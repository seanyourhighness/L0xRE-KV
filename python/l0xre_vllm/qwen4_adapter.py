# Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
"""Zero-fork vLLM 0.35.0 adapter for Qwen4Exp QSA (e.g., nvidia/Qwen4-35B-NVFP4).

Bridges Qwen4's native `QSAIndexer` (which stays in GPU VRAM and emits token-level
`topk_indices_buffer`) directly into `libl0xre_kv`'s host-mapped KV pool (`Q4_0` /
`FP8` / `BF16`) + 4-way set-associative VRAM hot cache + non-blocking miss bypass.

Activation:
    Set `L0XRE_KV_QWEN4_QSA=1` when launching vLLM with a Qwen4Exp checkpoint.
    All non-QSA layers (GDN Mamba states, PLE conv states, QSA indexer raw-key cache)
    continue running untouched in VRAM through stock vLLM.
"""

from __future__ import annotations

import os
from typing import Any

import torch

from vllm.logger import init_logger

from l0xre_vllm.config import L0xREvLLMConfig
from l0xre_vllm.pool_registry import L0xREPoolRegistry

logger = init_logger("vllm.l0xre_kv.qwen4")

_QWEN4_HOOKS_INSTALLED = False
_PLE_CACHES: dict[tuple[int, str], int] = {}
_HOST_EMBED_BUFFERS: list[torch.Tensor] = []


def get_ple_cache_stats() -> dict[str, dict[str, Any]]:
    """Return hit/miss statistics for active L0xRE C++ PLE host-RAM caches."""
    if not _PLE_CACHES:
        return {}
    from l0xre_kv import _C

    out: dict[str, dict[str, Any]] = {}
    for (obj_id, plane_name), handle in list(_PLE_CACHES.items()):
        out[f"{plane_name}@{obj_id}"] = dict(_C.ple_cache_stats(handle))
    return out


def _ple_cache_mib() -> int:
    raw = os.environ.get("L0XRE_PLE_CACHE_MIB", "1024").strip()
    try:
        return int(raw)
    except ValueError:
        return 1024


def is_qwen4_qsa_adapter_enabled() -> bool:
    raw = os.environ.get("L0XRE_KV_QWEN4_QSA", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def is_qwen4_idx_nvfp4_enabled() -> bool:
    raw = os.environ.get("L0XRE_QWEN4_IDX_NVFP4", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def resolve_auto_prefix_block_size(host_gib: float | None = None) -> int:
    """Resolve Qwen4 prefix-caching block_size (power of 2).

    Honors explicit integer `L0XRE_KV_QWEN4_PREFIX_BLOCK_SIZE`; when unset or
    `"auto"`, auto-sizes from `L0XRE_KV_HOST_GIB`:
      <= 10 GiB -> 1024
      <= 18 GiB -> 2048
       > 18 GiB -> 4096
    """
    raw = os.environ.get("L0XRE_KV_QWEN4_PREFIX_BLOCK_SIZE", "").strip().lower()
    if raw and raw != "auto":
        try:
            pref_bs = int(raw)
            return max(64, 1 << (max(64, pref_bs).bit_length() - 1))
        except ValueError:
            pass
    if host_gib is None:
        cfg = L0xREvLLMConfig.from_env()
        host_gib = (
            cfg.host_gib
            if cfg.host_gib is not None
            else (cfg.resolve_host_budget_bytes() / float(1 << 30))
        )
    if host_gib <= 10.0:
        return 1024
    if host_gib <= 18.0:
        return 2048
    return 4096


def _resolve_qwen4_qsa_layer_count(model_config: Any) -> int:
    """Return number of QSA/indexed_attention layers from model_config, defaulting to 10."""
    for attr in ("hf_text_config", "hf_config"):
        cfg = getattr(model_config, attr, None)
        if cfg is None:
            continue
        layer_types = getattr(cfg, "layer_types", None)
        if layer_types:
            count = sum(
                1 for lt in layer_types if lt in ("indexed_attention", "full_attention")
            )
            if count > 0:
                return count
    return 10


def _resolve_qwen4_compress_ratio(model_config: Any) -> int:
    """Return QSA indexer compress_ratio from model_config, defaulting to 4."""
    for attr in ("hf_text_config", "hf_config"):
        cfg = getattr(model_config, attr, None)
        if cfg is None:
            continue
        for key in ("indexer_compress_ratio", "compress_ratio"):
            val = getattr(cfg, key, None)
            if val is not None:
                try:
                    return max(1, int(val))
                except (TypeError, ValueError):
                    pass
    return 4


def is_qwen4_qsa_layer_module(mod: Any) -> bool:
    return bool(getattr(mod, "_l0xre_qwen4_qsa_active", False))


def install_qwen4_qsa_hooks() -> None:
    """Idempotently hook Qwen4ExpQSAAttention and Qwen4ExpQSAImpl in vLLM 0.35.0.

    No-op unless `L0XRE_KV_QWEN4_QSA=1` at layer instantiation / execution time, and
    silently skips on vLLM builds without `vllm.models.qwen4_exp.nvidia.qsa`.
    """
    global _QWEN4_HOOKS_INSTALLED
    if _QWEN4_HOOKS_INSTALLED:
        return
    try:
        # Must import `model` before `qsa` due to upstream circular import order
        import vllm.models.qwen4_exp.nvidia.model  # noqa: F401
        from vllm.models.qwen4_exp.nvidia import qsa as qwen4_qsa_mod
    except Exception:
        return

    _QWEN4_HOOKS_INSTALLED = True

    orig_attn_init = qwen4_qsa_mod.Qwen4ExpQSAAttention.__init__
    orig_do_kv_update = qwen4_qsa_mod.Qwen4ExpQSAImpl.do_kv_cache_update
    orig_impl_forward = qwen4_qsa_mod.Qwen4ExpQSAImpl.forward
    orig_get_kv_cfg = getattr(qwen4_qsa_mod.Qwen4ExpQSAAttention, "get_kv_cache_config", None)
    orig_backend_customize = getattr(qwen4_qsa_mod.Qwen4ExpQSABackend, "customize_spec", None)

    def _l0xre_qwen4_state_bytes() -> int:
        # When QSA main K/V lives in L0xRE Host RAM, its VRAM cost per token is 0
        # (only QSAIndexer compressed keys stay in VRAM at 64 B/tok/layer BF16).
        # Reporting 64 B/tok lets vLLM pack QSA+QSAIndexer beside single-layer GDN
        # Mamba groups (2.125 MiB/block) at block_size=3264 (~5.5M KV tokens in 30 GiB RAM
        # + 3.5 GiB compact VRAM on a single 32 GB RTX 5090!).
        raw = os.environ.get("L0XRE_KV_QWEN4_STATE_BYTES", "4").strip()
        try:
            val = int(raw)
        except ValueError:
            val = 4
        return val

    def _l0xre_qwen4_block_size() -> int:
        # Target QSA/hybrid manager block size (multiple of 64 & 4; 3264 = 3*1088 fits
        # 10x QSAIndexer compressed key layers in 2,040 KiB <= 1 GDN Mamba layer 2,176 KiB).
        raw = os.environ.get("L0XRE_KV_QWEN4_BLOCK_SIZE", "3264").strip()
        try:
            val = int(raw)
        except ValueError:
            val = 3264
        return val

    def l0xre_qwen4_attn_init(self, *args: Any, **kwargs: Any) -> None:
        orig_attn_init(self, *args, **kwargs)
        if not is_qwen4_qsa_adapter_enabled():
            self._l0xre_qwen4_qsa_active = False
            return
        if getattr(self, "index_group", None) is not None:
            logger.warning(
                "[l0xre_vllm.qwen4] Disabling L0xRE QSA adapter on %s because upstream HiSparse is active.",
                getattr(self, "layer_name", "<unknown>"),
            )
            self._l0xre_qwen4_qsa_active = False
            return

        # Route K/V writes through Qwen4ExpQSAImpl.do_kv_cache_update -> L0xRELayerPool
        # and keep Q/K/V/output_gate in BF16 for clean-room libl0xre_kv kernels.
        self.use_fused_qsa_prepare = False
        self.flashinfer_qsa_supported = False
        self.q_dtype = torch.bfloat16
        self._l0xre_qwen4_qsa_active = True
        self.impl._l0xre_qwen4_qsa_active = True
        self.impl._l0xre_cfg = L0xREvLLMConfig.from_env()
        self.impl._l0xre_pool = None
        self.impl._l0xre_hot_tok_cap = 0
        self.impl._l0xre_compress_ratio = int(getattr(getattr(self, "indexer", None), "compress_ratio", 1))

    def l0xre_qwen4_do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        if not getattr(self, "_l0xre_qwen4_qsa_active", False):
            return orig_do_kv_update(self, layer, key, value, kv_cache, slot_mapping)

        pool = getattr(self, "_l0xre_pool", None)
        if pool is None or getattr(pool, "_handle", 0) == 0:
            pool = L0xREPoolRegistry.get(getattr(layer, "layer_name", ""))
            if pool is None:
                return
            self._l0xre_pool = pool
            self._l0xre_hot_tok_cap = int(pool.cfg.hot_blocks) * int(pool.cfg.block_size)
        k_bf16 = key if (key.dtype is torch.bfloat16 and key.is_contiguous()) else key.to(torch.bfloat16).contiguous()
        v_bf16 = value if (value.dtype is torch.bfloat16 and value.is_contiguous()) else value.to(torch.bfloat16).contiguous()
        sm = slot_mapping if slot_mapping.is_contiguous() else slot_mapping.contiguous()
        cfg: L0xREvLLMConfig = getattr(self, "_l0xre_cfg", None) or L0xREvLLMConfig.from_env()
        admit_mode = cfg.resolve_prefill_admit_mode(
            int(k_bf16.shape[0]),
            in_cudagraph=torch.cuda.is_current_stream_capturing(),
            block_size=int(pool.cfg.block_size),
        )
        pool.kv_write_and_index(k_bf16, v_bf16, sm, admit_mode=admit_mode)

    def l0xre_qwen4_impl_forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: Any,
        output: torch.Tensor,
        *,
        token_to_req: torch.Tensor,
        use_prefill_config: bool,
        output_gate: torch.Tensor,
        block_indices: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        if not getattr(self, "_l0xre_qwen4_qsa_active", False):
            return orig_impl_forward(
                self,
                layer,
                query,
                kv_cache,
                attn_metadata,
                output,
                token_to_req=token_to_req,
                use_prefill_config=use_prefill_config,
                output_gate=output_gate,
                block_indices=block_indices,
                positions=positions,
            )

        num_tokens = int(attn_metadata.num_actual_tokens)
        if num_tokens == 0:
            return output

        pool = getattr(self, "_l0xre_pool", None)
        if pool is None or getattr(pool, "_handle", 0) == 0:
            pool = L0xREPoolRegistry.get(getattr(layer, "layer_name", ""))
            if pool is None:
                output.zero_()
                return output
            self._l0xre_pool = pool
            self._l0xre_hot_tok_cap = int(pool.cfg.hot_blocks) * int(pool.cfg.block_size)

        compress_ratio = getattr(self, "_l0xre_compress_ratio", None)
        if compress_ratio is None:
            compress_ratio = int(getattr(getattr(layer, "indexer", None), "compress_ratio", 1))
            self._l0xre_compress_ratio = compress_ratio
        if compress_ratio > 1:
            # vLLM 0.36+ QSA indexer returns compressed block IDs [num_tokens, block_topk]
            # and logical query positions [num_tokens] (with open-group causal tail).
            selected_blocks = block_indices[:num_tokens]
            if selected_blocks.dtype != torch.int32 or not selected_blocks.is_contiguous():
                selected_blocks = selected_blocks.to(torch.int32).contiguous()
            pos_slice = positions[:num_tokens]
            if pos_slice.dtype != torch.int32 or not pos_slice.is_contiguous():
                pos_slice = pos_slice.to(torch.int32).contiguous()
            sel_arg = selected_blocks
            counts_or_pos = pos_slice
        else:
            # Legacy packed topk_indices_buffer [num_tokens, TOPK + 1] (last col = valid_count)
            topk_buffer = getattr(layer, "topk_indices_buffer", None)
            if topk_buffer is None:
                raise RuntimeError("Qwen4ExpQSAAttention did not provide topk_indices_buffer")
            selected_packed = topk_buffer[:num_tokens]
            sel_arg = selected_packed[:, :-1]
            counts_or_pos = selected_packed[:, -1].contiguous()

        q_slice = query[:num_tokens]
        gate_slice = output_gate[:num_tokens]
        if gate_slice.ndim == 2:
            gate_slice = gate_slice.view(q_slice.shape)
        out_slice = output[:num_tokens]
        t2r = token_to_req[:num_tokens]
        if t2r.dtype != torch.int32 or not t2r.is_contiguous():
            t2r = t2r.to(torch.int32).contiguous()

        q_bf16 = q_slice.to(torch.bfloat16).contiguous() if (q_slice.dtype != torch.bfloat16 or not q_slice.is_contiguous()) else q_slice
        gate_bf16 = gate_slice.to(torch.bfloat16).contiguous() if (gate_slice.dtype != torch.bfloat16 or not gate_slice.is_contiguous()) else gate_slice
        out_bf16 = torch.empty_like(q_bf16) if (out_slice.dtype != torch.bfloat16 or not out_slice.is_contiguous()) else out_slice

        cfg: L0xREvLLMConfig = getattr(self, "_l0xre_cfg", None) or L0xREvLLMConfig.from_env()
        hot_tok_cap = getattr(self, "_l0xre_hot_tok_cap", 0) or (int(pool.cfg.hot_blocks) * int(pool.cfg.block_size))
        max_seq_len = int(getattr(attn_metadata, "max_seq_len", 0) or 0)
        enable_promo = cfg.should_enable_promotion(num_tokens, max_seq_len, hot_tok_cap)
        split_k = cfg.split_k
        spec_tile_q = 0
        num_reqs = int(getattr(attn_metadata, "num_reqs", 0) or 0)
        if not use_prefill_config and compress_ratio > 1 and num_reqs > 0 and (num_tokens % num_reqs) == 0:
            q_per_req = num_tokens // num_reqs
            if 1 <= q_per_req <= 8:
                spec_tile_q = q_per_req
        if split_k <= 0:
            # Explicit phase-aware dispatch (zero CPU-GPU sync, CUDA-graph safe):
            if not use_prefill_config:
                if compress_ratio > 1 and num_tokens >= 2 and spec_tile_q != 1:
                    eff_tile = spec_tile_q if spec_tile_q >= 2 else 8
                    nqt = (num_tokens + eff_tile - 1) // eff_tile
                    if nqt <= 1:
                        split_k = 64
                    elif nqt <= 4:
                        split_k = 32
                    elif nqt <= 20:
                        split_k = 16
                    elif nqt <= 32:
                        split_k = 8
                    else:
                        split_k = 4
                elif num_tokens <= 4:
                    split_k = 32
                elif num_tokens <= 24:
                    split_k = 16
                else:
                    split_k = 8 if num_tokens <= 128 else 4
            else:
                if num_tokens >= 128 and (num_reqs <= 0 or num_tokens >= 16 * num_reqs):
                    split_k = 1
                elif compress_ratio > 1 and num_tokens >= 2:
                    split_k = 64 if num_tokens <= 8 else (32 if num_tokens <= 32 else (16 if num_tokens <= 80 else (8 if num_tokens <= 160 else 4)))
                elif num_tokens <= 4:
                    split_k = 32
                else:
                    split_k = 8 if num_tokens <= 128 else 4
        bt = attn_metadata.block_table
        if not bt.is_contiguous():
            bt = bt.contiguous()
        pool.paged_token_sparse_attention(
            q_bf16,
            sel_arg,
            valid_counts=counts_or_pos,
            block_tables=bt,
            token_to_req=t2r,
            output_gate=gate_bf16,
            softmax_scale=float(self.scale),
            output=out_bf16,
            split_k=split_k,
            enable_promotion=enable_promo,
            compress_ratio=compress_ratio,
            spec_tile_q=spec_tile_q,
        )

        if out_bf16 is not out_slice:
            out_slice.copy_(out_bf16.to(out_slice.dtype))
        return output

    qwen4_qsa_mod.Qwen4ExpQSAAttention.__init__ = l0xre_qwen4_attn_init
    qwen4_qsa_mod.Qwen4ExpQSAImpl.do_kv_cache_update = l0xre_qwen4_do_kv_cache_update
    qwen4_qsa_mod.Qwen4ExpQSAImpl.forward = l0xre_qwen4_impl_forward

    if orig_get_kv_cfg is not None:
        from dataclasses import replace as _dc_replace

        def l0xre_qwen4_get_kv_cache_config(self, vllm_config: Any) -> Any:
            lc = orig_get_kv_cfg(self, vllm_config)
            sb = _l0xre_qwen4_state_bytes()
            if getattr(self, "_l0xre_qwen4_qsa_active", False) and sb > 0:
                return _dc_replace(lc, spec=_dc_replace(lc.spec, state_content_bytes=sb))
            return lc

        qwen4_qsa_mod.Qwen4ExpQSAAttention.get_kv_cache_config = l0xre_qwen4_get_kv_cache_config

    if orig_backend_customize is not None:
        from dataclasses import replace as _dc_replace

        @classmethod
        def l0xre_qwen4_customize_spec(cls, spec: Any) -> Any:
            out_spec = orig_backend_customize(spec)
            sb = _l0xre_qwen4_state_bytes()
            if is_qwen4_qsa_adapter_enabled() and sb > 0:
                return _dc_replace(out_spec, state_content_bytes=sb)
            return out_spec

        qwen4_qsa_mod.Qwen4ExpQSABackend.customize_spec = l0xre_qwen4_customize_spec

    # Hook Platform.update_block_size_for_backend so Qwen4 hybrid block_size scales
    # cleanly to L0XRE_KV_QWEN4_BLOCK_SIZE (default 3264) WITHOUT bloating Mamba padding!
    try:
        from vllm.platforms.interface import Platform as _VllmPlatform

        orig_update_bs = _VllmPlatform.update_block_size_for_backend

        @classmethod
        def l0xre_update_block_size_for_backend(cls, vllm_config: Any) -> None:
            orig_update_bs.__func__(cls, vllm_config)
            if not is_qwen4_qsa_adapter_enabled():
                return
            arch = getattr(vllm_config.model_config, "architecture", "") or ""
            if "Qwen4" not in arch:
                return
            target_bs = _l0xre_qwen4_block_size()
            cc = vllm_config.cache_config
            # Keep 10x (QSA logical + QSAIndexer compressed key) <= 1 Mamba page
            # so Mamba layers remain 1-layer overlaid groups even under bf16 SSM.
            mamba_page = getattr(cc, "mamba_page_size_padded", None)
            qsa_per_tok_all_layers = 0
            if mamba_page is not None and mamba_page > 0:
                idx_kv_dtype = getattr(
                    getattr(vllm_config, "attention_config", None),
                    "indexer_kv_dtype",
                    "bf16",
                )
                cr = _resolve_qwen4_compress_ratio(vllm_config.model_config)
                if is_qwen4_idx_nvfp4_enabled():
                    idx_b_per_tok = (72 + cr - 1) // cr  # 72 B/row / compress_ratio (= 18 at cr=4)
                elif str(idx_kv_dtype).startswith("fp8"):
                    idx_b_per_tok = (144 + cr - 1) // cr  # 36 at cr=4
                else:
                    idx_b_per_tok = (256 + cr - 1) // cr  # 64 at cr=4
                num_qsa_layers = _resolve_qwen4_qsa_layer_count(vllm_config.model_config)
                qsa_per_tok_all_layers = num_qsa_layers * (
                    _l0xre_qwen4_state_bytes() + idx_b_per_tok
                )
                max_fit_bs = max(
                    64, ((mamba_page // max(1, qsa_per_tok_all_layers)) // 64) * 64
                )
                target_bs = min(target_bs, max_fit_bs)
            if cc.enable_prefix_caching:
                # Power-of-2 block size aligns cleanly with 2^k Mamba/DFlash/raw-key
                # groups so scheduler hash_block_size (lcm) stays 1024..4096 instead
                # of exploding when coprime factors (e.g. 51 in 3264) appear.
                pref_pow2 = resolve_auto_prefix_block_size()
                # Allow power-of-2 prefix block size (e.g. 4096 under fp8/nvfp4 indexer + bf16 Mamba)
                # when it fits within +10% of the Mamba page so we do not waste ~48% of each page.
                if (
                    mamba_page is not None
                    and mamba_page > 0
                    and qsa_per_tok_all_layers > 0
                    and pref_pow2 > target_bs
                    and pref_pow2 * qsa_per_tok_all_layers <= int(mamba_page * 1.10)
                ):
                    target_bs = pref_pow2
                    cc.mamba_page_size_padded = max(
                        mamba_page, pref_pow2 * qsa_per_tok_all_layers
                    )
                else:
                    cap_bs = min(target_bs, pref_pow2)
                    target_bs = max(64, 1 << (cap_bs.bit_length() - 1))
            if target_bs != cc.block_size and target_bs % 64 == 0:
                logger.info(
                    "[l0xre_vllm.qwen4] Scaling QSA block_size %d -> %d tokens (keeping mamba_page_size_padded=%s, prefix_caching=%s).",
                    cc.block_size,
                    target_bs,
                    cc.mamba_page_size_padded,
                    cc.enable_prefix_caching,
                )
                cc.block_size = target_bs
                if cc.enable_prefix_caching:
                    cc.mamba_block_size = target_bs

        _VllmPlatform.update_block_size_for_backend = l0xre_update_block_size_for_backend
    except Exception as exc:
        logger.warning("[l0xre_vllm.qwen4] Could not hook update_block_size_for_backend: %s", exc)

    # Zero-fork 4-bit NVFP4 QSAIndexer hook (L0XRE_QWEN4_IDX_NVFP4=1):
    # Compresses compressed_key_cache from 128 B/row (FP8) / 256 B/row (BF16) to
    # 72 B/row (64B OCP E2M1 + 8B E4M3 scales = 1.78x VRAM & bandwidth reduction vs FP8)
    # and runs clean-room Tensor Core m16n8k16 decode/prefill scoring before vLLM's _topk.
    try:
        import vllm.envs as _vllm_envs
        from vllm.models.qwen4_exp.common.qsa_indexer import (
            canonical_qsa_rope_positions as _canon_qsa_rope_pos,
        )
        from vllm.models.qwen4_exp.nvidia import qsa_indexer as _qsa_idx_mod
        from vllm.models.qwen4_exp.nvidia.ops import (
            qsa as _qsa_ops_mod_idx,
            qsa_indexer as _qsa_idx_ops_mod,
        )

        orig_idx_init = _qsa_idx_mod.QSAIndexer.__init__
        orig_idx_forward = _qsa_idx_mod.QSAIndexer.forward
        orig_warmup_idx = getattr(_qsa_idx_ops_mod, "warmup_qsa_mqa_paged_decode", None)

        _idx_nvfp4_logged = [False]

        def l0xre_qsa_idx_init(self: Any, *args: Any, **kwargs: Any) -> None:
            orig_idx_init(self, *args, **kwargs)
            self._l0xre_idx_nvfp4 = False
            if (
                is_qwen4_qsa_adapter_enabled()
                and is_qwen4_idx_nvfp4_enabled()
                and int(getattr(self, "index_head_dim", 0)) == 128
                and int(getattr(self, "index_n_heads", 0)) in (4, 8)
                and int(getattr(self, "index_kv_heads", 0)) == 1
            ):
                self.indexer_dtype = torch.bfloat16
                self.compressed_key_cache.head_size = 72
                self.compressed_key_cache.dtype = torch.uint8
                self._l0xre_idx_nvfp4 = True
                if not _idx_nvfp4_logged[0]:
                    _idx_nvfp4_logged[0] = True
                    logger.info(
                        "[l0xre_vllm.qwen4] NVFP4 QSAIndexer enabled (H=%d, D=128 -> 72 B/row uint8, 1.78x vs fp8, Tensor Core m16n8k16).",
                        int(self.index_n_heads),
                    )

        def l0xre_qsa_idx_forward(
            self: Any,
            projected_qk: torch.Tensor,
            positions: torch.Tensor,
            out: torch.Tensor | None = None,
            *,
            attn: Any,
            qkv: torch.Tensor | None = None,
            slot_mapping: torch.Tensor | None = None,
            main_kv_cache: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
            if not getattr(self, "_l0xre_idx_nvfp4", False):
                return orig_idx_forward(
                    self,
                    projected_qk,
                    positions,
                    out,
                    attn=attn,
                    qkv=qkv,
                    slot_mapping=slot_mapping,
                    main_kv_cache=main_kv_cache,
                )

            metadata = self._metadata()
            if metadata is None:
                if self.skip_topk and out is not None:
                    return out, None
                result = torch.full(
                    (projected_qk.shape[0], self.block_topk),
                    -1,
                    dtype=torch.int32,
                    device=projected_qk.device,
                )
                if out is not None:
                    out.copy_(result)
                    return out, None
                return result, None

            from l0xre_kv import _C

            raw_metadata, compressed_metadata = metadata
            num_tokens = raw_metadata.num_actual_tokens
            projected_qk = projected_qk[:num_tokens]
            positions = positions[..., :num_tokens]

            projected_q, raw_keys = projected_qk.split(
                (
                    self.index_n_heads * self.index_head_dim,
                    self.index_kv_heads * self.index_head_dim,
                ),
                dim=-1,
            )
            raw_key_state_cache = self.raw_key_cache
            compressed_key_cache = self.compressed_key_cache.kv_cache

            q = projected_q.reshape(-1, self.index_n_heads, self.index_head_dim)
            q = self.q_layernorm(q.reshape(-1, self.index_head_dim)).reshape_as(q)
            q = _qsa_idx_mod.apply_qsa_rope(self.rotary_emb, positions, q)
            if q.dtype != torch.bfloat16:
                q = q.to(torch.bfloat16)

            raw_key_cache = raw_key_state_cache.key_cache
            rope_position_cache = raw_key_state_cache.rope_position_cache
            if rope_position_cache is None:
                position_rows = raw_metadata.logical_positions.view(-1, 1, 1).expand(
                    -1, 1, 3
                )
            else:
                position_rows = _canon_qsa_rope_pos(positions).to(
                    device=raw_key_cache.device
                )

            pooled, first_positions = _qsa_ops_mod_idx.qsa_compress_groups_with_ratio(
                raw_keys.reshape(-1, 1, self.index_head_dim),
                position_rows,
                raw_key_cache,
                raw_metadata.block_table,
                raw_metadata.token_to_req,
                raw_metadata.query_start_loc,
                raw_metadata.logical_positions,
                compressed_metadata.slot_mapping,
                self.compress_ratio,
                rope_position_cache,
            )
            compressed_keys = self.k_layernorm(
                pooled.reshape(-1, self.index_head_dim)
            ).reshape(-1, 1, self.index_head_dim)
            if getattr(self.rotary_emb, "mrope_section", None):
                first_positions = first_positions.transpose(0, 1)
            else:
                first_positions = first_positions[:, 0]
            compressed_keys = _qsa_idx_mod.apply_qsa_rope(
                self.rotary_emb,
                first_positions,
                compressed_keys,
            )
            if compressed_keys.dtype != torch.bfloat16 or not compressed_keys.is_contiguous():
                compressed_keys = compressed_keys.to(torch.bfloat16).contiguous()
            cslots = compressed_metadata.slot_mapping
            if cslots.dtype != torch.int64 or not cslots.is_contiguous():
                cslots = cslots.to(torch.int64).contiguous()
            _C.qsa_idx_nvfp4_write(compressed_keys, cslots, compressed_key_cache)

            _qsa_ops_mod_idx.qsa_store_cache_rows(
                raw_key_cache,
                raw_metadata.slot_mapping,
                raw_keys,
            )
            if rope_position_cache is not None:
                _qsa_ops_mod_idx.qsa_store_cache_rows(
                    rope_position_cache,
                    raw_metadata.slot_mapping,
                    position_rows,
                )

            if self.skip_topk:
                if out is None:
                    raise RuntimeError("QSA top-k reuse requires an output buffer")
                return out, None

            if out is None:
                out = torch.empty(
                    num_tokens, self.block_topk, dtype=torch.int32, device=q.device
                )
            elif out.shape != (num_tokens, self.block_topk):
                raise ValueError("QSA selection output has an invalid shape")

            num_decode_tokens = compressed_metadata.num_decode_tokens
            decode_query_len = compressed_metadata.decode_query_len
            visible_blocks = compressed_metadata.visible_blocks[:num_tokens]
            if not visible_blocks.is_contiguous():
                visible_blocks = visible_blocks.contiguous()
            block_indices = out
            topk_ws_bytes = int(getattr(_qsa_idx_ops_mod, "_TOPK_WORKSPACE_BYTES", 1024 * 1024))

            if num_decode_tokens:
                num_decodes = compressed_metadata.num_decodes
                if num_decodes * decode_query_len != num_decode_tokens:
                    raise ValueError("QSA decode rows must form a uniform request batch")
                decode_slice = slice(0, num_decode_tokens)
                q_dec = q[decode_slice]
                if not q_dec.is_contiguous():
                    q_dec = q_dec.contiguous()
                pt_dec = compressed_metadata.block_table[:num_decodes]
                if pt_dec.stride(1) != 1:
                    pt_dec = pt_dec.contiguous()
                vis_dec = visible_blocks[decode_slice]
                columns = int(pt_dec.shape[1]) * int(compressed_key_cache.shape[1])
                logits = torch.empty(
                    (num_decode_tokens, columns), dtype=torch.float32, device=q.device
                )
                _C.qsa_idx_nvfp4_score_decode(
                    q_dec,
                    compressed_key_cache,
                    pt_dec,
                    vis_dec,
                    logits,
                    int(decode_query_len),
                )
                _qsa_idx_ops_mod._topk(
                    logits,
                    vis_dec,
                    self.token_topk,
                    self.compress_ratio,
                    block_indices[decode_slice],
                    torch.empty((topk_ws_bytes,), dtype=torch.uint8, device=q.device),
                    self.topk_backend,
                    prefill=False,
                )

            if num_decode_tokens < num_tokens:
                num_decodes = compressed_metadata.num_decodes
                prefill_slice = slice(num_decode_tokens, num_tokens)
                q_pre = q[prefill_slice]
                if not q_pre.is_contiguous():
                    q_pre = q_pre.contiguous()
                pt_pre = compressed_metadata.block_table[num_decodes:]
                if pt_pre.stride(1) != 1:
                    pt_pre = pt_pre.contiguous()
                qsl_pre = compressed_metadata.query_start_loc[num_decodes:]
                if not qsl_pre.is_contiguous():
                    qsl_pre = qsl_pre.contiguous()
                vis_pre = visible_blocks[prefill_slice]
                rows = int(q_pre.shape[0])
                full_cols = int(pt_pre.shape[1]) * int(compressed_key_cache.shape[1])
                logits_width = _qsa_idx_ops_mod.qsa_prefill_logits_width(
                    compressed_metadata.max_seq_len,
                    self.compress_ratio,
                    full_cols,
                )
                max_logits_bytes = int(_vllm_envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB) * 1024 * 1024
                rows_per_chunk = max(1, max_logits_bytes // max(4, logits_width * 4))
                budget_bytes = max(max_logits_bytes, full_cols * 4)
                logits_workspace = q_pre.new_empty(budget_bytes // 4, dtype=torch.float32)
                topk_workspace = torch.empty(
                    (topk_ws_bytes,), dtype=torch.uint8, device=q.device
                )
                for q_start in range(0, rows, rows_per_chunk):
                    q_end = min(q_start + rows_per_chunk, rows)
                    n_chunk = q_end - q_start
                    logits_chunk = logits_workspace[: n_chunk * logits_width].view(
                        n_chunk, logits_width
                    )
                    _C.qsa_idx_nvfp4_score_prefill(
                        q_pre,
                        compressed_key_cache,
                        pt_pre,
                        qsl_pre,
                        vis_pre,
                        logits_chunk,
                        q_start,
                        n_chunk,
                        int(compressed_metadata.max_query_len),
                    )
                    _qsa_idx_ops_mod._topk(
                        logits_chunk,
                        vis_pre[q_start:q_end],
                        self.token_topk,
                        self.compress_ratio,
                        block_indices[num_decode_tokens + q_start : num_decode_tokens + q_end],
                        topk_workspace,
                        self.topk_backend,
                        prefill=True,
                    )

            return out, None

        _qsa_idx_mod.QSAIndexer.__init__ = l0xre_qsa_idx_init
        _qsa_idx_mod.QSAIndexer.forward = l0xre_qsa_idx_forward

        if orig_warmup_idx is not None:

            def l0xre_warmup_qsa_mqa_paged_decode(*args: Any, **kwargs: Any) -> Any:
                if is_qwen4_qsa_adapter_enabled() and is_qwen4_idx_nvfp4_enabled():
                    return []
                return orig_warmup_idx(*args, **kwargs)

            _qsa_idx_ops_mod.warmup_qsa_mqa_paged_decode = l0xre_warmup_qsa_mqa_paged_decode
    except Exception as exc:
        logger.warning("[l0xre_vllm.qwen4] Could not hook QSAIndexer for NVFP4: %s", exc)

    # Skip unused stock Triton QSA attention warmup (L0xRE uses compiled CUDA kernels
    # over host-mapped pools, so owner.kv_cache is a CPU placeholder tensor).
    try:
        from vllm.models.qwen4_exp.nvidia.ops import qsa as _qsa_ops_mod

        orig_warmup_qsa = _qsa_ops_mod.warmup_qsa_sparse_paged_attention

        def l0xre_warmup_qsa_sparse_paged_attention(*args: Any, **kwargs: Any) -> Any:
            if is_qwen4_qsa_adapter_enabled():
                # Pre-compile Qwen4 QSA group-compression and PLE short-conv Triton
                # kernels at engine startup so live serving incurs zero first-request
                # Triton JIT spikes.
                try:
                    dev = torch.device("cuda")
                    comp_ratio = int(kwargs.get("compress_ratio", 4) or 4)
                    if comp_ratio > 1 and hasattr(_qsa_ops_mod, "qsa_compress_groups_with_ratio"):
                        rows = 8
                        rk = torch.zeros((rows, 1, 128), dtype=torch.bfloat16, device=dev)
                        rp = torch.zeros((rows, 1, 3), dtype=torch.int64, device=dev)
                        rc = torch.zeros((2, 16, 1, 3), dtype=torch.int64, device=dev)
                        bt = torch.zeros((2, 1), dtype=torch.int32, device=dev)
                        t2r = torch.zeros((rows,), dtype=torch.int32, device=dev)
                        qsl = torch.tensor([0, rows], dtype=torch.int32, device=dev)
                        lpos = torch.arange(rows, dtype=torch.int32, device=dev)
                        cslots = torch.full((rows,), -1, dtype=torch.int64, device=dev)
                        csc = torch.zeros((2, 16, 1, 128), dtype=torch.bfloat16, device=dev)
                        for rope_arg in (None, rc):
                            _qsa_ops_mod.qsa_compress_groups_with_ratio(
                                rk, rp, csc, bt, t2r, qsl, lpos, cslots, comp_ratio, rope_cache=rope_arg
                            )
                    from vllm.models.qwen4_exp.common.ops.ple import ple_conv as _ple_conv

                    C_ple, K_ple = 2048, 4
                    w_ple = torch.zeros((C_ple, K_ple), dtype=torch.bfloat16, device=dev)
                    st_ple = torch.zeros((4, C_ple, 16), dtype=torch.bfloat16, device=dev)
                    sidx = torch.zeros((1,), dtype=torch.int32, device=dev)
                    qsl_1 = torch.tensor([0, 4], dtype=torch.int32, device=dev)
                    hinit = torch.zeros((1,), dtype=torch.bool, device=dev)
                    nacc = torch.ones((1,), dtype=torch.int32, device=dev)
                    for out_res_flag in (False, True):
                        inp4 = torch.zeros((4, C_ple), dtype=torch.bfloat16, device=dev)
                        res4 = torch.zeros((4, C_ple), dtype=torch.bfloat16, device=dev)
                        ores4 = torch.zeros((4, C_ple), dtype=torch.bfloat16, device=dev) if out_res_flag else None
                        _ple_conv(
                            inp4, res4, st_ple, w_ple, sidx, ores4,
                            mode="prefill", dilation=1, query_start_loc=qsl_1, has_initial_states=hinit,
                        )
                        for sq in (2, 3, 4, 5, 6, 7, 8):
                            inp_s = torch.zeros((sq, C_ple), dtype=torch.bfloat16, device=dev)
                            res_s = torch.zeros((sq, C_ple), dtype=torch.bfloat16, device=dev)
                            ores_s = torch.zeros((sq, C_ple), dtype=torch.bfloat16, device=dev) if out_res_flag else None
                            qsl_s = torch.tensor([0, sq], dtype=torch.int32, device=dev)
                            _ple_conv(
                                inp_s, res_s, st_ple, w_ple, sidx, ores_s,
                                mode="spec", dilation=1, query_start_loc=qsl_s,
                                num_accepted_tokens=nacc, spec_query_len=sq,
                            )
                    torch.cuda.synchronize()
                    logger.info(
                        "[l0xre_vllm.qwen4] Pre-warmed QSA group-compression and PLE conv Triton kernels."
                    )
                except Exception as exc:
                    logger.debug("[l0xre_vllm.qwen4] Optional QSA/PLE Triton pre-warmup skipped: %s", exc)
                return ["l0xre_cuda_host_sparse"]
            return orig_warmup_qsa(*args, **kwargs)

        _qsa_ops_mod.warmup_qsa_sparse_paged_attention = l0xre_warmup_qsa_sparse_paged_attention
    except Exception:
        pass

    # Accelerate disk-offloaded PLE n-gram row reads with zero-syscall mmap direct
    # gather (default: shares Linux OS page cache with 0 anonymous RAM overhead) or
    # C++ 4-way host-RAM cache + parallel pread when L0XRE_PLE_MMAP=0.
    try:
        import atexit
        from vllm.models.qwen4_exp.nvidia import ngram_embedding as _ple_mod

        orig_ple_read_rows = _ple_mod.Qwen4ExpPLEDiskOffloadEmbedding._read_rows
        orig_ple_gather_host_rows = (
            _ple_mod.Qwen4ExpPLEDiskOffloadEmbedding._gather_host_rows
        )

        def _ple_mmap_enabled() -> bool:
            raw = os.environ.get("L0XRE_PLE_MMAP", "1").strip().lower()
            return raw in ("1", "true", "yes", "on")

        def _cleanup_ple_caches() -> None:
            try:
                from l0xre_kv import _C

                for handle in list(_PLE_CACHES.values()):
                    _C.ple_cache_destroy(handle)
                _PLE_CACHES.clear()
            except Exception:
                pass

        atexit.register(_cleanup_ple_caches)

        def l0xre_ple_gather_host_rows(self: Any, ids: torch.Tensor) -> None:
            if not is_qwen4_qsa_adapter_enabled() or not _ple_mmap_enabled():
                return orig_ple_gather_host_rows(self, ids)
            num_tokens = ids.shape[0]
            if not self._fds:
                for _, host in self._planes.values():
                    host[:num_tokens].view(torch.uint8).zero_()
                return
            from l0xre_kv import _C

            flat_ids = ids.reshape(-1)
            if not flat_ids.is_contiguous():
                flat_ids = flat_ids.contiguous()
            for name, (_, host) in self._planes.items():
                out = host[:num_tokens].flatten(0, 1).view(torch.uint8)
                key = (id(self), f"mmap:{name}")
                handle = _PLE_CACHES.get(key)
                if handle is None:
                    row_bytes = int(out.shape[1])
                    threads = int(os.environ.get("L0XRE_PLE_THREADS", "0"))
                    # Zero anonymous RAM: OS page cache holds the full PLE table directly
                    handle = int(_C.ple_cache_create(row_bytes, 0, threads))
                    _PLE_CACHES[key] = handle
                    logger.info(
                        "[l0xre_vllm.qwen4] Enabled zero-syscall C++ mmap PLE direct gather "
                        "(plane=%s, row_bytes=%d, shard_size=%d, 0 MiB anonymous RAM).",
                        name,
                        row_bytes,
                        int(self._shard_size),
                    )
                fds, bases = self._sources[name]
                _C.ple_cache_gather_ids(
                    handle,
                    fds.contiguous(),
                    bases.contiguous(),
                    int(self._shard_size),
                    int(self.org_vocab_size),
                    flat_ids,
                    out,
                )

        def l0xre_ple_read_rows(
            self: Any,
            name: str,
            shard: torch.Tensor,
            local: torch.Tensor,
            rows: torch.Tensor,
        ) -> None:
            cache_mib = _ple_cache_mib()
            if not is_qwen4_qsa_adapter_enabled() or cache_mib < 0:
                return orig_ple_read_rows(self, name, shard, local, rows)
            from l0xre_kv import _C

            key = (id(self), name)
            handle = _PLE_CACHES.get(key)
            if handle is None:
                row_bytes = int(rows.shape[1])
                threads = int(os.environ.get("L0XRE_PLE_THREADS", "0"))
                handle = int(_C.ple_cache_create(row_bytes, cache_mib, threads))
                _PLE_CACHES[key] = handle
                st = _C.ple_cache_stats(handle)
                logger.info(
                    "[l0xre_vllm.qwen4] Enabled C++ PLE fast gather + 4-way host-RAM cache "
                    "(plane=%s, row_bytes=%d, cache_mib=%d, capacity_rows=%d).",
                    name,
                    row_bytes,
                    cache_mib,
                    int(st["capacity_rows"]),
                )
            fds, bases = self._sources[name]
            _C.ple_cache_read_rows(
                handle,
                fds.contiguous(),
                bases.contiguous(),
                shard.contiguous(),
                local.contiguous(),
                rows,
            )

        _ple_mod.Qwen4ExpPLEDiskOffloadEmbedding._gather_host_rows = (
            l0xre_ple_gather_host_rows
        )
        _ple_mod.Qwen4ExpPLEDiskOffloadEmbedding._read_rows = l0xre_ple_read_rows
    except Exception as exc:
        logger.warning("[l0xre_vllm.qwen4] Could not hook PLE disk offload reader: %s", exc)

    # Wire zero-fork SupportsEagle3 aux-hidden-state capture on Qwen4Exp so
    # vLLM 0.36's native DFlash2/DSpark/EAGLE-3 speculators work out of the box.
    # Captures Qwen4's post-hc_attn_norm `attn_mix` tensor (`block_input`, [T, H])
    # at each requested 1-based layer boundary (e.g. target_layer_ids=[19,23,27,31,35]
    # -> aux_layers=(20,24,28,32,36)), with zero overhead when spec decode is off.
    try:
        from vllm.models.qwen4_exp.nvidia import model as _qwen4_model_mod

        _ModelCls = _qwen4_model_mod.Qwen4ExpModel
        _CausalCls = _qwen4_model_mod.Qwen4ExpForCausalLM
        _CondCls = _qwen4_model_mod.Qwen4ExpForConditionalGeneration

        orig_model_forward = _ModelCls.forward

        def _clear_aux_hooks(inner_model: Any) -> None:
            for handle in getattr(inner_model, "_l0xre_aux_hook_handles", ()):
                try:
                    handle.remove()
                except Exception:
                    pass
            inner_model._l0xre_aux_hook_handles = []

        def _configure_qwen4_aux_layers(inner_model: Any, layers: tuple[int, ...]) -> None:
            _clear_aux_hooks(inner_model)
            aux_tuple = tuple(int(i) for i in layers)
            inner_model.aux_hidden_state_layers = aux_tuple
            if not aux_tuple:
                return
            tap_mode = os.environ.get("L0XRE_QWEN4_AUX_TAP", "attn_mix").strip().lower()
            handles = []
            start_layer = int(getattr(inner_model, "start_layer", 0))
            end_layer = int(getattr(inner_model, "end_layer", len(inner_model.layers)))
            for layer_idx in aux_tuple:
                if layer_idx < start_layer or layer_idx >= end_layer:
                    continue
                dec_layer = inner_model.layers[layer_idx]
                if tap_mode == "hc_mean":
                    def _make_hc_mean_hook(m_ref: Any, d_ref: Any):
                        def _pre_hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                            buf = getattr(m_ref, "_l0xre_aux_captured", None)
                            if buf is None:
                                return
                            hs = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
                            prev_out = kwargs.get("prev_block_output", args[1] if len(args) > 1 else None)
                            prev_inj = kwargs.get("prev_injection", args[2] if len(args) > 2 else None)
                            if hs is None:
                                return
                            if prev_out is not None:
                                hs = d_ref.attn_hyper_connection.combine(hs, prev_out, prev_inj)
                            hc_count = int(d_ref.config.hc_count)
                            hs_mean = hs.unflatten(-1, (hc_count, -1)).mean(dim=-2)
                            buf.append(hs_mean)
                        return _pre_hook
                    handles.append(
                        dec_layer.register_forward_pre_hook(
                            _make_hc_mean_hook(inner_model, dec_layer),
                            with_kwargs=True,
                        )
                    )
                else:
                    # Default `attn_mix` tap: capture post-hc_attn_norm single-stream
                    # `block_input` [T, H] entering linear_attn / self_attn of layer `layer_idx`.
                    target_submod = getattr(dec_layer, "linear_attn", None)
                    if target_submod is None:
                        target_submod = getattr(dec_layer, "self_attn", None)
                    if target_submod is None:
                        raise RuntimeError(
                            f"Qwen4ExpDecoderLayer[{layer_idx}] has neither linear_attn nor self_attn"
                        )

                    def _make_attn_mix_hook(m_ref: Any):
                        def _pre_hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                            buf = getattr(m_ref, "_l0xre_aux_captured", None)
                            if buf is None:
                                return
                            hs = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
                            if hs is not None:
                                buf.append(hs)
                        return _pre_hook

                    handles.append(
                        target_submod.register_forward_pre_hook(
                            _make_attn_mix_hook(inner_model),
                            with_kwargs=True,
                        )
                    )
            inner_model._l0xre_aux_hook_handles = handles
            logger.info(
                "[l0xre_vllm.qwen4] Enabled SupportsEagle3 aux hidden states on layers %s (tap=%s).",
                aux_tuple,
                tap_mode,
            )

        def l0xre_qwen4_model_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
            aux_layers = getattr(self, "aux_hidden_state_layers", ())
            if not aux_layers:
                return orig_model_forward(self, *args, **kwargs)
            captured: list[torch.Tensor] = []
            self._l0xre_aux_captured = captured
            try:
                out = orig_model_forward(self, *args, **kwargs)
            finally:
                self._l0xre_aux_captured = None
            if isinstance(out, torch.Tensor):
                if len(self.layers) in aux_layers:
                    captured.append(out)
                return out, captured
            return out

        def _causal_set_aux(self: Any, layers: tuple[int, ...]) -> None:
            _configure_qwen4_aux_layers(self.model, layers)

        def _causal_default_aux(self: Any) -> tuple[int, ...]:
            return (20, 24, 28, 32, 36)

        def _cond_set_aux(self: Any, layers: tuple[int, ...]) -> None:
            _configure_qwen4_aux_layers(self.language_model.model, layers)

        def _cond_default_aux(self: Any) -> tuple[int, ...]:
            return (20, 24, 28, 32, 36)

        _ModelCls.aux_hidden_state_layers = ()
        _ModelCls.forward = l0xre_qwen4_model_forward

        for _cls, _set_fn, _def_fn in (
            (_CausalCls, _causal_set_aux, _causal_default_aux),
            (_CondCls, _cond_set_aux, _cond_default_aux),
        ):
            _cls.supports_eagle3 = True
            if not hasattr(_cls, "has_own_lm_head"):
                _cls.has_own_lm_head = False
            if not hasattr(_cls, "has_own_embed_tokens"):
                _cls.has_own_embed_tokens = False
            _cls.set_aux_hidden_state_layers = _set_fn
            _cls.get_eagle3_default_aux_hidden_state_layers = _def_fn

        # Allow DFlash/DSpark speculative decoding on Qwen4Exp now that
        # SupportsEagle3 aux-hidden-state capture is wired above.
        from vllm.model_executor.models import config as _models_cfg_mod

        _Q4CfgCls = getattr(
            _models_cfg_mod, "Qwen4ExpForConditionalGenerationConfig", None
        )
        if _Q4CfgCls is not None:
            orig_q4_verify = _Q4CfgCls.verify_and_update_config

            @staticmethod
            def l0xre_q4_verify_and_update_config(vllm_config: Any) -> None:
                spec_cfg = getattr(vllm_config, "speculative_config", None)
                if spec_cfg is not None and getattr(spec_cfg, "method", None) in (
                    "dflash",
                    "dspark",
                ):
                    vllm_config.speculative_config = None
                    try:
                        orig_q4_verify(vllm_config)
                    finally:
                        vllm_config.speculative_config = spec_cfg
                else:
                    orig_q4_verify(vllm_config)

            _Q4CfgCls.verify_and_update_config = l0xre_q4_verify_and_update_config

        # Keep DFlash/DFlash2 multi-layer sliding-window draft KV groups within
        # a single hybrid page (mamba_page_size_padded) so the 5 draft layers
        # combined never inflate unified-pool bytes_per_block by 5x.
        from dataclasses import replace as _dc_replace2
        from vllm.model_executor.layers.attention import attention as _attn_mod

        _orig_attn_get_kv_cfg = _attn_mod.Attention.get_kv_cache_config
        _warned_non_swa_draft = [False]

        def l0xre_draft_swa_get_kv_cache_config(self: Any, vllm_config: Any) -> Any:
            if (
                is_qwen4_qsa_adapter_enabled()
                and getattr(self, "is_draft_layer", False)
                and getattr(self, "sliding_window", None) is None
            ):
                raw_win = os.environ.get("L0XRE_DFLASH_FORCE_SWA_WINDOW", "").strip()
                forced_win = int(raw_win) if raw_win.isdigit() and int(raw_win) > 0 else 0
                if forced_win > 0:
                    self.sliding_window = forced_win
                    if not _warned_non_swa_draft[0]:
                        _warned_non_swa_draft[0] = True
                        logger.warning(
                            "[l0xre_vllm.qwen4] Non-SWA DFlash draft layer detected; clamped "
                            "sliding_window=%d via L0XRE_DFLASH_FORCE_SWA_WINDOW to bound VRAM.",
                            forced_win,
                        )
                elif not _warned_non_swa_draft[0]:
                    _warned_non_swa_draft[0] = True
                    logger.warning(
                        "[l0xre_vllm.qwen4] Non-SWA DFlash draft checkpoint detected "
                        "(sliding_window=None): draft KV cache scales linearly with context in VRAM "
                        "and may OOM at 256K-512K. Use an SWA DFlash2 checkpoint or set "
                        "L0XRE_DFLASH_FORCE_SWA_WINDOW=<tokens> to bound draft KV VRAM."
                    )
            lc = _orig_attn_get_kv_cfg(self, vllm_config)
            if (
                lc is None
                or not is_qwen4_qsa_adapter_enabled()
                or not getattr(self, "is_draft_layer", False)
                or getattr(self, "sliding_window", None) is None
            ):
                return lc
            hybrid_page = getattr(
                vllm_config.cache_config, "mamba_page_size_padded", None
            )
            spec_cfg = getattr(vllm_config, "speculative_config", None)
            draft_mc = getattr(spec_cfg, "draft_model_config", None)
            draft_hf = getattr(draft_mc, "hf_config", None)
            n_draft = int(getattr(draft_hf, "num_hidden_layers", 1) or 1)
            if hybrid_page is None or n_draft <= 1:
                return lc
            spec = lc.spec
            per_tok = spec.real_page_size_bytes // max(1, spec.block_size)
            if per_tok <= 0:
                return lc
            per_layer_budget = hybrid_page // n_draft
            fit_bs = max(16, ((per_layer_budget // per_tok) // 16) * 16)
            fit_bs = min(spec.block_size, fit_bs)
            if vllm_config.cache_config.enable_prefix_caching:
                fit_bs = max(16, 1 << (fit_bs.bit_length() - 1))
            if fit_bs < spec.block_size or spec.page_size_padded is not None:
                new_spec = _dc_replace2(
                    spec, block_size=fit_bs, page_size_padded=None
                )
                return _dc_replace2(lc, spec=new_spec)
            return lc

        _attn_mod.Attention.get_kv_cache_config = l0xre_draft_swa_get_kv_cache_config

        # Enable `draft_lm_head_quantization` (e.g. "fp8") on DFlash/DFlash2 so the
        # drafter can score 248K vocab logits at 2x lower GDDR7 bandwidth (Q8 quality)
        # while target verification keeps the full-precision lm_head (100% lossless).
        try:
            from vllm.v1.worker.gpu.spec_decode.dflash import (
                config as _dflash_cfg_mod,
                utils as _dflash_utils_mod,
            )
            from vllm.v1.worker.gpu.spec_decode.dflash2 import (
                config as _dflash2_cfg_mod,
            )
            from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
                get_target_lm_head as _get_target_lm_head,
                share_target_lm_head as _share_target_lm_head,
            )
            from vllm.model_executor.layers.logits_processor import (
                LogitsProcessor as _LogitsProcessor,
            )

            for _cfg_cls in (
                _dflash_cfg_mod.DFlashSpeculatorConfig,
                _dflash2_cfg_mod.DFlash2SpeculatorConfig,
            ):
                if "draft_lm_head_quantization" not in _cfg_cls.supported_options:
                    _cfg_cls.supported_options = _cfg_cls.supported_options | {
                        "draft_lm_head_quantization"
                    }

            _orig_load_dflash = _dflash_utils_mod.load_dflash_model

            def l0xre_load_dflash_model(target_model: Any, vllm_config: Any) -> Any:
                dflash_model = _orig_load_dflash(target_model, vllm_config)
                spec_cfg = vllm_config.speculative_config
                q_lm = getattr(spec_cfg, "draft_lm_head_quantization", None)
                t_lm = (
                    target_model.get_language_model()
                    if hasattr(target_model, "get_language_model")
                    else target_model
                )
                target_head = _get_target_lm_head(target_model, t_lm)
                if q_lm is not None and target_head is not None:
                    from vllm.model_executor.layers.quantization.online.fp8 import (
                        Fp8PtpcOnlineLinearMethod as _Fp8PtpcMethod,
                    )

                    if q_lm == "fp8" and isinstance(
                        getattr(target_head, "quant_method", None), _Fp8PtpcMethod
                    ):
                        # Target lm_head is already FP8 PTPC: share it directly
                        # with DFlash2 (zero duplicate 485 MiB allocation!).
                        if hasattr(dflash_model, "lm_head"):
                            del dflash_model.lm_head
                        dflash_model.lm_head = target_head
                        for mod in dflash_model.modules():
                            if isinstance(mod, _LogitsProcessor):
                                mod.head_dtype = vllm_config.model_config.head_dtype
                        logger.info(
                            "[l0xre_vllm.qwen4] Shared target FP8 PTPC lm_head directly with DFlash2."
                        )
                    else:
                        q_head = _share_target_lm_head(dflash_model, target_head, q_lm)
                        if q_head is not None:
                            for mod in dflash_model.modules():
                                if isinstance(mod, _LogitsProcessor):
                                    mod.head_dtype = vllm_config.model_config.head_dtype
                            logger.info(
                                "[l0xre_vllm.qwen4] Enabled %s quantized draft lm_head on DFlash2.",
                                q_lm,
                            )
                return dflash_model

            _dflash_utils_mod.load_dflash_model = l0xre_load_dflash_model
            # Also update the imported symbol inside dflash/speculator.py
            from vllm.v1.worker.gpu.spec_decode.dflash import (
                speculator as _dflash_spec_mod,
            )
            _dflash_spec_mod.load_dflash_model = l0xre_load_dflash_model

            # Zero-fork fix for vLLM Issue #65751: under dynamic speculative
            # decoding (`num_speculative_tokens_per_batch_size`), trim DFlash2's
            # draft pass, lm_head, candidate_selector, and FULL CUDA graphs to
            # match the active runtime K instead of always drafting max_K tokens.
            from vllm.v1.worker.gpu.spec_decode.dflash2 import (
                speculator as _dflash2_spec_mod,
            )
            from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import (
                DFlashCudaGraphManager as _DFlashCGMgr,
            )
            from vllm.config.compilation import CUDAGraphMode as _CGMode
            from vllm.v1.attention.backend import AttentionCGSupport as _AttnCG

            _DFlashCls = _dflash_spec_mod.DFlashSpeculator
            _DFlash2Cls = _dflash2_spec_mod.DFlash2Speculator
            _orig_init_cg = _DFlashCls.init_cudagraph_manager
            _orig_num_graph_ctx = _DFlashCls._num_graph_context_tokens
            _orig_dflash_propose = _DFlashCls.propose
            _orig_dflash2_gen = _DFlash2Cls._generate_draft

            def _set_dflash2_conv_block_size(model: Any, block_size: int) -> None:
                inner = getattr(model, "model", None)
                layers = getattr(inner, "layers", None)
                if layers is None:
                    return
                for layer in layers:
                    for attr in ("attention_conv", "mlp_conv"):
                        conv = getattr(layer, attr, None)
                        if conv is not None:
                            conv.block_size = block_size

            def l0xre_dflash_init_cg(self: Any, cudagraph_mode: Any) -> None:
                spec_cfg = self.speculative_config
                if not (
                    isinstance(self, _DFlash2Cls)
                    and spec_cfg is not None
                    and spec_cfg.uses_dynamic_speculative_decoding()
                ):
                    return _orig_init_cg(self, cudagraph_mode)

                wants_full = (
                    cudagraph_mode.decode_mode() == _CGMode.FULL
                    and not self.context_kv_only
                    and not self._replicated_pcp_draft
                )
                supports_full = (
                    self.attn_cg_support.min_cg_support.value
                    >= _AttnCG.UNIFORM_BATCH.value
                )
                cg_mode = (
                    _CGMode.FULL_DECODE_ONLY
                    if (wants_full and supports_full)
                    else _CGMode.NONE
                )
                extra = 0 if self.sample_from_anchor else 1
                decode_q_lens: dict[int, int] = {}
                for _lo, hi, k in spec_cfg.num_speculative_tokens_per_batch_size or ():
                    if k > 0:
                        q = min(int(k), self.num_speculative_steps) + extra
                        cap = min(int(hi), self.max_num_reqs)
                        if cap > 0:
                            decode_q_lens[q] = max(decode_q_lens.get(q, 0), cap)
                if not decode_q_lens:
                    decode_q_lens = {self.num_query_per_req: self.max_num_reqs}

                self._l0xre_max_spec_steps = int(self.num_speculative_steps)
                self._l0xre_max_query_per_req = int(self.num_query_per_req)
                self._l0xre_trimmed_draft_buf = torch.empty(
                    self.max_num_reqs * self._l0xre_max_spec_steps,
                    dtype=self.draft_tokens.dtype,
                    device=self.draft_tokens.device,
                )
                self._l0xre_dynamic_trim = True
                logger.info(
                    "[l0xre_vllm.qwen4] Enabled Issue-#65751 DFlash2 draft trimming: "
                    "decode_query_lens=%s (max_k=%d).",
                    decode_q_lens,
                    self._l0xre_max_spec_steps,
                )
                self.query_cudagraph_manager = _DFlashCGMgr(
                    self.vllm_config,
                    self.device,
                    cg_mode,
                    decode_query_lens=decode_q_lens,
                )

            def l0xre_dflash_num_graph_ctx(self: Any, num_reqs: int) -> int:
                if getattr(self, "_l0xre_dynamic_trim", False):
                    max_k = int(self._l0xre_max_spec_steps)
                    return min(num_reqs * (max_k + 1), self.max_num_tokens)
                return _orig_num_graph_ctx(self, num_reqs)

            def l0xre_dflash2_generate_draft(
                self: Any,
                num_reqs: int,
                num_tokens_padded: int,
                attn_metadata: Any,
                slot_mappings: Any,
                num_tokens_across_dp: Any,
                cudagraph_runtime_mode: Any = _CGMode.NONE,
            ) -> None:
                if not getattr(self, "_l0xre_dynamic_trim", False):
                    return _orig_dflash2_gen(
                        self,
                        num_reqs,
                        num_tokens_padded,
                        attn_metadata,
                        slot_mappings,
                        num_tokens_across_dp,
                        cudagraph_runtime_mode,
                    )

                extra = 0 if self.sample_from_anchor else 1
                active_q = max(1 + extra, num_tokens_padded // max(1, num_reqs))
                active_k = max(1, min(active_q - extra, int(self._l0xre_max_spec_steps)))

                saved_k = self.num_speculative_steps
                saved_q = self.num_query_per_req
                saved_cs_steps = self.candidate_sampler.num_steps
                self.num_speculative_steps = active_k
                self.num_query_per_req = active_q
                self.candidate_sampler.num_steps = active_k
                _set_dflash2_conv_block_size(self.model, active_q)
                try:
                    model_output = self._run_model(
                        num_tokens_padded,
                        attn_metadata,
                        slot_mappings,
                        num_tokens_across_dp,
                        cudagraph_runtime_mode,
                    )
                    candidate_ids, scores = self._prepare_candidates(model_output, num_reqs)
                    if active_k == int(self._l0xre_max_spec_steps):
                        target_buf = self.draft_tokens
                    else:
                        target_buf = self._l0xre_trimmed_draft_buf
                    self.candidate_sampler.sample(
                        candidate_ids,
                        scores,
                        num_reqs,
                        self.sample_pos,
                        self.sample_idx_mapping,
                        self.temperature,
                        self.seeds,
                        target_buf,
                        self.draft_logits,
                        self.use_fp64_gumbel,
                        self.draft_watermarker,
                    )
                    if target_buf is not self.draft_tokens:
                        self.draft_tokens[:num_reqs, :active_k].copy_(
                            target_buf[: num_reqs * active_k].view(num_reqs, active_k)
                        )
                finally:
                    self.num_speculative_steps = saved_k
                    self.num_query_per_req = saved_q
                    self.candidate_sampler.num_steps = saved_cs_steps
                    _set_dflash2_conv_block_size(self.model, saved_q)

            def l0xre_dflash_propose(self: Any, *args: Any, **kwargs: Any) -> Any:
                if not getattr(self, "_l0xre_dynamic_trim", False):
                    return _orig_dflash_propose(self, *args, **kwargs)
                runtime_k = kwargs.get("num_speculative_tokens", None)
                if runtime_k is None and len(args) >= 16:
                    runtime_k = args[15]
                max_k = int(self._l0xre_max_spec_steps)
                max_q = int(self._l0xre_max_query_per_req)
                if runtime_k is None or runtime_k <= 0 or runtime_k >= max_k:
                    return _orig_dflash_propose(self, *args, **kwargs)
                extra = 0 if self.sample_from_anchor else 1
                active_k = int(runtime_k)
                active_q = active_k + extra
                self.num_speculative_steps = active_k
                self.num_query_per_req = active_q
                self.candidate_sampler.num_steps = active_k
                _set_dflash2_conv_block_size(self.model, active_q)
                try:
                    return _orig_dflash_propose(self, *args, **kwargs)
                finally:
                    self.num_speculative_steps = max_k
                    self.num_query_per_req = max_q
                    self.candidate_sampler.num_steps = max_k
                    _set_dflash2_conv_block_size(self.model, max_q)

            _DFlashCls.init_cudagraph_manager = l0xre_dflash_init_cg
            _DFlashCls._num_graph_context_tokens = l0xre_dflash_num_graph_ctx
            _DFlash2Cls._generate_draft = l0xre_dflash2_generate_draft
            _DFlashCls.propose = l0xre_dflash_propose
        except Exception as exc:
            logger.warning(
                "[l0xre_vllm.qwen4] Could not wire draft_lm_head_quantization on DFlash2: %s",
                exc,
            )

        # Post-load SM120 FP8 PTPC quantization for selected BF16 dense layers +
        # host-pinned UVA embed_tokens offload (env-gated via L0XRE_QWEN4_FP8_DENSE
        # and L0XRE_QWEN4_EMBED_HOST). Frees up to ~2.85 GiB VRAM and cuts dense
        # decode bandwidth up to 2x on Blackwell SM120.
        try:
            from vllm.model_executor.model_loader import (
                base_loader as _base_loader_mod,
                default_loader as _default_loader_mod,
                utils as _loader_utils_mod,
            )

            _orig_pwal = _loader_utils_mod.process_weights_after_loading

            def _apply_l0xre_qwen4_post_load(model: Any) -> None:
                if not is_qwen4_qsa_adapter_enabled():
                    return
                if "Qwen4" not in type(model).__name__:
                    return
                fp8_raw = os.environ.get("L0XRE_QWEN4_FP8_DENSE", "").strip().lower()
                fp8_targets = {
                    tok.strip() for tok in fp8_raw.split(",") if tok.strip()
                }
                if "all" in fp8_targets:
                    fp8_targets |= {"head", "qkv", "attn_out", "shared"}
                raw_embed_host = os.environ.get("L0XRE_QWEN4_EMBED_HOST", "").strip().lower()
                if raw_embed_host == "":
                    # Default ON when sufficient host RAM is available: bit-exact BF16 UVA
                    # row lookup (~15 us/step, CUDA-graph safe) frees 970 MiB GPU VRAM.
                    try:
                        import psutil as _psutil

                        embed_host = _psutil.virtual_memory().available >= (8 << 30)
                    except Exception:
                        embed_host = False
                else:
                    embed_host = raw_embed_host in ("1", "true", "yes", "on")
                if not fp8_targets and not embed_host:
                    return

                from vllm.model_executor.layers.linear import (
                    LinearBase,
                    UnquantizedLinearMethod,
                )
                from vllm.model_executor.layers.vocab_parallel_embedding import (
                    ParallelLMHead,
                    VocabParallelEmbedding,
                )
                from vllm.model_executor.kernels.linear import init_fp8_linear_kernel
                from vllm.model_executor.layers.quantization.online.fp8 import (
                    Fp8PtpcOnlineLinearMethod,
                )
                from vllm.model_executor.layers.quantization.online.lm_head import (
                    _SOURCES as _LM_HEAD_SOURCES,
                    quantized_lm_head_copy,
                )
                from vllm.utils.torch_utils import (
                    get_accelerator_view_from_cpu_tensor,
                    set_default_torch_dtype,
                )

                saved_bytes = 0
                counts: dict[str, int] = {}

                if fp8_targets - {"head"}:
                    for name, m in model.named_modules():
                        if not isinstance(m, LinearBase) or not isinstance(
                            m.quant_method, UnquantizedLinearMethod
                        ):
                            continue
                        cat = None
                        if "qkv" in fp8_targets and (
                            name.endswith(".linear_attn.in_proj_qkvz")
                            or name.endswith(".self_attn.qkv_proj")
                        ):
                            cat = "qkv"
                        elif "attn_out" in fp8_targets and (
                            name.endswith(".linear_attn.out_proj")
                            or name.endswith(".self_attn.o_proj")
                        ):
                            cat = "attn_out"
                        elif "shared" in fp8_targets and (
                            name.endswith(".shared_expert.gate_up_proj")
                            or name.endswith(".shared_expert.down_proj")
                        ):
                            cat = "shared"
                        if cat is None:
                            continue
                        w = getattr(m, "weight", None)
                        if (
                            not isinstance(w, torch.Tensor)
                            or w.dim() != 2
                            or w.dtype not in (torch.bfloat16, torch.float16)
                            or not w.is_cuda
                            or w.shape[0] % 16 != 0
                            or w.shape[1] % 16 != 0
                        ):
                            continue
                        orig_nbytes = w.numel() * w.element_size()
                        with set_default_torch_dtype(w.dtype):
                            method = Fp8PtpcOnlineLinearMethod()
                            method.fp8_linear = init_fp8_linear_kernel(
                                activation_quant_key=method.activation_quant_key,
                                weight_quant_key=method.weight_quant_key,
                                weight_shape=w.shape,
                                input_dtype=w.dtype,
                                out_dtype=w.dtype,
                                module_name=Fp8PtpcOnlineLinearMethod.__name__,
                            )
                            m.quant_method = method
                            m._already_called_process_weights_after_loading = False
                            method.process_weights_after_loading(m)
                        saved_bytes += orig_nbytes // 2
                        counts[cat] = counts.get(cat, 0) + 1

                if "head" in fp8_targets:
                    lm = (
                        model.get_language_model()
                        if hasattr(model, "get_language_model")
                        else model
                    )
                    head = getattr(lm, "lm_head", None)
                    if (
                        isinstance(head, ParallelLMHead)
                        and getattr(head, "weight", None) is not None
                        and head.weight.dtype in (torch.bfloat16, torch.float16)
                        and head.weight.is_cuda
                    ):
                        orig_nbytes = head.weight.numel() * head.weight.element_size()
                        q_head = quantized_lm_head_copy(head, "fp8")
                        # Release strong reference to the original BF16 lm_head so
                        # its 970 MiB VRAM tensor is actually freed immediately.
                        _LM_HEAD_SOURCES.pop(q_head, None)
                        lm.lm_head = q_head
                        del head
                        saved_bytes += orig_nbytes // 2
                        counts["head"] = counts.get("head", 0) + 1

                if embed_host:
                    for name, m in model.named_modules():
                        if type(m) is not VocabParallelEmbedding:
                            continue
                        w = getattr(m, "weight", None)
                        if (
                            not isinstance(w, torch.Tensor)
                            or w.dim() != 2
                            or not w.is_cuda
                            or getattr(m, "_l0xre_embed_host", False)
                        ):
                            continue
                        try:
                            host = torch.empty(
                                w.shape, dtype=w.dtype, device="cpu", pin_memory=True
                            )
                            host.copy_(w.data)
                            uva_view = get_accelerator_view_from_cpu_tensor(host)
                        except Exception as exc:
                            logger.warning(
                                "[l0xre_vllm.qwen4] Skipping embed_host UVA offload for %s: %s",
                                name,
                                exc,
                            )
                            continue
                        _HOST_EMBED_BUFFERS.append(host)
                        m.weight.data = uva_view
                        m._l0xre_embed_host = True
                        saved_bytes += host.numel() * host.element_size()
                        counts["embed_host"] = counts.get("embed_host", 0) + 1

                if counts:
                    torch.cuda.empty_cache()
                    logger.info(
                        "[l0xre_vllm.qwen4] Post-load SM120 FP8/UVA optimization: %s (freed ~%.2f GiB VRAM).",
                        counts,
                        saved_bytes / (1 << 30),
                    )

            def l0xre_process_weights_after_loading(
                model: Any, model_config: Any, target_device: Any
            ) -> None:
                _orig_pwal(model, model_config, target_device)
                _apply_l0xre_qwen4_post_load(model)

            _loader_utils_mod.process_weights_after_loading = (
                l0xre_process_weights_after_loading
            )
            for _loader_m in (_base_loader_mod, _default_loader_mod):
                if hasattr(_loader_m, "process_weights_after_loading"):
                    _loader_m.process_weights_after_loading = (
                        l0xre_process_weights_after_loading
                    )
        except Exception as exc:
            logger.warning(
                "[l0xre_vllm.qwen4] Could not install post-load FP8/UVA hook: %s",
                exc,
            )

        # Optional lightweight worker step profiler (env-gated: L0XRE_PROFILE_STEPS=1).
        if os.environ.get("L0XRE_PROFILE_STEPS", "0").strip() in ("1", "true", "yes"):
            try:
                import time as _time
                from vllm.v1.worker.gpu.spec_decode.dflash import (
                    speculator as _df_sp,
                )

                _prof = {
                    "steps": 0,
                    "propose_ms": 0.0,
                    "ple_ms": 0.0,
                    "ple_calls": 0,
                }
                _orig_propose = _df_sp.DFlashSpeculator.propose

                def _prof_propose(self: Any, *a: Any, **kw: Any) -> Any:
                    if kw.get("dummy_run", False) or torch.cuda.is_current_stream_capturing():
                        return _orig_propose(self, *a, **kw)
                    torch.cuda.synchronize()
                    t0 = _time.perf_counter()
                    out = _orig_propose(self, *a, **kw)
                    torch.cuda.synchronize()
                    _prof["propose_ms"] += (_time.perf_counter() - t0) * 1000.0
                    _prof["steps"] += 1
                    if _prof["steps"] % 40 == 0:
                        ple_st = get_ple_cache_stats()
                        logger.info(
                            "[l0xre_prof] steps=%d avg_propose=%.2fms avg_ple=%.2fms (ple_calls=%d) ple_cache=%s",
                            _prof["steps"],
                            _prof["propose_ms"] / max(1, _prof["steps"]),
                            _prof["ple_ms"] / max(1, _prof["ple_calls"]),
                            _prof["ple_calls"],
                            ple_st,
                        )
                    return out

                _df_sp.DFlashSpeculator.propose = _prof_propose

                from vllm.models.qwen4_exp.nvidia import ngram_embedding as _ple_m

                _cur_ple_read = _ple_m.Qwen4ExpPLEDiskOffloadEmbedding._read_rows

                def _prof_ple_read(self: Any, *a: Any, **kw: Any) -> Any:
                    t0 = _time.perf_counter()
                    out = _cur_ple_read(self, *a, **kw)
                    _prof["ple_ms"] += (_time.perf_counter() - t0) * 1000.0
                    _prof["ple_calls"] += 1
                    return out

                _ple_m.Qwen4ExpPLEDiskOffloadEmbedding._read_rows = _prof_ple_read
            except Exception as exc:
                logger.warning("[l0xre_prof] Could not attach profiler: %s", exc)
    except Exception as exc:
        logger.warning("[l0xre_vllm.qwen4] Could not hook SupportsEagle3 aux hidden states: %s", exc)

    logger.info("Installed zero-fork L0xRE Qwen4Exp QSA host-backed adapter hooks.")
