# Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
"""Zero-fork vLLM V1 AttentionBackend for L0xRE Host-Backed Sparse KV Attention."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import torch

from vllm.logger import init_logger
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionLayer,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)

from l0xre_kv import expand_query_metadata
from l0xre_vllm.config import L0xREvLLMConfig
from l0xre_vllm.pool_registry import L0xREPoolRegistry

try:
    from vllm.vllm_flash_attn import flash_attn_varlen_func as _flash_attn_varlen_func
except Exception:
    _flash_attn_varlen_func = None

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.config.cache import CacheDType
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec

logger = init_logger(__name__)


@dataclass
class L0xREHostSparseAttentionMetadata:
    num_actual_tokens: int
    num_reqs: int
    max_query_len: int
    max_seq_len: int
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    query_seq_idx: torch.Tensor
    query_positions: torch.Tensor
    query_start_loc: torch.Tensor
    selected_logical_pages: torch.Tensor | None
    selected_counts: torch.Tensor | None
    use_sparse: bool
    is_pure_cold_prefill: bool


class L0xREHostSparseMetadataBuilder(
    AttentionMetadataBuilder[L0xREHostSparseAttentionMetadata]
):
    """Builds zero-sync GPU metadata for L0xRE host-backed sparse attention."""

    # Universal sparse/host-backed attention switches between eager prefill,
    # sparse selection, and dynamic seq_len decode metadata; restrict vLLM to
    # PIECEWISE CUDA graphs (GEMMs/norms stay graphed; attention runs safely).
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.NEVER

    def __init__(
        self,
        kv_cache_spec: "AttentionSpec",
        layer_names: list[str],
        vllm_config: "VllmConfig",
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.cfg = L0xREvLLMConfig.from_env()
        self.block_size = kv_cache_spec.block_size
        self.num_kv_heads = kv_cache_spec.num_kv_heads
        # Scale page budgets when vLLM chooses block_size > 16 (e.g. 64) so token budgets remain consistent.
        scale = max(1, self.block_size // 16)
        self.eff_sink_pages = max(1, self.cfg.sink_pages // scale)
        self.eff_window_pages = max(2, self.cfg.window_pages // scale)
        self.eff_top_k_pages = max(4, self.cfg.top_k_pages // scale)
        self.eff_dense_threshold_pages = max(
            self.eff_sink_pages + self.eff_window_pages + self.eff_top_k_pages,
            self.cfg.dense_threshold_pages // scale,
        )
        self.max_num_tokens = max(
            vllm_config.scheduler_config.max_num_batched_tokens,
            vllm_config.scheduler_config.max_num_seqs,
        )

        # Persistent GPU scratch buffers (CUDA-graph safe, zero per-step malloc)
        self._query_seq_idx_buf = torch.zeros(
            self.max_num_tokens, dtype=torch.int32, device=device
        )
        self._query_positions_buf = torch.zeros(
            self.max_num_tokens, dtype=torch.int32, device=device
        )
        self._max_sel = self.eff_dense_threshold_pages
        self._selected_pages_buf = torch.full(
            (self.max_num_tokens, self.num_kv_heads, self._max_sel),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self._selected_counts_buf = torch.zeros(
            (self.max_num_tokens, self.num_kv_heads),
            dtype=torch.int32,
            device=device,
        )

    def _ensure_capacity(self, num_tokens: int) -> None:
        if num_tokens <= self.max_num_tokens:
            return
        self.max_num_tokens = num_tokens
        self._query_seq_idx_buf = torch.zeros(
            num_tokens, dtype=torch.int32, device=self.device
        )
        self._query_positions_buf = torch.zeros(
            num_tokens, dtype=torch.int32, device=self.device
        )
        self._selected_pages_buf = torch.full(
            (num_tokens, self.num_kv_heads, self._max_sel),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        self._selected_counts_buf = torch.zeros(
            (num_tokens, self.num_kv_heads),
            dtype=torch.int32,
            device=self.device,
        )

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> L0xREHostSparseAttentionMetadata:
        meta = self.build(0, common_attn_metadata)
        # Keep graph capture fast with short dummy seq_lens (standard vLLM pattern)
        common_attn_metadata.seq_lens.fill_(1)
        return meta

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> L0xREHostSparseAttentionMetadata:
        del common_prefix_len, fast_build
        num_tokens = int(common_attn_metadata.num_actual_tokens)
        num_reqs = int(common_attn_metadata.num_reqs)
        max_seq_len = int(common_attn_metadata.max_seq_len)

        self._ensure_capacity(max(num_tokens, 1))
        q_seq = self._query_seq_idx_buf[:num_tokens]
        q_pos = self._query_positions_buf[:num_tokens]

        if num_tokens > 0 and num_reqs > 0:
            expand_query_metadata(
                common_attn_metadata.query_start_loc.contiguous(),
                common_attn_metadata.seq_lens.contiguous(),
                num_reqs,
                num_tokens,
                q_seq,
                q_pos,
            )

        dense_token_limit = self.eff_dense_threshold_pages * self.block_size
        max_query_len = int(common_attn_metadata.max_query_len)
        use_sparse = (not self.cfg.force_dense) and (max_seq_len > dense_token_limit)
        cu_q = common_attn_metadata.query_start_loc[: num_reqs + 1].contiguous()

        is_pure_cold_prefill = False
        if (
            self.cfg.cold_prefill_fa
            and not torch.cuda.is_current_stream_capturing()
            and bool(getattr(common_attn_metadata, "causal", True))
            and num_reqs > 0
            and max_query_len >= 64
            and max_query_len == max_seq_len
        ):
            if num_reqs == 1:
                is_pure_cold_prefill = True
            else:
                q_lens = cu_q[1:] - cu_q[:-1]
                is_pure_cold_prefill = bool(
                    torch.equal(common_attn_metadata.seq_lens[:num_reqs], q_lens)
                )

        return L0xREHostSparseAttentionMetadata(
            num_actual_tokens=num_tokens,
            num_reqs=num_reqs,
            max_query_len=max_query_len,
            max_seq_len=max_seq_len,
            block_table=common_attn_metadata.block_table_tensor.contiguous(),
            slot_mapping=common_attn_metadata.slot_mapping[:num_tokens].contiguous(),
            query_seq_idx=q_seq,
            query_positions=q_pos,
            query_start_loc=cu_q,
            selected_logical_pages=self._selected_pages_buf[:num_tokens] if use_sparse else None,
            selected_counts=self._selected_counts_buf[:num_tokens] if use_sparse else None,
            use_sparse=use_sparse,
            is_pure_cold_prefill=is_pure_cold_prefill,
        )


class L0xREHostSparseAttentionImpl(AttentionImpl[L0xREHostSparseAttentionMetadata]):
    """Executes KV write + universal landmark update + sparse selection + host/hot attention."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
    ) -> None:
        if alibi_slopes is not None:
            raise NotImplementedError("L0XRE_HOST_SPARSE does not yet support ALiBi slopes.")
        if logits_soft_cap is not None and logits_soft_cap > 0:
            raise NotImplementedError("L0XRE_HOST_SPARSE does not yet support logits soft cap.")
        if attn_type != AttentionType.DECODER:
            raise NotImplementedError(f"L0XRE_HOST_SPARSE supports DECODER only, got {attn_type}.")

        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.sliding_window = sliding_window
        self.kv_cache_dtype = kv_cache_dtype
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name
        self.cfg = L0xREvLLMConfig.from_env()

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: L0xREHostSparseAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del kv_cache, output_scale, output_block_scale
        if attn_metadata is None or attn_metadata.num_actual_tokens == 0:
            output.zero_()
            return output

        layer_name = self.kv_sharing_target_layer_name or getattr(layer, "layer_name", "")
        pool = L0xREPoolRegistry.get(layer_name)
        if pool is None:
            # Dummy profile_run before KV pools are initialized
            output.zero_()
            return output

        n = attn_metadata.num_actual_tokens
        orig_dtype = query.dtype
        q = query[:n]
        k = key[:n] if key is not None else None
        v = value[:n] if value is not None else None
        out_slice = output[:n]

        # Ensure BF16 tensors for the libl0xre_kv kernel entry points
        need_cast = orig_dtype != torch.bfloat16
        q_bf16 = q.to(torch.bfloat16).contiguous() if (need_cast or not q.is_contiguous()) else q
        out_bf16 = torch.empty_like(q_bf16) if (need_cast or not out_slice.is_contiguous()) else out_slice

        # 1. Write new K/V tokens to host-mapped pages + VRAM hot cache write-through + landmarks
        k_bf16 = None
        v_bf16 = None
        if k is not None and v is not None and self.kv_sharing_target_layer_name is None:
            k_bf16 = k.to(torch.bfloat16).contiguous() if (need_cast or not k.is_contiguous()) else k
            v_bf16 = v.to(torch.bfloat16).contiguous() if (need_cast or not v.is_contiguous()) else v
            admit_mode = self.cfg.resolve_prefill_admit_mode(
                n,
                in_cudagraph=torch.cuda.is_current_stream_capturing(),
                block_size=int(pool.cfg.block_size),
            )
            pool.kv_write_and_index(
                k_bf16, v_bf16, attn_metadata.slot_mapping, admit_mode=admit_mode
            )

        # 1b. Pure cold prefill fast path: compute attention directly on resident VRAM K/V
        # after persisting to host/hot pool, skipping selector & PCIe read amplification.
        if (
            attn_metadata.is_pure_cold_prefill
            and k_bf16 is not None
            and v_bf16 is not None
            and self.sliding_window is None
        ):
            fa_out = None
            if _flash_attn_varlen_func is not None:
                fa_res = _flash_attn_varlen_func(
                    q_bf16,
                    k_bf16,
                    v_bf16,
                    max_seqlen_q=attn_metadata.max_query_len,
                    cu_seqlens_q=attn_metadata.query_start_loc,
                    max_seqlen_k=attn_metadata.max_query_len,
                    cu_seqlens_k=attn_metadata.query_start_loc,
                    softmax_scale=self.scale,
                    causal=True,
                )
                fa_out = fa_res[0] if isinstance(fa_res, tuple) else fa_res
            elif attn_metadata.num_reqs == 1:
                fa_out = (
                    torch.nn.functional.scaled_dot_product_attention(
                        q_bf16.transpose(0, 1).unsqueeze(0),
                        k_bf16.transpose(0, 1).unsqueeze(0),
                        v_bf16.transpose(0, 1).unsqueeze(0),
                        is_causal=True,
                        scale=self.scale,
                        enable_gqa=(self.num_heads != self.num_kv_heads),
                    )
                    .squeeze(0)
                    .transpose(0, 1)
                )
            if fa_out is not None:
                if fa_out.dtype != orig_dtype or not out_slice.is_contiguous():
                    out_slice.copy_(fa_out.to(orig_dtype))
                elif out_slice.data_ptr() != fa_out.data_ptr():
                    out_slice.copy_(fa_out)
                return output

        # 2. Universal training-free sparse page selection (or external native selector hook)
        sel_pages = None
        sel_counts = None
        if attn_metadata.use_sparse:
            assert attn_metadata.selected_logical_pages is not None
            assert attn_metadata.selected_counts is not None
            sel_pages = attn_metadata.selected_logical_pages
            sel_counts = attn_metadata.selected_counts
            scale = max(1, pool.cfg.block_size // 16)
            eff_sink = max(1, self.cfg.sink_pages // scale)
            eff_win = max(2, self.cfg.window_pages // scale)
            eff_topk = max(4, self.cfg.top_k_pages // scale)
            eff_dense = max(eff_sink + eff_win + eff_topk, self.cfg.dense_threshold_pages // scale)
            pool.select_pages_universal(
                q_bf16,
                attn_metadata.block_table,
                attn_metadata.query_seq_idx,
                attn_metadata.query_positions,
                sink_pages=eff_sink,
                window_pages=eff_win,
                top_k_pages=eff_topk,
                dense_threshold_pages=eff_dense,
                selected_logical_pages=sel_pages,
                selected_counts=sel_counts,
            )

        # 3. Direct-host + 4-way VRAM hot-cache indirect paged attention + compact promotion
        hot_tok_cap = int(pool.cfg.hot_blocks) * int(pool.cfg.block_size)
        enable_promo = self.cfg.should_enable_promotion(
            n, int(attn_metadata.max_seq_len), hot_tok_cap
        )
        split_k = self.cfg.split_k
        if split_k <= 0:
            num_reqs = int(getattr(attn_metadata, "num_reqs", 0) or 0)
            if (
                attn_metadata.max_query_len >= 16
                and num_reqs > 0
                and n >= 16 * num_reqs
            ):
                split_k = 1
        pool.paged_sparse_attention(
            q_bf16,
            attn_metadata.block_table,
            attn_metadata.query_seq_idx,
            attn_metadata.query_positions,
            selected_logical_pages=sel_pages,
            selected_counts=sel_counts,
            softmax_scale=self.scale,
            output=out_bf16,
            split_k=split_k,
            enable_promotion=enable_promo,
            max_query_len=attn_metadata.max_query_len,
        )

        if out_bf16 is not out_slice:
            out_slice.copy_(out_bf16.to(orig_dtype))
        return output


class L0xREHostSparseAttentionBackend(AttentionBackend):
    """vLLM V1 AttentionBackend backed by L0xRE host-mapped KV RAM + 4-way VRAM hot cache."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16, torch.float16]
    supported_kv_cache_dtypes: ClassVar[list["CacheDType"]] = [
        "auto",
        "bfloat16",
        "float16",
        "fp8",
        "fp8_e4m3",
    ]
    forward_includes_kv_cache_update: bool = True

    @staticmethod
    def get_name() -> str:
        return "L0XRE_HOST_SPARSE"

    @staticmethod
    def get_impl_cls() -> type[L0xREHostSparseAttentionImpl]:
        return L0xREHostSparseAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[L0xREHostSparseMetadataBuilder]:
        return L0xREHostSparseMetadataBuilder

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [64, 128, 256]

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: "KVCacheSpec | None" = None,
    ) -> list[int | MultipleOf]:
        return [MultipleOf(16)]

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        if default_block_size >= 16 and default_block_size % 16 == 0:
            return default_block_size
        return 16

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return False

    @classmethod
    def supports_kv_connector(cls) -> bool:
        return False
