# Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
"""Zero-fork vLLM V1 general plugin entry point for L0xRE Host-Backed Sparse KV Attention.

Installed via `entry_points["vllm.general_plugins"]`.
Select --attention-backend L0XRE_HOST_SPARSE for the general backend or set
L0XRE_KV_QWEN4_QSA=1 for the model-specific QSA hooks.
"""

from __future__ import annotations

from collections.abc import Callable
import os
from typing import Any

import torch

from vllm.logger import init_logger

from l0xre_kv import L0xRELayerPool, L0xREPoolConfig, kv_page_bytes
from l0xre_vllm.config import L0xREvLLMConfig
from l0xre_vllm.pool_registry import L0xREPoolRegistry
from l0xre_vllm.qwen4_adapter import (
    install_qwen4_qsa_hooks,
    is_qwen4_qsa_adapter_enabled,
    is_qwen4_qsa_layer_module,
)

logger = init_logger("vllm.l0xre_kv")

BACKEND_NAME = "L0XRE_HOST_SPARSE"
BACKEND_PATH = "l0xre_vllm.backend.L0xREHostSparseAttentionBackend"
SUPPORTED_VLLM_MIN = (0, 18)
SUPPORTED_VLLM_TESTED = "0.36.x"
HOST_BLOCK_ID_TAG = 1 << 29
MAMBA_BLOCK_ID_TAG = 1 << 28

_HOOKS_INSTALLED = False


def _tag_host_block_id(block_id: int) -> int:
    return int(block_id) | HOST_BLOCK_ID_TAG


def _is_host_tagged_block_id(block_id: int) -> bool:
    return (int(block_id) & HOST_BLOCK_ID_TAG) != 0


def _untag_host_block_id(block_id: int) -> int:
    return int(block_id) & ~HOST_BLOCK_ID_TAG


def _tag_mamba_block_id(block_id: int) -> int:
    return int(block_id) | MAMBA_BLOCK_ID_TAG


def _is_mamba_tagged_block_id(block_id: int) -> bool:
    return (int(block_id) & MAMBA_BLOCK_ID_TAG) != 0


def _untag_mamba_block_id(block_id: int) -> int:
    return int(block_id) & ~MAMBA_BLOCK_ID_TAG


def check_vllm_compatibility(*, strict: bool = False) -> dict[str, Any]:
    """Validate installed vLLM V1 worker hook surfaces before registering L0xRE.

    Logs a clear diagnostic warning if an untested vLLM version is detected, and
    raises RuntimeError when required V1 hook symbols are missing (unless
    `L0XRE_KV_IGNORE_VERSION_CHECK=1` is set).
    """
    import vllm
    from vllm.v1.worker import gpu_worker, utils as worker_utils_mod
    from vllm.v1.worker.gpu.attn_utils import allocate_kv_cache, init_kv_cache

    v_str = str(getattr(vllm, "__version__", "unknown"))
    required: dict[str, bool] = {
        "Worker.determine_available_memory": hasattr(
            gpu_worker.Worker, "determine_available_memory"
        ),
        "worker.utils.allocate_kv_cache": hasattr(
            worker_utils_mod, "allocate_kv_cache"
        ),
        "worker.utils.clear_layer_kv_caches": hasattr(
            worker_utils_mod, "clear_layer_kv_caches"
        ),
        "gpu.attn_utils.allocate_kv_cache": callable(allocate_kv_cache),
        "gpu.attn_utils.init_kv_cache": callable(init_kv_cache),
    }
    optional: dict[str, bool] = {
        "worker.utils.copy_kv_cache_blocks_inplace": hasattr(
            worker_utils_mod, "copy_kv_cache_blocks_inplace"
        ),
        "worker.utils._block_copy_runs": hasattr(
            worker_utils_mod, "_block_copy_runs"
        ),
        "worker.utils.KVBlockZeroer.zero_block_ids": hasattr(
            getattr(worker_utils_mod, "KVBlockZeroer", None), "zero_block_ids"
        ),
    }
    missing = [name for name, ok in required.items() if not ok]
    ignore = os.environ.get("L0XRE_KV_IGNORE_VERSION_CHECK", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    if missing and not ignore:
        raise RuntimeError(
            f"[l0xre_vllm] Incompatible vLLM version {v_str!r} (tested on {SUPPORTED_VLLM_TESTED}): "
            f"missing required V1 worker hooks: {missing}. "
            "Set L0XRE_KV_IGNORE_VERSION_CHECK=1 to bypass."
        )
    if strict and any(not ok for ok in optional.values()) and not ignore:
        missing_opt = [k for k, ok in optional.items() if not ok]
        raise RuntimeError(
            f"[l0xre_vllm] vLLM {v_str!r} is missing optional CoW/prefix-cache hooks: {missing_opt}"
        )
    return {
        "vllm_version": v_str,
        "tested_series": SUPPORTED_VLLM_TESTED,
        "required_ok": not missing,
        "missing_required": missing,
        "optional_hooks": optional,
    }


def _is_l0xre_backend_selected(vllm_config: Any) -> bool:
    if is_qwen4_qsa_adapter_enabled():
        return True
    attn_cfg = getattr(vllm_config, "attention_config", None)
    if attn_cfg is None:
        return False
    backend = getattr(attn_cfg, "backend", None)
    if backend is not None:
        name = getattr(backend, "name", str(backend))
        if name == BACKEND_NAME:
            return True
    bpk = getattr(attn_cfg, "backend_per_kind", None)
    if bpk:
        for val in bpk.values():
            if getattr(val, "name", str(val)) == BACKEND_NAME:
                return True
    return False


def _get_attn_layer_module(vllm_config: Any, layer_name: str) -> Any:
    from vllm.config import get_layers_from_vllm_config
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase

    attn_layers = get_layers_from_vllm_config(vllm_config, AttentionLayerBase)
    return attn_layers.get(layer_name)


def _layer_uses_l0xre(vllm_config: Any, layer_name: str) -> bool:
    if not _is_l0xre_backend_selected(vllm_config):
        return False
    mod = _get_attn_layer_module(vllm_config, layer_name)
    if mod is None:
        return False
    if is_qwen4_qsa_layer_module(mod):
        return True
    try:
        return mod.get_attn_backend().get_name() == BACKEND_NAME
    except Exception:
        return False


def _layer_kv_format(vllm_config: Any, layer_name: str, cfg: L0xREvLLMConfig) -> str:
    """Resolve per-layer KV format (protects raw-K-outlier layers like Layer 0 on non-QSA models)."""
    if cfg.kv_format == "bf16" or not cfg.bf16_layers:
        return cfg.kv_format
    mod = _get_attn_layer_module(vllm_config, layer_name)
    # Qwen4 QSA layers apply QK-Norm (GemmaRMSNorm) and need no BF16 outlier override
    if mod is not None and is_qwen4_qsa_layer_module(mod):
        return cfg.kv_format
    import re
    m = re.search(r"\.layers\.(\d+)\.", layer_name)
    if m is not None and int(m.group(1)) in cfg.bf16_layers:
        return "bf16"
    return cfg.kv_format


def _layer_needs_landmarks(vllm_config: Any, layer_name: str, cfg: L0xREvLLMConfig) -> bool:
    if cfg.force_dense:
        return False
    mod = _get_attn_layer_module(vllm_config, layer_name)
    # Native-indexer sparse layers (e.g., Qwen4 QSA) use their own indexer -> zero landmark VRAM
    if mod is not None and is_qwen4_qsa_layer_module(mod):
        return False
    return True


def _install_worker_hooks() -> None:
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return
    _HOOKS_INSTALLED = True

    import vllm.v1.worker.gpu.attn_utils as gpu_attn_utils
    import vllm.v1.worker.gpu_worker as gpu_worker_mod
    import vllm.v1.worker.utils as worker_utils_mod
    from vllm.config import get_current_vllm_config_or_none
    from vllm.v1.kv_cache_interface import AttentionSpec

    # ------------------------------------------------------------------
    # Hook 1: Worker.determine_available_memory -> report host RAM KV budget
    # ------------------------------------------------------------------
    orig_determine = gpu_worker_mod.Worker.determine_available_memory
    _in_profile_memory = [False]

    def l0xre_determine_available_memory(self) -> int:
        L0xREPoolRegistry.clear_decoupled_plan()
        _in_profile_memory[0] = True
        try:
            vram_available_bytes = orig_determine(self)
        finally:
            _in_profile_memory[0] = False
            if L0xREPoolRegistry.layer_names():
                L0xREPoolRegistry.clear_layers()
                torch.cuda.empty_cache()
        if not _is_l0xre_backend_selected(self.vllm_config):
            return vram_available_bytes

        cfg = L0xREvLLMConfig.from_env()
        host_budget_bytes = cfg.resolve_host_budget_bytes()
        L0xREPoolRegistry.set_active_vllm_config(self.vllm_config)
        L0xREPoolRegistry.set_memory_budgets(
            free_vram_bytes=vram_available_bytes,
            host_budget_bytes=host_budget_bytes,
        )

        # Inspect layer specs to convert physical host RAM capacity (at L0XRE_KV_FORMAT)
        # into equivalent vLLM logical KV bytes so KVCacheManager computes the exact
        # host-backed num_blocks without modifying vLLM's AttentionSpec or scheduler.
        layer_configs = self.get_kv_cache_layer_configs()
        total_vllm_page_bytes = 0
        total_l0xre_page_bytes = 0
        total_landmark_bytes_per_block = 0
        num_l0xre_layers = 0
        l0xre_layer_names: list[str] = []

        for layer_name, lc in layer_configs.items():
            spec = getattr(lc, "spec", lc)
            if isinstance(spec, AttentionSpec) and _layer_uses_l0xre(self.vllm_config, layer_name):
                num_l0xre_layers += 1
                l0xre_layer_names.append(layer_name)
                total_vllm_page_bytes += spec.page_size_bytes
                # Both K and V live in host RAM
                lfmt = _layer_kv_format(self.vllm_config, layer_name, cfg)
                l0xre_kv_bytes = 2 * kv_page_bytes(
                    lfmt, spec.block_size, spec.num_kv_heads, spec.head_size
                )
                total_l0xre_page_bytes += l0xre_kv_bytes
                # VRAM landmarks: (k_min, k_max) in FP16 per (block, kv_head, head_dim)
                if _layer_needs_landmarks(self.vllm_config, layer_name, cfg):
                    total_landmark_bytes_per_block += 2 * spec.num_kv_heads * spec.head_size * 2

        if num_l0xre_layers == 0 or total_l0xre_page_bytes == 0:
            L0xREPoolRegistry.clear_decoupled_plan()
            return vram_available_bytes

        # Non-L0xRE layers (e.g., QSAIndexer, GDN Mamba, PLE conv, DFlash draft):
        # In vLLM hybrid layouts, groups overlay each other in the unified block pool,
        # and Mamba layers are partitioned into groups matching num_l0xre_layers (e.g.
        # 30 GDN layers -> 30 single-layer groups when QSA logical fits in 1 Mamba page).
        non_l0xre_by_type: dict[str, int] = {}
        non_l0xre_count_by_type: dict[str, int] = {}
        non_l0xre_max_layer_by_type: dict[str, int] = {}
        mamba_layer_names: list[str] = []
        for name, lc in layer_configs.items():
            spec = getattr(lc, "spec", lc)
            if isinstance(spec, AttentionSpec) and _layer_uses_l0xre(self.vllm_config, name):
                continue
            key = type(spec).__name__
            if key == "MambaSpec":
                mamba_layer_names.append(name)
            non_l0xre_by_type[key] = non_l0xre_by_type.get(key, 0) + spec.page_size_bytes
            non_l0xre_count_by_type[key] = non_l0xre_count_by_type.get(key, 0) + 1
            non_l0xre_max_layer_by_type[key] = max(
                non_l0xre_max_layer_by_type.get(key, 0), spec.page_size_bytes
            )

        # Estimate true per-block VRAM of overlaid non-L0xRE groups:
        # When QSA logical page size <= 1 Mamba layer page, vLLM places each Mamba layer
        # in its own overlaid group (bpb = max_layer_mamba_page).
        non_l0xre_group_bytes: list[int] = []
        dev_only_group_bytes: list[int] = []
        non_mamba_dev_group_bytes: list[int] = []
        mamba_vram_per_block = 0
        for key, tot_b in non_l0xre_by_type.items():
            cnt = non_l0xre_count_by_type[key]
            if key == "MambaSpec" and num_l0xre_layers > 0 and cnt > num_l0xre_layers:
                single_mamba_b = non_l0xre_max_layer_by_type[key]
                # If QSA logical group fits in ~1-2 Mamba layer pages, vLLM uses 1 Mamba layer/group
                if total_vllm_page_bytes <= single_mamba_b * 2:
                    gb = single_mamba_b
                else:
                    gb = single_mamba_b * num_l0xre_layers
            else:
                gb = tot_b
            non_l0xre_group_bytes.append(gb)
            if key == "MambaSpec":
                mamba_vram_per_block = max(mamba_vram_per_block, gb)
            if key != "MLAAttentionSpec":
                dev_only_group_bytes.append(gb)
                if key != "MambaSpec":
                    non_mamba_dev_group_bytes.append(gb)
        non_l0xre_vram_per_block = max(non_l0xre_group_bytes, default=0)
        dev_only_vram_per_block = max(dev_only_group_bytes, default=0)
        non_mamba_dev_bpb = max(non_mamba_dev_group_bytes, default=0)

        max_blocks_by_host = host_budget_bytes // total_l0xre_page_bytes

        # Also respect VRAM budget for landmarks + non-L0xRE layers while reserving
        # room for the 4-way VRAM hot cache + 256 MiB safety slack.
        vram_slack = 256 << 20
        hot_reserve = (cfg.hot_mib << 20) if cfg.hot_mib is not None else min(vram_available_bytes // 3, 2 << 30)
        vram_for_per_block = max(0, vram_available_bytes - vram_slack - hot_reserve)

        l0xre_group_vllm_bytes = (
            total_vllm_page_bytes
            + non_l0xre_by_type.get("MLAAttentionSpec", 0)
        )
        logical_bytes_per_block = max(l0xre_group_vllm_bytes, non_l0xre_vram_per_block)

        # Decoupled hybrid pool mode: give the L0xRE host-backed attention group its own
        # host-RAM-sized BlockPool (N_host) while VRAM-only hybrid groups (Mamba/PLE/DFlash)
        # draw from the device BlockPool (N_dev) — and optionally give MambaSpec groups a
        # 3rd host-offloaded checkpoint pool (N_mamba_logical host blocks -> N_mamba_vram active slots).
        if cfg.decoupled_pool and dev_only_vram_per_block > 0:
            host_group_vram_bpb = (
                total_landmark_bytes_per_block
                + non_l0xre_by_type.get("MLAAttentionSpec", 0)
            )
            if host_group_vram_bpb > 0:
                # Cap Group 0 VRAM (e.g. QSAIndexer) to cfg.host_group_vram_frac (default 0.50)
                # of usable KV VRAM so device groups (Mamba/PLE/DFlash) retain concurrency headroom.
                max_host_by_vram = int(vram_for_per_block * cfg.host_group_vram_frac) // host_group_vram_bpb
                n_host = min(max_blocks_by_host, max_host_by_vram)
            else:
                n_host = max_blocks_by_host
            n_host = max(16, n_host - 4)
            host_vram_used = n_host * host_group_vram_bpb
            dev_vram_rem = max(0, vram_for_per_block - host_vram_used)

            if cfg.mamba_host_offload and mamba_layer_names and mamba_vram_per_block > 0:
                import psutil as _psutil

                sched_cfg = getattr(self.vllm_config, "scheduler_config", None)
                max_reqs = int(getattr(sched_cfg, "max_num_seqs", 16) or 16)
                cc_cfg = getattr(self.vllm_config, "cache_config", None)
                use_replayssm = bool(getattr(cc_cfg, "use_replayssm", False))
                num_spec_v = int(getattr(self.vllm_config, "num_spec_tokens_for_verification", 0) or 0)
                blks_per_req_per_layer = 2 if use_replayssm else (2 + num_spec_v)
                auto_vram_slots = max_reqs * len(mamba_layer_names) * blks_per_req_per_layer + 64
                # Reserve space for tiny non-Mamba dev groups (e.g. DFlash SWA + QSA raw key)
                dev_target = max(512, cfg.dev_blocks if cfg.dev_blocks > 0 else 1024)
                small_dev_reserve = min(
                    dev_vram_rem // 4, max(non_mamba_dev_bpb * dev_target, 128 << 20)
                )
                max_mamba_vram_slots = max(
                    64, (max(0, dev_vram_rem - small_dev_reserve) // mamba_vram_per_block) - 4
                )

                # Host RAM budget for cold Mamba checkpoints, respecting host headroom after KV pool
                avail_host_rem = max(
                    0,
                    int(_psutil.virtual_memory().available)
                    - host_budget_bytes
                    - int(cfg.host_headroom_gib * (1 << 30)),
                )
                mamba_host_budget = min(int(cfg.mamba_host_gib * (1 << 30)), avail_host_rem)
                host_fit_blocks = mamba_host_budget // mamba_vram_per_block

                if cfg.mamba_vram_slots > 0:
                    req_mamba_vram_slots = max(64, cfg.mamba_vram_slots)
                else:
                    # Auto-fill spare VRAM up to host_fit_blocks so free HBM eliminates D2H thrashing
                    req_mamba_vram_slots = max(256, auto_vram_slots, host_fit_blocks)
                n_mamba_vram = min(req_mamba_vram_slots, max_mamba_vram_slots)
                mamba_vram_used = n_mamba_vram * mamba_vram_per_block

                n_mamba_logical = max(n_mamba_vram, host_fit_blocks)

                rem_dev_vram = max(0, dev_vram_rem - mamba_vram_used)
                blk_sz = max(1, int(getattr(cc_cfg, "block_size", 1024) or 1024))
                if non_mamba_dev_bpb > 0:
                    # Non-Mamba dev groups in hybrid Qwen4 (DFlash SWA + QSA raw-key ring)
                    # only need bounded blocks per active request, while keeping logical_kv_bytes
                    # large enough to satisfy vLLM's upstream _check_enough_kv_cache_memory
                    # check (which runs before plan_kv_cache splits out host & mamba pools).
                    max_ml = int(getattr(self.vllm_config.model_config, "max_model_len", 0) or 0)
                    min_for_vllm_check = (max_ml + blk_sz - 1) // blk_sz + len(mamba_layer_names) * 4 + 64
                    if cfg.dev_blocks > 0:
                        dev_small_cap = max(min_for_vllm_check, cfg.dev_blocks)
                    else:
                        # Give non-Mamba dev groups enough blocks (>=1024) so SWA prefix tips
                        # do not evict before host-offloaded Mamba.
                        dev_small_cap = max(min_for_vllm_check, 1024, max_reqs * 16)
                    n_dev = max(64, min(dev_small_cap, (rem_dev_vram // non_mamba_dev_bpb) - 4))
                else:
                    n_dev = max(64, n_mamba_vram)

                L0xREPoolRegistry.set_decoupled_plan(
                    host_num_blocks=n_host,
                    dev_num_blocks=n_dev,
                    host_layer_names=frozenset(l0xre_layer_names),
                    mamba_layer_names=frozenset(mamba_layer_names),
                    mamba_logical_blocks=n_mamba_logical,
                    mamba_vram_slots=n_mamba_vram,
                )
                logical_kv_bytes = n_dev * logical_bytes_per_block
                host_cap_blocks = min(n_host, n_mamba_logical)
                active_cap_blocks = min(n_host, n_mamba_vram)
                logger.info(
                    "[l0xre_vllm] Decoupled 3-pool hybrid KV + Mamba Host Offload active: "
                    "format=%s, layers=%d, host_blocks=%d (%d QSA tok, host_vram=%.2f GiB), "
                    "mamba_logical=%d (host=%.2f GiB) -> mamba_vram_slots=%d (vram=%.2f GiB), "
                    "dev_blocks=%d (dev_vram=%.2f GiB), active_blocks<=%d, host_cache_blocks<=%d",
                    cfg.kv_format,
                    num_l0xre_layers,
                    n_host,
                    n_host * blk_sz,
                    host_vram_used / (1 << 30),
                    n_mamba_logical,
                    (n_mamba_logical * mamba_vram_per_block) / (1 << 30),
                    n_mamba_vram,
                    mamba_vram_used / (1 << 30),
                    n_dev,
                    (n_dev * max(non_mamba_dev_bpb, 1)) / (1 << 30),
                    active_cap_blocks,
                    host_cap_blocks,
                )
                return int(logical_kv_bytes)

            n_dev = max(64, (dev_vram_rem // dev_only_vram_per_block) - 4)
            L0xREPoolRegistry.set_decoupled_plan(
                host_num_blocks=n_host,
                dev_num_blocks=n_dev,
                host_layer_names=frozenset(l0xre_layer_names),
            )
            logical_kv_bytes = n_dev * logical_bytes_per_block
            logger.info(
                "[l0xre_vllm] Decoupled hybrid KV active: format=%s, layers=%d, "
                "host_budget=%.2f GiB, free_vram=%.2f GiB, non_l0xre=%s -> "
                "host_blocks=%d (host_vram=%.2f GiB), dev_blocks=%d (dev_vram=%.2f GiB, logical_vllm_kv=%.2f GiB)",
                cfg.kv_format,
                num_l0xre_layers,
                host_budget_bytes / (1 << 30),
                vram_available_bytes / (1 << 30),
                {k: f"{v / 1024:.1f}KiB" for k, v in non_l0xre_by_type.items()},
                n_host,
                host_vram_used / (1 << 30),
                n_dev,
                (n_dev * dev_only_vram_per_block) / (1 << 30),
                logical_kv_bytes / (1 << 30),
            )
            return int(logical_kv_bytes)

        L0xREPoolRegistry.clear_decoupled_plan()
        vram_bytes_per_block = total_landmark_bytes_per_block + non_l0xre_vram_per_block
        if vram_bytes_per_block > 0:
            max_blocks_by_vram = vram_for_per_block // vram_bytes_per_block
            target_blocks = min(max_blocks_by_host, max_blocks_by_vram)
        else:
            target_blocks = max_blocks_by_host

        # Leave small margin (4 blocks) so rounding never exceeds budget
        target_blocks = max(16, target_blocks - 4)
        logical_kv_bytes = target_blocks * logical_bytes_per_block

        logger.info(
            "[l0xre_vllm] Host-backed KV active: format=%s, layers=%d, host_budget=%.2f GiB, "
            "free_vram=%.2f GiB, non_l0xre=%s -> target_blocks=%d (logical_vllm_kv=%.2f GiB)",
            cfg.kv_format,
            num_l0xre_layers,
            host_budget_bytes / (1 << 30),
            vram_available_bytes / (1 << 30),
            {k: f"{v / 1024:.1f}KiB" for k, v in non_l0xre_by_type.items()},
            target_blocks,
            logical_kv_bytes / (1 << 30),
        )
        return int(logical_kv_bytes)

    gpu_worker_mod.Worker.determine_available_memory = l0xre_determine_available_memory

    # ------------------------------------------------------------------
    # Hook 1b: Disable GPU CUDA-VMM extensible_kv_cache when L0xRE owns host KV
    # ------------------------------------------------------------------
    if hasattr(gpu_worker_mod.Worker, "extensible_kv_cache_unsupported_reason"):
        orig_ext_reason = gpu_worker_mod.Worker.extensible_kv_cache_unsupported_reason

        def l0xre_extensible_unsupported_reason(self) -> str | None:
            if _is_l0xre_backend_selected(self.vllm_config):
                return "L0XRE_HOST_SPARSE allocates host-mapped KV pools directly"
            return orig_ext_reason(self)

        gpu_worker_mod.Worker.extensible_kv_cache_unsupported_reason = (
            l0xre_extensible_unsupported_reason
        )

    # ------------------------------------------------------------------
    # Hook 2: allocate_kv_cache -> allocate L0xRELayerPool in host RAM (zero giant VRAM slab)
    # ------------------------------------------------------------------
    orig_allocate_kv_cache = worker_utils_mod.allocate_kv_cache

    def l0xre_allocate_kv_cache(
        kv_cache_config: Any,
        device: torch.device,
        layout: Any,
        kernel_block_sizes: list[int] | None = None,
        allocate: Callable[[int], torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        vllm_config = get_current_vllm_config_or_none() or L0xREPoolRegistry.get_active_vllm_config()
        if vllm_config is None or not _is_l0xre_backend_selected(vllm_config):
            return orig_allocate_kv_cache(
                kv_cache_config, device, layout, kernel_block_sizes, allocate=allocate
            )

        cfg = L0xREvLLMConfig.from_env()
        free_vram_bytes, _ = L0xREPoolRegistry.get_memory_budgets()

        # Detect decoupled host/VRAM hybrid pool plan (set by plan_kv_cache on
        # hybrid models when L0XRE_KV_DECOUPLED_POOL=1), plus optional 3rd pool
        # for host-offloaded cold Mamba/GDN prefix checkpoints.
        host_group_ids: frozenset[int] = frozenset(
            getattr(kv_cache_config, "_l0xre_host_group_ids", ())
        )
        host_num_blocks_cfg: int | None = getattr(
            kv_cache_config, "_l0xre_host_num_blocks", None
        )
        mamba_group_ids: frozenset[int] = frozenset(
            getattr(kv_cache_config, "_l0xre_mamba_group_ids", ())
        )
        mamba_logical_blocks_cfg: int | None = getattr(
            kv_cache_config, "_l0xre_mamba_logical_blocks", None
        )
        mamba_vram_slots_cfg: int | None = getattr(
            kv_cache_config, "_l0xre_mamba_vram_slots", None
        )
        decoupled = bool(
            host_group_ids
            and host_num_blocks_cfg is not None
            and host_num_blocks_cfg > 0
            and not _in_profile_memory[0]
        )
        mamba_offload = bool(
            decoupled
            and mamba_group_ids
            and mamba_logical_blocks_cfg is not None
            and mamba_vram_slots_cfg is not None
            and mamba_logical_blocks_cfg >= mamba_vram_slots_cfg > 0
        )

        # Partition KVCacheTensors into L0xRE host-backed vs standard VRAM tensors
        l0xre_layers_info: list[tuple[str, AttentionSpec, int, int]] = []
        host_passthrough_tensors = []
        mamba_passthrough_tensors = []
        dev_passthrough_tensors = []

        def _layer_spec_for_tensor(cfg_obj: Any, tensor_obj: Any) -> tuple[int, Any]:
            fn = getattr(worker_utils_mod, "layer_spec_for_tensor", None)
            if fn is not None:
                return fn(cfg_obj, tensor_obj)
            first_layer = tensor_obj.layers[0]
            group_id = cfg_obj.group_id_by_layer[first_layer]
            spec = cfg_obj.kv_cache_groups[group_id].kv_cache_specs[first_layer]
            return group_id, spec

        def _wrap_kv_caches(kv_caches_dict: dict[str, torch.Tensor], pt_views: list[Any]) -> Any:
            try:
                from vllm.v1.kv_cache_interface import KVCacheMemory, KVCacheViews
            except ImportError:
                return kv_caches_dict
            base_tensors = tuple(
                t for v in pt_views if hasattr(v, "memory") for t in v.memory.base_tensors
            )
            reg_tensors = tuple(
                t for v in pt_views if hasattr(v, "memory") for t in v.memory.registration_tensors
            )
            segs = tuple(
                s for v in pt_views if hasattr(v, "memory") for s in v.memory.segments
            )
            lspans: dict[str, Any] = {}
            for v in pt_views:
                if hasattr(v, "memory"):
                    lspans.update(v.memory.layer_spans)
            group_kbs = tuple(
                worker_utils_mod.layer_kernel_block_size(gid, kernel_block_sizes) or g.block_size
                for gid, g in enumerate(kv_cache_config.kv_cache_groups)
            )
            mem = KVCacheMemory(base_tensors, reg_tensors, segs, lspans)
            return KVCacheViews(kv_caches_dict, mem, group_kbs)

        for tensor in kv_cache_config.kv_cache_tensors:
            group_id, spec = _layer_spec_for_tensor(kv_cache_config, tensor)
            kbs = worker_utils_mod.layer_kernel_block_size(group_id, kernel_block_sizes) or spec.block_size
            if isinstance(spec, AttentionSpec) and all(
                _layer_uses_l0xre(vllm_config, name) for name in tensor.layers
            ):
                num_blocks = (
                    int(host_num_blocks_cfg)
                    if decoupled and group_id in host_group_ids
                    else kv_cache_config.num_blocks_of(tensor)
                )
                for layer_name in tensor.layers:
                    l0xre_layers_info.append((layer_name, spec, num_blocks, kbs))
            else:
                if decoupled and group_id in host_group_ids:
                    host_passthrough_tensors.append(tensor)
                elif mamba_offload and group_id in mamba_group_ids:
                    mamba_passthrough_tensors.append(tensor)
                else:
                    dev_passthrough_tensors.append(tensor)

        kv_caches: dict[str, torch.Tensor] = {}
        pt_views: list[Any] = []

        def _allocate_compact_passthrough(
            tensors: list[Any], num_blocks_slab: int, label: str
        ) -> Any:
            if not tensors:
                return {}
            import math
            from collections import defaultdict
            from dataclasses import replace

            from vllm.utils.math_utils import round_up
            from vllm.v1.kv_cache_interface import KVCacheTensor, compute_layout_strides

            by_group: dict[int, list[tuple[Any, Any]]] = defaultdict(list)
            alignments: list[int] = []
            for t in tensors:
                gid, spec = _layer_spec_for_tensor(kv_cache_config, t)
                by_group[gid].append((t, spec))
                alignments.append(spec.get_block_stride_alignment())

            group_bytes_per_block: list[int] = []
            for gid, items in by_group.items():
                if layout.is_block_outermost:
                    gb = sum(len(t.layers) * spec.page_size_bytes for t, spec in items)
                else:
                    gb = sum(
                        len(t.layers) * round_up(spec.page_size_bytes, spec.get_block_stride_alignment())
                        for t, spec in items
                    )
                group_bytes_per_block.append(gb)

            compact_bpb = max(group_bytes_per_block)
            if layout.is_block_outermost and alignments:
                compact_bpb = round_up(compact_bpb, math.lcm(*alignments))
            compact_size = compact_bpb * num_blocks_slab
            interleaved_bs = compact_bpb if layout.is_block_outermost else None

            repacked_tensors: list[Any] = []
            for gid, items in by_group.items():
                byte_offset = 0
                for t, spec in items:
                    block_stride = interleaved_bs
                    padded_page = round_up(spec.page_size_bytes, spec.get_block_stride_alignment())
                    if block_stride is None and padded_page != spec.page_size_bytes:
                        block_stride = padded_page
                    ls, bs, _, _, _ = compute_layout_strides(
                        spec,
                        num_blocks_slab,
                        len(t.layers),
                        layout,
                        fixed_strides=(None, block_stride, None, None, None),
                    )
                    repacked_tensors.append(
                        KVCacheTensor(
                            size=compact_size,
                            layers=t.layers,
                            layer_stride=ls,
                            block_stride=bs,
                            offset=byte_offset,
                        )
                    )
                    byte_offset += len(t.layers) * (
                        spec.page_size_bytes if layout.is_block_outermost else ls
                    )

            logger.info(
                "[l0xre_vllm] Compact passthrough VRAM backing (%s) for %d non-L0xRE tensors across %d groups: "
                "bpb=%.1f KiB (down from %.1f KiB), num_blocks=%d, compact_vram=%.2f GiB",
                label,
                len(repacked_tensors),
                len(by_group),
                compact_bpb / 1024.0,
                (tensors[0].size / max(1, kv_cache_config.num_blocks)) / 1024.0,
                num_blocks_slab,
                compact_size / (1 << 30),
            )
            sub_cfg = replace(
                kv_cache_config,
                num_blocks=num_blocks_slab,
                kv_cache_tensors=repacked_tensors,
            )
            return orig_allocate_kv_cache(
                sub_cfg, device, layout, kernel_block_sizes, allocate=allocate
            )

        # Allocate device-group non-L0xRE layers (e.g. Mamba/GDN, PLE conv, DFlash)
        if dev_passthrough_tensors:
            dev_pt_res = _allocate_compact_passthrough(
                dev_passthrough_tensors,
                kv_cache_config.num_blocks,
                "dev_small" if mamba_offload else ("dev" if decoupled else "unified"),
            )
            pt_views.append(dev_pt_res)
            kv_caches.update(dev_pt_res)

        # Allocate host-offloaded Mamba VRAM active-slot slab + pinned host checkpoint backing
        if mamba_passthrough_tensors:
            assert mamba_vram_slots_cfg is not None and mamba_logical_blocks_cfg is not None
            mamba_pt_caches = _allocate_compact_passthrough(
                mamba_passthrough_tensors,
                int(mamba_vram_slots_cfg),
                "mamba_vram_slots",
            )
            pt_views.append(mamba_pt_caches)
            mamba_storages = {
                int(t.untyped_storage().data_ptr()): t
                for t in mamba_pt_caches.values()
                if isinstance(t, torch.Tensor) and t.is_cuda
            }
            L0xREPoolRegistry.set_mamba_vram_storage_ptrs(set(mamba_storages.keys()))
            if len(mamba_storages) != 1:
                raise RuntimeError(
                    f"[l0xre_vllm.mamba] Expected 1 unified Mamba compact VRAM storage, got {len(mamba_storages)}"
                )
            vram_storage_ptr, sample_t = next(iter(mamba_storages.items()))
            total_slab_bytes = int(sample_t.untyped_storage().nbytes())
            if total_slab_bytes % int(mamba_vram_slots_cfg) != 0:
                raise RuntimeError(
                    f"[l0xre_vllm.mamba] Mamba VRAM slab bytes ({total_slab_bytes}) not divisible by vram_slots ({mamba_vram_slots_cfg})"
                )
            block_bytes = total_slab_bytes // int(mamba_vram_slots_cfg)
            for ln, mt in mamba_pt_caches.items():
                if isinstance(mt, torch.Tensor) and mt.is_cuda:
                    bstride = int(mt.stride(0)) * int(mt.element_size())
                    if bstride != block_bytes:
                        raise RuntimeError(
                            f"[l0xre_vllm.mamba] Layer {ln} block stride {bstride} != slab block_bytes {block_bytes}"
                        )
            from l0xre_kv import _C
            from l0xre_vllm.mamba_offload import MambaSlotManager

            dev_idx = int(device.index) if device.index is not None else int(torch.cuda.current_device())
            mamba_bs = int(
                getattr(vllm_config.cache_config, "mamba_block_size", None)
                or vllm_config.cache_config.block_size
            )
            pool_handle = _C.mamba_pool_create(
                dev_idx,
                int(mamba_logical_blocks_cfg),
                int(mamba_vram_slots_cfg),
                block_bytes,
                vram_storage_ptr,
                int(cfg.host_headroom_gib * (1 << 30)),
                cfg.enable_thp,
            )
            mgr = MambaSlotManager(
                pool_handle=pool_handle,
                num_logical_blocks=int(mamba_logical_blocks_cfg),
                num_vram_slots=int(mamba_vram_slots_cfg),
                block_bytes=block_bytes,
                mamba_group_ids=mamba_group_ids,
                mamba_block_size=mamba_bs,
                device=device,
                vram_storage_ptr=vram_storage_ptr,
            )
            L0xREPoolRegistry.set_mamba_slot_manager(mgr)
            info_m = _C.mamba_pool_info(pool_handle)
            logger.info(
                "[l0xre_vllm.mamba] Host-offloaded Mamba checkpoint pool ready: "
                "groups=%d, logical=%d (host=%.2f GiB, mode=%d) -> vram_slots=%d (vram=%.2f GiB, bpb=%.1f KiB)",
                len(mamba_group_ids),
                int(mamba_logical_blocks_cfg),
                info_m["host_bytes"] / (1 << 30),
                info_m["alloc_mode"],
                int(mamba_vram_slots_cfg),
                total_slab_bytes / (1 << 30),
                block_bytes / 1024.0,
            )
            kv_caches.update(mamba_pt_caches)
        elif not _in_profile_memory[0]:
            L0xREPoolRegistry.clear_mamba_slot_manager()

        # Allocate host-group non-L0xRE layers (e.g. QSAIndexer compressed keys) in their
        # own compact VRAM slab sized strictly to `host_num_blocks_cfg`.
        if host_passthrough_tensors:
            assert host_num_blocks_cfg is not None
            host_pt_caches = _allocate_compact_passthrough(
                host_passthrough_tensors,
                int(host_num_blocks_cfg),
                "host_group",
            )
            pt_views.append(host_pt_caches)
            L0xREPoolRegistry.set_host_vram_storage_ptrs(
                {
                    int(t.untyped_storage().data_ptr())
                    for t in host_pt_caches.values()
                    if isinstance(t, torch.Tensor) and t.is_cuda
                }
            )
            kv_caches.update(host_pt_caches)
        elif not _in_profile_memory[0]:
            L0xREPoolRegistry.set_host_vram_storage_ptrs(set())

        if not l0xre_layers_info:
            return _wrap_kv_caches(kv_caches, pt_views)

        # Compute per-layer VRAM hot-cache block count from hot budget.
        # Note: when vLLM virtual-block-splits a large hybrid manager block (e.g. 1088)
        # into smaller kernel blocks (e.g. kbs=64), slot_mapping and block_table use
        # kernel block granularity: eff_block_size = kbs, eff_num_blocks = num_blocks * (spec.block_size // kbs).
        num_layers = len(l0xre_layers_info)
        sample_spec = l0xre_layers_info[0][1]
        sample_blocks = l0xre_layers_info[0][2]
        sample_kbs = l0xre_layers_info[0][3]
        sample_ratio = max(1, sample_spec.block_size // sample_kbs)
        sample_eff_blocks = sample_blocks * sample_ratio
        page_kv_bytes = 2 * kv_page_bytes(
            cfg.kv_format, sample_kbs, sample_spec.num_kv_heads, sample_spec.head_size
        )
        landmark_bytes_total = sum(
            ((num_blocks * max(1, spec.block_size // kbs)) * 2 * spec.num_kv_heads * spec.head_size * 2)
            if _layer_needs_landmarks(vllm_config, layer_name, cfg)
            else 0
            for layer_name, spec, num_blocks, kbs in l0xre_layers_info
        )

        if _in_profile_memory[0]:
            # During vLLM's CUDA-graph memory profiling pass, keep the dummy
            # profiling pools free of VRAM hot-cache allocations so vLLM does
            # not misattribute L0xRE's hot cache to cudagraph_memory_estimate
            # and double-count it against free VRAM.
            total_hot_bytes = 0
        elif cfg.hot_mib is not None:
            total_hot_bytes = cfg.hot_mib << 20
        else:
            # Auto-size hot cache to 60% of remaining VRAM after landmarks + 512 MiB headroom
            avail_for_hot = max(0, free_vram_bytes - landmark_bytes_total - (512 << 20))
            total_hot_bytes = int(avail_for_hot * 0.60)

        hot_blocks_per_layer = (
            (total_hot_bytes // num_layers) // page_kv_bytes if page_kv_bytes > 0 else 0
        )
        # Round down to valid pin + 4-way set multiple, keeping at least 75% dynamic
        # 4-way LRU sets so multi-user concurrency always benefits from the hot cache.
        hot_blocks_per_layer = min(hot_blocks_per_layer, sample_eff_blocks)
        max_pin = hot_blocks_per_layer // 4 if hot_blocks_per_layer >= cfg.hot_ways * 2 else 0
        pin_blocks = min(cfg.pin_blocks, max_pin)
        dyn = hot_blocks_per_layer - pin_blocks
        dyn = (dyn // cfg.hot_ways) * cfg.hot_ways
        hot_blocks_per_layer = pin_blocks + dyn

        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        headroom_bytes = int(cfg.host_headroom_gib * (1 << 30))

        for layer_name, spec, num_blocks, kbs in l0xre_layers_info:
            ratio = max(1, spec.block_size // kbs)
            eff_num_blocks = num_blocks * ratio
            lfmt = _layer_kv_format(vllm_config, layer_name, cfg)
            pool_cfg = L0xREPoolConfig(
                device_id=dev_idx,
                num_blocks=eff_num_blocks,
                block_size=kbs,
                num_kv_heads=spec.num_kv_heads,
                head_dim=spec.head_size,
                kv_format=lfmt,
                hot_blocks=min(hot_blocks_per_layer, eff_num_blocks),
                pin_blocks=min(pin_blocks, eff_num_blocks),
                hot_ways=cfg.hot_ways,
                promote_max_queue=cfg.promote_max_queue,
                host_headroom_bytes=headroom_bytes,
                enable_thp=cfg.enable_thp,
                enable_landmarks=_layer_needs_landmarks(vllm_config, layer_name, cfg),
                enable_stats=cfg.enable_stats,
            )
            pool = L0xRELayerPool(pool_cfg)
            L0xREPoolRegistry.register(layer_name, pool, block_ratio=ratio)
            # Bind a tiny CPU placeholder tensor shaped (1, 1, kernel_rows, 1) so vLLM's
            # map_kv_cache_to_kernel_blocks returns immediately and KVBlockZeroer skips it
            # (device != cuda) with zero VRAM consumed.
            kernel_rows = spec.get_num_kernel_states(kbs)
            kv_caches[layer_name] = torch.zeros(
                (1, 1, kernel_rows, 1), dtype=torch.int8, device="cpu"
            )

        agg = L0xREPoolRegistry.aggregate_stats()
        logger.info(
            "[l0xre_vllm] Initialized %d host-mapped KV pools (%s): num_blocks=%d (kbs=%d, %d tok/layer), "
            "hot_blocks=%d/layer (pin=%d, %d-way), total_host=%.2f GiB, total_vram=%.2f GiB, alloc=%s",
            num_layers,
            cfg.kv_format,
            sample_eff_blocks,
            sample_kbs,
            sample_eff_blocks * sample_kbs,
            hot_blocks_per_layer,
            pin_blocks,
            cfg.hot_ways,
            agg["host_bytes"] / (1 << 30),
            agg["vram_bytes"] / (1 << 30),
            agg["alloc_modes"],
        )
        return _wrap_kv_caches(kv_caches, pt_views)

    worker_utils_mod.allocate_kv_cache = l0xre_allocate_kv_cache
    gpu_attn_utils.allocate_kv_cache = l0xre_allocate_kv_cache

    orig_init_kv_cache = gpu_attn_utils.init_kv_cache

    def l0xre_init_kv_cache(*args: Any, **kwargs: Any) -> dict[str, Any]:
        # Capture vllm_config regardless of positional or keyword call style
        vllm_cfg = kwargs.get("vllm_config")
        if vllm_cfg is None and len(args) >= 5:
            vllm_cfg = args[4]
        if vllm_cfg is not None:
            L0xREPoolRegistry.set_active_vllm_config(vllm_cfg)
        return orig_init_kv_cache(*args, **kwargs)

    gpu_attn_utils.init_kv_cache = l0xre_init_kv_cache

    # ------------------------------------------------------------------
    # Hook 3: clear_layer_kv_caches -> release native pools cleanly on teardown
    # ------------------------------------------------------------------
    orig_clear = worker_utils_mod.clear_layer_kv_caches

    def l0xre_clear_layer_kv_caches(layers: Any) -> None:
        names = [getattr(l, "layer_name", None) for l in layers]
        L0xREPoolRegistry.clear_layers([n for n in names if n is not None])
        orig_clear(layers)

    worker_utils_mod.clear_layer_kv_caches = l0xre_clear_layer_kv_caches

    # ------------------------------------------------------------------
    # Hook 4: copy_kv_cache_blocks_inplace -> CoW block copy for prefix caching
    #         + fix upstream non-contiguous `_block_copy_runs` bug when 1 unified
    #           storage view is copied (Fortran-order `(3, N)` broke Triton strides)
    #         + KVBlockZeroer.zero_block_ids -> invalidate recycled hot-cache tags
    # ------------------------------------------------------------------
    orig_block_copy_runs = getattr(worker_utils_mod, "_block_copy_runs", None)
    if orig_block_copy_runs is not None:
        import numpy as _np

        def l0xre_block_copy_runs(blocks: Any, block_ids: Any) -> Any:
            return _np.ascontiguousarray(orig_block_copy_runs(blocks, block_ids))

        worker_utils_mod._block_copy_runs = l0xre_block_copy_runs

    orig_copy_blocks = getattr(worker_utils_mod, "copy_kv_cache_blocks_inplace", None)
    if orig_copy_blocks is not None:

        def l0xre_copy_kv_cache_blocks_inplace(
            kv_caches: Any,
            num_blocks: int,
            kv_cache_block_copies: Any,
        ) -> None:
            if not kv_cache_block_copies:
                return
            plan = L0xREPoolRegistry.get_decoupled_plan()
            mamba_mgr = L0xREPoolRegistry.get_mamba_slot_manager()
            if (plan is not None and plan.get("host_group_ids")) or mamba_mgr is not None:
                from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy

                host_copies: list[Any] = []
                mamba_copies: list[tuple[int, int]] = []
                dev_copies: list[Any] = []
                for c in kv_cache_block_copies:
                    s, d = int(c[0]), int(c[1])
                    if _is_host_tagged_block_id(s) or _is_host_tagged_block_id(d):
                        host_copies.append(
                            KVCacheBlockCopy(
                                src_block_id=_untag_host_block_id(s),
                                dst_block_id=_untag_host_block_id(d),
                            )
                        )
                    elif _is_mamba_tagged_block_id(s) or _is_mamba_tagged_block_id(d):
                        mamba_copies.append(
                            (_untag_mamba_block_id(s), _untag_mamba_block_id(d))
                        )
                    else:
                        dev_copies.append(c)
                caches_list = list(kv_caches)
                host_caches = [c for c in caches_list if L0xREPoolRegistry.is_host_vram_tensor(c)]
                dev_caches = [
                    c for c in caches_list
                    if isinstance(c, torch.Tensor)
                    and c.is_cuda
                    and not L0xREPoolRegistry.is_host_vram_tensor(c)
                    and not L0xREPoolRegistry.is_mamba_vram_tensor(c)
                ]
                if dev_copies and dev_caches:
                    orig_copy_blocks(dev_caches, num_blocks, dev_copies)
                if mamba_copies and mamba_mgr is not None:
                    mamba_mgr.copy_logical_blocks(mamba_copies)
                if host_copies:
                    if host_caches and plan is not None:
                        orig_copy_blocks(host_caches, int(plan["host_num_blocks"]), host_copies)
                    dev = (
                        host_caches[0].device
                        if host_caches
                        else (dev_caches[0].device if dev_caches else None)
                    )
                    L0xREPoolRegistry.copy_scheduler_blocks(host_copies, device=dev)
                return

            orig_copy_blocks(kv_caches, num_blocks, kv_cache_block_copies)
            dev = None
            for c in kv_caches:
                if isinstance(c, torch.Tensor) and c.is_cuda:
                    dev = c.device
                    break
            L0xREPoolRegistry.copy_scheduler_blocks(
                kv_cache_block_copies, device=dev
            )

        worker_utils_mod.copy_kv_cache_blocks_inplace = (
            l0xre_copy_kv_cache_blocks_inplace
        )
        try:
            from vllm.v1.worker.gpu import model_runner as _gpu_mr_mod

            if hasattr(_gpu_mr_mod, "copy_kv_cache_blocks_inplace"):
                _gpu_mr_mod.copy_kv_cache_blocks_inplace = (
                    l0xre_copy_kv_cache_blocks_inplace
                )
        except Exception:
            pass

    kv_zeroer_cls = getattr(worker_utils_mod, "KVBlockZeroer", None)
    if kv_zeroer_cls is not None and hasattr(kv_zeroer_cls, "zero_block_ids"):
        orig_zeroer_init = kv_zeroer_cls.__init__
        orig_zero_block_ids = kv_zeroer_cls.zero_block_ids
        orig_zeroer_warmup = getattr(kv_zeroer_cls, "warmup", None)

        def l0xre_zeroer_init(
            self: Any,
            device: Any,
            attn_groups_iter: Any,
            kernel_block_sizes: Any,
            static_forward_context: Any,
            num_blocks: int,
            runner_only_attn_layers: Any = None,
            *,
            _l0xre_skip_split: bool = False,
        ) -> None:
            self._l0xre_host_zeroer = None
            plan = None if _l0xre_skip_split else L0xREPoolRegistry.get_decoupled_plan()
            host_gids = plan.get("host_group_ids", frozenset()) if plan else frozenset()
            mamba_gids = plan.get("mamba_group_ids", frozenset()) if plan else frozenset()
            if plan is not None and (host_gids or mamba_gids):
                all_groups = list(attn_groups_iter)
                host_groups = [g for g in all_groups if g.kv_cache_group_id in host_gids]
                dev_groups = [
                    g for g in all_groups
                    if g.kv_cache_group_id not in host_gids
                    and g.kv_cache_group_id not in mamba_gids
                ]
                orig_zeroer_init(
                    self,
                    device,
                    dev_groups,
                    kernel_block_sizes,
                    static_forward_context,
                    num_blocks,
                    runner_only_attn_layers,
                )
                if host_groups:
                    host_z = object.__new__(kv_zeroer_cls)
                    l0xre_zeroer_init(
                        host_z,
                        device,
                        host_groups,
                        kernel_block_sizes,
                        static_forward_context,
                        int(plan["host_num_blocks"]),
                        runner_only_attn_layers,
                        _l0xre_skip_split=True,
                    )
                    self._l0xre_host_zeroer = host_z
                return
            orig_zeroer_init(
                self,
                device,
                attn_groups_iter,
                kernel_block_sizes,
                static_forward_context,
                num_blocks,
                runner_only_attn_layers,
            )

        def l0xre_zero_block_ids(self: Any, block_ids: Any) -> None:
            if not block_ids:
                return
            host_z = getattr(self, "_l0xre_host_zeroer", None)
            plan = L0xREPoolRegistry.get_decoupled_plan()
            if host_z is not None or (
                plan is not None and (plan.get("host_group_ids") or plan.get("mamba_group_ids"))
            ):
                dev_ids = [
                    int(b) for b in block_ids
                    if not _is_host_tagged_block_id(b) and not _is_mamba_tagged_block_id(b)
                ]
                host_ids = [_untag_host_block_id(b) for b in block_ids if _is_host_tagged_block_id(b)]
                if dev_ids:
                    orig_zero_block_ids(self, dev_ids)
                if host_ids:
                    if host_z is not None:
                        orig_zero_block_ids(host_z, host_ids)
                    if not torch.cuda.is_current_stream_capturing():
                        dev = getattr(self, "device", None)
                        L0xREPoolRegistry.invalidate_scheduler_blocks(host_ids, device=dev)
                return
            orig_zero_block_ids(self, block_ids)
            if not torch.cuda.is_current_stream_capturing():
                dev = getattr(self, "device", None)
                L0xREPoolRegistry.invalidate_scheduler_blocks(block_ids, device=dev)

        kv_zeroer_cls.__init__ = l0xre_zeroer_init
        kv_zeroer_cls.zero_block_ids = l0xre_zero_block_ids
        if orig_zeroer_warmup is not None:

            def l0xre_zeroer_warmup(self: Any, num_kv_blocks: int) -> None:
                orig_zeroer_warmup(self, num_kv_blocks)
                host_z = getattr(self, "_l0xre_host_zeroer", None)
                if host_z is not None:
                    orig_zero_block_ids(host_z, [0])

            kv_zeroer_cls.warmup = l0xre_zeroer_warmup

    _install_decoupled_scheduler_hooks()
    _install_mamba_offload_worker_hooks()


def _install_mamba_offload_worker_hooks() -> None:
    """Hook GPU worker BlockTables, GPUModelRunner, and prefill checkpoints for Mamba offload.

    100% no-op unless `L0xREPoolRegistry.get_mamba_slot_manager()` is active.
    """
    try:
        from vllm.model_executor.layers.mamba import checkpoint as _mamba_ckpt_mod
        from vllm.v1.worker.gpu import (
            block_table as _bt_mod,
            model_runner as _gpu_mr_mod,
        )
    except Exception as exc:
        logger.warning("[l0xre_vllm.mamba] Skipping Mamba worker offload hooks: %s", exc)
        return

    # 1. BlockTables.append_block_ids & apply_staged_writes -> logical->VRAM slot translation + DMA flush
    orig_append = _bt_mod.BlockTables.append_block_ids
    orig_apply = _bt_mod.BlockTables.apply_staged_writes

    def l0xre_bt_append_block_ids(
        self: Any,
        req_index: int,
        new_block_ids: tuple[list[int], ...],
        overwrite: bool,
    ) -> None:
        mgr = L0xREPoolRegistry.get_mamba_slot_manager()
        if mgr is None or self.redirect_writes_to_null_block:
            return orig_append(self, req_index, new_block_ids, overwrite)

        active_col_floor: int | None = None
        if not overwrite:
            nc_np = getattr(self, "_l0xre_num_computed_np", None)
            if nc_np is not None:
                nc = int(nc_np[req_index])
                if nc > 0:
                    active_col_floor = max(0, (nc - 1) // mgr.mamba_block_size - 1)

        remapped = list(new_block_ids)
        for gid in mgr.mamba_group_ids:
            if gid < len(remapped):
                start = 0 if overwrite else int(self.num_blocks.np[gid, req_index])
                remapped[gid] = mgr.translate_and_pin_append(
                    int(req_index),
                    int(gid),
                    start,
                    remapped[gid],
                    overwrite=overwrite,
                    active_col_floor=active_col_floor,
                )
        return orig_append(self, req_index, tuple(remapped), overwrite)

    def l0xre_bt_apply_staged_writes(self: Any) -> None:
        mgr = L0xREPoolRegistry.get_mamba_slot_manager()
        if mgr is not None:
            mgr.flush_transfers()
        return orig_apply(self)

    _bt_mod.BlockTables.append_block_ids = l0xre_bt_append_block_ids
    _bt_mod.BlockTables.apply_staged_writes = l0xre_bt_apply_staged_writes

    # 2. GPUModelRunner._remove_request / add_requests / update_requests
    mr_cls = _gpu_mr_mod.GPUModelRunner
    orig_remove_req = getattr(mr_cls, "_remove_request", None)
    orig_add_reqs = getattr(mr_cls, "add_requests", None)
    orig_update_reqs = getattr(mr_cls, "update_requests", None)

    if orig_remove_req is not None:

        def l0xre_remove_request(self: Any, req_id: str) -> bool:
            mgr = L0xREPoolRegistry.get_mamba_slot_manager()
            req_idx = (
                self.req_states.req_id_to_index.get(req_id)
                if mgr is not None and hasattr(self, "req_states")
                else None
            )
            removed = orig_remove_req(self, req_id)
            if mgr is not None and req_idx is not None:
                mgr.release_request(int(req_idx))
            return removed

        mr_cls._remove_request = l0xre_remove_request

    def _invalidate_step_fresh_mamba(mgr: Any, scheduler_output: Any) -> None:
        step_id = id(scheduler_output)
        if getattr(mgr, "_last_invalidated_step_id", -1) == step_id:
            return
        mgr._last_invalidated_step_id = step_id
        fresh: set[int] = set()
        new_ids = getattr(scheduler_output, "new_block_ids_to_zero", None)
        if new_ids:
            for b in new_ids:
                if _is_mamba_tagged_block_id(b):
                    fresh.add(_untag_mamba_block_id(b))
        copies = getattr(scheduler_output, "kv_cache_block_copies", None)
        if copies:
            srcs: set[int] = set()
            dsts: set[int] = set()
            for c in copies:
                s, d = int(c[0]), int(c[1])
                if _is_mamba_tagged_block_id(s):
                    srcs.add(_untag_mamba_block_id(s))
                if _is_mamba_tagged_block_id(d):
                    dsts.add(_untag_mamba_block_id(d))
            fresh.update(dsts - srcs)
        if fresh:
            mgr.invalidate_fresh_blocks(tuple(fresh))

    if orig_add_reqs is not None:

        def l0xre_add_requests(self: Any, scheduler_output: Any) -> None:
            mgr = L0xREPoolRegistry.get_mamba_slot_manager()
            if mgr is not None and hasattr(self, "req_states"):
                mgr._req_id_to_index = self.req_states.req_id_to_index
                self.block_tables._l0xre_num_computed_np = self.req_states.num_computed_tokens_np
                _invalidate_step_fresh_mamba(mgr, scheduler_output)
            return orig_add_reqs(self, scheduler_output)

        mr_cls.add_requests = l0xre_add_requests

    if orig_update_reqs is not None:

        def l0xre_update_requests(self: Any, scheduler_output: Any) -> None:
            mgr = L0xREPoolRegistry.get_mamba_slot_manager()
            if mgr is not None and hasattr(self, "req_states"):
                mgr._req_id_to_index = self.req_states.req_id_to_index
                self.block_tables._l0xre_num_computed_np = self.req_states.num_computed_tokens_np
                _invalidate_step_fresh_mamba(mgr, scheduler_output)
            return orig_update_reqs(self, scheduler_output)

        mr_cls.update_requests = l0xre_update_requests

    # 3. align_mamba_prefill_checkpoints -> translate checkpoint logical block IDs -> VRAM slots
    orig_align_ckpts = getattr(_mamba_ckpt_mod, "align_mamba_prefill_checkpoints", None)
    if orig_align_ckpts is not None:

        def l0xre_align_mamba_prefill_checkpoints(
            checkpoints: Any,
            req_ids: Any,
        ) -> Any:
            mgr = L0xREPoolRegistry.get_mamba_slot_manager()
            if mgr is None or not checkpoints:
                return orig_align_ckpts(checkpoints, req_ids)
            req_id_to_idx = getattr(mgr, "_req_id_to_index", {})
            translated: dict[int, dict[str, tuple[int, int]]] = {}
            any_mamba = False
            for gid, group_ckpts in checkpoints.items():
                if gid in mgr.mamba_group_ids:
                    any_mamba = True
                    new_grp: dict[str, tuple[int, int]] = {}
                    for req_id, (off, logical_blk) in group_ckpts.items():
                        ridx = int(req_id_to_idx.get(req_id, -1))
                        slot = mgr.translate_prefill_checkpoint(ridx, int(logical_blk))
                        new_grp[req_id] = (off, slot)
                    translated[gid] = new_grp
                else:
                    translated[gid] = group_ckpts
            if any_mamba:
                mgr.flush_transfers()
            return orig_align_ckpts(translated, req_ids)

        _mamba_ckpt_mod.align_mamba_prefill_checkpoints = (
            l0xre_align_mamba_prefill_checkpoints
        )
        if hasattr(_gpu_mr_mod, "align_mamba_prefill_checkpoints"):
            _gpu_mr_mod.align_mamba_prefill_checkpoints = (
                l0xre_align_mamba_prefill_checkpoints
            )


def _install_decoupled_scheduler_hooks() -> None:
    """Hook vLLM V1 planner, coordinator, and KVCacheManager for decoupled host/VRAM pools.

    100% no-op unless a decoupled hybrid plan (`_l0xre_host_group_ids` +
    `_l0xre_host_num_blocks`) is stamped on `KVCacheConfig` by `plan_kv_cache`.
    """
    try:
        from vllm.utils.math_utils import cdiv
        from vllm.v1.core import (
            kv_cache_coordinator as coord_mod,
            kv_cache_manager as mgr_mod,
            kv_cache_planning as plan_mod,
            kv_cache_utils as utils_mod,
        )
        from vllm.v1.core.block_pool import BlockPool
        from vllm.v1.core.single_type_kv_cache_manager import (
            CrossAttentionManager,
            MambaManager,
            SparseSlidingWindowManager,
            create_single_type_manager,
        )
        from vllm.v1.kv_cache_interface import KVCacheConfig
        from vllm.v1.request import RequestStatus
    except Exception as exc:
        logger.warning("[l0xre_vllm] Skipping decoupled scheduler hooks: %s", exc)
        return

    # 0. Hook KVCacheConfig.block_pool_ids & pool_num_blocks so worker warmup
    #    (_WarmupBlockIds) and dummy-context setup (set_dummy_context) know that
    #    decoupled host groups draw from an independent block pool sized to
    #    `_l0xre_host_num_blocks` rather than sharing pool 0 (`num_blocks`).
    #    100% no-op unless `_l0xre_host_group_ids` + `_l0xre_host_num_blocks`
    #    are stamped on the KVCacheConfig instance.
    if hasattr(KVCacheConfig, "pool_num_blocks") and hasattr(KVCacheConfig, "block_pool_ids"):
        orig_pool_num_blocks = KVCacheConfig.pool_num_blocks

        def l0xre_block_pool_ids(self: Any) -> tuple[int, ...]:
            base_ids = tuple(int(group.host_resident) for group in self.kv_cache_groups)
            host_gids = getattr(self, "_l0xre_host_group_ids", None)
            n_host = getattr(self, "_l0xre_host_num_blocks", None)
            mamba_gids = getattr(self, "_l0xre_mamba_group_ids", None)
            n_mamba_vram = getattr(self, "_l0xre_mamba_vram_slots", None)
            if not (host_gids and n_host) and not (mamba_gids and n_mamba_vram):
                return base_ids
            base_max = max(base_ids, default=0)
            l0xre_host_pool_id = base_max + 1
            l0xre_mamba_pool_id = base_max + 2
            out: list[int] = []
            for gid, pid in enumerate(base_ids):
                if host_gids and n_host and gid in host_gids:
                    out.append(l0xre_host_pool_id)
                elif mamba_gids and n_mamba_vram and gid in mamba_gids:
                    out.append(l0xre_mamba_pool_id)
                else:
                    out.append(pid)
            return tuple(out)

        def l0xre_pool_num_blocks(self: Any, pool_id: int) -> int:
            if pool_id == 0:
                return self.num_blocks
            base_max = max(
                (int(g.host_resident) for g in self.kv_cache_groups),
                default=0,
            )
            host_gids = getattr(self, "_l0xre_host_group_ids", None)
            n_host = getattr(self, "_l0xre_host_num_blocks", None)
            if host_gids and n_host and pool_id == base_max + 1:
                return int(n_host)
            mamba_gids = getattr(self, "_l0xre_mamba_group_ids", None)
            n_mamba_vram = getattr(self, "_l0xre_mamba_vram_slots", None)
            if mamba_gids and n_mamba_vram and pool_id == base_max + 2:
                # Worker warmup / dummy runs index physical VRAM slots [0, n_mamba_vram)
                return int(n_mamba_vram)
            return orig_pool_num_blocks(self, pool_id)

        KVCacheConfig.block_pool_ids = property(l0xre_block_pool_ids)  # type: ignore[assignment]
        KVCacheConfig.pool_num_blocks = l0xre_pool_num_blocks  # type: ignore[method-assign]

    # 1. Hook plan_kv_cache -> stamp decoupled host + mamba pool metadata on KVCacheConfigs
    orig_plan_kv_cache = plan_mod.plan_kv_cache

    def l0xre_plan_kv_cache(
        vllm_config: Any,
        layer_configs: Any,
        available_memory: Any,
        global_kv_cache_groups: Any,
    ) -> tuple[Any, list[Any]]:
        scheduler_cfg, worker_cfgs = orig_plan_kv_cache(
            vllm_config, layer_configs, available_memory, global_kv_cache_groups
        )
        plan = L0xREPoolRegistry.get_decoupled_plan()
        if plan is None or not _is_l0xre_backend_selected(vllm_config):
            return scheduler_cfg, worker_cfgs
        host_layer_names = plan["host_layer_names"]
        mamba_layer_names = plan.get("mamba_layer_names", frozenset())
        host_gids = frozenset(
            gid
            for gid, grp in enumerate(scheduler_cfg.kv_cache_groups)
            if any(ln in host_layer_names for ln in grp.layer_names)
        )
        mamba_gids = frozenset(
            gid
            for gid, grp in enumerate(scheduler_cfg.kv_cache_groups)
            if gid not in host_gids
            and mamba_layer_names
            and any(ln in mamba_layer_names for ln in grp.layer_names)
        )
        n_mamba_logical = int(plan.get("mamba_logical_blocks", 0) or 0)
        n_mamba_vram = int(plan.get("mamba_vram_slots", 0) or 0)
        use_mamba_pool = bool(mamba_gids and n_mamba_logical >= n_mamba_vram > 0)
        if 0 < len(host_gids) < len(scheduler_cfg.kv_cache_groups):
            n_host = int(plan["host_num_blocks"])
            L0xREPoolRegistry.update_decoupled_host_group_ids(
                host_gids, mamba_gids if use_mamba_pool else frozenset()
            )
            for cfg_obj in (scheduler_cfg, *worker_cfgs):
                cfg_obj._l0xre_host_group_ids = host_gids
                cfg_obj._l0xre_host_num_blocks = n_host
                if use_mamba_pool:
                    cfg_obj._l0xre_mamba_group_ids = mamba_gids
                    cfg_obj._l0xre_mamba_logical_blocks = n_mamba_logical
                    cfg_obj._l0xre_mamba_vram_slots = n_mamba_vram
                cfg_obj.__dict__.pop("block_pool_ids", None)
            logger.info(
                "[l0xre_vllm] Decoupled KVCacheConfig ready: host_groups=%s (%d host blocks), "
                "mamba_groups=%d (%d logical -> %d vram slots), dev_groups=%d (%d dev blocks).",
                sorted(host_gids),
                n_host,
                len(mamba_gids) if use_mamba_pool else 0,
                n_mamba_logical if use_mamba_pool else 0,
                n_mamba_vram if use_mamba_pool else 0,
                len(scheduler_cfg.kv_cache_groups) - len(host_gids) - (len(mamba_gids) if use_mamba_pool else 0),
                scheduler_cfg.num_blocks,
            )
        return scheduler_cfg, worker_cfgs

    plan_mod.plan_kv_cache = l0xre_plan_kv_cache
    try:
        from vllm.v1.engine import core as _engine_core_mod

        if hasattr(_engine_core_mod, "plan_kv_cache"):
            _engine_core_mod.plan_kv_cache = l0xre_plan_kv_cache
    except Exception:
        pass

    # 2. Hook get_max_concurrency_for_kv_cache_config -> min(dev_pool, host_pool, mamba_vram)
    orig_max_conc = utils_mod.get_max_concurrency_for_kv_cache_config

    def l0xre_get_max_concurrency(vllm_config: Any, kv_cache_config: Any) -> float:
        host_gids = getattr(kv_cache_config, "_l0xre_host_group_ids", None)
        n_host = getattr(kv_cache_config, "_l0xre_host_num_blocks", None)
        mamba_gids = getattr(kv_cache_config, "_l0xre_mamba_group_ids", None) or frozenset()
        n_mamba_vram = getattr(kv_cache_config, "_l0xre_mamba_vram_slots", None)
        if not host_gids or not n_host:
            return orig_max_conc(vllm_config, kv_cache_config)
        dev_per_req = 0
        host_per_req = 0
        mamba_per_req = 0
        for gid, grp in enumerate(kv_cache_config.kv_cache_groups):
            req_b = grp.max_allocated_blocks_per_request(vllm_config)
            if gid in host_gids:
                host_per_req += req_b
            elif gid in mamba_gids:
                mamba_per_req += req_b
            else:
                dev_per_req += req_b
        limits: list[float] = []
        if dev_per_req > 0:
            limits.append(kv_cache_config.num_blocks / dev_per_req)
        if host_per_req > 0:
            limits.append(int(n_host) / host_per_req)
        if mamba_per_req > 0 and n_mamba_vram:
            limits.append(int(n_mamba_vram) / mamba_per_req)
        return min(limits) if limits else orig_max_conc(vllm_config, kv_cache_config)

    utils_mod.get_max_concurrency_for_kv_cache_config = l0xre_get_max_concurrency

    # 3. Hook KVCacheCoordinator -> bind dedicated host & mamba BlockPools
    orig_coord_init = coord_mod.KVCacheCoordinator.__init__
    orig_coord_new_step = coord_mod.KVCacheCoordinator.new_step_starts
    orig_coord_get_num = coord_mod.KVCacheCoordinator.get_num_blocks_to_allocate

    def l0xre_coord_init(
        self: Any,
        kv_cache_config: Any,
        max_model_len: int,
        max_in_flight_tokens: int,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: Any = None,
        num_hash_lookahead_tokens: int = 0,
    ) -> None:
        orig_coord_init(
            self,
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size,
            scheduler_block_size,
            hash_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
        host_gids = getattr(kv_cache_config, "_l0xre_host_group_ids", None)
        n_host = getattr(kv_cache_config, "_l0xre_host_num_blocks", None)
        mamba_gids = getattr(kv_cache_config, "_l0xre_mamba_group_ids", None)
        n_mamba_logical = getattr(kv_cache_config, "_l0xre_mamba_logical_blocks", None)
        self._l0xre_host_group_ids: frozenset[int] = frozenset(host_gids or ())
        self._l0xre_mamba_group_ids: frozenset[int] = frozenset(mamba_gids or ())
        self._l0xre_host_pool: Any = None
        self._l0xre_mamba_pool: Any = None
        new_managers = list(self.single_type_managers)
        changed = False
        if host_gids and n_host:
            host_pool = BlockPool(
                num_gpu_blocks=int(n_host),
                enable_caching=enable_caching,
                hash_block_size=hash_block_size,
                enable_kv_cache_events=enable_kv_cache_events,
                metrics_collector=metrics_collector,
                num_hash_lookahead_tokens=num_hash_lookahead_tokens,
            )
            self._l0xre_host_pool = host_pool
            for gid in host_gids:
                kv_group = kv_cache_config.kv_cache_groups[gid]
                new_managers[gid] = create_single_type_manager(
                    kv_group,
                    max_in_flight_tokens=max_in_flight_tokens,
                    max_model_len=max_model_len,
                    block_pool=host_pool,
                    enable_caching=enable_caching,
                    kv_cache_group_id=gid,
                    dcp_world_size=dcp_world_size,
                    scheduler_block_size=self.scheduler_block_size,
                    needs_kv_cache_zeroing=kv_cache_config.needs_kv_cache_zeroing,
                    retention_interval=self.retention_interval,
                )
            changed = True
        if mamba_gids and n_mamba_logical:
            mamba_pool = BlockPool(
                num_gpu_blocks=int(n_mamba_logical),
                enable_caching=enable_caching,
                hash_block_size=hash_block_size,
                enable_kv_cache_events=enable_kv_cache_events,
                metrics_collector=metrics_collector,
                num_hash_lookahead_tokens=num_hash_lookahead_tokens,
            )
            mamba_pool._l0xre_new_block_ids = []
            _orig_mamba_get_new = mamba_pool.get_new_blocks

            def _l0xre_mamba_get_new_blocks(num_blocks: int) -> Any:
                blocks = _orig_mamba_get_new(num_blocks)
                mamba_pool._l0xre_new_block_ids.extend(b.block_id for b in blocks)
                return blocks

            mamba_pool.get_new_blocks = _l0xre_mamba_get_new_blocks  # type: ignore[method-assign]
            self._l0xre_mamba_pool = mamba_pool
            for gid in mamba_gids:
                kv_group = kv_cache_config.kv_cache_groups[gid]
                new_managers[gid] = create_single_type_manager(
                    kv_group,
                    max_in_flight_tokens=max_in_flight_tokens,
                    max_model_len=max_model_len,
                    block_pool=mamba_pool,
                    enable_caching=enable_caching,
                    kv_cache_group_id=gid,
                    dcp_world_size=dcp_world_size,
                    scheduler_block_size=self.scheduler_block_size,
                    needs_kv_cache_zeroing=kv_cache_config.needs_kv_cache_zeroing,
                    retention_interval=self.retention_interval,
                )
            changed = True
        if changed:
            self.single_type_managers = tuple(new_managers)

    def l0xre_coord_new_step(self: Any) -> None:
        orig_coord_new_step(self)
        host_pool = getattr(self, "_l0xre_host_pool", None)
        if host_pool is not None:
            host_pool.new_step_starts()
        mamba_pool = getattr(self, "_l0xre_mamba_pool", None)
        if mamba_pool is not None:
            mamba_pool.new_step_starts()

    def _sum_group_blocks(
        coord: Any,
        *,
        pool_kind: str,  # "dev" | "host" | "mamba"
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Any,
        num_encoder_tokens: int,
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
        num_prompt_tokens: int | None = None,
        reachable_boundaries: Any = (),
    ) -> int:
        host_gids = getattr(coord, "_l0xre_host_group_ids", frozenset())
        mamba_gids = getattr(coord, "_l0xre_mamba_group_ids", frozenset())
        total = 0
        for i, manager in enumerate(coord.single_type_managers):
            kind = "host" if i in host_gids else ("mamba" if i in mamba_gids else "dev")
            if kind != pool_kind:
                continue
            if isinstance(manager, CrossAttentionManager):
                total += manager.get_num_blocks_to_allocate(
                    request_id,
                    num_encoder_tokens,
                    [],
                    0,
                    0,
                    num_encoder_tokens,
                    apply_admission_cap=apply_admission_cap,
                )
            elif isinstance(manager, MambaManager):
                total += manager.get_num_blocks_to_allocate(
                    request_id,
                    num_tokens,
                    new_computed_blocks[i],
                    total_computed_tokens,
                    num_local_computed_tokens,
                    num_tokens_main_model,
                    apply_admission_cap=apply_admission_cap,
                    prefill_end=prefill_end,
                    num_prompt_tokens=num_prompt_tokens,
                    retention_interval=coord.retention_interval,
                )
            else:
                total += manager.get_num_blocks_to_allocate(
                    request_id,
                    num_tokens,
                    new_computed_blocks[i],
                    total_computed_tokens,
                    num_local_computed_tokens,
                    num_tokens_main_model,
                    apply_admission_cap=apply_admission_cap,
                    prefill_end=prefill_end,
                    **(
                        {"reachable_boundaries": reachable_boundaries}
                        if isinstance(manager, SparseSlidingWindowManager)
                        else {}
                    ),
                )
        return total

    def l0xre_coord_get_num_blocks_to_allocate(
        self: Any,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Any,
        num_encoder_tokens: int,
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
        num_prompt_tokens: int | None = None,
        reachable_boundaries: Any = (),
    ) -> int:
        if (
            getattr(self, "_l0xre_host_pool", None) is None
            and getattr(self, "_l0xre_mamba_pool", None) is None
        ):
            return orig_coord_get_num(
                self,
                request_id,
                num_tokens,
                new_computed_blocks,
                num_encoder_tokens,
                total_computed_tokens,
                num_local_computed_tokens,
                num_tokens_main_model,
                apply_admission_cap=apply_admission_cap,
                prefill_end=prefill_end,
                num_prompt_tokens=num_prompt_tokens,
                reachable_boundaries=reachable_boundaries,
            )
        return _sum_group_blocks(
            self,
            pool_kind="dev",
            request_id=request_id,
            num_tokens=num_tokens,
            new_computed_blocks=new_computed_blocks,
            num_encoder_tokens=num_encoder_tokens,
            total_computed_tokens=total_computed_tokens,
            num_local_computed_tokens=num_local_computed_tokens,
            num_tokens_main_model=num_tokens_main_model,
            apply_admission_cap=apply_admission_cap,
            prefill_end=prefill_end,
            num_prompt_tokens=num_prompt_tokens,
            reachable_boundaries=reachable_boundaries,
        )

    coord_mod.KVCacheCoordinator.__init__ = l0xre_coord_init
    coord_mod.KVCacheCoordinator.new_step_starts = l0xre_coord_new_step
    coord_mod.KVCacheCoordinator.get_num_blocks_to_allocate = (
        l0xre_coord_get_num_blocks_to_allocate
    )

    # 4. Hook KVCacheManager -> dual-pool admission, freeing, tagging & metrics
    mgr_cls = mgr_mod.KVCacheManager
    orig_usage_fget = mgr_cls.usage.fget
    orig_has_cached = mgr_cls.has_cached_block
    orig_extend_prefix = mgr_cls.extend_cached_prefix
    orig_allocate_slots = mgr_cls.allocate_slots
    orig_free_blocks = mgr_cls.free_blocks
    orig_take_new_ids = mgr_cls.take_new_block_ids
    orig_take_copies = mgr_cls.take_kv_cache_block_copies
    orig_take_events = mgr_cls.take_events

    def l0xre_mgr_usage(self: Any) -> float:
        u = orig_usage_fget(self)
        host_pool = getattr(self.coordinator, "_l0xre_host_pool", None)
        if host_pool is not None:
            u = max(u, host_pool.get_usage())
        mamba_pool = getattr(self.coordinator, "_l0xre_mamba_pool", None)
        if mamba_pool is not None:
            u = max(u, mamba_pool.get_usage())
        return u

    def l0xre_has_cached_block(self: Any, block_hash: Any, group_id: int) -> bool:
        if (
            getattr(self.coordinator, "_l0xre_host_pool", None) is None
            and getattr(self.coordinator, "_l0xre_mamba_pool", None) is None
        ):
            return orig_has_cached(self, block_hash, group_id)
        pool = self.coordinator.single_type_managers[group_id].block_pool
        return pool.get_cached_block(block_hash, [group_id]) is not None

    def l0xre_extend_cached_prefix(self: Any, request: Any, num_tokens: int) -> int:
        if (
            getattr(self.coordinator, "_l0xre_host_pool", None) is None
            and getattr(self.coordinator, "_l0xre_mamba_pool", None) is None
        ):
            return orig_extend_prefix(self, request, num_tokens)
        if not self.prefix_probe_group_ids or not self.prefix_cache_lookup_enabled(request):
            return num_tokens
        block_size = self.block_pool.hash_block_size
        block_hashes = request.block_hashes
        max_blocks = min(len(block_hashes), (request.num_tokens - 1) // block_size)
        num_blocks = num_tokens // block_size
        by_pool: dict[Any, list[int]] = {}
        for gid in self.prefix_probe_group_ids:
            p = self.coordinator.single_type_managers[gid].block_pool
            by_pool.setdefault(p, []).append(gid)
        while num_blocks < max_blocks and all(
            p.get_cached_block(block_hashes[num_blocks], gids)
            for p, gids in by_pool.items()
        ):
            num_blocks += 1
        return num_blocks * block_size

    def l0xre_allocate_slots(
        self: Any,
        request: Any,
        num_new_tokens: int,
        num_new_computed_tokens: int = 0,
        new_computed_blocks: Any = None,
        num_lookahead_tokens: int = 0,
        num_external_computed_tokens: int = 0,
        delay_cache_blocks: bool = False,
        num_encoder_tokens: int = 0,
        full_sequence_must_fit: bool = False,
        reserved_blocks: int = 0,
        has_scheduled_reqs: bool = True,
        skip_zeroing_group_ids: tuple[int, ...] = (),
    ) -> Any:
        host_pool = getattr(self.coordinator, "_l0xre_host_pool", None)
        mamba_pool = getattr(self.coordinator, "_l0xre_mamba_pool", None)
        if host_pool is not None or mamba_pool is not None:
            if new_computed_blocks is not None:
                ncb_list = new_computed_blocks.blocks
                if self.retained_hit_group_ids:
                    reused = num_new_computed_tokens + num_external_computed_tokens
                    groups_tmp = list(ncb_list)
                    for gid in self.retained_hit_group_ids:
                        m = self.coordinator.single_type_managers[gid]
                        groups_tmp[gid] = groups_tmp[gid][: cdiv(reused, m.block_size)]
                    ncb_list = tuple(groups_tmp)
            else:
                ncb_list = self.empty_kv_cache_blocks.blocks

            num_local_comp = request.num_computed_tokens + num_new_computed_tokens
            total_comp = min(
                num_local_comp + num_external_computed_tokens, self.max_model_len
            )
            prefill_end = max(request.num_prompt_tokens, request.num_tokens - 1)
            num_tokens_main = total_comp + num_new_tokens
            num_tokens_slot = min(
                num_tokens_main + num_lookahead_tokens, self.max_model_len
            )

            for pool_kind, extra_pool in (("host", host_pool), ("mamba", mamba_pool)):
                if extra_pool is None:
                    continue
                pool_wm = (
                    max(1, int(extra_pool.num_gpu_blocks * 0.01))
                    if has_scheduled_reqs
                    and request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
                    else 0
                )
                pool_free = extra_pool.get_num_free_blocks()
                if full_sequence_must_fit:
                    full_toks = min(request.num_tokens, self.max_model_len)
                    full_need = _sum_group_blocks(
                        self.coordinator,
                        pool_kind=pool_kind,
                        request_id=request.request_id,
                        num_tokens=full_toks,
                        new_computed_blocks=ncb_list,
                        num_encoder_tokens=num_encoder_tokens,
                        total_computed_tokens=total_comp,
                        num_local_computed_tokens=num_local_comp,
                        num_tokens_main_model=full_toks,
                        apply_admission_cap=True,
                        prefill_end=prefill_end,
                        num_prompt_tokens=request.num_prompt_tokens,
                    )
                    if full_need + pool_wm > pool_free:
                        return None
                step_need = _sum_group_blocks(
                    self.coordinator,
                    pool_kind=pool_kind,
                    request_id=request.request_id,
                    num_tokens=num_tokens_slot,
                    new_computed_blocks=ncb_list,
                    num_encoder_tokens=num_encoder_tokens,
                    total_computed_tokens=num_local_comp + num_external_computed_tokens,
                    num_local_computed_tokens=num_local_comp,
                    num_tokens_main_model=num_tokens_main,
                    prefill_end=prefill_end,
                    num_prompt_tokens=request.num_prompt_tokens,
                )
                if step_need + pool_wm > pool_free:
                    return None

        return orig_allocate_slots(
            self,
            request,
            num_new_tokens,
            num_new_computed_tokens=num_new_computed_tokens,
            new_computed_blocks=new_computed_blocks,
            num_lookahead_tokens=num_lookahead_tokens,
            num_external_computed_tokens=num_external_computed_tokens,
            delay_cache_blocks=delay_cache_blocks,
            num_encoder_tokens=num_encoder_tokens,
            full_sequence_must_fit=full_sequence_must_fit,
            reserved_blocks=reserved_blocks,
            has_scheduled_reqs=has_scheduled_reqs,
            skip_zeroing_group_ids=skip_zeroing_group_ids,
        )

    def l0xre_free_blocks(self: Any, blocks: Any) -> None:
        host_pool = getattr(self.coordinator, "_l0xre_host_pool", None)
        mamba_pool = getattr(self.coordinator, "_l0xre_mamba_pool", None)
        if host_pool is None and mamba_pool is None:
            orig_free_blocks(self, blocks)
            return
        host_pool_blocks = host_pool.blocks if host_pool is not None else ()
        mamba_pool_blocks = mamba_pool.blocks if mamba_pool is not None else ()
        n_hb = len(host_pool_blocks)
        n_mb = len(mamba_pool_blocks)
        host_list = []
        mamba_list = []
        dev_list = []
        for blk in blocks:
            bid = blk.block_id
            if 0 <= bid < n_hb and host_pool_blocks[bid] is blk:
                host_list.append(blk)
            elif 0 <= bid < n_mb and mamba_pool_blocks[bid] is blk:
                mamba_list.append(blk)
            else:
                dev_list.append(blk)
        if host_list and host_pool is not None:
            host_pool.free_blocks(host_list)
        if mamba_list and mamba_pool is not None:
            mamba_pool.free_blocks(mamba_list)
        if dev_list:
            self.block_pool.free_blocks(dev_list)

    def l0xre_take_new_block_ids(self: Any) -> list[int]:
        host_gids = getattr(self.coordinator, "_l0xre_host_group_ids", frozenset())
        mamba_gids = getattr(self.coordinator, "_l0xre_mamba_group_ids", frozenset())
        has_h = bool(host_gids and getattr(self.coordinator, "_l0xre_host_pool", None) is not None)
        has_m = bool(mamba_gids and getattr(self.coordinator, "_l0xre_mamba_pool", None) is not None)
        if not has_h and not has_m:
            return orig_take_new_ids(self)
        ids: list[int] = []
        for gid, mgr in enumerate(self.coordinator.single_type_managers):
            new_ids = mgr.take_new_block_ids()
            if has_h and gid in host_gids:
                ids.extend(_tag_host_block_id(b) for b in new_ids)
            elif has_m and gid in mamba_gids:
                ids.extend(_tag_mamba_block_id(b) for b in new_ids)
            else:
                ids.extend(new_ids)
        if has_m:
            mamba_pool = getattr(self.coordinator, "_l0xre_mamba_pool", None)
            fresh_m = getattr(mamba_pool, "_l0xre_new_block_ids", None)
            if fresh_m:
                ids.extend(_tag_mamba_block_id(b) for b in fresh_m)
                fresh_m.clear()
        return ids

    def l0xre_take_kv_cache_block_copies(self: Any) -> tuple[list[Any], list[Any]]:
        host_gids = getattr(self.coordinator, "_l0xre_host_group_ids", frozenset())
        mamba_gids = getattr(self.coordinator, "_l0xre_mamba_group_ids", frozenset())
        has_h = bool(host_gids and getattr(self.coordinator, "_l0xre_host_pool", None) is not None)
        has_m = bool(mamba_gids and getattr(self.coordinator, "_l0xre_mamba_pool", None) is not None)
        if not has_h and not has_m:
            return orig_take_copies(self)
        from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy

        copies: list[Any] = []
        retained_blocks: list[Any] = []
        for gid, mgr in enumerate(self.coordinator.single_type_managers):
            pending = mgr.take_pending_cow_copies()
            is_h = has_h and gid in host_gids
            is_m = has_m and gid in mamba_gids
            for src_blk, dst_blk in pending:
                if is_h:
                    s_id = _tag_host_block_id(src_blk.block_id)
                    d_id = _tag_host_block_id(dst_blk.block_id)
                elif is_m:
                    s_id = _tag_mamba_block_id(src_blk.block_id)
                    d_id = _tag_mamba_block_id(dst_blk.block_id)
                else:
                    s_id = src_blk.block_id
                    d_id = dst_blk.block_id
                copies.append(KVCacheBlockCopy(src_block_id=s_id, dst_block_id=d_id))
                retained_blocks.append(src_blk)
                retained_blocks.append(dst_blk)
        return copies, retained_blocks

    def l0xre_take_events(self: Any) -> list[Any]:
        events = orig_take_events(self)
        host_pool = getattr(self.coordinator, "_l0xre_host_pool", None)
        if host_pool is not None:
            events = list(events) + list(host_pool.take_events())
        mamba_pool = getattr(self.coordinator, "_l0xre_mamba_pool", None)
        if mamba_pool is not None:
            events = list(events) + list(mamba_pool.take_events())
        return events

    mgr_cls.usage = property(l0xre_mgr_usage)
    mgr_cls.has_cached_block = l0xre_has_cached_block
    mgr_cls.extend_cached_prefix = l0xre_extend_cached_prefix
    mgr_cls.allocate_slots = l0xre_allocate_slots
    mgr_cls.free_blocks = l0xre_free_blocks
    mgr_cls.take_new_block_ids = l0xre_take_new_block_ids
    mgr_cls.take_kv_cache_block_copies = l0xre_take_kv_cache_block_copies
    mgr_cls.take_events = l0xre_take_events


def _unpickle_l0xre_backend() -> Any:
    """Restore AttentionBackendEnum.L0XRE_HOST_SPARSE in spawned worker processes
    before vLLM's own load_general_plugins() runs."""
    register()
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    return AttentionBackendEnum[BACKEND_NAME]


def register() -> None:
    """Entry point invoked by vLLM via `vllm.general_plugins` in all processes."""
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    check_vllm_compatibility(strict=False)
    if BACKEND_NAME not in AttentionBackendEnum._member_map_:
        member = AttentionBackendEnum.register(BACKEND_NAME, BACKEND_PATH)
        # Ensure multiprocessing 'spawn' workers auto-register the plugin when unpickling
        # VllmConfig / AttentionConfig before load_general_plugins() runs.
        member.__reduce_ex__ = lambda _proto: (_unpickle_l0xre_backend, ())  # type: ignore[method-assign]
        logger.info("Registered L0xRE host-backed sparse attention backend: %s", BACKEND_NAME)

    _install_worker_hooks()
    install_qwen4_qsa_hooks()
