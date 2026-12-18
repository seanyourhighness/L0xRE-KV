# Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
"""Environment and programmatic configuration for the L0xRE vLLM V1 plugin."""

from __future__ import annotations

import os
from dataclasses import dataclass

import psutil


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return int(raw)


def _env_opt_int(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return None
    return int(raw)


def _env_opt_float(name: str) -> float | None:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return None
    return float(raw)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class L0xREvLLMConfig:
    """Configuration knobs for L0XRE_HOST_SPARSE backend."""

    kv_format: str = "fp8"                # bf16 | fp8 | q4_0 | nvfp4 | nvfp4_scaled
    host_gib: float | None = None         # explicit host RAM KV pool budget (GiB)
    host_headroom_gib: float = 4.0        # minimum free host RAM to preserve (GiB)
    hot_mib: int | None = None            # total VRAM hot-cache budget across all layers (MiB)
    pin_blocks: int = 128                 # leading physical blocks pinned in VRAM per layer
    hot_ways: int = 4                     # set associativity (1, 2, or 4)
    promote_max_queue: int = 4096         # max deferred promotions per layer per step
    sink_pages: int = 4                   # always-attended leading pages (64 tok @ bs=16)
    window_pages: int = 32                # always-attended local window pages (512 tok @ bs=16)
    top_k_pages: int = 128                # top-K sparse middle pages per KV head (2048 tok @ bs=16)
    dense_threshold_pages: int = 164      # attend densely when seq pages <= threshold
    force_dense: bool = False             # disable sparse approximation (keeps host RAM + hot cache)
    split_k: int = 0                      # 0 = auto, 1..64 explicit
    enable_thp: bool = True               # mmap + MADV_HUGEPAGE + cudaHostRegister
    enable_stats: bool = True             # zero-copy hit/miss/promotion counters
    bf16_layers: tuple[int, ...] = (0,)   # sensitive layer indices kept in BF16 for non-QSA quantized KV
    decoupled_pool: bool = True           # decouple L0xRE host-backed group from VRAM-only hybrid groups
    host_group_vram_frac: float = 0.50    # max fraction of usable KV VRAM for decoupled host-group metadata (e.g. QSAIndexer)
    dev_blocks: int = 0                   # 0 = auto, or explicit minimum target for decoupled non-Mamba dev pool
    cold_prefill_fa: bool = True          # use FlashAttention varlen on pure-cold prefill batches
    prefill_admit_policy: str = "protect_decode"  # protect_decode | always | bypass
    prefill_thresh_tokens: int = 128      # bulk-prefill query threshold for admission & promotion throttling
    prefill_writeback_dma: bool = False   # opt-in eager bulk-prefill write-back coalesced host flush
    mamba_host_offload: bool = False      # host-offload cold Mamba/GDN prefix checkpoints
    mamba_host_gib: float = 6.0           # pinned host RAM budget for cold Mamba checkpoints (GiB)
    mamba_vram_slots: int = 0             # explicit VRAM active Mamba slots (0 = auto-size)

    @classmethod
    def from_env(cls) -> "L0xREvLLMConfig":
        fmt = os.environ.get("L0XRE_KV_FORMAT", "fp8").strip().lower()
        if fmt == "bfloat16":
            fmt = "bf16"
        elif fmt == "fp8_e4m3":
            fmt = "fp8"
        elif fmt == "int4":
            fmt = "q4_0"
        elif fmt == "fp4":
            fmt = "nvfp4"
        elif fmt == "fp4_scaled":
            fmt = "nvfp4_scaled"
        if fmt not in ("bf16", "fp8", "q4_0", "nvfp4", "nvfp4_scaled"):
            raise ValueError(
                f"Unsupported L0XRE_KV_FORMAT={fmt!r}; expected bf16, fp8, q4_0, nvfp4, or nvfp4_scaled"
            )

        sink = _env_int("L0XRE_KV_SINK_PAGES", 4)
        win = _env_int("L0XRE_KV_WINDOW_PAGES", 32)
        topk = _env_int("L0XRE_KV_TOPK_PAGES", 128)
        default_dense_thresh = sink + win + topk

        raw_bf16 = os.environ.get("L0XRE_KV_BF16_LAYERS", "0").strip()
        if raw_bf16 == "" or raw_bf16.lower() in ("none", "off"):
            bf16_layers: tuple[int, ...] = ()
        else:
            bf16_layers = tuple(int(x.strip()) for x in raw_bf16.split(",") if x.strip())

        admit_policy = os.environ.get(
            "L0XRE_KV_PREFILL_ADMIT_POLICY", "protect_decode"
        ).strip().lower()
        if admit_policy not in ("protect_decode", "always", "bypass"):
            raise ValueError(
                f"Unsupported L0XRE_KV_PREFILL_ADMIT_POLICY={admit_policy!r}; "
                "expected protect_decode, always, or bypass"
            )

        raw_vram_frac = os.environ.get("L0XRE_KV_HOST_GROUP_VRAM_FRAC", "0.50").strip()
        try:
            host_group_vram_frac = float(raw_vram_frac) if raw_vram_frac else 0.50
        except ValueError:
            host_group_vram_frac = 0.50
        host_group_vram_frac = min(0.95, max(0.05, host_group_vram_frac))

        return cls(
            kv_format=fmt,
            host_gib=_env_opt_float("L0XRE_KV_HOST_GIB"),
            host_headroom_gib=float(os.environ.get("L0XRE_KV_HOST_HEADROOM_GIB", "4.0")),
            hot_mib=_env_opt_int("L0XRE_KV_HOT_MIB"),
            pin_blocks=_env_int("L0XRE_KV_PIN_BLOCKS", 128),
            hot_ways=_env_int("L0XRE_KV_HOT_WAYS", 4),
            promote_max_queue=_env_int("L0XRE_KV_PROMOTE_MAX_Q", 4096),
            sink_pages=sink,
            window_pages=win,
            top_k_pages=topk,
            dense_threshold_pages=_env_int("L0XRE_KV_DENSE_THRESHOLD_PAGES", default_dense_thresh),
            force_dense=_env_bool("L0XRE_KV_FORCE_DENSE", False),
            split_k=_env_int("L0XRE_KV_SPLIT_K", 0),
            enable_thp=_env_bool("L0XRE_KV_THP", True),
            enable_stats=_env_bool("L0XRE_KV_STATS", True),
            bf16_layers=bf16_layers,
            decoupled_pool=_env_bool("L0XRE_KV_DECOUPLED_POOL", True),
            host_group_vram_frac=host_group_vram_frac,
            dev_blocks=max(0, _env_int("L0XRE_KV_DEV_BLOCKS", 0)),
            cold_prefill_fa=_env_bool("L0XRE_KV_COLD_PREFILL_FA", True),
            prefill_admit_policy=admit_policy,
            prefill_thresh_tokens=max(1, _env_int("L0XRE_KV_PREFILL_THRESH_TOKENS", 128)),
            prefill_writeback_dma=_env_bool("L0XRE_KV_PREFILL_WRITEBACK_DMA", False),
            mamba_host_offload=_env_bool("L0XRE_MAMBA_HOST_OFFLOAD", False),
            mamba_host_gib=float(os.environ.get("L0XRE_MAMBA_HOST_GIB", "6.0")),
            mamba_vram_slots=max(0, _env_int("L0XRE_MAMBA_VRAM_SLOTS", 0)),
        )

    def resolve_prefill_admit_mode(
        self, num_tokens: int, *, in_cudagraph: bool = False, block_size: int = 64
    ) -> int:
        """Return C ABI l0xre_admit_mode_t (0=always, 1=protect_decode, 2=bypass, |0x100 writeback)."""
        if num_tokens < self.prefill_thresh_tokens:
            return 0
        if self.prefill_admit_policy == "bypass":
            mode = 2
        elif self.prefill_admit_policy == "always":
            mode = 0
        else:
            mode = 1
        # Only use full-page writeback DMA when the prefill batch is large enough to
        # amortize flushing entire physical pages (avoids 20x PCIe write amplification on bs=4096).
        if (
            self.prefill_writeback_dma
            and not in_cudagraph
            and mode != 2
            and num_tokens >= max(self.prefill_thresh_tokens, block_size // 2)
        ):
            mode |= 0x100
        return mode

    def should_enable_promotion(
        self, num_queries: int, max_seq_len: int, hot_token_capacity: int
    ) -> bool:
        """Throttle deferred hot-cache promotions on bulk prefills exceeding hot capacity."""
        if num_queries < self.prefill_thresh_tokens or self.prefill_admit_policy == "always":
            return True
        if self.prefill_admit_policy == "bypass":
            return False
        if hot_token_capacity <= 0:
            return False
        return max_seq_len <= hot_token_capacity

    @property
    def max_selected_pages(self) -> int:
        return max(self.dense_threshold_pages, self.sink_pages + self.window_pages + self.top_k_pages)

    def resolve_host_budget_bytes(self) -> int:
        """Compute safe host RAM budget in bytes for all L0xRE host-mapped KV pools."""
        avail = int(psutil.virtual_memory().available)
        headroom = int(self.host_headroom_gib * (1 << 30))
        safe_max = max(0, avail - headroom)
        if self.host_gib is not None:
            requested = int(self.host_gib * (1 << 30))
            if requested > safe_max:
                raise RuntimeError(
                    f"[l0xre_vllm] Requested L0XRE_KV_HOST_GIB={self.host_gib:.2f} GiB exceeds "
                    f"available host RAM minus {self.host_headroom_gib:.2f} GiB headroom "
                    f"({safe_max / (1 << 30):.2f} GiB safe)."
                )
            return requested
        # Default plug-and-play policy: up to 50% of safe available host RAM (capped at 64 GiB)
        return min(int(safe_max * 0.50), 64 << 30)
