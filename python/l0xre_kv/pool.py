# Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from l0xre_kv import _C

ALLOC_MODE_NAMES = {
    0: "thp_single",
    1: "thp_chunked",
    2: "cuda_host_alloc",
}


@dataclass(frozen=True)
class L0xREPoolConfig:
    device_id: int
    num_blocks: int
    block_size: int
    num_kv_heads: int
    head_dim: int
    kv_format: str = "fp8"
    hot_blocks: int = 0
    pin_blocks: int = 0
    hot_ways: int = 4
    promote_max_queue: int = 4096
    host_headroom_bytes: int = 2 << 30
    enable_thp: bool = True
    enable_landmarks: bool = True
    enable_stats: bool = True


def kv_page_bytes(kv_format: str, block_size: int, num_kv_heads: int, head_dim: int) -> int:
    return int(_C.kv_page_bytes(kv_format, block_size, num_kv_heads, head_dim))


def expand_query_metadata(
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    num_reqs: int,
    num_queries: int,
    query_seq_idx: torch.Tensor,
    query_positions: torch.Tensor,
) -> None:
    _C.expand_query_metadata(
        query_start_loc, seq_lens, num_reqs, num_queries, query_seq_idx, query_positions
    )


@dataclass(frozen=True)
class L0xRERouteLeaseConfig:
    max_seqs: int
    max_q_heads: int
    max_top_k_pages: int
    slack_pages: int = 32
    max_new_pages: int = 16


class L0xRERouteLease:
    """Owns device-resident certified sparse-route lease state (Rebase / Lease)."""

    def __init__(self, pool: L0xRELayerPool, cfg: L0xRERouteLeaseConfig) -> None:
        self._pool = pool
        self.cfg = cfg
        self._handle: int = int(
            _C.route_lease_create(
                pool.handle,
                cfg.max_seqs,
                cfg.max_q_heads,
                cfg.max_top_k_pages,
                cfg.slack_pages,
                cfg.max_new_pages,
            )
        )

    @property
    def handle(self) -> int:
        if self._handle == 0:
            raise RuntimeError("L0xRERouteLease has been destroyed")
        return self._handle

    def invalidate(self, seq_ids: torch.Tensor | None = None) -> None:
        _C.route_lease_invalidate(self.handle, seq_ids)

    def stats(self) -> dict[str, int]:
        return _C.route_lease_stats(self.handle)

    def reset_stats(self) -> None:
        _C.route_lease_reset_stats(self.handle)

    def close(self) -> None:
        if self._handle != 0:
            _C.route_lease_destroy(self._handle)
            self._handle = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class L0xRELayerPool:
    """Owns one layer's host-mapped KV pool, 4-way VRAM hot cache, and page landmarks."""

    def __init__(self, cfg: L0xREPoolConfig) -> None:
        self.cfg = cfg
        self._handle: int = int(
            _C.create_layer_pool(
                cfg.device_id,
                cfg.num_blocks,
                cfg.block_size,
                cfg.num_kv_heads,
                cfg.head_dim,
                cfg.kv_format,
                cfg.hot_blocks,
                cfg.pin_blocks,
                cfg.hot_ways,
                cfg.promote_max_queue,
                cfg.host_headroom_bytes,
                cfg.enable_thp,
                cfg.enable_landmarks,
                cfg.enable_stats,
            )
        )

    @property
    def handle(self) -> int:
        if self._handle == 0:
            raise RuntimeError("L0xRELayerPool has been destroyed")
        return self._handle

    def info(self) -> dict[str, Any]:
        d = _C.pool_info(self.handle)
        d["alloc_mode_name"] = ALLOC_MODE_NAMES.get(d["alloc_mode"], str(d["alloc_mode"]))
        return d

    def stats(self) -> dict[str, int]:
        return _C.get_stats(self.handle)

    def reset_stats(self) -> None:
        _C.reset_stats(self.handle)

    def invalidate_blocks(self, block_ids: torch.Tensor) -> None:
        _C.invalidate_blocks(self.handle, block_ids)

    def copy_blocks(
        self, src_block_ids: torch.Tensor, dst_block_ids: torch.Tensor
    ) -> None:
        _C.copy_blocks(self.handle, src_block_ids, dst_block_ids)

    def kv_write_and_index(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        slot_mapping: torch.Tensor,
        *,
        admit_mode: int = 0,
    ) -> None:
        _C.kv_write_and_index(self.handle, key, value, slot_mapping, int(admit_mode))

    def select_pages_universal(
        self,
        query: torch.Tensor,
        block_tables: torch.Tensor,
        query_seq_idx: torch.Tensor,
        query_positions: torch.Tensor,
        *,
        sink_pages: int,
        window_pages: int,
        top_k_pages: int,
        dense_threshold_pages: int,
        selected_logical_pages: torch.Tensor,
        selected_counts: torch.Tensor,
    ) -> None:
        _C.select_pages_universal(
            self.handle,
            query,
            block_tables,
            query_seq_idx,
            query_positions,
            sink_pages,
            window_pages,
            top_k_pages,
            dense_threshold_pages,
            selected_logical_pages,
            selected_counts,
        )

    def create_route_lease(self, cfg: L0xRERouteLeaseConfig) -> L0xRERouteLease:
        return L0xRERouteLease(self, cfg)

    def select_pages_leased(
        self,
        lease: L0xRERouteLease,
        query: torch.Tensor,
        block_tables: torch.Tensor,
        query_seq_idx: torch.Tensor,
        query_positions: torch.Tensor,
        *,
        sink_pages: int,
        window_pages: int,
        top_k_pages: int,
        dense_threshold_pages: int,
        selected_logical_pages: torch.Tensor,
        selected_counts: torch.Tensor,
    ) -> None:
        _C.select_pages_leased(
            self.handle,
            lease.handle,
            query,
            block_tables,
            query_seq_idx,
            query_positions,
            sink_pages,
            window_pages,
            top_k_pages,
            dense_threshold_pages,
            selected_logical_pages,
            selected_counts,
        )

    def paged_sparse_attention(
        self,
        query: torch.Tensor,
        block_tables: torch.Tensor,
        query_seq_idx: torch.Tensor,
        query_positions: torch.Tensor,
        *,
        selected_logical_pages: torch.Tensor | None,
        selected_counts: torch.Tensor | None,
        softmax_scale: float,
        output: torch.Tensor,
        split_k: int = 0,
        enable_promotion: bool = True,
        max_query_len: int = 0,
    ) -> None:
        _C.paged_sparse_attention(
            self.handle,
            query,
            block_tables,
            query_seq_idx,
            query_positions,
            selected_logical_pages,
            selected_counts,
            softmax_scale,
            split_k,
            enable_promotion,
            output,
            max_query_len=int(max_query_len),
        )

    def paged_token_sparse_attention(
        self,
        query: torch.Tensor,
        selected_tokens: torch.Tensor,
        *,
        valid_counts: torch.Tensor | None,
        block_tables: torch.Tensor,
        token_to_req: torch.Tensor,
        output_gate: torch.Tensor | None = None,
        softmax_scale: float,
        output: torch.Tensor,
        split_k: int = 0,
        enable_promotion: bool = True,
        compress_ratio: int = 1,
        spec_tile_q: int = 0,
    ) -> None:
        _C.paged_token_sparse_attention(
            self.handle,
            query,
            selected_tokens,
            valid_counts,
            block_tables,
            token_to_req,
            output_gate,
            softmax_scale,
            split_k,
            enable_promotion,
            compress_ratio,
            output,
            spec_tile_q,
        )

    def close(self) -> None:
        if self._handle != 0:
            _C.destroy_layer_pool(self._handle)
            self._handle = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
