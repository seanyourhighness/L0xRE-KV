# Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
"""Host-offloaded cold Mamba/GDN prefix checkpoint manager.

Maps a large logical Mamba BlockPool (`[0, num_logical_blocks)`) onto a compact
VRAM active-slot cache (`[0, num_vram_slots)`) backed by THP-pinned host RAM
(`l0xre_mamba_pool_t`). Active running states stay 100% resident in GDDR7 VRAM
(zero decode overhead, full CUDA-graph compatibility); cold/inactive prefix
checkpoints evict lazily to pinned host RAM and promote back on prefix hit via
batched GPU DMA kernels.
"""

from __future__ import annotations

from collections import OrderedDict
import logging
from typing import Any, Sequence

import torch

logger = logging.getLogger("vllm.l0xre_kv.mamba")


class MambaSlotManager:
    """CPU-side O(1) LRU virtualizer + batched GPU DMA driver for Mamba slabs."""

    def __init__(
        self,
        *,
        pool_handle: int,
        num_logical_blocks: int,
        num_vram_slots: int,
        block_bytes: int,
        mamba_group_ids: frozenset[int],
        mamba_block_size: int = 1024,
        device: torch.device | None = None,
        vram_storage_ptr: int = 0,
    ) -> None:
        if num_vram_slots < 2:
            raise ValueError(f"num_vram_slots must be >= 2, got {num_vram_slots}")
        if num_logical_blocks < num_vram_slots:
            raise ValueError(
                f"num_logical_blocks ({num_logical_blocks}) < num_vram_slots ({num_vram_slots})"
            )
        self._handle = int(pool_handle)
        self.num_logical_blocks = int(num_logical_blocks)
        self.num_vram_slots = int(num_vram_slots)
        self.block_bytes = int(block_bytes)
        self.mamba_group_ids = frozenset(int(g) for g in mamba_group_ids)
        self.mamba_block_size = max(1, int(mamba_block_size))
        self.device = device or torch.device("cuda", torch.cuda.current_device())
        self.vram_storage_ptr = int(vram_storage_ptr)

        # Slot 0 is permanently reserved for NULL_BLOCK_ID (logical 0 <-> VRAM 0).
        self._logical_to_slot: dict[int, int] = {0: 0}
        self._slot_to_logical: list[int] = [-1] * self.num_vram_slots
        self._slot_to_logical[0] = 0
        self._slot_dirty: bytearray = bytearray(self.num_vram_slots)
        self._host_valid: bytearray = bytearray(self.num_logical_blocks)

        # Free VRAM slots [1 .. num_vram_slots - 1]
        self._free_slots: list[int] = list(range(self.num_vram_slots - 1, 0, -1))
        # Unpinned resident VRAM slots in LRU order (oldest first)
        self._lru_unpinned: OrderedDict[int, None] = OrderedDict()

        # Active request pinning & logical block-table shadow
        self._block_pin_count: dict[int, int] = {}
        self._req_pinned: dict[int, set[int]] = {}
        self._req_cols: dict[int, dict[int, list[int]]] = {}

        # Queued GPU DMA transfers for current step (evicts always execute before loads)
        self._pending_evict_slots: list[int] = []
        self._pending_evict_blocks: list[int] = []
        self._pending_evict_logical_set: set[int] = set()
        self._pending_load_blocks: list[int] = []
        self._pending_load_slots: list[int] = []

        # Cumulative runtime metrics
        self.stats_hits: int = 0
        self.stats_evictions: int = 0
        self.stats_loads: int = 0
        self.stats_fresh_allocs: int = 0
        self.stats_cow_copies: int = 0
        self.stats_cow_h2d: int = 0
        self.stats_cow_v2h: int = 0
        self.stats_cow_v2v: int = 0
        self.stats_cow_h2h: int = 0
        self._last_invalidated_step_id: int = -1

    def close(self) -> None:
        if self._handle != 0:
            from l0xre_kv import _C

            _C.mamba_pool_destroy(self._handle)
            self._handle = 0

    def _pin_logical(self, req_index: int, logical_id: int) -> int:
        """Ensure logical_id is resident in a pinned VRAM slot and return slot ID."""
        if logical_id <= 0:
            return 0
        if logical_id >= self.num_logical_blocks:
            raise IndexError(
                f"Logical Mamba block {logical_id} >= num_logical_blocks {self.num_logical_blocks}"
            )

        # If this logical block was queued for D2H eviction earlier in the SAME step,
        # flush pending transfers first so host storage holds its up-to-date bytes.
        if logical_id in self._pending_evict_logical_set:
            self.flush_transfers()

        slot = self._logical_to_slot.get(logical_id)
        if slot is not None:
            self.stats_hits += 1
            self._lru_unpinned.pop(slot, None)
            self._slot_dirty[slot] = 1
        else:
            slot = self._acquire_slot()
            self._logical_to_slot[logical_id] = slot
            self._slot_to_logical[slot] = logical_id
            self._slot_dirty[slot] = 1
            if self._host_valid[logical_id]:
                self._pending_load_blocks.append(logical_id)
                self._pending_load_slots.append(slot)
                self.stats_loads += 1
            else:
                self.stats_fresh_allocs += 1

        if req_index >= 0:
            req_set = self._req_pinned.get(req_index)
            if req_set is None:
                req_set = set()
                self._req_pinned[req_index] = req_set
            if logical_id not in req_set:
                req_set.add(logical_id)
                self._block_pin_count[logical_id] = self._block_pin_count.get(logical_id, 0) + 1
        elif logical_id not in self._block_pin_count and slot != 0:
            # Never leak a pin under a negative/unknown req_index; keep slot MRU instead.
            self._lru_unpinned.pop(slot, None)
            self._lru_unpinned[slot] = None
        return slot

    def invalidate_fresh_blocks(self, logical_ids: Sequence[int]) -> None:
        """Mark freshly allocated/recycled logical blocks as clean so stale host bytes
        are never spuriously loaded H2D or evicted D2H."""
        for raw_b in logical_ids:
            lb = int(raw_b)
            if lb <= 0 or lb >= self.num_logical_blocks:
                continue
            self._host_valid[lb] = 0
            slot = self._logical_to_slot.get(lb)
            if slot is not None and slot != 0 and lb not in self._block_pin_count:
                self._slot_dirty[slot] = 0

    def _unpin_logical_for_req(self, req_index: int, logical_id: int) -> None:
        if logical_id <= 0:
            return
        req_set = self._req_pinned.get(req_index)
        if not req_set or logical_id not in req_set:
            return
        req_set.discard(logical_id)
        cnt = self._block_pin_count.get(logical_id, 0) - 1
        if cnt <= 0:
            self._block_pin_count.pop(logical_id, None)
            slot = self._logical_to_slot.get(logical_id)
            if slot is not None and slot != 0:
                self._lru_unpinned.pop(slot, None)
                self._lru_unpinned[slot] = None
        else:
            self._block_pin_count[logical_id] = cnt

    def _acquire_slot(self) -> int:
        if self._free_slots:
            return self._free_slots.pop()
        if not self._lru_unpinned:
            # Reclaim any stale historical columns before failing
            self._reclaim_stale_historical_pins()
        if not self._lru_unpinned:
            raise RuntimeError(
                f"[l0xre_vllm.mamba] All {self.num_vram_slots - 1} VRAM Mamba slots are pinned "
                f"({len(self._req_pinned)} active reqs, {len(self._block_pin_count)} pinned blocks). "
                "Increase L0XRE_MAMBA_VRAM_SLOTS or reduce --max-num-seqs."
            )
        victim_slot, _ = self._lru_unpinned.popitem(last=False)
        old_logical = self._slot_to_logical[victim_slot]
        if old_logical > 0:
            self._logical_to_slot.pop(old_logical, None)
            if self._slot_dirty[victim_slot]:
                self._pending_evict_slots.append(victim_slot)
                self._pending_evict_blocks.append(old_logical)
                self._pending_evict_logical_set.add(old_logical)
                self._host_valid[old_logical] = 1
                self.stats_evictions += 1
        self._slot_to_logical[victim_slot] = -1
        self._slot_dirty[victim_slot] = 0
        return victim_slot

    def _reclaim_stale_historical_pins(self) -> None:
        """Emergency sweep: keep only the trailing 4 columns pinned per running request."""
        for req_index, cols_by_gid in self._req_cols.items():
            keep: set[int] = set()
            for cols in cols_by_gid.values():
                for b in cols[-4:]:
                    if b > 0:
                        keep.add(b)
            req_set = self._req_pinned.get(req_index)
            if not req_set:
                continue
            to_drop = [b for b in req_set if b not in keep]
            for b in to_drop:
                self._unpin_logical_for_req(req_index, b)

    def translate_and_pin_append(
        self,
        req_index: int,
        group_id: int,
        start_col: int,
        logical_block_ids: Sequence[int],
        *,
        overwrite: bool,
        active_col_floor: int | None = None,
    ) -> list[int]:
        """Translate logical Mamba block IDs to pinned VRAM slot IDs for BlockTables."""
        cols_by_gid = self._req_cols.setdefault(req_index, {})
        if overwrite:
            old_cols = cols_by_gid.get(group_id)
            if old_cols:
                new_set = {int(b) for b in logical_block_ids if int(b) > 0}
                for ob in old_cols:
                    if ob > 0 and ob not in new_set:
                        self._unpin_logical_for_req(req_index, ob)
            cols: list[int] = []
            cols_by_gid[group_id] = cols
        else:
            cols = cols_by_gid.setdefault(group_id, [])

        # Extend/write shadow logical columns
        end_col = start_col + len(logical_block_ids)
        if len(cols) < end_col:
            cols.extend([0] * (end_col - len(cols)))

        # Unpin strictly historical columns behind active_col_floor (already frozen checkpoints)
        if active_col_floor is not None and active_col_floor > 0:
            limit = min(active_col_floor, start_col)
            if limit > 0:
                keep_recent = {int(b) for b in cols[limit:] if int(b) > 0}
                keep_recent.update(int(b) for b in logical_block_ids if int(b) > 0)
                for c in range(limit):
                    old_b = cols[c]
                    if old_b > 0 and old_b not in keep_recent:
                        self._unpin_logical_for_req(req_index, old_b)
                        cols[c] = 0

        translated: list[int] = []
        for i, raw_b in enumerate(logical_block_ids):
            lb = int(raw_b)
            cols[start_col + i] = lb
            if lb <= 0:
                translated.append(0)
            else:
                translated.append(self._pin_logical(req_index, lb))
        return translated

    def translate_prefill_checkpoint(self, req_index: int, logical_block_id: int) -> int:
        """Pin and translate an internal prefill checkpoint block for `req_index`."""
        lb = int(logical_block_id)
        if lb <= 0:
            return 0
        return self._pin_logical(req_index, lb)

    def release_request(self, req_index: int) -> None:
        """Unpin all Mamba blocks held by a finished/preempted request (stays hot in LRU)."""
        self._req_cols.pop(req_index, None)
        req_set = self._req_pinned.pop(req_index, None)
        if not req_set:
            return
        for lb in req_set:
            cnt = self._block_pin_count.get(lb, 0) - 1
            if cnt <= 0:
                self._block_pin_count.pop(lb, None)
                slot = self._logical_to_slot.get(lb)
                if slot is not None and slot != 0:
                    self._lru_unpinned.pop(slot, None)
                    self._lru_unpinned[slot] = None
            else:
                self._block_pin_count[lb] = cnt

    def flush_transfers(self) -> None:
        """Execute queued D2H evictions then H2D loads on the current CUDA stream."""
        if not self._pending_evict_slots and not self._pending_load_blocks:
            return
        if self._handle == 0:
            self._pending_evict_slots.clear()
            self._pending_evict_blocks.clear()
            self._pending_evict_logical_set.clear()
            self._pending_load_blocks.clear()
            self._pending_load_slots.clear()
            return
        from l0xre_kv import _C

        if self._pending_evict_slots:
            n_ev = len(self._pending_evict_slots)
            ev_slots = torch.tensor(
                self._pending_evict_slots, dtype=torch.int32, device=self.device
            )
            ev_blocks = torch.tensor(
                self._pending_evict_blocks, dtype=torch.int32, device=self.device
            )
            _C.mamba_pool_evict_d2h(self._handle, ev_slots, ev_blocks)
            self._pending_evict_slots.clear()
            self._pending_evict_blocks.clear()
            self._pending_evict_logical_set.clear()
            if self.stats_evictions <= n_ev or (self.stats_evictions % 64) < n_ev:
                logger.info(
                    "[l0xre_vllm.mamba] Evicted %d cold blocks D2H (total_evicts=%d, direct_h2d=%d, cow_h2d=%d, hits=%d, pinned=%d, resident=%d/%d)",
                    n_ev,
                    self.stats_evictions,
                    self.stats_loads,
                    self.stats_cow_h2d,
                    self.stats_hits,
                    len(self._block_pin_count),
                    len(self._logical_to_slot) - 1,
                    self.num_vram_slots - 1,
                )

        if self._pending_load_blocks:
            n_ld = len(self._pending_load_blocks)
            ld_blocks = torch.tensor(
                self._pending_load_blocks, dtype=torch.int32, device=self.device
            )
            ld_slots = torch.tensor(
                self._pending_load_slots, dtype=torch.int32, device=self.device
            )
            _C.mamba_pool_load_h2d(self._handle, ld_blocks, ld_slots)
            self._pending_load_blocks.clear()
            self._pending_load_slots.clear()
            if self.stats_loads <= n_ld or (self.stats_loads % 64) < n_ld:
                logger.info(
                    "[l0xre_vllm.mamba] Promoted %d cold checkpoint blocks H2D (direct_h2d=%d, cow_h2d=%d, total_evicts=%d, hits=%d)",
                    n_ld,
                    self.stats_loads,
                    self.stats_cow_h2d,
                    self.stats_evictions,
                    self.stats_hits,
                )

    def copy_logical_blocks(self, pairs: Sequence[tuple[int, int]]) -> None:
        """Execute CoW block copies `(src_logical, dst_logical)` across VRAM/Host."""
        if not pairs or self._handle == 0:
            return
        self.flush_transfers()
        src_is_vram: list[int] = []
        src_ids: list[int] = []
        dst_is_vram: list[int] = []
        dst_ids: list[int] = []
        n_h2d = 0
        n_v2h = 0
        n_v2v = 0
        n_h2h = 0
        for s_raw, d_raw in pairs:
            s_l, d_l = int(s_raw), int(d_raw)
            if s_l <= 0 or d_l <= 0 or s_l == d_l:
                continue
            s_slot = self._logical_to_slot.get(s_l)
            d_slot = self._logical_to_slot.get(d_l)
            if s_slot is not None:
                src_is_vram.append(1)
                src_ids.append(s_slot)
            else:
                src_is_vram.append(0)
                src_ids.append(s_l)
            if d_slot is not None:
                dst_is_vram.append(1)
                dst_ids.append(d_slot)
                self._slot_dirty[d_slot] = 1
            else:
                dst_is_vram.append(0)
                dst_ids.append(d_l)
                self._host_valid[d_l] = 1
            if s_slot is None and d_slot is not None:
                n_h2d += 1
            elif s_slot is not None and d_slot is None:
                n_v2h += 1
            elif s_slot is not None and d_slot is not None:
                n_v2v += 1
            else:
                n_h2h += 1
        if not src_ids:
            return
        from l0xre_kv import _C

        _C.mamba_pool_copy_blocks(
            self._handle,
            torch.tensor(src_is_vram, dtype=torch.uint8, device=self.device),
            torch.tensor(src_ids, dtype=torch.int32, device=self.device),
            torch.tensor(dst_is_vram, dtype=torch.uint8, device=self.device),
            torch.tensor(dst_ids, dtype=torch.int32, device=self.device),
        )
        self.stats_cow_copies += len(src_ids)
        self.stats_cow_h2d += n_h2d
        self.stats_cow_v2h += n_v2h
        self.stats_cow_v2v += n_v2v
        self.stats_cow_h2h += n_h2h
        if n_h2d > 0 and (self.stats_cow_h2d <= n_h2d or (self.stats_cow_h2d % 64) < n_h2d):
            logger.info(
                "[l0xre_vllm.mamba] Promoted %d cold checkpoint blocks Host->VRAM via CoW (cow_h2d=%d, direct_h2d=%d, cow_v2h=%d, total_evicts=%d, pinned=%d)",
                n_h2d,
                self.stats_cow_h2d,
                self.stats_loads,
                self.stats_cow_v2h,
                self.stats_evictions,
                len(self._block_pin_count),
            )

    def stats(self) -> dict[str, Any]:
        return {
            "num_logical_blocks": self.num_logical_blocks,
            "num_vram_slots": self.num_vram_slots,
            "block_bytes": self.block_bytes,
            "resident_blocks": len(self._logical_to_slot) - 1,
            "pinned_blocks": len(self._block_pin_count),
            "unpinned_lru": len(self._lru_unpinned),
            "free_slots": len(self._free_slots),
            "hits": self.stats_hits,
            "evictions_d2h": self.stats_evictions,
            "loads_h2d": self.stats_loads,
            "fresh_allocs": self.stats_fresh_allocs,
            "cow_copies": self.stats_cow_copies,
            "cow_h2d": self.stats_cow_h2d,
            "cow_v2h": self.stats_cow_v2h,
            "cow_v2v": self.stats_cow_v2v,
            "cow_h2h": self.stats_cow_h2h,
        }
