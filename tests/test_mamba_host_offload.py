# Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
"""Unit, bit-exact GPU DMA, LRU eviction/reload, CoW, and prefill checkpoint tests
for host-offloaded cold Mamba prefix checkpoints (MambaSlotManager + l0xre_mamba_pool_t)."""

from __future__ import annotations

import pytest
import torch

from l0xre_kv import _C
from l0xre_vllm.mamba_offload import MambaSlotManager


def _make_manager(num_logical: int, num_vram: int, block_bytes: int):
    dev = torch.device("cuda", torch.cuda.current_device())
    vram_slab = torch.zeros((num_vram, block_bytes), dtype=torch.uint8, device=dev)
    handle = _C.mamba_pool_create(
        dev.index or 0,
        num_logical,
        num_vram,
        block_bytes,
        vram_slab.data_ptr(),
        1 << 30,  # 1 GiB headroom
        True,
    )
    mgr = MambaSlotManager(
        pool_handle=handle,
        num_logical_blocks=num_logical,
        num_vram_slots=num_vram,
        block_bytes=block_bytes,
        mamba_group_ids=frozenset({1, 2}),
        mamba_block_size=1024,
        device=dev,
        vram_storage_ptr=vram_slab.data_ptr(),
    )
    return mgr, vram_slab


def test_mamba_evict_reload_bit_exact() -> None:
    """Write distinct patterns into more logical blocks than VRAM slots, evict D2H,
    reload H2D on cold prefix hit, and verify bit-exact recovery."""
    torch.manual_seed(101)
    block_bytes = 65536  # 64 KiB
    num_vram = 6  # slot 0 = NULL, 5 usable VRAM slots
    num_logical = 32
    mgr, vram_slab = _make_manager(num_logical, num_vram, block_bytes)
    try:
        expected: dict[int, torch.Tensor] = {}

        # Populate 12 cold checkpoints (exceeds 5 VRAM slots -> forces D2H evictions!)
        for req_i in range(12):
            lb = req_i + 1  # logical blocks 1..12
            slots = mgr.translate_and_pin_append(req_i, 1, 0, [0, lb], overwrite=True)
            assert slots[0] == 0 and 1 <= slots[1] < num_vram
            mgr.flush_transfers()
            pattern = torch.randint(0, 256, (block_bytes,), dtype=torch.uint8, device=vram_slab.device)
            vram_slab[slots[1]].copy_(pattern)
            expected[lb] = pattern
            mgr.release_request(req_i)

        st = mgr.stats()
        assert st["evictions_d2h"] >= 7, f"Expected D2H evictions, got {st}"

        # Now reload ALL 12 checkpoints in scrambled order and verify bit-exact recovery!
        order = [1, 7, 2, 12, 3, 9, 4, 11, 5, 8, 6, 10]
        for idx, lb in enumerate(order):
            req_i = 100 + idx
            slots = mgr.translate_and_pin_append(req_i, 1, 0, [0, lb], overwrite=True)
            mgr.flush_transfers()
            got = vram_slab[slots[1]]
            assert torch.equal(got, expected[lb]), f"Bit mismatch reloading cold block {lb}"
            mgr.release_request(req_i)

        st2 = mgr.stats()
        assert st2["loads_h2d"] >= 7, f"Expected H2D cold reloads, got {st2}"
    finally:
        mgr.close()


def test_mamba_same_step_evict_and_rehit() -> None:
    """Verify safety when a block is evicted and re-requested within the same step."""
    torch.manual_seed(202)
    block_bytes = 16384
    mgr, vram_slab = _make_manager(16, 4, block_bytes)  # 3 usable slots
    try:
        patterns: dict[int, torch.Tensor] = {}
        for i in range(1, 4):
            s = mgr.translate_and_pin_append(i, 1, 0, [i], overwrite=True)
            mgr.flush_transfers()
            p = torch.randint(0, 256, (block_bytes,), dtype=torch.uint8, device=vram_slab.device)
            vram_slab[s[0]].copy_(p)
            patterns[i] = p
            mgr.release_request(i)

        # In a single step (without calling flush_transfers between requests):
        # req 10 allocates block 4 (evicts LRU block 1 into pending_evicts),
        # then req 11 IMMEDIATELY requests block 1!
        s4 = mgr.translate_and_pin_append(10, 1, 0, [4], overwrite=True)
        s1 = mgr.translate_and_pin_append(11, 1, 0, [1], overwrite=True)
        mgr.flush_transfers()
        assert torch.equal(vram_slab[s1[0]], patterns[1])
        assert s4[0] != s1[0]
        mgr.release_request(10)
        mgr.release_request(11)
    finally:
        mgr.close()


def test_mamba_cow_copy_all_four_directions() -> None:
    """Test VRAM->VRAM, Host->VRAM, VRAM->Host, and Host->Host CoW block copies."""
    torch.manual_seed(303)
    block_bytes = 32768
    mgr, vram_slab = _make_manager(20, 4, block_bytes)  # 3 usable slots
    try:
        # Write blocks 1, 2, 3, 4 -> block 1 gets evicted to Host, blocks 2,3,4 stay in VRAM
        pats: dict[int, torch.Tensor] = {}
        for b in (1, 2, 3, 4):
            s = mgr.translate_and_pin_append(b, 1, 0, [b], overwrite=True)
            mgr.flush_transfers()
            p = torch.randint(0, 256, (block_bytes,), dtype=torch.uint8, device=vram_slab.device)
            vram_slab[s[0]].copy_(p)
            pats[b] = p
            mgr.release_request(b)

        # Pin block 2 (VRAM) and block 5 (VRAM fresh)
        s2 = mgr.translate_and_pin_append(20, 1, 0, [2], overwrite=True)[0]
        s5 = mgr.translate_and_pin_append(21, 1, 0, [5], overwrite=True)[0]
        s6 = mgr.translate_and_pin_append(22, 1, 0, [6], overwrite=True)[0]
        mgr.flush_transfers()
        assert 1 not in mgr._logical_to_slot  # block 1 is in Host!
        assert 2 in mgr._logical_to_slot      # block 2 is in VRAM!

        # 1) VRAM->VRAM (2 -> 5), 2) Host->VRAM (1 -> 6), 3) VRAM->Host (2 -> 10), 4) Host->Host (1 -> 11)
        mgr.copy_logical_blocks([(2, 5), (1, 6), (2, 10), (1, 11)])
        torch.cuda.synchronize()
        assert torch.equal(vram_slab[s5], pats[2]), "VRAM->VRAM CoW failed"
        assert torch.equal(vram_slab[s6], pats[1]), "Host->VRAM CoW failed"
        mgr.release_request(20)
        mgr.release_request(21)
        mgr.release_request(22)

        # Reload Host destinations 10 and 11 and verify bit-exact!
        s10 = mgr.translate_and_pin_append(30, 1, 0, [10], overwrite=True)[0]
        s11 = mgr.translate_and_pin_append(31, 1, 0, [11], overwrite=True)[0]
        mgr.flush_transfers()
        assert torch.equal(vram_slab[s10], pats[2]), "VRAM->Host CoW failed"
        assert torch.equal(vram_slab[s11], pats[1]), "Host->Host CoW failed"
        mgr.release_request(30)
        mgr.release_request(31)
    finally:
        mgr.close()


def test_mamba_long_running_historical_unpin_and_prefill_ckpt() -> None:
    """Verify a long-running request advancing across 15 blocks unpins old historical
    checkpoints so it runs inside just 4 VRAM slots, and prefill checkpoints reload bit-exact."""
    torch.manual_seed(404)
    block_bytes = 8192
    mgr, vram_slab = _make_manager(32, 5, block_bytes)  # 4 usable VRAM slots!
    try:
        saved: dict[int, torch.Tensor] = {}
        # Start req 0 on col 0 -> block 1
        s0 = mgr.translate_and_pin_append(0, 1, 0, [1], overwrite=True)[0]
        mgr.flush_transfers()
        p = torch.randint(0, 256, (block_bytes,), dtype=torch.uint8, device=vram_slab.device)
        vram_slab[s0].copy_(p)
        saved[1] = p

        # Advance req 0 through columns 1..14 (blocks 2..15) with sliding active_col_floor
        for col in range(1, 15):
            lb = col + 1
            active_floor = max(0, col - 1)
            s = mgr.translate_and_pin_append(
                0, 1, col, [lb], overwrite=False, active_col_floor=active_floor
            )[0]
            mgr.flush_transfers()
            p = torch.randint(0, 256, (block_bytes,), dtype=torch.uint8, device=vram_slab.device)
            vram_slab[s].copy_(p)
            saved[lb] = p

        # Also test internal prefill checkpoint translation (block 20)
        ckpt_slot = mgr.translate_prefill_checkpoint(0, 20)
        mgr.flush_transfers()
        p20 = torch.randint(0, 256, (block_bytes,), dtype=torch.uint8, device=vram_slab.device)
        vram_slab[ckpt_slot].copy_(p20)
        saved[20] = p20

        mgr.release_request(0)

        # Verify early evicted checkpoint block 1 AND prefill checkpoint 20 reload bit-exact!
        for lb in (1, 5, 14, 20):
            s = mgr.translate_and_pin_append(50 + lb, 1, 0, [lb], overwrite=True)[0]
            mgr.flush_transfers()
            assert torch.equal(vram_slab[s], saved[lb]), f"Mismatch on block {lb}"
            mgr.release_request(50 + lb)
    finally:
        mgr.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_invalidate_fresh_blocks_and_cow_h2d_metrics():
    """Recycled blocks marked fresh skip spurious H2D loads; Host->VRAM CoW tracks cow_h2d."""
    block_bytes = 32 * 1024
    mgr, vram_slab = _make_manager(24, 5, block_bytes)
    try:
        saved: dict[int, torch.Tensor] = {}
        # Fill and evict blocks 1..8 so blocks 1..4 are cold in host RAM
        for lb in range(1, 9):
            s = mgr.translate_and_pin_append(lb, 0, 0, [lb], overwrite=True)[0]
            mgr.flush_transfers()
            p = torch.randint(0, 256, (block_bytes,), dtype=torch.uint8, device=vram_slab.device)
            vram_slab[s].copy_(p)
            saved[lb] = p
            mgr.release_request(lb)

        assert mgr.stats_evictions >= 4
        assert mgr.stats_loads == 0

        # Block 2 was evicted to host RAM; now scheduler recycles block 2 as a fresh CoW dst
        # for cold host source block 1 -> invalidate_fresh_blocks prevents wasted H2D load of block 2!
        mgr.invalidate_fresh_blocks([2])
        s2 = mgr.translate_and_pin_append(99, 0, 0, [2], overwrite=True)[0]
        mgr.flush_transfers()
        assert mgr.stats_loads == 0, "Fresh recycled block must not trigger spurious H2D load"

        # Now CoW copies cold host block 1 -> resident VRAM block 2
        mgr.copy_logical_blocks([(1, 2)])
        torch.cuda.synchronize()
        assert mgr.stats_cow_h2d == 1
        assert torch.equal(vram_slab[s2], saved[1]), "Host->VRAM CoW must be bit-exact"
        mgr.release_request(99)

        # Negative req_index in translate_prefill_checkpoint must never leak pins
        mgr.translate_prefill_checkpoint(-1, 3)
        mgr.flush_transfers()
        assert mgr.stats()["pinned_blocks"] == 0
    finally:
        mgr.close()
