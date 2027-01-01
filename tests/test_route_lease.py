# Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
"""Exactness, FP32 cancellation, invalidation, remap, tie, append, spec-decode, and CUDA-graph tests
for Rebase/Lease certified sparse route reuse."""

from __future__ import annotations

import pytest
import torch

from l0xre_kv import (
    L0xRELayerPool,
    L0xREPoolConfig,
    L0xRERouteLeaseConfig,
)


def _extract_selected_sets(
    sel_pages: torch.Tensor, sel_counts: torch.Tensor
) -> list[list[set[int]]]:
    out: list[list[set[int]]] = []
    nq, nkv = sel_counts.shape
    for r in range(nq):
        row_sets: list[set[int]] = []
        for h in range(nkv):
            c = int(sel_counts[r, h].item())
            row_sets.append(set(sel_pages[r, h, :c].tolist()))
        out.append(row_sets)
    return out


def _assert_exact_route_match(
    pool: L0xRELayerPool,
    lease,
    query: torch.Tensor,
    block_tables: torch.Tensor,
    q_seq: torch.Tensor,
    q_pos: torch.Tensor,
    *,
    sink_pages: int,
    window_pages: int,
    top_k_pages: int,
    dense_threshold_pages: int,
    max_selected_pages: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    nq = query.shape[0]
    nkv = pool.cfg.num_kv_heads
    max_sel = max_selected_pages if max_selected_pages is not None else (sink_pages + window_pages + top_k_pages)
    dev = query.device

    ref_pages = torch.full((nq, nkv, max_sel), -1, dtype=torch.int32, device=dev)
    ref_counts = torch.zeros((nq, nkv), dtype=torch.int32, device=dev)
    pool.select_pages_universal(
        query,
        block_tables,
        q_seq,
        q_pos,
        sink_pages=sink_pages,
        window_pages=window_pages,
        top_k_pages=top_k_pages,
        dense_threshold_pages=dense_threshold_pages,
        selected_logical_pages=ref_pages,
        selected_counts=ref_counts,
    )

    got_pages = torch.full((nq, nkv, max_sel), -1, dtype=torch.int32, device=dev)
    got_counts = torch.zeros((nq, nkv), dtype=torch.int32, device=dev)
    pool.select_pages_leased(
        lease,
        query,
        block_tables,
        q_seq,
        q_pos,
        sink_pages=sink_pages,
        window_pages=window_pages,
        top_k_pages=top_k_pages,
        dense_threshold_pages=dense_threshold_pages,
        selected_logical_pages=got_pages,
        selected_counts=got_counts,
    )
    torch.cuda.synchronize()

    assert torch.equal(got_counts, ref_counts)
    ref_sets = _extract_selected_sets(ref_pages, ref_counts)
    got_sets = _extract_selected_sets(got_pages, got_counts)
    for r in range(nq):
        for h in range(nkv):
            assert got_sets[r][h] == ref_sets[r][h], (
                f"Route mismatch at row={r}, h_kv={h}: "
                f"extra={got_sets[r][h] - ref_sets[r][h]}, "
                f"missing={ref_sets[r][h] - got_sets[r][h]}"
            )
    return got_pages, got_counts


@pytest.mark.parametrize("head_dim,num_q_heads,num_kv_heads", [
    (64, 8, 2),
    (128, 28, 4),   # non-power-of-two GQA=7
    (256, 16, 2),
])
def test_route_lease_exact_parity_slow_and_abrupt_drift(
    head_dim: int, num_q_heads: int, num_kv_heads: int
) -> None:
    torch.manual_seed(101 + head_dim)
    dev = torch.device("cuda:0")
    block_size = 16
    num_seqs = 3
    pages_per_seq = 256
    total_pages = num_seqs * pages_per_seq

    pool = L0xRELayerPool(L0xREPoolConfig(
        device_id=0,
        num_blocks=total_pages + 32,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_format="q4_0",
        hot_blocks=32,
        pin_blocks=4,
        hot_ways=4,
        host_headroom_bytes=256 << 20,
    ))
    lease = pool.create_route_lease(L0xRERouteLeaseConfig(
        max_seqs=num_seqs,
        max_q_heads=num_q_heads,
        max_top_k_pages=32,
        slack_pages=32,
        max_new_pages=16,
    ))
    try:
        k = torch.randn(total_pages * block_size, num_kv_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.25
        v = torch.randn_like(k)
        g_dir = torch.randn(num_kv_heads, head_dim, dtype=torch.float32, device=dev)
        g_dir = g_dir / (g_dir.norm(dim=-1, keepdim=True) + 1e-6)
        for s in range(num_seqs):
            base = s * pages_per_seq
            for hot_p in range(10, 46):
                t0 = (base + hot_p) * block_size
                k[t0 : t0 + block_size] = (k[t0 : t0 + block_size].float() + 1.4 * g_dir.unsqueeze(0)).to(torch.bfloat16)
            for out_p in (120, 180):
                t0 = (base + out_p) * block_size
                k[t0 : t0 + block_size] = (k[t0 : t0 + block_size].float() * 3.0 - 0.5 * g_dir.unsqueeze(0)).to(torch.bfloat16)

        perm = torch.randperm(total_pages, device=dev)
        bt = perm.view(num_seqs, pages_per_seq).to(torch.int32).contiguous()
        slots = []
        for s in range(num_seqs):
            for lp in range(pages_per_seq):
                pb = int(bt[s, lp].item())
                slots.extend(range(pb * block_size, (pb + 1) * block_size))
        pool.kv_write_and_index(k, v, torch.tensor(slots, dtype=torch.int64, device=dev))

        q_base = (
            g_dir.repeat_interleave(num_q_heads // num_kv_heads, dim=0)
            .unsqueeze(0)
            .expand(num_seqs, -1, -1)
            .clone()
        )
        q_base = (q_base + 0.1 * torch.randn_like(q_base)).to(torch.bfloat16).contiguous()
        q_seq = torch.arange(num_seqs, dtype=torch.int32, device=dev)
        q_pos = torch.full((num_seqs,), pages_per_seq * block_size - 1, dtype=torch.int32, device=dev)

        # Step 0: cold anchor (all misses)
        _assert_exact_route_match(
            pool, lease, q_base, bt, q_seq, q_pos,
            sink_pages=4, window_pages=16, top_k_pages=32, dense_threshold_pages=52,
        )
        st0 = lease.stats()
        assert st0["misses"] == num_seqs * num_kv_heads
        assert st0["hits"] == 0

        # Steps 1..10: small query drift -> must certify hits and stay 100% exact
        lease.reset_stats()
        q_cur = q_base.float()
        for _ in range(10):
            q_cur = q_cur + 0.004 * torch.randn_like(q_cur)
            _assert_exact_route_match(
                pool, lease, q_cur.to(torch.bfloat16).contiguous(), bt, q_seq, q_pos,
                sink_pages=4, window_pages=16, top_k_pages=32, dense_threshold_pages=52,
            )
        st_drift = lease.stats()
        assert st_drift["hits"] > 0, f"Expected certified hits under small drift, got {st_drift}"
        assert st_drift["pages_scored_leased"] < st_drift["hits"] * (pages_per_seq - 20)

        # Abrupt query rotation -> must automatically fall back, re-anchor, and remain 100% exact
        lease.reset_stats()
        q_flip = (-q_base.float() + 0.5 * torch.randn_like(q_base.float())).to(torch.bfloat16).contiguous()
        _assert_exact_route_match(
            pool, lease, q_flip, bt, q_seq, q_pos,
            sink_pages=4, window_pages=16, top_k_pages=32, dense_threshold_pages=52,
        )
        st_flip = lease.stats()
        assert st_flip["misses"] == num_seqs * num_kv_heads
    finally:
        lease.close()
        pool.close()


@pytest.mark.parametrize("case", ["large_cancel_2e24", "small_cancel_64"])
def test_route_lease_fp32_cancellation_counterexamples(case: str) -> None:
    """Regressions for catastrophic FP32 cancellation in score reductions:
    certificate MUST reject reuse when forward-error bound can cross the cutoff."""
    dev = torch.device("cuda:0")
    block_size = 16
    head_dim = 64
    num_pages = 8  # sink=1, win=1 -> 6 middle pages, k=1, slack=0

    pool = L0xRELayerPool(L0xREPoolConfig(
        device_id=0, num_blocks=16, block_size=block_size,
        num_kv_heads=1, head_dim=head_dim, kv_format="bf16",
        hot_blocks=0, pin_blocks=0, host_headroom_bytes=64 << 20,
    ))
    lease = pool.create_route_lease(L0xRERouteLeaseConfig(
        max_seqs=1, max_q_heads=1, max_top_k_pages=1, slack_pages=0, max_new_pages=4,
    ))
    try:
        k = torch.zeros(num_pages * block_size, 1, head_dim, dtype=torch.bfloat16, device=dev)
        v = torch.zeros_like(k)
        q0 = torch.zeros(1, 1, head_dim, dtype=torch.bfloat16, device=dev)
        q1 = torch.zeros(1, 1, head_dim, dtype=torch.bfloat16, device=dev)

        if case == "large_cancel_2e24":
            # Winner page 1 gets score 1.0 via coord 1; omitted page 2 cancels 2^24 - 2^24 + 1 -> 0 vs 2
            k[1 * block_size : 2 * block_size, 0, 1] = 1.0
            k[2 * block_size : 3 * block_size, 0, 0] = 1.0
            k[2 * block_size : 3 * block_size, 0, 16] = 1.0
            k[2 * block_size : 3 * block_size, 0, 32] = 1.0
            q0[0, 0, 1] = 1.0
            q0[0, 0, 0] = float(2**24)
            q0[0, 0, 16] = float(-(2**24))
            q0[0, 0, 32] = 1.0
            q1.copy_(q0)
            q1[0, 0, 32] = 1.0078125
        else:
            # Winner page 1 gets 2^-15; omitted page 2 cancels 64*8 - 64*8 + 2^-18*8 -> 0 vs 2^-14
            k[1 * block_size : 2 * block_size, 0, 1] = 1.0
            k[2 * block_size : 3 * block_size, 0, 0] = 8.0
            k[2 * block_size : 3 * block_size, 0, 8] = 8.0
            k[2 * block_size : 3 * block_size, 0, 16] = 8.0
            q0[0, 0, 1] = float(2**-15)
            q0[0, 0, 0] = 64.0
            q0[0, 0, 8] = -64.0
            q0[0, 0, 16] = float(2**-18)
            q1.copy_(q0)
            q1[0, 0, 16] = float(2**-18 + 2**-25)

        pool.kv_write_and_index(k, v, torch.arange(num_pages * block_size, dtype=torch.int64, device=dev))
        bt = torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0)
        q_seq = torch.tensor([0], dtype=torch.int32, device=dev)
        q_pos = torch.tensor([num_pages * block_size - 1], dtype=torch.int32, device=dev)

        # Anchor on q0
        _assert_exact_route_match(
            pool, lease, q0, bt, q_seq, q_pos,
            sink_pages=1, window_pages=1, top_k_pages=1, dense_threshold_pages=3,
        )
        # Step to q1: must NOT falsely certify stale winner; must match stock exactly!
        lease.reset_stats()
        _assert_exact_route_match(
            pool, lease, q1, bt, q_seq, q_pos,
            sink_pages=1, window_pages=1, top_k_pages=1, dense_threshold_pages=3,
        )
        assert lease.stats()["hits"] == 0, f"Cancellation case {case} should not certify stale route"
    finally:
        lease.close()
        pool.close()


def test_route_lease_pool_binding_interior_remap_and_per_seq_isolation() -> None:
    """Verify:
    1) A lease created for pool A is rejected on same-shaped pool B.
    2) An interior omitted block-table remap ([..., old_pb, ...] -> [..., new_pb, ...]) auto-invalidates.
    3) Mutating an anchored middle block of seq 0 invalidates seq 0 ONLY (seq 1 still hits!).
    4) Graduating newly-entered middle pages (pages 184..186) are scored live and can enter top-K.
    5) CoW copy_blocks increments destination block version and invalidates stale leases.
    6) Undersized max_selected_pages (both sparse and dense-skip) and OOB positive seq IDs stay safe.
    """
    torch.manual_seed(2026)
    dev = torch.device("cuda:0")
    block_size = 16
    num_kv_heads, num_q_heads, head_dim = 2, 8, 128
    init_pages = 200
    extra_pages = 6
    max_pages = init_pages + extra_pages

    cfg = L0xREPoolConfig(
        device_id=0,
        num_blocks=max_pages * 2 + 16,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_format="bf16",
        hot_blocks=32,
        pin_blocks=4,
        hot_ways=4,
        host_headroom_bytes=256 << 20,
    )
    pool = L0xRELayerPool(cfg)
    pool_other = L0xRELayerPool(cfg)
    lease = pool.create_route_lease(L0xRERouteLeaseConfig(
        max_seqs=2,
        max_q_heads=num_q_heads,
        max_top_k_pages=24,
        slack_pages=24,
        max_new_pages=8,
    ))
    try:
        g_dir = torch.randn(num_kv_heads, head_dim, device=dev)
        g_dir = g_dir / (g_dir.norm(dim=-1, keepdim=True) + 1e-6)
        bt = torch.full((2, max_pages), -1, dtype=torch.int32, device=dev)
        for s in range(2):
            blks = torch.arange(s * max_pages, s * max_pages + init_pages, dtype=torch.int32, device=dev)
            bt[s, :init_pages] = blks
            k = torch.randn(init_pages * block_size, num_kv_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.2
            v = torch.randn_like(k)
            for p in range(12, 40):
                k[p * block_size : (p + 1) * block_size] = (
                    k[p * block_size : (p + 1) * block_size].float() + 1.5 * g_dir.unsqueeze(0)
                ).to(torch.bfloat16)
            # Plant hot keys in pages 184..186 (currently inside the 16-page window [184..199],
            # so they will ACTUALLY GRADUATE into the middle range when 3 new pages append!)
            for p in (184, 185, 186):
                hot_scale = 9.0 + 0.5 * (p - 184)
                k[p * block_size : (p + 1) * block_size] = (
                    torch.ones(block_size, num_kv_heads, head_dim, device=dev) * hot_scale * g_dir.unsqueeze(0)
                ).to(torch.bfloat16)
            slots = torch.arange(s * max_pages * block_size, (s * max_pages + init_pages) * block_size, dtype=torch.int64, device=dev)
            pool.kv_write_and_index(k, v, slots)

        # Also pre-index one spare super-hot physical block for the interior block-table remap test
        spare_pb = max_pages * 2 + 5
        k_spare = (torch.ones(block_size, num_kv_heads, head_dim, device=dev) * 12.0 * g_dir.unsqueeze(0)).to(torch.bfloat16)
        pool.kv_write_and_index(
            k_spare,
            torch.randn_like(k_spare),
            torch.arange(spare_pb * block_size, (spare_pb + 1) * block_size, dtype=torch.int64, device=dev),
        )

        q = (g_dir.repeat_interleave(4, dim=0).unsqueeze(0).expand(2, -1, -1).to(torch.bfloat16)).contiguous()
        q_seq = torch.tensor([0, 1], dtype=torch.int32, device=dev)
        q_pos = torch.tensor([init_pages * block_size - 1, init_pages * block_size - 1], dtype=torch.int32, device=dev)

        # 1) Reject lease on a different same-shaped pool!
        with pytest.raises(RuntimeError):
            sp_tmp = torch.empty((2, num_kv_heads, 44), dtype=torch.int32, device=dev)
            sc_tmp = torch.empty((2, num_kv_heads), dtype=torch.int32, device=dev)
            pool_other.select_pages_leased(
                lease, q, bt, q_seq, q_pos,
                sink_pages=4, window_pages=16, top_k_pages=24, dense_threshold_pages=44,
                selected_logical_pages=sp_tmp, selected_counts=sc_tmp,
            )

        # Anchor at init_pages
        _assert_exact_route_match(
            pool, lease, q, bt, q_seq, q_pos,
            sink_pages=4, window_pages=16, top_k_pages=24, dense_threshold_pages=44,
        )

        # 2) Append 3 new pages so pages 184..186 actually graduate from window -> middle while hitting!
        lease.reset_stats()
        for step_p in range(3):
            lp = init_pages + step_p
            for s in range(2):
                pb = s * max_pages + lp
                bt[s, lp] = pb
                k_new = torch.randn(block_size, num_kv_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.2
                pool.kv_write_and_index(
                    k_new, torch.randn_like(k_new),
                    torch.arange(pb * block_size, (pb + 1) * block_size, dtype=torch.int64, device=dev),
                )
            q_pos = torch.tensor([(lp + 1) * block_size - 1, (lp + 1) * block_size - 1], dtype=torch.int32, device=dev)
            q_step = (q.float() + 0.002 * torch.randn_like(q.float())).to(torch.bfloat16).contiguous()
            got_p, got_c = _assert_exact_route_match(
                pool, lease, q_step, bt, q_seq, q_pos,
                sink_pages=4, window_pages=16, top_k_pages=24, dense_threshold_pages=44,
            )
            # Newly graduated hot page (184 + step_p) must be selected on certified hit!
            for s in range(2):
                for h in range(num_kv_heads):
                    assert (184 + step_p) in set(got_p[s, h, : int(got_c[s, h].item())].tolist())
        assert lease.stats()["hits"] > 0

        # 3) Per-sequence mutation isolation: mutate an anchored middle block of seq 0 ONLY!
        # Seq 0 must auto-invalidate; seq 1 MUST STILL HIT (no cross-sequence churn)!
        lease.reset_stats()
        mutated_lp = 150
        mutated_pb = int(bt[0, mutated_lp].item())
        k_hot = (torch.ones(block_size, num_kv_heads, head_dim, device=dev) * 11.0 * g_dir.unsqueeze(0)).to(torch.bfloat16)
        pool.kv_write_and_index(
            k_hot, torch.randn_like(k_hot),
            torch.arange(mutated_pb * block_size, (mutated_pb + 1) * block_size, dtype=torch.int64, device=dev),
        )
        got_p, got_c = _assert_exact_route_match(
            pool, lease, q, bt, q_seq, q_pos,
            sink_pages=4, window_pages=16, top_k_pages=24, dense_threshold_pages=44,
        )
        st_mut = lease.stats()
        assert st_mut["misses"] == num_kv_heads, f"Only seq 0 should miss, got {st_mut}"
        assert st_mut["hits"] == num_kv_heads, f"Seq 1 should stay cached, got {st_mut}"
        for h in range(num_kv_heads):
            assert mutated_lp in set(got_p[0, h, : int(got_c[0, h].item())].tolist())

        # 4) Interior omitted block-table remap on seq 1 WITHOUT calling invalidate() or writing!
        lease.reset_stats()
        remap_lp = 120
        bt[1, remap_lp] = spare_pb
        got_p, got_c = _assert_exact_route_match(
            pool, lease, q, bt, q_seq, q_pos,
            sink_pages=4, window_pages=16, top_k_pages=24, dense_threshold_pages=44,
        )
        st_remap = lease.stats()
        assert st_remap["misses"] == num_kv_heads, f"Remapped seq 1 must miss, got {st_remap}"
        assert st_remap["hits"] == num_kv_heads, f"Unchanged seq 0 must hit, got {st_remap}"
        for h in range(num_kv_heads):
            assert remap_lp in set(got_p[1, h, : int(got_c[1, h].item())].tolist())

        # 5) copy_blocks into seq 0 middle block -> invalidates seq 0 only
        lease.reset_stats()
        dst_pb = int(bt[0, 140].item())
        pool.copy_blocks(
            torch.tensor([spare_pb], dtype=torch.int32, device=dev),
            torch.tensor([dst_pb], dtype=torch.int32, device=dev),
        )
        _assert_exact_route_match(
            pool, lease, q, bt, q_seq, q_pos,
            sink_pages=4, window_pages=16, top_k_pages=24, dense_threshold_pages=44,
        )
        st_cow = lease.stats()
        assert st_cow["misses"] == num_kv_heads and st_cow["hits"] == num_kv_heads

        # 6) Undersized max_selected_pages (both sparse and dense-skip), OOB positive seq IDs
        #    (isolating num_seqs <= seq < max_seqs), and int32/size_t overflow rejections
        _assert_exact_route_match(
            pool, lease, q, bt, q_seq, q_pos,
            sink_pages=2, window_pages=4, top_k_pages=8, dense_threshold_pages=0,
            max_selected_pages=10,
        )
        _assert_exact_route_match(
            pool, lease, q, bt, q_seq, q_pos,
            sink_pages=4, window_pages=16, top_k_pages=24, dense_threshold_pages=44,
            max_selected_pages=10,
        )
        sel_oob = torch.full((1, num_kv_heads, 16), -1, dtype=torch.int32, device=dev)
        cnt_oob = torch.full((1, num_kv_heads), -1, dtype=torch.int32, device=dev)
        # seq=1 is a valid lease slot (< max_seqs=2) but >= bt[:1].size(0)=1 -> isolates num_seqs check!
        pool.select_pages_leased(
            lease, q[:1], bt[:1],
            torch.tensor([1], dtype=torch.int32, device=dev),
            q_pos[:1],
            sink_pages=2, window_pages=4, top_k_pages=8, dense_threshold_pages=0,
            selected_logical_pages=sel_oob, selected_counts=cnt_oob,
        )
        torch.cuda.synchronize()
        assert (cnt_oob == 0).all(), f"Expected count=0 for seq >= num_seqs, got {cnt_oob}"

        # Reject Python int64 budget narrowing and size_t lease allocation overflow
        with pytest.raises(RuntimeError):
            pool.select_pages_leased(
                lease, q[:1], bt[:1], q_seq[:1], q_pos[:1],
                sink_pages=2, window_pages=4, top_k_pages=(1 << 32) + 1, dense_threshold_pages=0,
                selected_logical_pages=sel_oob, selected_counts=cnt_oob,
            )
        with pytest.raises(RuntimeError):
            pool.create_route_lease(L0xRERouteLeaseConfig(
                max_seqs=8_418_244,
                max_q_heads=2_139_923_540,  # multiple of num_kv_heads=2; anchor_bytes overflows size_t
                max_top_k_pages=16,
                slack_pages=16,
                max_new_pages=8,
            ))
    finally:
        lease.close()
        pool.close()
        pool_other.close()


def test_route_lease_spec_decode_and_cuda_graph_reanchor_cycle() -> None:
    """Verify multi-query spec-decode (dq=8) AND CUDA graph replay across forced invalidation ->
    miss -> re-anchor -> subsequent hit (catches baked host step_id bugs)."""
    torch.manual_seed(3030)
    dev = torch.device("cuda:0")
    block_size = 16
    num_kv_heads, num_q_heads, head_dim = 2, 8, 128
    pages_per_seq = 192

    pool = L0xRELayerPool(L0xREPoolConfig(
        device_id=0,
        num_blocks=pages_per_seq + 16,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_format="fp8",
        hot_blocks=32,
        pin_blocks=4,
        hot_ways=4,
        host_headroom_bytes=256 << 20,
    ))
    lease = pool.create_route_lease(L0xRERouteLeaseConfig(
        max_seqs=2,
        max_q_heads=num_q_heads,
        max_top_k_pages=24,
        slack_pages=24,
        max_new_pages=8,
    ))
    try:
        g_dir = torch.randn(num_kv_heads, head_dim, device=dev)
        g_dir = g_dir / (g_dir.norm(dim=-1, keepdim=True) + 1e-6)
        k = torch.randn(pages_per_seq * block_size, num_kv_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.2
        v = torch.randn_like(k)
        for p in range(10, 40):
            k[p * block_size : (p + 1) * block_size] = (
                k[p * block_size : (p + 1) * block_size].float() + 1.5 * g_dir.unsqueeze(0)
            ).to(torch.bfloat16)
        pool.kv_write_and_index(k, v, torch.arange(pages_per_seq * block_size, dtype=torch.int64, device=dev))
        bt = torch.arange(pages_per_seq, dtype=torch.int32, device=dev).unsqueeze(0)

        dq = 8
        q_spec = (
            g_dir.repeat_interleave(4, dim=0).unsqueeze(0).expand(dq, -1, -1)
            + 0.003 * torch.randn(dq, num_q_heads, head_dim, device=dev)
        ).to(torch.bfloat16).contiguous()
        q_seq = torch.zeros(dq, dtype=torch.int32, device=dev)
        q_pos = torch.arange(pages_per_seq * block_size - dq, pages_per_seq * block_size, dtype=torch.int32, device=dev)

        # Warmup eager + capture CUDA graph
        max_sel = 4 + 16 + 24
        sel_g = torch.full((dq, num_kv_heads, max_sel), -1, dtype=torch.int32, device=dev)
        cnt_g = torch.zeros((dq, num_kv_heads), dtype=torch.int32, device=dev)
        q_buf = q_spec.clone()

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            pool.select_pages_leased(
                lease, q_buf, bt, q_seq, q_pos,
                sink_pages=4, window_pages=16, top_k_pages=24, dense_threshold_pages=44,
                selected_logical_pages=sel_g, selected_counts=cnt_g,
            )
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            pool.select_pages_leased(
                lease, q_buf, bt, q_seq, q_pos,
                sink_pages=4, window_pages=16, top_k_pages=24, dense_threshold_pages=44,
                selected_logical_pages=sel_g, selected_counts=cnt_g,
            )

        # Repeat THREE full cycles inside the SAME captured graph:
        # invalidate -> replay 1 (miss + re-anchor inside graph!) -> replay 2 (must HIT inside graph!)
        for cycle in range(3):
            lease.invalidate()
            lease.reset_stats()
            q_buf.copy_((q_spec.float() + 0.002 * (cycle + 1) * torch.randn_like(q_spec.float())).to(torch.bfloat16))
            g.replay()
            torch.cuda.synchronize()
            st_miss = lease.stats()
            assert st_miss["misses"] == dq * num_kv_heads and st_miss["hits"] == 0

            lease.reset_stats()
            g.replay()
            torch.cuda.synchronize()
            st_hit = lease.stats()
            assert st_hit["hits"] == dq * num_kv_heads and st_hit["misses"] == 0, (
                f"CUDA graph cycle {cycle} failed to re-anchor and hit on next replay: {st_hit}"
            )

            ref_p = torch.full_like(sel_g, -1)
            ref_c = torch.zeros_like(cnt_g)
            pool.select_pages_universal(
                q_buf, bt, q_seq, q_pos,
                sink_pages=4, window_pages=16, top_k_pages=24, dense_threshold_pages=44,
                selected_logical_pages=ref_p, selected_counts=ref_c,
            )
            torch.cuda.synchronize()
            assert _extract_selected_sets(sel_g, cnt_g) == _extract_selected_sets(ref_p, ref_c)

        # Now grow pool selector scratch via a larger eager selection (max_blocks_per_seq * 4),
        # invalidate the lease, and replay the earlier captured graph on a MISS!
        # Retired scratch allocations must remain live so the captured graph stays valid.
        bt_big = torch.arange(pages_per_seq, dtype=torch.int32, device=dev).unsqueeze(0)
        bt_big = torch.cat([bt_big, torch.full((1, pages_per_seq * 3), -1, dtype=torch.int32, device=dev)], dim=1).contiguous()
        q_big = q_spec.repeat(4, 1, 1).contiguous()  # 32 queries * 768 max_blocks -> forces scratch growth!
        q_seq_big = torch.zeros(q_big.size(0), dtype=torch.int32, device=dev)
        q_pos_big = torch.full((q_big.size(0),), pages_per_seq * block_size - 1, dtype=torch.int32, device=dev)
        sel_big = torch.full((q_big.size(0), num_kv_heads, max_sel), -1, dtype=torch.int32, device=dev)
        cnt_big = torch.zeros((q_big.size(0), num_kv_heads), dtype=torch.int32, device=dev)
        lease.invalidate()
        pool.select_pages_leased(
            lease, q_big, bt_big, q_seq_big, q_pos_big,
            sink_pages=4, window_pages=16, top_k_pages=24, dense_threshold_pages=44,
            selected_logical_pages=sel_big, selected_counts=cnt_big,
        )
        torch.cuda.synchronize()

        lease.invalidate()
        lease.reset_stats()
        sel_g.fill_(-1)
        cnt_g.zero_()
        q_buf.copy_((q_spec.float() + 0.01 * torch.randn_like(q_spec.float())).to(torch.bfloat16))
        g.replay()
        torch.cuda.synchronize()
        st_after = lease.stats()
        assert st_after["misses"] == dq * num_kv_heads and st_after["hits"] == 0
        ref_p2 = torch.full_like(sel_g, -1)
        ref_c2 = torch.zeros_like(cnt_g)
        pool.select_pages_universal(
            q_buf, bt, q_seq, q_pos,
            sink_pages=4, window_pages=16, top_k_pages=24, dense_threshold_pages=44,
            selected_logical_pages=ref_p2, selected_counts=ref_c2,
        )
        torch.cuda.synchronize()
        assert _extract_selected_sets(sel_g, cnt_g) == _extract_selected_sets(ref_p2, ref_c2)
    finally:
        lease.close()
        pool.close()


def test_route_lease_straddling_tie_falls_back_to_stock() -> None:
    """When multiple leased candidates tie right at the top-k cutoff (n_gt + n_eq > k_sel),
    the lease must fall back to the stock selector rather than picking an arbitrary tied subset."""
    torch.manual_seed(4040)
    dev = torch.device("cuda:0")
    block_size = 16
    num_kv_heads, num_q_heads, head_dim = 1, 1, 64
    pages_per_seq = 64

    pool = L0xRELayerPool(L0xREPoolConfig(
        device_id=0,
        num_blocks=pages_per_seq + 8,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_format="fp8",
        hot_blocks=16,
        pin_blocks=4,
        hot_ways=4,
        host_headroom_bytes=128 << 20,
    ))
    lease = pool.create_route_lease(L0xRERouteLeaseConfig(
        max_seqs=1,
        max_q_heads=num_q_heads,
        max_top_k_pages=8,
        slack_pages=8,
        max_new_pages=8,
    ))
    try:
        k = torch.zeros(pages_per_seq * block_size, num_kv_heads, head_dim, dtype=torch.bfloat16, device=dev)
        v = torch.zeros_like(k)
        # 6 clearly-winning pages (score 10.0), 6 tied pages at cutoff (score 4.0), rest 0.0
        for p in range(10, 16):
            k[p * block_size : (p + 1) * block_size, :, 0] = 10.0
        for p in range(16, 22):
            k[p * block_size : (p + 1) * block_size, :, 0] = 4.0
        pool.kv_write_and_index(k, v, torch.arange(pages_per_seq * block_size, dtype=torch.int64, device=dev))
        bt = torch.arange(pages_per_seq, dtype=torch.int32, device=dev).unsqueeze(0)
        q = torch.zeros(1, num_q_heads, head_dim, dtype=torch.bfloat16, device=dev)
        q[:, :, 0] = 1.0
        q_seq = torch.zeros(1, dtype=torch.int32, device=dev)
        q_pos = torch.tensor([pages_per_seq * block_size - 1], dtype=torch.int32, device=dev)

        # Call 1: anchor with top_k_pages=8 -> 6 strictly-above + 6 tied at 4.0 -> straddles cutoff!
        max_sel = 4 + 16 + 8
        got_p = torch.full((1, num_kv_heads, max_sel), -1, dtype=torch.int32, device=dev)
        got_c = torch.zeros((1, num_kv_heads), dtype=torch.int32, device=dev)
        pool.select_pages_leased(
            lease, q, bt, q_seq, q_pos,
            sink_pages=4, window_pages=16, top_k_pages=8, dense_threshold_pages=28,
            selected_logical_pages=got_p, selected_counts=got_c,
        )
        # Call 2: exact same query; lease sees straddling tie (6 + 6 = 12 > 8) and MUST fall back!
        lease.reset_stats()
        got_p.fill_(-1)
        got_c.zero_()
        pool.select_pages_leased(
            lease, q, bt, q_seq, q_pos,
            sink_pages=4, window_pages=16, top_k_pages=8, dense_threshold_pages=28,
            selected_logical_pages=got_p, selected_counts=got_c,
        )
        torch.cuda.synchronize()
        st = lease.stats()
        assert st["hits"] == 0 and st["misses"] == 1, f"expected straddling tie fallback, got {st}"
        # Verify returned set is a valid top-8 selection (all 6 strictly-above + 2 from tied cutoff set)
        assert int(got_c[0, 0].item()) == max_sel
        sel_set = set(got_p[0, 0, :max_sel].tolist())
        assert len(sel_set) == max_sel
        assert set(range(0, 4)).issubset(sel_set)
        assert set(range(pages_per_seq - 16, pages_per_seq)).issubset(sel_set)
        mid_sel = sel_set - set(range(0, 4)) - set(range(pages_per_seq - 16, pages_per_seq))
        assert set(range(10, 16)).issubset(mid_sel)
        assert (mid_sel - set(range(10, 16))).issubset(set(range(16, 22)))
    finally:
        lease.close()
        pool.close()
