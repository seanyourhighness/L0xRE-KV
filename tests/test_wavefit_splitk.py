# Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
"""Unit, dispatch, arena-stability, and CUDA parity tests for WaveFit (arXiv:2612.48034) Split-K."""

from __future__ import annotations

import math
import pytest
import torch
import torch.nn.functional as F

from l0xre_kv import L0xRELayerPool, L0xREPoolConfig, select_wavefit_splits


def test_wavefit_selector_scaling_saturation_and_bounds() -> None:
    # 1) Scales cleanly with GPU wave capacity (exact 1-wave sweet spots on 3060 / 4090 / 5090)
    s_3060 = select_wavefit_splits(
        base_ctas=16, work_units=512, min_work_per_split=4, max_splits=64, wave_capacity_ctas=112
    )
    s_4090 = select_wavefit_splits(
        base_ctas=16, work_units=512, min_work_per_split=4, max_splits=64, wave_capacity_ctas=512
    )
    s_5090 = select_wavefit_splits(
        base_ctas=16, work_units=512, min_work_per_split=4, max_splits=64, wave_capacity_ctas=680
    )
    assert s_3060 == 7, f"Expected 1-wave fit s=7 on wcap=112, got {s_3060}"
    assert s_4090 > s_3060
    assert s_5090 >= s_4090

    # 2) Avoids tail-wave cliff at s=14 (8*14=112, ceil(140/14)=10) vs s=15 (spills 1 CTA into wave 2)
    s_exact = select_wavefit_splits(
        base_ctas=8, work_units=140, min_work_per_split=4, max_splits=64, wave_capacity_ctas=112
    )
    assert s_exact == 14, f"Expected exact 1-wave fit s=14, got {s_exact}"

    # 3) Saturated grids (base_ctas >= wave_cap) must NEVER split (boundary + strictly above)
    for base_ctas, work in [(112, 128), (1024, 1024)]:
        assert select_wavefit_splits(
            base_ctas=base_ctas, work_units=work, min_work_per_split=4, max_splits=64, wave_capacity_ctas=112
        ) == 1, f"Saturated grid base_ctas={base_ctas} must choose s=1"

    # 4) Huge max_splits and INT32_MAX work_units stay bounded and never overflow
    s_big = select_wavefit_splits(
        base_ctas=8, work_units=2_147_483_647, min_work_per_split=4,
        max_splits=1_000_000_000, wave_capacity_ctas=112,
    )
    assert 1 <= s_big <= 64

    # 5) Python int64 overflow is rejected rather than silently truncated
    with pytest.raises(RuntimeError):
        select_wavefit_splits(base_ctas=1 << 40, work_units=256, wave_capacity_ctas=112)

    # 6) Direct search with min_splits=2 & require_pow2=True (spec_qtiled_splitk path)
    for wcap in (56, 112, 256, 512, 680):
        s_pow2 = select_wavefit_splits(
            base_ctas=6, work_units=256, min_work_per_split=4, max_splits=64,
            wave_capacity_ctas=wcap, require_pow2=True, min_splits=2,
        )
        assert s_pow2 >= 2 and (s_pow2 & (s_pow2 - 1)) == 0, f"Invalid spec split {s_pow2} for wcap={wcap}"

    # 7) Edge cases
    assert select_wavefit_splits(0, 128, wave_capacity_ctas=112) == 1
    assert select_wavefit_splits(8, 0, wave_capacity_ctas=112) == 1
    assert select_wavefit_splits(8, 3, min_work_per_split=4, wave_capacity_ctas=112) == 1
    assert select_wavefit_splits(8, 256, max_splits=1, wave_capacity_ctas=112) == 1
    assert select_wavefit_splits(8, 256, wave_capacity_ctas=0) == 1


@pytest.mark.parametrize(
    "kv_format,batch_size,block_size",
    [
        ("bf16", 1, 16),
        ("fp8", 1, 16),
        ("q4_0", 1, 16),
        ("nvfp4_scaled", 1, 16),
        ("q4_0", 8, 16),
        ("q4_0", 4, 128),
    ],
)
def test_wavefit_auto_splitk_matches_explicit_split1_sparse_attn(
    kv_format: str, batch_size: int, block_size: int
) -> None:
    torch.manual_seed(404 + batch_size + block_size)
    dev = torch.device("cuda:0")
    num_kv_heads, num_q_heads, head_dim = 4, 16, 128
    seq_len = 2048
    pages_per_seq = seq_len // block_size
    total_pages = batch_size * pages_per_seq

    pool = L0xRELayerPool(L0xREPoolConfig(
        device_id=0,
        num_blocks=total_pages + 16,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_format=kv_format,
        hot_blocks=min(256, total_pages),
        pin_blocks=8,
        hot_ways=4,
        host_headroom_bytes=256 << 20,
    ))
    try:
        k = torch.randn(total_pages * block_size, num_kv_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.25
        v = torch.randn_like(k)
        slots = torch.arange(total_pages * block_size, dtype=torch.int64, device=dev)
        pool.kv_write_and_index(k, v, slots)

        bt = torch.arange(total_pages, dtype=torch.int32, device=dev).view(batch_size, pages_per_seq)
        q = torch.randn(batch_size, num_q_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.25
        q_seq = torch.arange(batch_size, dtype=torch.int32, device=dev)
        q_pos = torch.full((batch_size,), seq_len - 1, dtype=torch.int32, device=dev)
        scale = 1.0 / math.sqrt(head_dim)

        out_auto = torch.empty_like(q)
        out_s1 = torch.empty_like(q)
        pool.paged_sparse_attention(
            q, bt, q_seq, q_pos,
            selected_logical_pages=None, selected_counts=None,
            softmax_scale=scale, output=out_auto, split_k=0, enable_promotion=False, max_query_len=1,
        )
        pool.paged_sparse_attention(
            q, bt, q_seq, q_pos,
            selected_logical_pages=None, selected_counts=None,
            softmax_scale=scale, output=out_s1, split_k=1, enable_promotion=False, max_query_len=1,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out_auto).all()
        cos = F.cosine_similarity(out_auto.float().flatten(), out_s1.float().flatten(), dim=0).item()
        max_abs = (out_auto.float() - out_s1.float()).abs().max().item()
        assert cos > 0.99995 and max_abs < 2e-2, (
            f"WaveFit auto vs split_k=1 mismatch ({kv_format} B={batch_size} bs={block_size}): "
            f"cos={cos:.6f} max_abs={max_abs:.4f}"
        )
    finally:
        pool.close()


@pytest.mark.parametrize(
    "num_queries,compress_ratio,topk_w,spec_tile_q",
    [
        (1, 1, 512, 0),    # single-token direct token-sparse decode
        (8, 4, 256, 4),    # spec-decode pow2 Split-K path
        (24, 4, 128, 1),   # non-spec compressed decode (spec_tile_q=1 must stay on fattn even when k_splits=1!)
        (24, 32, 32, 0),   # cr=32 > PREFILL_BK_TOKS=16 must route to generic fattn, not Q-tiled prefill!
    ],
)
def test_wavefit_token_sparse_dispatch_and_parity(
    num_queries: int, compress_ratio: int, topk_w: int, spec_tile_q: int
) -> None:
    torch.manual_seed(505 + num_queries + compress_ratio * 10 + spec_tile_q)
    dev = torch.device("cuda:0")
    block_size = 16
    num_kv_heads, num_q_heads, head_dim = 4, 16, 128
    seq_len = 2048
    pages_per_seq = seq_len // block_size
    q_per_req = 4 if (compress_ratio > 1 and spec_tile_q != 1 and compress_ratio <= 16) else 1
    num_reqs = max(1, (num_queries + q_per_req - 1) // q_per_req)
    total_pages = num_reqs * pages_per_seq

    pool = L0xRELayerPool(L0xREPoolConfig(
        device_id=0,
        num_blocks=total_pages + 16,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_format="q4_0",
        hot_blocks=128,
        pin_blocks=8,
        hot_ways=4,
        enable_landmarks=False,
        host_headroom_bytes=256 << 20,
    ))
    try:
        k = torch.randn(total_pages * block_size, num_kv_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.25
        v = torch.randn_like(k)
        pool.kv_write_and_index(k, v, torch.arange(total_pages * block_size, dtype=torch.int64, device=dev))
        bt = torch.arange(total_pages, dtype=torch.int32, device=dev).view(num_reqs, pages_per_seq)

        q = torch.randn(num_queries, num_q_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.25
        tok_to_req = torch.arange(num_reqs, dtype=torch.int32, device=dev).repeat_interleave(q_per_req)[:num_queries].contiguous()
        max_id = (seq_len // compress_ratio) if compress_ratio > 1 else seq_len
        sel_rows = [torch.randperm(max_id, dtype=torch.int32, device=dev)[:topk_w] for _ in range(num_queries)]
        sel_toks = torch.stack(sel_rows, dim=0).contiguous()
        valid_counts = torch.full((num_queries,), seq_len - 1 if compress_ratio > 1 else topk_w, dtype=torch.int32, device=dev)
        scale = 1.0 / math.sqrt(head_dim)

        out_auto = torch.empty_like(q)
        out_ref = torch.empty_like(q)
        pool.paged_token_sparse_attention(
            q, sel_toks, valid_counts=valid_counts, block_tables=bt, token_to_req=tok_to_req,
            softmax_scale=scale, output=out_auto, split_k=0, enable_promotion=False,
            compress_ratio=compress_ratio, spec_tile_q=spec_tile_q,
        )
        # Compare against explicit non-split fattn (spec_tile_q=1 guarantees fattn reference!)
        pool.paged_token_sparse_attention(
            q, sel_toks, valid_counts=valid_counts, block_tables=bt, token_to_req=tok_to_req,
            softmax_scale=scale, output=out_ref, split_k=1, enable_promotion=False,
            compress_ratio=compress_ratio, spec_tile_q=1,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out_auto).all()
        cos = F.cosine_similarity(out_auto.float().flatten(), out_ref.float().flatten(), dim=0).item()
        max_abs = (out_auto.float() - out_ref.float()).abs().max().item()
        assert cos > 0.9998 and max_abs < 3e-2, (
            f"Token-sparse WaveFit mismatch (nq={num_queries} cr={compress_ratio} stq={spec_tile_q}): "
            f"cos={cos:.6f} max_abs={max_abs:.4f}"
        )
    finally:
        pool.close()


def test_wavefit_sibling_pools_and_cuda_graph_arena_stability() -> None:
    """Verify:
    1) Auto mode never reallocates the shared Split-K arena across large requests or sibling pools.
    2) Explicit large split_k growth AND creating a larger sibling pool retire (rather than free)
       prior arena allocations so earlier captured CUDA graphs stay valid on fresh inputs, while
       sibling pools receive synchronized pointers for subsequent eager calls."""
    torch.manual_seed(606)
    dev = torch.device("cuda:0")
    block_size = 16
    num_kv_heads, num_q_heads, head_dim = 2, 32, 128
    pages_per_seq = 64

    cfg = L0xREPoolConfig(
        device_id=0,
        num_blocks=pages_per_seq + 16,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_format="q4_0",
        hot_blocks=32,
        pin_blocks=4,
        hot_ways=4,
        enable_landmarks=False,
        host_headroom_bytes=256 << 20,
    )
    pool_a = L0xRELayerPool(cfg)
    pool_b = L0xRELayerPool(cfg)
    pool_c: L0xRELayerPool | None = None
    try:
        k = torch.randn(pages_per_seq * block_size, num_kv_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.25
        v = torch.randn_like(k)
        slots = torch.arange(pages_per_seq * block_size, dtype=torch.int64, device=dev)
        pool_a.kv_write_and_index(k, v, slots)
        pool_b.kv_write_and_index(k, v, slots)
        bt = torch.arange(pages_per_seq, dtype=torch.int32, device=dev).unsqueeze(0)
        scale = 1.0 / math.sqrt(head_dim)

        # Capture CUDA graph on pool_a using auto WaveFit Split-K (B=1 decode)
        q1 = torch.randn(1, num_q_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.25
        q1_seq = torch.zeros(1, dtype=torch.int32, device=dev)
        q1_pos = torch.tensor([pages_per_seq * block_size - 1], dtype=torch.int32, device=dev)
        out_g = torch.empty_like(q1)
        out_ref = torch.empty_like(q1)

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            pool_a.paged_sparse_attention(
                q1, bt, q1_seq, q1_pos,
                selected_logical_pages=None, selected_counts=None,
                softmax_scale=scale, output=out_g, split_k=0, enable_promotion=False, max_query_len=1,
            )
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            pool_a.paged_sparse_attention(
                q1, bt, q1_seq, q1_pos,
                selected_logical_pages=None, selected_counts=None,
                softmax_scale=scale, output=out_g, split_k=0, enable_promotion=False, max_query_len=1,
            )

        # 1) Large auto-mode batches on pool_b (nq=128 & nq=300) must stay bounded cleanly
        for nq in (128, 300):
            q_big = torch.randn(nq, num_q_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.25
            tok_req = torch.zeros(nq, dtype=torch.int32, device=dev)
            sel = torch.arange(512, dtype=torch.int32, device=dev).unsqueeze(0).expand(nq, -1).contiguous()
            out_big = torch.empty_like(q_big)
            pool_b.paged_token_sparse_attention(
                q_big, sel, valid_counts=None, block_tables=bt, token_to_req=tok_req,
                softmax_scale=scale, output=out_big, split_k=0, enable_promotion=False, compress_ratio=1,
            )

        # 2) Force EXPLICIT shared-arena growth on pool_b (nq=64 * Hq=32 * split_k=32 = 65536 > init 32768 ml elems!)
        q_grow = torch.randn(64, num_q_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.25
        tok_req_g = torch.zeros(64, dtype=torch.int32, device=dev)
        sel_g = torch.arange(512, dtype=torch.int32, device=dev).unsqueeze(0).expand(64, -1).contiguous()
        out_grow = torch.empty_like(q_grow)
        pool_b.paged_token_sparse_attention(
            q_grow, sel_g, valid_counts=None, block_tables=bt, token_to_req=tok_req_g,
            softmax_scale=scale, output=out_grow, split_k=32, enable_promotion=False, compress_ratio=1,
        )

        # 3) Also create a larger sibling pool_c (more KV heads -> larger initial need)
        pool_c = L0xRELayerPool(L0xREPoolConfig(
            device_id=0, num_blocks=32, block_size=16, num_kv_heads=8, head_dim=128,
            kv_format="q4_0", hot_blocks=16, pin_blocks=4, hot_ways=4,
            enable_landmarks=False, host_headroom_bytes=256 << 20,
        ))
        torch.cuda.synchronize()

        # Mutate q1 in-place and zero out_g so warmup output cannot mask a broken graph replay!
        q1.copy_(torch.randn_like(q1) * 0.35)
        out_g.zero_()
        g.replay()
        pool_a.paged_sparse_attention(
            q1, bt, q1_seq, q1_pos,
            selected_logical_pages=None, selected_counts=None,
            softmax_scale=scale, output=out_ref, split_k=1, enable_promotion=False, max_query_len=1,
        )
        # Also verify pool_a eager call using synchronized grown arena pointers
        out_eager = torch.zeros_like(q1)
        pool_a.paged_sparse_attention(
            q1, bt, q1_seq, q1_pos,
            selected_logical_pages=None, selected_counts=None,
            softmax_scale=scale, output=out_eager, split_k=0, enable_promotion=False, max_query_len=1,
        )
        torch.cuda.synchronize()
        cos_g = F.cosine_similarity(out_g.float().flatten(), out_ref.float().flatten(), dim=0).item()
        cos_e = F.cosine_similarity(out_eager.float().flatten(), out_ref.float().flatten(), dim=0).item()
        assert cos_g > 0.9999, f"Captured graph corrupted after sibling arena growth: cos={cos_g:.6f}"
        assert cos_e > 0.9999, f"Sibling eager call corrupted after arena growth: cos={cos_e:.6f}"
    finally:
        if pool_c is not None:
            pool_c.close()
        pool_b.close()
        pool_a.close()
