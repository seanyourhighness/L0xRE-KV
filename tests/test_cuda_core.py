# Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
"""Comprehensive unit, parity, hot-cache stress, and long-context needle recall tests for libl0xre_kv."""

from __future__ import annotations

import math
import pytest
import torch
import torch.nn.functional as F

from l0xre_kv import L0xRELayerPool, L0xREPoolConfig, expand_query_metadata


def reference_paged_sdpa(
    query: torch.Tensor,         # [num_queries, H_q, D]
    k_all: torch.Tensor,         # [num_seqs, seq_len, H_kv, D] (padded to max_seq_len)
    v_all: torch.Tensor,         # [num_seqs, seq_len, H_kv, D]
    query_seq_idx: torch.Tensor, # [num_queries]
    query_positions: torch.Tensor, # [num_queries]
    scale: float,
) -> torch.Tensor:
    """Exact FP32 causal reference attention for arbitrary GQA and ragged positions."""
    num_q, h_q, d = query.shape
    h_kv = k_all.shape[2]
    gqa = h_q // h_kv
    out = torch.empty((num_q, h_q, d), dtype=torch.float32, device=query.device)
    for r in range(num_q):
        s = int(query_seq_idx[r].item())
        pos = int(query_positions[r].item())
        q = query[r].float()                       # [H_q, D]
        k = k_all[s, : pos + 1].float()            # [L, H_kv, D]
        v = v_all[s, : pos + 1].float()            # [L, H_kv, D]
        k_exp = k.repeat_interleave(gqa, dim=1)    # [L, H_q, D]
        v_exp = v.repeat_interleave(gqa, dim=1)    # [L, H_q, D]
        scores = torch.einsum("hd,lhd->hl", q, k_exp) * scale
        probs = torch.softmax(scores, dim=-1)
        out[r] = torch.einsum("hl,lhd->hd", probs, v_exp)
    return out.to(torch.bfloat16)


def populate_ragged_pool(
    pool: L0xRELayerPool,
    k_seqs: list[torch.Tensor],
    v_seqs: list[torch.Tensor],
    block_size: int,
    permute_blocks: bool = True,
) -> tuple[torch.Tensor, list[list[int]]]:
    """Pack ragged sequences into non-contiguous physical pages and write via kv_write_and_index."""
    device = k_seqs[0].device
    max_pages = max((k.shape[0] + block_size - 1) // block_size for k in k_seqs)
    total_pages = sum((k.shape[0] + block_size - 1) // block_size for k in k_seqs)
    assert total_pages <= pool.cfg.num_blocks

    if permute_blocks:
        g = torch.Generator().manual_seed(1234)
        phys_ids = torch.randperm(pool.cfg.num_blocks, generator=g)[:total_pages].tolist()
    else:
        phys_ids = list(range(total_pages))

    block_tables = torch.full((len(k_seqs), max_pages), -1, dtype=torch.int32, device=device)
    slot_list = []
    k_chunks = []
    v_chunks = []
    tables_py: list[list[int]] = []
    cursor = 0
    for s, (k, v) in enumerate(zip(k_seqs, v_seqs)):
        seq_len = k.shape[0]
        n_pages = (seq_len + block_size - 1) // block_size
        seq_blks = phys_ids[cursor : cursor + n_pages]
        cursor += n_pages
        tables_py.append(seq_blks)
        block_tables[s, :n_pages] = torch.tensor(seq_blks, dtype=torch.int32, device=device)
        slots = [seq_blks[t // block_size] * block_size + (t % block_size) for t in range(seq_len)]
        slot_list.extend(slots)
        k_chunks.append(k)
        v_chunks.append(v)

    k_cat = torch.cat(k_chunks, dim=0).contiguous()
    v_cat = torch.cat(v_chunks, dim=0).contiguous()
    slot_t = torch.tensor(slot_list, dtype=torch.int64, device=device)
    pool.kv_write_and_index(k_cat, v_cat, slot_t)
    return block_tables, tables_py


@pytest.mark.parametrize("kv_format", ["bf16", "fp8", "q4_0"])
@pytest.mark.parametrize("head_dim,num_q_heads,num_kv_heads", [
    (64, 8, 2),     # GQA=4
    (128, 28, 4),   # GQA=7 (non-power-of-2, e.g. Qwen2.5-7B)
    (128, 16, 2),   # GQA=8
    (256, 16, 2),   # head_dim=256 (e.g. Qwen3.5/Qwen4/Gemma)
])
def test_dense_host_and_hot_parity(kv_format: str, head_dim: int, num_q_heads: int, num_kv_heads: int):
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    block_size = 16
    seq_lens = [37, 113, 64]  # ragged, includes partial & exact page boundaries
    max_seq = max(seq_lens)

    pool = L0xRELayerPool(L0xREPoolConfig(
        device_id=0,
        num_blocks=64,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_format=kv_format,
        hot_blocks=32,
        pin_blocks=4,
        hot_ways=4,
        host_headroom_bytes=256 << 20,
    ))
    try:
        k_seqs = [torch.randn(L, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.5 for L in seq_lens]
        v_seqs = [torch.randn(L, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.5 for L in seq_lens]
        block_tables, _ = populate_ragged_pool(pool, k_seqs, v_seqs, block_size)

        # Build padded ref tensor
        k_pad = torch.zeros((len(seq_lens), max_seq, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device)
        v_pad = torch.zeros_like(k_pad)
        for s, (k, v) in enumerate(zip(k_seqs, v_seqs)):
            k_pad[s, : k.shape[0]] = k
            v_pad[s, : v.shape[0]] = v

        # Test mixed prefill + decode query batch via expand_query_metadata
        q_lens = [1, 7, 1]  # seq0 decode, seq1 7-tok chunked prefill, seq2 decode
        cu_q = torch.tensor([0, 1, 8, 9], dtype=torch.int32, device=device)
        seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device=device)
        num_q = sum(q_lens)
        q_seq = torch.empty(num_q, dtype=torch.int32, device=device)
        q_pos = torch.empty(num_q, dtype=torch.int32, device=device)
        expand_query_metadata(cu_q, seq_lens_t, len(seq_lens), num_q, q_seq, q_pos)

        query = torch.randn(num_q, num_q_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.5
        scale = 1.0 / math.sqrt(head_dim)
        ref = reference_paged_sdpa(query, k_pad, v_pad, q_seq, q_pos, scale)

        # Force a true cold pass from host RAM (evicting write-allocated non-pinned pages)
        pool.invalidate_blocks(torch.arange(4, 64, dtype=torch.int32, device=device))
        pool.reset_stats()

        # Cold pass (reads from host RAM + promotes to VRAM hot cache)
        out_cold = torch.empty_like(query)
        pool.paged_sparse_attention(
            query, block_tables, q_seq, q_pos,
            selected_logical_pages=None, selected_counts=None,
            softmax_scale=scale, output=out_cold, split_k=4, enable_promotion=True,
        )
        torch.cuda.synchronize()
        stats_cold = pool.stats()
        assert stats_cold["misses"] > 0
        assert stats_cold["promotions"] > 0

        # Warm pass (should hit VRAM hot cache and match cold pass!)
        pool.reset_stats()
        out_warm = torch.empty_like(query)
        pool.paged_sparse_attention(
            query, block_tables, q_seq, q_pos,
            selected_logical_pages=None, selected_counts=None,
            softmax_scale=scale, output=out_warm, split_k=1, enable_promotion=True,
        )
        torch.cuda.synchronize()
        stats_warm = pool.stats()
        assert stats_warm["hits"] > 0

        cos_cold = F.cosine_similarity(out_cold.float().flatten(), ref.float().flatten(), dim=0).item()
        cos_warm = F.cosine_similarity(out_warm.float().flatten(), ref.float().flatten(), dim=0).item()
        max_diff_cw = (out_cold.float() - out_warm.float()).abs().max().item()

        assert max_diff_cw < 1e-2, f"cold vs warm mismatch ({kv_format}): {max_diff_cw}"
        if kv_format == "bf16":
            assert cos_cold > 0.9999 and cos_warm > 0.9999
            assert (out_cold.float() - ref.float()).abs().max().item() < 2.5e-2
        elif kv_format == "fp8":
            assert cos_cold > 0.998 and cos_warm > 0.998
        else:  # q4_0
            assert cos_cold > 0.985 and cos_warm > 0.985
    finally:
        pool.close()


def test_hot_cache_collision_overflow_and_write_through():
    """Force heavy 4-way collisions (hot_blocks << working_set), verify non-blocking miss bypass,
    and verify write-through coherence when appending tokens into an already-hot page."""
    torch.manual_seed(7)
    device = torch.device("cuda:0")
    block_size = 16
    num_kv_heads, num_q_heads, head_dim = 4, 16, 128
    seq_len = 512  # 32 pages, while hot_blocks is only 8 (2 sets x 4 ways)!

    pool = L0xRELayerPool(L0xREPoolConfig(
        device_id=0,
        num_blocks=64,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_format="bf16",
        hot_blocks=8,
        pin_blocks=0,
        hot_ways=4,
        promote_max_queue=4,  # intentionally smaller than 32 misses -> tests queue overflow safety!
        host_headroom_bytes=256 << 20,
    ))
    try:
        k = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.4
        v = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.4
        # Write first 500 tokens (page 31 partially filled with 4 tokens: 496..499)
        block_tables, tables_py = populate_ragged_pool(pool, [k[:500]], [v[:500]], block_size, permute_blocks=True)
        scale = 1.0 / math.sqrt(head_dim)
        q = torch.randn(1, num_q_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.4
        q_seq = torch.tensor([0], dtype=torch.int32, device=device)
        q_pos = torch.tensor([499], dtype=torch.int32, device=device)

        out1 = torch.empty_like(q)
        pool.paged_sparse_attention(
            q, block_tables, q_seq, q_pos,
            selected_logical_pages=None, selected_counts=None,
            softmax_scale=scale, output=out1, split_k=4, enable_promotion=True,
        )
        ref1 = reference_paged_sdpa(q, k[:500].unsqueeze(0), v[:500].unsqueeze(0), q_seq, q_pos, scale)
        torch.cuda.synchronize()
        assert (out1.float() - ref1.float()).abs().max().item() < 2e-2

        # Now append tokens 500..511 into the SAME tail page (testing write-through on hot tail page!)
        tail_phys = tables_py[0][-1]
        append_slots = torch.tensor([tail_phys * block_size + off for off in range(4, 16)], dtype=torch.int64, device=device)
        pool.kv_write_and_index(k[500:512].contiguous(), v[500:512].contiguous(), append_slots)

        q_pos2 = torch.tensor([511], dtype=torch.int32, device=device)
        out2 = torch.empty_like(q)
        pool.paged_sparse_attention(
            q, block_tables, q_seq, q_pos2,
            selected_logical_pages=None, selected_counts=None,
            softmax_scale=scale, output=out2, split_k=4, enable_promotion=True,
        )
        ref2 = reference_paged_sdpa(q, k.unsqueeze(0), v.unsqueeze(0), q_seq, q_pos2, scale)
        torch.cuda.synchronize()
        assert (out2.float() - ref2.float()).abs().max().item() < 2e-2
    finally:
        pool.close()


@pytest.mark.parametrize("kv_format", ["bf16", "fp8", "q4_0", "nvfp4", "nvfp4_scaled"])
def test_universal_sparse_64k_needle_recall(kv_format: str):
    """65,536-token context in host RAM with tiny VRAM hot cache (256 pages).
    Plants needle tokens at 5%, 50%, 95% depth and verifies Quest landmark selector finds
    ALL needle pages and reproduces exact attention output while attending only ~2% of pages."""
    torch.manual_seed(99)
    device = torch.device("cuda:0")
    block_size = 16
    num_pages = 4096  # 65,536 tokens!
    seq_len = num_pages * block_size
    num_kv_heads, num_q_heads, head_dim = 4, 16, 128

    pool = L0xRELayerPool(L0xREPoolConfig(
        device_id=0,
        num_blocks=num_pages + 16,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_format=kv_format,
        hot_blocks=256,
        pin_blocks=16,
        hot_ways=4,
        host_headroom_bytes=256 << 20,
    ))
    try:
        # Random Gaussian haystack
        k = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.25
        v = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.25

        # Create 3 needle queries (early=5%, mid=50%, late=95%) with realistic retrieval logit ~12.7
        needle_positions = [int(seq_len * 0.05) + 7, int(seq_len * 0.50) + 3, int(seq_len * 0.95) + 11]
        needle_pages = [p // block_size for p in needle_positions]
        queries = torch.randn(3, num_q_heads, head_dim, dtype=torch.bfloat16, device=device)
        queries = F.normalize(queries.float(), dim=-1).to(torch.bfloat16) * 12.0

        target_values = []
        for qi, npos in enumerate(needle_positions):
            # Plant strong aligned needle key for each KV head (matching its first Q head)
            for h_kv in range(num_kv_heads):
                h_q = h_kv * (num_q_heads // num_kv_heads)
                k[npos, h_kv] = queries[qi, h_q]
            tv = torch.randn(num_kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 3.0
            v[npos] = tv
            target_values.append(tv)

        # Write 64K tokens in chunks of 4096 into host-mapped RAM
        block_tables = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
        for start in range(0, seq_len, 4096):
            end = min(seq_len, start + 4096)
            slots = torch.arange(start, end, dtype=torch.int64, device=device)
            pool.kv_write_and_index(k[start:end].contiguous(), v[start:end].contiguous(), slots)

        # Run universal sparse selection: attend only 4 + 16 + 64 = 84 / 4096 pages (2.05%!)
        sink_pages, window_pages, top_k_pages = 4, 16, 64
        max_sel = sink_pages + window_pages + top_k_pages
        q_seq = torch.zeros(3, dtype=torch.int32, device=device)
        q_pos = torch.full((3,), seq_len - 1, dtype=torch.int32, device=device)
        sel_pages = torch.full((3, num_kv_heads, max_sel), -1, dtype=torch.int32, device=device)
        sel_counts = torch.zeros((3, num_kv_heads), dtype=torch.int32, device=device)

        pool.select_pages_universal(
            queries, block_tables, q_seq, q_pos,
            sink_pages=sink_pages,
            window_pages=window_pages,
            top_k_pages=top_k_pages,
            dense_threshold_pages=max_sel,
            selected_logical_pages=sel_pages,
            selected_counts=sel_counts,
        )

        out = torch.empty_like(queries)
        pool.paged_sparse_attention(
            queries, block_tables, q_seq, q_pos,
            selected_logical_pages=sel_pages,
            selected_counts=sel_counts,
            softmax_scale=1.0 / math.sqrt(head_dim),
            output=out,
            split_k=0,
            enable_promotion=True,
        )
        torch.cuda.synchronize()

        # Verify 100% needle page recall across all 3 depths & all KV heads!
        sel_cpu = sel_pages.cpu()
        for qi, npage in enumerate(needle_pages):
            for h_kv in range(num_kv_heads):
                chosen = set(sel_cpu[qi, h_kv, : int(sel_counts[qi, h_kv].item())].tolist())
                assert npage in chosen, f"Missed needle page {npage} at depth idx {qi}, h_kv {h_kv}"
                # Verify attention output actually retrieved the planted needle value!
                h_q = h_kv * (num_q_heads // num_kv_heads)
                cos = F.cosine_similarity(out[qi, h_q].float(), target_values[qi][h_kv].float(), dim=0).item()
                min_cos = 0.96 if kv_format in ("q4_0", "nvfp4", "nvfp4_scaled") else 0.99
                assert cos > min_cos, f"Needle value retrieval cos={cos:.4f} < {min_cos} ({kv_format})"
    finally:
        pool.close()


@pytest.mark.parametrize("kv_format", ["bf16", "fp8", "q4_0", "nvfp4", "nvfp4_scaled"])
def test_layer_pool_copy_blocks_cow_and_hot_cache(kv_format: str):
    """Verify CoW block copy preserves host K/V, VRAM hot cache, and landmarks cleanly."""
    torch.manual_seed(77)
    block_size = 16
    num_kv_heads = 4
    num_q_heads = 16
    head_dim = 128
    num_blocks = 16

    pool = L0xRELayerPool(
        L0xREPoolConfig(
            device_id=0,
            num_blocks=num_blocks,
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            kv_format=kv_format,
            hot_blocks=8,
            pin_blocks=0,
            enable_landmarks=True,
        )
    )
    try:
        # Write distinct K/V into physical blocks 2 and 3
        k_orig = torch.randn(2 * block_size, num_kv_heads, head_dim, device="cuda", dtype=torch.bfloat16)
        v_orig = torch.randn(2 * block_size, num_kv_heads, head_dim, device="cuda", dtype=torch.bfloat16)
        slots_src = torch.arange(2 * block_size, 4 * block_size, device="cuda", dtype=torch.int64)
        pool.kv_write_and_index(k_orig, v_orig, slots_src)

        q = torch.randn(1, num_q_heads, head_dim, device="cuda", dtype=torch.bfloat16)
        bt_src = torch.tensor([[2, 3]], device="cuda", dtype=torch.int32)
        seq_idx = torch.tensor([0], device="cuda", dtype=torch.int32)
        pos = torch.tensor([2 * block_size - 1], device="cuda", dtype=torch.int32)
        scale = 1.0 / math.sqrt(head_dim)

        out_src = torch.empty_like(q)
        pool.paged_sparse_attention(
            q, bt_src, seq_idx, pos,
            selected_logical_pages=None,
            selected_counts=None,
            softmax_scale=scale,
            output=out_src,
            split_k=0,
            enable_promotion=True,
        )

        # CoW copy blocks [2, 3] -> [10, 11]
        src_ids = torch.tensor([2, 3], device="cuda", dtype=torch.int32)
        dst_ids = torch.tensor([10, 11], device="cuda", dtype=torch.int32)
        pool.copy_blocks(src_ids, dst_ids)

        # Overwrite source blocks [2, 3] with zeros to prove dst [10, 11] is fully independent
        pool.kv_write_and_index(torch.zeros_like(k_orig), torch.zeros_like(v_orig), slots_src)

        bt_dst = torch.tensor([[10, 11]], device="cuda", dtype=torch.int32)
        out_dst = torch.empty_like(q)
        pool.paged_sparse_attention(
            q, bt_dst, seq_idx, pos,
            selected_logical_pages=None,
            selected_counts=None,
            softmax_scale=scale,
            output=out_dst,
            split_k=0,
            enable_promotion=True,
        )
        torch.cuda.synchronize()
        assert torch.allclose(out_dst, out_src, atol=1e-3, rtol=1e-3), (
            f"CoW copy_blocks mismatch for {kv_format}: max_diff={(out_dst - out_src).abs().max().item():.5f}"
        )

        # Also verify copied landmarks match by running universal page selection on dst
        sel_pages = torch.full((1, num_kv_heads, 2), -1, dtype=torch.int32, device="cuda")
        sel_counts = torch.zeros((1, num_kv_heads), dtype=torch.int32, device="cuda")
        pool.select_pages_universal(
            q, bt_dst, seq_idx, pos,
            sink_pages=0,
            window_pages=0,
            top_k_pages=2,
            dense_threshold_pages=0,
            selected_logical_pages=sel_pages,
            selected_counts=sel_counts,
        )
        torch.cuda.synchronize()
        assert int(sel_counts[0, 0].item()) == 2
        assert set(sel_pages[0, 0, :2].cpu().tolist()) == {0, 1}
    finally:
        pool.close()


def test_nvfp4_native_ptx_and_quiet_v_scaled_parity():
    """Verify SM120a native FP4 PTX diagnostic and NVFP4 / NVFP4_SCALED parity (incl. quiet V)."""
    from l0xre_kv import _C

    cc = torch.cuda.get_device_capability(0)
    if cc[0] >= 10:
        assert _C.has_native_fp4_ptx(0) is True, (
            "Blackwell build must compile with SM120a native FP4 PTX enabled"
        )

    torch.manual_seed(123)
    device = torch.device("cuda:0")
    for head_dim in (64, 128, 256):
        block_size, num_pages = 16, 16
        seq_len = block_size * num_pages
        num_kv_heads, num_q_heads = 2, 8
        q = torch.randn(4, num_q_heads, head_dim, device=device, dtype=torch.bfloat16)
        k = torch.randn(seq_len, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16)
        v_norm = torch.randn(seq_len, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16)
        v_quiet = v_norm * 1e-4
        scale = 1.0 / math.sqrt(head_dim)
        q_seq = torch.zeros(4, dtype=torch.int32, device=device)
        q_pos = torch.arange(seq_len - 4, seq_len, dtype=torch.int32, device=device)
        bt = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
        slots = torch.arange(seq_len, dtype=torch.int64, device=device)

        ref_norm = reference_paged_sdpa(q, k.unsqueeze(0), v_norm.unsqueeze(0), q_seq, q_pos, scale)
        ref_quiet = reference_paged_sdpa(q, k.unsqueeze(0), v_quiet.unsqueeze(0), q_seq, q_pos, scale)

        for fmt in ("nvfp4", "nvfp4_scaled"):
            pool = L0xRELayerPool(L0xREPoolConfig(
                device_id=0, num_blocks=num_pages + 4, block_size=block_size,
                num_kv_heads=num_kv_heads, head_dim=head_dim, kv_format=fmt,
                hot_blocks=num_pages + 4, pin_blocks=0, enable_landmarks=False,
            ))
            try:
                pool.kv_write_and_index(k, v_norm, slots)
                out = torch.empty_like(q)
                pool.paged_sparse_attention(
                    q, bt, q_seq, q_pos, selected_logical_pages=None, selected_counts=None,
                    softmax_scale=scale, output=out, split_k=1,
                )
                torch.cuda.synchronize()
                cos = F.cosine_similarity(out.float().flatten(), ref_norm.float().flatten(), dim=0).item()
                assert cos > 0.985, f"{fmt} D={head_dim} normal-scale cos={cos:.5f}"

                if fmt == "nvfp4_scaled":
                    pool.kv_write_and_index(k, v_quiet, slots)
                    pool.paged_sparse_attention(
                        q, bt, q_seq, q_pos, selected_logical_pages=None, selected_counts=None,
                        softmax_scale=scale, output=out, split_k=1,
                    )
                    torch.cuda.synchronize()
                    cos_q = F.cosine_similarity(out.float().flatten(), ref_quiet.float().flatten(), dim=0).item()
                    assert cos_q > 0.985, f"nvfp4_scaled D={head_dim} quiet-V cos={cos_q:.5f}"
            finally:
                pool.close()


def test_prefill_protect_decode_admission_and_writeback_dma():
    """Verify WS2 protect_decode keeps hotness>=4 decode blocks resident across bulk prefill,
    and WS4 write-back coalesced burst flush guarantees immediate host-RAM coherence."""
    torch.manual_seed(2026)
    device = torch.device("cuda:0")
    block_size, num_kv_heads, num_q_heads, head_dim = 16, 2, 8, 128
    # 1 set x 4 ways (hot_blocks=4, pin_blocks=0) -> ALL blocks map to set 0!
    pool = L0xRELayerPool(L0xREPoolConfig(
        device_id=0, num_blocks=64, block_size=block_size,
        num_kv_heads=num_kv_heads, head_dim=head_dim, kv_format="bf16",
        hot_blocks=4, pin_blocks=0, hot_ways=4, enable_landmarks=False,
    ))
    try:
        # Step 1: Write blocks 0..3 (decode working set) and attend 4x to bump hotness >= 4
        k4 = torch.randn(4 * block_size, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16)
        v4 = torch.randn(4 * block_size, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16)
        pool.kv_write_and_index(k4, v4, torch.arange(4 * block_size, dtype=torch.int64, device=device), admit_mode=0)

        q = torch.randn(1, num_q_heads, head_dim, device=device, dtype=torch.bfloat16)
        bt = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device)
        q_seq = torch.zeros(1, dtype=torch.int32, device=device)
        q_pos = torch.tensor([4 * block_size - 1], dtype=torch.int32, device=device)
        out = torch.empty_like(q)
        scale = 1.0 / math.sqrt(head_dim)
        for _ in range(4):
            pool.paged_sparse_attention(
                q, bt, q_seq, q_pos, selected_logical_pages=None, selected_counts=None,
                softmax_scale=scale, output=out, split_k=1, enable_promotion=True,
            )

        # Step 2: Stream 32 prefill blocks (blocks 8..39) with protect_decode (admit_mode=1)
        k_pre = torch.randn(32 * block_size, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16)
        v_pre = torch.randn(32 * block_size, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16)
        pre_slots = torch.arange(8 * block_size, 40 * block_size, dtype=torch.int64, device=device)
        pool.kv_write_and_index(k_pre, v_pre, pre_slots, admit_mode=1)

        # Step 3: Re-attend decode blocks 0..3 -> must be 100% hot hits (0 misses)!
        pool.reset_stats()
        pool.paged_sparse_attention(
            q, bt, q_seq, q_pos, selected_logical_pages=None, selected_counts=None,
            softmax_scale=scale, output=out, split_k=1, enable_promotion=False,
        )
        torch.cuda.synchronize()
        st = pool.stats()
        assert st["hits"] > 0 and st["misses"] == 0, (
            f"protect_decode failed: active decode blocks were evicted ({st})"
        )

        # Step 4: Verify WS4 write-back DMA flush (admit_mode=0 | 0x100) host-RAM coherence!
        k_wb = torch.randn(4 * block_size, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16)
        v_wb = torch.randn(4 * block_size, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16)
        wb_slots = torch.arange(44 * block_size, 48 * block_size, dtype=torch.int64, device=device)
        pool.kv_write_and_index(k_wb, v_wb, wb_slots, admit_mode=0x100)
        # Invalidate hot cache so the subsequent attention MUST read from host RAM!
        pool.invalidate_blocks(torch.tensor([44, 45, 46, 47], dtype=torch.int32, device=device))
        bt_wb = torch.tensor([[44, 45, 46, 47]], dtype=torch.int32, device=device)
        out_wb = torch.empty_like(q)
        pool.paged_sparse_attention(
            q, bt_wb, q_seq, q_pos, selected_logical_pages=None, selected_counts=None,
            softmax_scale=scale, output=out_wb, split_k=1, enable_promotion=False,
        )
        ref_wb = reference_paged_sdpa(q, k_wb.unsqueeze(0), v_wb.unsqueeze(0), q_seq, q_pos, scale)
        torch.cuda.synchronize()
        assert (out_wb.float() - ref_wb.float()).abs().max().item() < 2e-2
    finally:
        pool.close()


@pytest.mark.parametrize("head_dim,num_q_heads,num_kv_heads", [(64, 4, 4), (128, 16, 4), (256, 16, 2)])
@pytest.mark.parametrize("kv_format", ["bf16", "fp8", "nvfp4_scaled"])
@pytest.mark.parametrize("use_sparse", [False, True])
def test_universal_qtiled_prefill_bf16_tensorcore_parity(
    head_dim: int, num_q_heads: int, num_kv_heads: int, kv_format: str, use_sparse: bool
):
    """Verify WS3 universal Q-tiled BF16 Tensor Core prefill (num_queries >= 16)
    across HEAD_DIM={64,128,256}, GQA={1,4,8}, mixed 2-seq batch, dense & sparse."""
    torch.manual_seed(314)
    device = torch.device("cuda:0")
    block_size = 16
    seq0, seq1 = 192, 128  # 12 + 8 pages = 20 pages total
    n_pages = (seq0 + seq1) // block_size
    pool = L0xRELayerPool(L0xREPoolConfig(
        device_id=0, num_blocks=n_pages + 8, block_size=block_size,
        num_kv_heads=num_kv_heads, head_dim=head_dim, kv_format=kv_format,
        hot_blocks=12, pin_blocks=2, hot_ways=4, enable_landmarks=True,
    ))
    try:
        k0 = torch.randn(seq0, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.4
        v0 = torch.randn(seq0, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.4
        k1 = torch.randn(seq1, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.4
        v1 = torch.randn(seq1, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.4

        # Non-contiguous physical page assignment
        p0 = [i * 2 for i in range(seq0 // block_size)]
        p1 = [i * 2 + 1 for i in range(seq1 // block_size)]
        slots0 = torch.tensor([pb * block_size + off for pb in p0 for off in range(block_size)], dtype=torch.int64, device=device)
        slots1 = torch.tensor([pb * block_size + off for pb in p1 for off in range(block_size)], dtype=torch.int64, device=device)
        pool.kv_write_and_index(k0, v0, slots0)
        pool.kv_write_and_index(k1, v1, slots1)

        # Mixed-request Q batch of 40 queries (2 full 16-row tiles + 8-row partial tail!)
        nq0, nq1 = 23, 17
        nq = nq0 + nq1
        q = torch.randn(nq, num_q_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.4
        q_seq = torch.cat([torch.zeros(nq0, dtype=torch.int32, device=device), torch.ones(nq1, dtype=torch.int32, device=device)])
        q_pos = torch.cat([
            torch.arange(seq0 - nq0, seq0, dtype=torch.int32, device=device),
            torch.arange(seq1 - nq1, seq1, dtype=torch.int32, device=device),
        ])
        max_b = max(len(p0), len(p1))
        bt = torch.full((2, max_b), -1, dtype=torch.int32, device=device)
        bt[0, : len(p0)] = torch.tensor(p0, dtype=torch.int32, device=device)
        bt[1, : len(p1)] = torch.tensor(p1, dtype=torch.int32, device=device)

        scale = 1.0 / math.sqrt(head_dim)
        sel_pages = None
        sel_counts = None
        if use_sparse:
            # Select ALL pages via dense_threshold_pages so sparse hash-union path matches dense ref exactly
            max_sel = max_b
            sel_pages = torch.full((nq, num_kv_heads, max_sel), -1, dtype=torch.int32, device=device)
            sel_counts = torch.zeros((nq, num_kv_heads), dtype=torch.int32, device=device)
            pool.select_pages_universal(
                q, bt, q_seq, q_pos,
                sink_pages=2, window_pages=4, top_k_pages=max_sel,
                dense_threshold_pages=max_sel,
                selected_logical_pages=sel_pages,
                selected_counts=sel_counts,
            )

        out = torch.empty_like(q)
        pool.paged_sparse_attention(
            q, bt, q_seq, q_pos,
            selected_logical_pages=sel_pages,
            selected_counts=sel_counts,
            softmax_scale=scale,
            output=out,
            split_k=1,
            enable_promotion=False,
        )
        torch.cuda.synchronize()

        # Reference SDPA per sequence
        ref0 = reference_paged_sdpa(q[:nq0], k0.unsqueeze(0), v0.unsqueeze(0), torch.zeros(nq0, dtype=torch.int32, device=device), q_pos[:nq0], scale)
        ref1 = reference_paged_sdpa(q[nq0:], k1.unsqueeze(0), v1.unsqueeze(0), torch.zeros(nq1, dtype=torch.int32, device=device), q_pos[nq0:], scale)
        ref = torch.cat([ref0, ref1], dim=0)

        cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
        max_abs = (out.float() - ref.float()).abs().max().item()
        if kv_format == "bf16":
            assert cos > 0.99995 and max_abs < 2.5e-2, f"BF16 mismatch: cos={cos:.6f} max_abs={max_abs:.4f}"
        elif kv_format == "fp8":
            assert cos > 0.998, f"FP8 mismatch: cos={cos:.6f}"
        else:
            assert cos > 0.985, f"NVFP4_SCALED mismatch: cos={cos:.6f}"
    finally:
        pool.close()


def test_universal_qtiled_hash_overflow_and_auto_splitk():
    """Adversarial stress: force universal Q-tiled hash-union overflow (16 distinct reqs x 180 pages
    = 2880 unique pages > 2048 HT) with auto split_k=0 and verify exact BF16 SDPA parity."""
    torch.manual_seed(777)
    device = torch.device("cuda:0")
    block_size = 16
    num_reqs = 16
    pages_per_req = 180  # 16 * 180 = 2880 > UPREFILL_HT_SIZE (2048)
    seq_len = pages_per_req * block_size
    num_kv_heads, num_q_heads, head_dim = 2, 8, 64
    total_blocks = num_reqs * pages_per_req
    pool = L0xRELayerPool(L0xREPoolConfig(
        device_id=0, num_blocks=total_blocks + 8, block_size=block_size,
        num_kv_heads=num_kv_heads, head_dim=head_dim, kv_format="bf16",
        hot_blocks=32, pin_blocks=4, hot_ways=4, enable_landmarks=False,
    ))
    try:
        k_all = torch.randn(num_reqs, seq_len, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.25
        v_all = torch.randn(num_reqs, seq_len, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.25
        bt = torch.arange(total_blocks, dtype=torch.int32, device=device).view(num_reqs, pages_per_req)
        slots = torch.arange(total_blocks * block_size, dtype=torch.int64, device=device)
        pool.kv_write_and_index(k_all.reshape(-1, num_kv_heads, head_dim), v_all.reshape(-1, num_kv_heads, head_dim), slots)

        q = torch.randn(num_reqs, num_q_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.25
        q_seq = torch.arange(num_reqs, dtype=torch.int32, device=device)
        q_pos = torch.full((num_reqs,), seq_len - 1, dtype=torch.int32, device=device)
        sel_pages = (
            torch.arange(pages_per_req, dtype=torch.int32, device=device)
            .view(1, 1, pages_per_req)
            .expand(num_reqs, num_kv_heads, pages_per_req)
            .contiguous()
        )
        sel_counts = torch.full((num_reqs, num_kv_heads), pages_per_req, dtype=torch.int32, device=device)

        scale = 1.0 / math.sqrt(head_dim)
        out = torch.empty_like(q)
        ref = reference_paged_sdpa(q, k_all, v_all, q_seq, q_pos, scale)
        for sk_test in (1, 0):  # sk=1 forces Q-tiled HT overflow fallback; sk=0 exercises multi-req auto Split-K
            out.zero_()
            pool.paged_sparse_attention(
                q, bt, q_seq, q_pos,
                selected_logical_pages=sel_pages,
                selected_counts=sel_counts,
                softmax_scale=scale,
                output=out,
                split_k=sk_test,
                enable_promotion=False,
            )
            torch.cuda.synchronize()
            cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
            max_abs = (out.float() - ref.float()).abs().max().item()
            assert cos > 0.99995 and max_abs < 2.5e-2, f"Overflow/auto-sk (sk={sk_test}) mismatch: cos={cos:.6f} max_abs={max_abs:.4f}"
    finally:
        pool.close()


@pytest.mark.parametrize("num_q_heads,num_kv_heads", [(6, 2), (24, 2)])  # GQA=3 and GQA=12 (q_tiles=2!)
@pytest.mark.parametrize("kv_format", ["bf16", "nvfp4", "nvfp4_scaled"])
def test_universal_qtiled_ragged_gqa_and_mixed_prefill_decode(num_q_heads: int, num_kv_heads: int, kv_format: str):
    """Adversarial stress: non-power-of-two GQA (3, 12 -> multi-q_tile), non-multiple-of-16 query count (37),
    mixed 1 long prefill + 12 single-token decodes in one forward pass with auto split_k=0."""
    torch.manual_seed(909)
    device = torch.device("cuda:0")
    block_size = 16
    head_dim = 128
    num_reqs = 13
    seq_lens = [112] + [32 + (i % 4) * 16 for i in range(12)]
    max_pages = max(seq_lens) // block_size
    total_pages = sum(s // block_size for s in seq_lens)

    pool = L0xRELayerPool(L0xREPoolConfig(
        device_id=0, num_blocks=total_pages + 8, block_size=block_size,
        num_kv_heads=num_kv_heads, head_dim=head_dim, kv_format=kv_format,
        hot_blocks=16, pin_blocks=2, hot_ways=4, enable_landmarks=True,
    ))
    try:
        bt = torch.full((num_reqs, max_pages), -1, dtype=torch.int32, device=device)
        ks, vs = [], []
        cur_blk = 0
        for r, sl in enumerate(seq_lens):
            npages = sl // block_size
            k_r = torch.randn(sl, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.35
            v_r = torch.randn(sl, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.35
            ks.append(k_r)
            vs.append(v_r)
            pblks = list(range(cur_blk, cur_blk + npages))
            bt[r, :npages] = torch.tensor(pblks, dtype=torch.int32, device=device)
            slots = torch.arange(cur_blk * block_size, (cur_blk + npages) * block_size, dtype=torch.int64, device=device)
            pool.kv_write_and_index(k_r, v_r, slots)
            cur_blk += npages

        # 25 prefill queries for req 0 + 1 decode query each for reqs 1..12 => 37 queries total
        q_seq_list = [0] * 25 + list(range(1, num_reqs))
        q_pos_list = list(range(seq_lens[0] - 25, seq_lens[0])) + [seq_lens[r] - 1 for r in range(1, num_reqs)]
        nq = len(q_seq_list)
        q = torch.randn(nq, num_q_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.35
        q_seq = torch.tensor(q_seq_list, dtype=torch.int32, device=device)
        q_pos = torch.tensor(q_pos_list, dtype=torch.int32, device=device)
        scale = 1.0 / math.sqrt(head_dim)

        out = torch.empty_like(q)
        pool.paged_sparse_attention(
            q, bt, q_seq, q_pos,
            selected_logical_pages=None, selected_counts=None,
            softmax_scale=scale, output=out, split_k=0, enable_promotion=True,
        )
        torch.cuda.synchronize()

        refs = []
        refs.append(reference_paged_sdpa(q[:25], ks[0].unsqueeze(0), vs[0].unsqueeze(0), torch.zeros(25, dtype=torch.int32, device=device), q_pos[:25], scale))
        for r in range(1, num_reqs):
            qi = 25 + (r - 1)
            refs.append(reference_paged_sdpa(q[qi:qi + 1], ks[r].unsqueeze(0), vs[r].unsqueeze(0), torch.zeros(1, dtype=torch.int32, device=device), q_pos[qi:qi + 1], scale))
        ref = torch.cat(refs, dim=0)

        cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
        min_cos = 0.9999 if kv_format == "bf16" else 0.98
        assert torch.isfinite(out).all(), "Non-finite output!"
        assert cos > min_cos, f"Ragged GQA mismatch ({kv_format}, q={num_q_heads}/kv={num_kv_heads}): cos={cos:.6f}"
    finally:
        pool.close()


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("kv_format", ["nvfp4", "nvfp4_scaled"])
def test_nvfp4_extreme_numerics_zero_outlier_subnormal(head_dim: int, kv_format: str):
    """Verify NVFP4 and NVFP4_SCALED never produce NaN/Inf on zero rows, extreme outliers, or subnormals."""
    device = torch.device("cuda:0")
    block_size = 16
    num_kv_heads, num_q_heads = 2, 4
    pool = L0xRELayerPool(L0xREPoolConfig(
        device_id=0, num_blocks=8, block_size=block_size,
        num_kv_heads=num_kv_heads, head_dim=head_dim, kv_format=kv_format,
        hot_blocks=4, pin_blocks=1, hot_ways=4, enable_landmarks=True,
    ))
    try:
        k = torch.zeros(block_size, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16)
        v = torch.zeros(block_size, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16)
        # Row 0: all zeros
        # Row 1: extreme outlier + tiny quiet values
        k[1, :, 0] = 512.0
        k[1, :, 1:] = 1e-3
        v[1, :, 0] = -512.0
        v[1, :, 1:] = 1e-3
        # Row 2: pure tiny subnormals
        k[2] = 1e-5
        v[2] = -1e-5
        # Rows 3..15: normal random
        torch.manual_seed(42)
        k[3:] = torch.randn(block_size - 3, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.5
        v[3:] = torch.randn(block_size - 3, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.5

        slots = torch.arange(block_size, dtype=torch.int64, device=device)
        pool.kv_write_and_index(k, v, slots)

        q = torch.randn(1, num_q_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.1
        bt = torch.tensor([[0]], dtype=torch.int32, device=device)
        q_seq = torch.tensor([0], dtype=torch.int32, device=device)
        q_pos = torch.tensor([block_size - 1], dtype=torch.int32, device=device)
        out = torch.empty_like(q)
        pool.paged_sparse_attention(
            q, bt, q_seq, q_pos, selected_logical_pages=None, selected_counts=None,
            softmax_scale=1.0 / math.sqrt(head_dim), output=out, split_k=1, enable_promotion=False,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out).all(), f"NaN/Inf in {kv_format} D={head_dim} extreme test!"
    finally:
        pool.close()


@pytest.mark.parametrize("kv_format", ["nvfp4", "nvfp4_scaled"])
def test_cuda_graph_capture_and_replay_nvfp4(kv_format: str):
    """Verify full CUDA graph capture & multi-step replay stability for NVFP4/NVFP4_SCALED."""
    torch.manual_seed(555)
    device = torch.device("cuda:0")
    block_size = 16
    num_kv_heads, num_q_heads, head_dim = 2, 8, 128
    pool = L0xRELayerPool(L0xREPoolConfig(
        device_id=0, num_blocks=32, block_size=block_size,
        num_kv_heads=num_kv_heads, head_dim=head_dim, kv_format=kv_format,
        hot_blocks=16, pin_blocks=2, hot_ways=4, enable_landmarks=True,
    ))
    try:
        # Prefill 4 blocks eagerly
        k_init = torch.randn(4 * block_size, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.3
        v_init = torch.randn(4 * block_size, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.3
        pool.kv_write_and_index(k_init, v_init, torch.arange(4 * block_size, dtype=torch.int64, device=device))

        # Static graph buffers for 1-token decode step
        k_tok = torch.randn(1, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.3
        v_tok = torch.randn(1, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.3
        q_tok = torch.randn(1, num_q_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.3
        slot_buf = torch.tensor([4 * block_size], dtype=torch.int64, device=device)
        bt = torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.int32, device=device)
        q_seq = torch.tensor([0], dtype=torch.int32, device=device)
        q_pos = torch.tensor([4 * block_size], dtype=torch.int32, device=device)
        out_g = torch.empty_like(q_tok)
        scale = 1.0 / math.sqrt(head_dim)

        # Warmup on capture stream
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            pool.kv_write_and_index(k_tok, v_tok, slot_buf, admit_mode=0)
            pool.paged_sparse_attention(
                q_tok, bt, q_seq, q_pos, selected_logical_pages=None, selected_counts=None,
                softmax_scale=scale, output=out_g, split_k=1, enable_promotion=True,
            )
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            pool.kv_write_and_index(k_tok, v_tok, slot_buf, admit_mode=0)
            pool.paged_sparse_attention(
                q_tok, bt, q_seq, q_pos, selected_logical_pages=None, selected_counts=None,
                softmax_scale=scale, output=out_g, split_k=1, enable_promotion=True,
            )

        # Replay 10 steps advancing slot/pos each turn and verify exact parity vs eager!
        for step in range(1, 11):
            k_tok.normal_(0, 0.3)
            v_tok.normal_(0, 0.3)
            q_tok.normal_(0, 0.3)
            slot_buf.fill_(4 * block_size + step)
            q_pos.fill_(4 * block_size + step)
            g.replay()
            torch.cuda.synchronize()
            out_eager = torch.empty_like(q_tok)
            pool.paged_sparse_attention(
                q_tok, bt, q_seq, q_pos, selected_logical_pages=None, selected_counts=None,
                softmax_scale=scale, output=out_eager, split_k=1, enable_promotion=False,
            )
            torch.cuda.synchronize()
            assert torch.equal(out_g, out_eager), f"CUDA graph replay mismatch at step {step} ({kv_format})"
    finally:
        pool.close()


@pytest.mark.parametrize("kv_format", ["q4_0", "nvfp4_scaled"])
@pytest.mark.parametrize("split_k", [0, 16, 32])
def test_decode_16user_dispatch_splitk_and_block128(kv_format: str, split_k: int):
    """Verify 16-user single-token decode (num_queries=16 >= UPREFILL_QT) with max_query_len=1,
    block_size=128, and Split-K up to 32 skips prefill Q-tiling and matches reference SDPA."""
    torch.manual_seed(777)
    device = torch.device("cuda:0")
    block_size = 128
    num_kv_heads, num_q_heads, head_dim = 4, 16, 128
    num_seqs = 16
    seq_len = 2560  # 20 pages of bs=128 per req
    pages_per_req = seq_len // block_size
    total_pages = num_seqs * pages_per_req

    pool = L0xRELayerPool(L0xREPoolConfig(
        device_id=0,
        num_blocks=total_pages + 16,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_format=kv_format,
        hot_blocks=64,
        pin_blocks=8,
        hot_ways=4,
        enable_landmarks=True,
    ))
    try:
        ks = [torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.25 for _ in range(num_seqs)]
        vs = [torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.25 for _ in range(num_seqs)]
        block_tables, _ = populate_ragged_pool(pool, ks, vs, block_size, permute_blocks=True)

        q = torch.randn(num_seqs, num_q_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.25
        q_seq = torch.arange(num_seqs, dtype=torch.int32, device=device)
        q_pos = torch.full((num_seqs,), seq_len - 1, dtype=torch.int32, device=device)
        out = torch.empty_like(q)
        scale = 1.0 / math.sqrt(head_dim)

        pool.paged_sparse_attention(
            q,
            block_tables,
            q_seq,
            q_pos,
            selected_logical_pages=None,
            selected_counts=None,
            softmax_scale=scale,
            output=out,
            split_k=split_k,
            enable_promotion=False,
            max_query_len=1,
        )
        k_stack = torch.stack(ks, dim=0)
        v_stack = torch.stack(vs, dim=0)
        ref = reference_paged_sdpa(q, k_stack, v_stack, q_seq, q_pos, scale)
        torch.cuda.synchronize()

        cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
        min_cos = 0.985 if kv_format == "q4_0" else 0.987
        assert torch.isfinite(out).all()
        assert cos > min_cos, f"Expected cos > {min_cos} for {kv_format} split_k={split_k}, got {cos:.5f}"
    finally:
        pool.close()
