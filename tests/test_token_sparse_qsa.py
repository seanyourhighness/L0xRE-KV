# Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
"""Numerical parity & hot-cache tests for token-indexed QSA attention (exact Qwen4-35B-A3B geometry).

Run once RTX 5090 is free (after rebuilding l0xre_kv._C to include token_sparse_attention.cu):
    .venv/bin/python -m pytest -v tests/test_token_sparse_qsa.py
"""

from __future__ import annotations

import math
import pytest
import torch
import torch.nn.functional as F

from l0xre_kv import L0xRELayerPool, L0xREPoolConfig


def reference_qwen4_qsa(
    query: torch.Tensor,          # [N, H_q, D]
    k_seqs: list[torch.Tensor],   # list of [L_s, H_kv, D]
    v_seqs: list[torch.Tensor],
    selected_tokens: torch.Tensor,# [N, TOPK]
    valid_counts: torch.Tensor,   # [N]
    token_to_req: torch.Tensor,   # [N]
    output_gate: torch.Tensor,    # [N, H_q, D]
    scale: float,
) -> torch.Tensor:
    num_q, h_q, d = query.shape
    h_kv = k_seqs[0].shape[1]
    gqa = h_q // h_kv
    out = torch.zeros((num_q, h_q, d), dtype=torch.bfloat16, device=query.device)

    for r in range(num_q):
        req = int(token_to_req[r].item())
        vc = int(valid_counts[r].item())
        toks = selected_tokens[r, :vc]
        toks = toks[toks >= 0]
        if toks.numel() == 0:
            continue
        q = query[r].float()
        k = k_seqs[req][toks].float().repeat_interleave(gqa, dim=1)
        v = v_seqs[req][toks].float().repeat_interleave(gqa, dim=1)
        scores = torch.einsum("hd,lhd->hl", q, k) * scale
        probs = torch.softmax(scores, dim=-1)
        attn = torch.einsum("hl,lhd->hd", probs, v).to(torch.bfloat16)
        gated = attn.float() * torch.sigmoid(output_gate[r].float())
        out[r] = gated.to(torch.bfloat16)
    return out


@pytest.mark.parametrize("kv_format", ["bf16", "fp8", "q4_0"])
@pytest.mark.parametrize("split_k", [1, 4])
def test_qwen4_qsa_token_sparse_parity(kv_format: str, split_k: int):
    """Exact Qwen4-35B-A3B QSA geometry: H_q=16, H_kv=2, head_dim=256, 4-token quads, sigmoid output_gate."""
    torch.manual_seed(2026)
    device = torch.device("cuda:0")
    block_size = 16
    num_q_heads, num_kv_heads, head_dim = 16, 2, 256
    seq_lens = [1024, 1536, 768]
    max_pages = max(seq_lens) // block_size
    total_pages = sum(seq_lens) // block_size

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
        enable_landmarks=False,  # Native Qwen4 QSA indexer handles selection -> zero landmark VRAM!
        host_headroom_bytes=256 << 20,
    ))
    try:
        k_seqs = [torch.randn(L, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.4 for L in seq_lens]
        v_seqs = [torch.randn(L, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.4 for L in seq_lens]

        # Non-contiguous physical pages across all 3 sequences
        perm = torch.randperm(pool.cfg.num_blocks, generator=torch.Generator().manual_seed(99))[:total_pages].tolist()
        block_tables = torch.full((len(seq_lens), max_pages), -1, dtype=torch.int32, device=device)
        cursor = 0
        for s, (k, v) in enumerate(zip(k_seqs, v_seqs)):
            npages = k.shape[0] // block_size
            blks = perm[cursor : cursor + npages]
            cursor += npages
            block_tables[s, :npages] = torch.tensor(blks, dtype=torch.int32, device=device)
            slots = torch.tensor(
                [blks[t // block_size] * block_size + (t % block_size) for t in range(k.shape[0])],
                dtype=torch.int64,
                device=device,
            )
            pool.kv_write_and_index(k.contiguous(), v.contiguous(), slots)

        # Build Qwen4-style packed [num_queries, TOPK + 1] quad selections (with valid_counts & -1 sentinels)
        num_queries = 6
        topk = 256
        packed = torch.full((num_queries, topk + 1), -1, dtype=torch.int32, device=device)
        token_to_req = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int32, device=device)
        vcs = [256, 200, 128, 64, 240, 160]
        for r in range(num_queries):
            req = int(token_to_req[r].item())
            vc = vcs[r]
            n_quads = vc // 4
            max_quad = seq_lens[req] // 4
            chosen_quads = torch.randperm(max_quad)[:n_quads]
            toks = (chosen_quads.unsqueeze(1) * 4 + torch.arange(4)).reshape(-1).to(torch.int32)
            packed[r, :vc] = toks.to(device)
            packed[r, topk] = vc

        query = torch.randn(num_queries, num_q_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.4
        output_gate = torch.randn(num_queries, num_q_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.8
        scale = 1.0 / math.sqrt(head_dim)

        ref = reference_qwen4_qsa(
            query, k_seqs, v_seqs, packed[:, :-1], packed[:, -1], token_to_req, output_gate, scale
        )

        # Cold pass (host RAM -> promotes to 4-way VRAM hot cache)
        out_cold = torch.empty_like(query)
        pool.paged_token_sparse_attention(
            query,
            packed[:, :-1],  # tests non-contiguous row stride (selected_stride = topk + 1)!
            valid_counts=packed[:, -1].contiguous(),
            block_tables=block_tables,
            token_to_req=token_to_req,
            output_gate=output_gate,
            softmax_scale=scale,
            output=out_cold,
            split_k=split_k,
            enable_promotion=True,
        )
        torch.cuda.synchronize()
        st_cold = pool.stats()
        assert st_cold["misses"] > 0 and st_cold["promotions"] > 0

        # Warm pass (hits 4-way VRAM hot cache)
        pool.reset_stats()
        out_warm = torch.empty_like(query)
        pool.paged_token_sparse_attention(
            query,
            packed[:, :-1],
            valid_counts=packed[:, -1].contiguous(),
            block_tables=block_tables,
            token_to_req=token_to_req,
            output_gate=output_gate,
            softmax_scale=scale,
            output=out_warm,
            split_k=split_k,
            enable_promotion=True,
        )
        torch.cuda.synchronize()
        st_warm = pool.stats()
        assert st_warm["hits"] > 0

        cos_cold = F.cosine_similarity(out_cold.float().flatten(), ref.float().flatten(), dim=0).item()
        cos_warm = F.cosine_similarity(out_warm.float().flatten(), ref.float().flatten(), dim=0).item()
        assert (out_cold.float() - out_warm.float()).abs().max().item() < 1e-2

        if kv_format == "bf16":
            assert cos_cold > 0.9999 and cos_warm > 0.9999
            assert (out_cold.float() - ref.float()).abs().max().item() < 2.5e-2
        elif kv_format == "fp8":
            assert cos_cold > 0.998 and cos_warm > 0.998
        else:
            assert cos_cold > 0.985 and cos_warm > 0.985
    finally:
        pool.close()


@pytest.mark.parametrize("kv_format", ["bf16", "fp8", "q4_0"])
def test_qwen4_qsa_compressed_blocks_with_causal_tail(kv_format: str):
    """Verify vLLM 0.36+ compressed-block QSA mode (compress_ratio=4 + open-group causal tail)."""
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    h_q, h_kv, head_dim, block_size = 16, 2, 256, 64
    seq_len = 1027  # non-multiple of 4 -> 256 complete blocks + 3-token open-group tail
    n_blocks = (seq_len + block_size - 1) // block_size + 2

    pool = L0xRELayerPool(L0xREPoolConfig(
        device_id=0,
        num_blocks=n_blocks,
        block_size=block_size,
        num_kv_heads=h_kv,
        head_dim=head_dim,
        kv_format=kv_format,
        hot_blocks=16,
        pin_blocks=4,
        hot_ways=4,
        enable_landmarks=False,
        host_headroom_bytes=256 << 20,
    ))
    try:
        k = torch.randn(seq_len, h_kv, head_dim, device=device, dtype=torch.bfloat16) * 0.4
        v = torch.randn(seq_len, h_kv, head_dim, device=device, dtype=torch.bfloat16) * 0.4
        pool.kv_write_and_index(k, v, torch.arange(seq_len, device=device, dtype=torch.int64))

        q = torch.randn(2, h_q, head_dim, device=device, dtype=torch.bfloat16) * 0.4
        gate = torch.randn(2, h_q, head_dim, device=device, dtype=torch.bfloat16) * 0.8
        bt = torch.arange(n_blocks, device=device, dtype=torch.int32).unsqueeze(0)
        t2r = torch.zeros(2, device=device, dtype=torch.int32)
        positions = torch.tensor([seq_len - 1, 13], device=device, dtype=torch.int32)

        b0 = torch.randperm(256, device=device, dtype=torch.int32)[:64]
        b1 = torch.full((64,), -1, device=device, dtype=torch.int32)
        b1[:3] = torch.tensor([0, 1, 2], device=device, dtype=torch.int32)
        sel_blks = torch.stack([b0, b1], dim=0)

        scale = 1.0 / math.sqrt(head_dim)
        out = torch.empty_like(q)
        pool.paged_token_sparse_attention(
            q,
            sel_blks,
            valid_counts=positions,
            block_tables=bt,
            token_to_req=t2r,
            output_gate=gate,
            softmax_scale=scale,
            output=out,
            split_k=4,
            compress_ratio=4,
        )
        torch.cuda.synchronize()

        for r in range(2):
            pos = int(positions[r].item())
            s_len = pos + 1
            vis = s_len // 4
            cb = min(vis, 64)
            toks: list[int] = []
            for bi in sel_blks[r, :cb].tolist():
                if bi >= 0:
                    toks.extend(range(bi * 4, bi * 4 + 4))
            toks.extend(range(vis * 4, s_len))
            idx = torch.tensor(toks, device=device)
            kr = k[idx].float().repeat_interleave(h_q // h_kv, dim=1)
            vr = v[idx].float().repeat_interleave(h_q // h_kv, dim=1)
            scores = torch.einsum("hd,thd->ht", q[r].float(), kr) * scale
            probs = torch.softmax(scores, dim=-1)
            att = torch.einsum("ht,thd->hd", probs, vr).to(torch.bfloat16).float()
            ref = (att * torch.sigmoid(gate[r].float())).to(torch.bfloat16).float()
            cos = F.cosine_similarity(out[r].float().flatten(), ref.flatten(), dim=0).item()
            if kv_format == "bf16":
                assert cos > 0.99999
                assert (out[r].float() - ref).abs().max().item() < 2e-2
            elif kv_format == "fp8":
                assert cos > 0.998
            else:
                assert cos > 0.985
    finally:
        pool.close()


@pytest.mark.parametrize("kv_format", ["bf16", "fp8", "q4_0", "nvfp4", "nvfp4_scaled"])
def test_qwen4_qsa_qtiled_prefill_parity(kv_format: str):
    """Verify 16-query hash-union Q-tiled prefill (mixed-request boundary + partial last tile + causal tails)."""
    torch.manual_seed(7)
    device = torch.device("cuda:0")
    h_q, h_kv, head_dim, block_size = 16, 2, 256, 64
    seq_len = 2051  # 512 complete blocks + 3-token open-group tail
    n_blocks = (seq_len + block_size - 1) // block_size + 4

    pool = L0xRELayerPool(L0xREPoolConfig(
        device_id=0,
        num_blocks=n_blocks * 2,
        block_size=block_size,
        num_kv_heads=h_kv,
        head_dim=head_dim,
        kv_format=kv_format,
        hot_blocks=32,
        pin_blocks=4,
        hot_ways=4,
        enable_landmarks=False,
        host_headroom_bytes=256 << 20,
    ))
    try:
        k0 = torch.randn(seq_len, h_kv, head_dim, device=device, dtype=torch.bfloat16) * 0.4
        v0 = torch.randn(seq_len, h_kv, head_dim, device=device, dtype=torch.bfloat16) * 0.4
        k1 = torch.randn(seq_len, h_kv, head_dim, device=device, dtype=torch.bfloat16) * 0.4
        v1 = torch.randn(seq_len, h_kv, head_dim, device=device, dtype=torch.bfloat16) * 0.4
        pool.kv_write_and_index(k0, v0, torch.arange(seq_len, device=device, dtype=torch.int64))
        pool.kv_write_and_index(v0 * 0 + k1, v1, torch.arange(seq_len, device=device, dtype=torch.int64) + n_blocks * block_size)

        bt = torch.tensor(
            [list(range(n_blocks)), list(range(n_blocks, 2 * n_blocks))],
            device=device,
            dtype=torch.int32,
        )
        # 100 queries: req 0 = 0..54 (crosses tile boundary 48..63), req 1 = 55..99 (partial last tile 96..99)
        num_q = 100
        t2r = torch.cat([torch.zeros(55, dtype=torch.int32), torch.ones(45, dtype=torch.int32)]).to(device)
        pos = torch.cat([torch.arange(1000, 1055, dtype=torch.int32), torch.arange(500, 545, dtype=torch.int32)]).to(device)
        sel = torch.empty((num_q, 64), device=device, dtype=torch.int32)
        sel[:, :56] = torch.arange(56, device=device, dtype=torch.int32).unsqueeze(0)
        for r in range(num_q):
            start = 56 + (r % 17)
            sel[r, 56:] = torch.arange(start, start + 8, device=device, dtype=torch.int32)

        q = torch.randn(num_q, h_q, head_dim, device=device, dtype=torch.bfloat16) * 0.4
        gate = torch.randn(num_q, h_q, head_dim, device=device, dtype=torch.bfloat16) * 0.8
        out_qt = torch.empty_like(q)
        out_ref = torch.empty_like(q)
        scale = 1.0 / math.sqrt(head_dim)

        # split_k=1 -> Q-tiled prefill kernel; split_k=2 -> non-qtiled Split-K reference kernel
        pool.paged_token_sparse_attention(
            q, sel, valid_counts=pos, block_tables=bt, token_to_req=t2r,
            output_gate=gate, softmax_scale=scale, output=out_qt,
            split_k=1, enable_promotion=False, compress_ratio=4,
        )
        pool.paged_token_sparse_attention(
            q, sel, valid_counts=pos, block_tables=bt, token_to_req=t2r,
            output_gate=gate, softmax_scale=scale, output=out_ref,
            split_k=2, enable_promotion=False, compress_ratio=4,
        )
        torch.cuda.synchronize()
        cos = F.cosine_similarity(out_qt.float().flatten(), out_ref.float().flatten(), dim=0).item()
        max_diff = (out_qt.float() - out_ref.float()).abs().max().item()
        assert cos > 0.99995 and max_diff < 2e-2, f"Q-tiled mismatch: cos={cos}, max_diff={max_diff}"
    finally:
        pool.close()


def test_qwen4_qsa_qtiled_overflow_barrier_stress():
    """Regression test for CTA s_overflow barrier under >2048 unique blocks across 16 queries."""
    torch.manual_seed(99)
    device = torch.device("cuda:0")
    h_q, h_kv, head_dim, block_size, cr, topk = 16, 2, 256, 3264, 4, 512
    seq_len = 32768
    n_blocks = (seq_len + block_size - 1) // block_size + 2
    pool = L0xRELayerPool(L0xREPoolConfig(
        device_id=0,
        num_blocks=n_blocks,
        block_size=block_size,
        num_kv_heads=h_kv,
        head_dim=head_dim,
        kv_format="q4_0",
        hot_blocks=16,
        pin_blocks=4,
        hot_ways=4,
        enable_landmarks=False,
        host_headroom_bytes=256 << 20,
    ))
    try:
        k = torch.randn(seq_len, h_kv, head_dim, device=device, dtype=torch.bfloat16) * 0.4
        v = torch.randn(seq_len, h_kv, head_dim, device=device, dtype=torch.bfloat16) * 0.4
        pool.kv_write_and_index(k, v, torch.arange(seq_len, device=device, dtype=torch.int64))

        # 128 queries = 8 tiles x 2 kv heads = 16 CTAs, each tile forcing >2048 unique blocks
        N = 128
        q = torch.randn(N, h_q, head_dim, device=device, dtype=torch.bfloat16) * 0.4
        gate = torch.randn(N, h_q, head_dim, device=device, dtype=torch.bfloat16) * 0.5
        bt = torch.arange(n_blocks, device=device, dtype=torch.int32).unsqueeze(0)
        t2r = torch.zeros(N, device=device, dtype=torch.int32)
        pos = torch.arange(seq_len - N, seq_len, device=device, dtype=torch.int32)
        max_blk = (seq_len - N) // cr
        sel = torch.stack(
            [torch.randperm(max_blk, device=device, dtype=torch.int32)[:topk] for _ in range(N)],
            dim=0,
        )
        scale = 1.0 / math.sqrt(head_dim)
        out_ref = torch.empty_like(q)
        pool.paged_token_sparse_attention(
            q, sel, valid_counts=pos, block_tables=bt, token_to_req=t2r,
            output_gate=gate, softmax_scale=scale, output=out_ref,
            split_k=2, enable_promotion=False, compress_ratio=cr,
        )
        out_tc = torch.empty_like(q)
        for _ in range(10):
            pool.paged_token_sparse_attention(
                q, sel, valid_counts=pos, block_tables=bt, token_to_req=t2r,
                output_gate=gate, softmax_scale=scale, output=out_tc,
                split_k=1, enable_promotion=True, compress_ratio=cr,
            )
            torch.cuda.synchronize()
            assert not torch.isnan(out_tc).any(), "NaN detected under s_overflow stress!"
            cos = F.cosine_similarity(out_tc.float().flatten(), out_ref.float().flatten(), dim=0).item()
            assert cos > 0.9999, f"Overflow TC vs ref parity mismatch: cos={cos}"
    finally:
        pool.close()


@pytest.mark.parametrize("kv_format", ["bf16", "fp8", "q4_0", "nvfp4", "nvfp4_scaled"])
def test_spec_qtiled_splitk_parity_and_overflow(kv_format: str):
    """Verify SPEC_QT=8 Split-K Tensor Core kernel across k_splits=8/16/32,
    empty-split short contexts with causal tail, and adversarial single-split overflow."""
    torch.manual_seed(123)
    device = torch.device("cuda:0")
    h_q, h_kv, head_dim, block_size, cr = 16, 2, 256, 256, 4
    n_tok = 4096
    n_blocks = 32
    pool = L0xRELayerPool(L0xREPoolConfig(
        device_id=0,
        num_blocks=n_blocks,
        block_size=block_size,
        num_kv_heads=h_kv,
        head_dim=head_dim,
        kv_format=kv_format,
        hot_blocks=16,
        pin_blocks=4,
        hot_ways=4,
        enable_landmarks=False,
        host_headroom_bytes=256 << 20,
    ))
    try:
        k = torch.randn(n_tok, h_kv, head_dim, device=device, dtype=torch.bfloat16) * 0.4
        v = torch.randn(n_tok, h_kv, head_dim, device=device, dtype=torch.bfloat16) * 0.4
        pool.kv_write_and_index(k, v, torch.arange(n_tok, device=device, dtype=torch.int64))

        bt = torch.arange(16, device=device, dtype=torch.int32).unsqueeze(0).repeat(8, 1)
        scale = 1.0 / math.sqrt(head_dim)

        # 1) Multi-request spec-decode (4 reqs x 6 queries = 24, spans multiple 8-row tiles & split reqs)
        t2r = torch.repeat_interleave(torch.arange(4, device=device, dtype=torch.int32), 6)
        pos = torch.full((24,), 4093, device=device, dtype=torch.int32)
        sel = torch.stack(
            [torch.randperm(1020, device=device, dtype=torch.int32)[:256] for _ in range(24)],
            dim=0,
        )
        q = torch.randn(24, h_q, head_dim, device=device, dtype=torch.bfloat16) * 0.4
        gate = torch.randn(24, h_q, head_dim, device=device, dtype=torch.bfloat16) * 0.5
        ref = torch.empty_like(q)
        # Non-power-of-2 split_k=6 forces fattn reference path
        pool.paged_token_sparse_attention(
            q, sel, valid_counts=pos, block_tables=bt, token_to_req=t2r,
            output_gate=gate, softmax_scale=scale, output=ref,
            split_k=6, enable_promotion=False, compress_ratio=cr,
        )
        for sk in (8, 16, 32):
            for tq in (0, 6, 5, 4, 1):
                out = torch.empty_like(q)
                pool.paged_token_sparse_attention(
                    q, sel, valid_counts=pos, block_tables=bt, token_to_req=t2r,
                    output_gate=gate, softmax_scale=scale, output=out,
                    split_k=sk, enable_promotion=True, compress_ratio=cr,
                    spec_tile_q=tq,
                )
                assert torch.isfinite(out).all()
                assert (out.float() - ref.float()).abs().max().item() < 0.01

        # 2) Short context (seq_len=5..10 -> empty splits on sk=64 + causal tail on split 0)
        sel_s = torch.tensor([[0, 1, -1, -1]] * 6, device=device, dtype=torch.int32)
        pos_s = torch.tensor([4, 5, 6, 7, 8, 9], device=device, dtype=torch.int32)
        t2r_s = torch.zeros(6, device=device, dtype=torch.int32)
        q_s = torch.randn(6, h_q, head_dim, device=device, dtype=torch.bfloat16) * 0.4
        g_s = torch.randn(6, h_q, head_dim, device=device, dtype=torch.bfloat16) * 0.5
        ref_s = torch.empty_like(q_s)
        out_s = torch.empty_like(q_s)
        pool.paged_token_sparse_attention(
            q_s, sel_s, valid_counts=pos_s, block_tables=bt, token_to_req=t2r_s,
            output_gate=g_s, softmax_scale=scale, output=ref_s,
            split_k=6, enable_promotion=False, compress_ratio=cr,
        )
        for sk_s in (32, 64):
            pool.paged_token_sparse_attention(
                q_s, sel_s, valid_counts=pos_s, block_tables=bt, token_to_req=t2r_s,
                output_gate=g_s, softmax_scale=scale, output=out_s,
                split_k=sk_s, enable_promotion=False, compress_ratio=cr,
                spec_tile_q=6,
            )
            assert torch.isfinite(out_s).all()
            assert (out_s.float() - ref_s.float()).abs().max().item() < 0.01

        # 3) Adversarial single-split hash overflow: 8 distinct reqs x 160 unique blks all hashing to split 0
        #    (1280 unique entries > SPEC_HT_SIZE=1024 on split_k=4!)
        ids_split0 = [g * 16 + o for g in range(40) for o in range(4)]  # all < 640, distinct, ((id>>2)&3)==0
        sel_o = torch.tensor([ids_split0] * 8, device=device, dtype=torch.int32)
        pos_o = torch.full((8,), 4095, device=device, dtype=torch.int32)
        t2r_o = torch.arange(8, device=device, dtype=torch.int32)
        q_o = torch.randn(8, h_q, head_dim, device=device, dtype=torch.bfloat16) * 0.4
        g_o = torch.randn(8, h_q, head_dim, device=device, dtype=torch.bfloat16) * 0.5
        ref_o = torch.empty_like(q_o)
        out_o = torch.empty_like(q_o)
        pool.paged_token_sparse_attention(
            q_o, sel_o, valid_counts=pos_o, block_tables=bt, token_to_req=t2r_o,
            output_gate=g_o, softmax_scale=scale, output=ref_o,
            split_k=6, enable_promotion=False, compress_ratio=cr,
        )
        pool.paged_token_sparse_attention(
            q_o, sel_o, valid_counts=pos_o, block_tables=bt, token_to_req=t2r_o,
            output_gate=g_o, softmax_scale=scale, output=out_o,
            split_k=4, enable_promotion=False, compress_ratio=cr,
        )
        assert torch.isfinite(out_o).all()
        assert (out_o.float() - ref_o.float()).abs().max().item() < 0.01
    finally:
        pool.close()


@pytest.mark.parametrize("kv_format", ["bf16", "q4_0"])
def test_qwen38_flash_next_qsa_gqa12_parity(kv_format: str):
    """Qwen3.8-Flash-Next QSA geometry: H_q=24, H_kv=2 (GQA=12), head_dim=256, compress_ratio=4 (decode + prefill)."""
    torch.manual_seed(38)
    device = torch.device("cuda:0")
    h_q, h_kv, head_dim, block_size, cr = 24, 2, 256, 64, 4
    seq_len = 1027  # 256 complete compressed blocks + 3-token open-group causal tail
    n_blocks = (seq_len + block_size - 1) // block_size + 2

    pool = L0xRELayerPool(L0xREPoolConfig(
        device_id=0,
        num_blocks=n_blocks,
        block_size=block_size,
        num_kv_heads=h_kv,
        head_dim=head_dim,
        kv_format=kv_format,
        hot_blocks=32,
        pin_blocks=4,
        hot_ways=4,
        enable_landmarks=False,
        host_headroom_bytes=256 << 20,
    ))
    try:
        k = torch.randn(seq_len, h_kv, head_dim, device=device, dtype=torch.bfloat16) * 0.4
        v = torch.randn(seq_len, h_kv, head_dim, device=device, dtype=torch.bfloat16) * 0.4
        pool.kv_write_and_index(k, v, torch.arange(seq_len, device=device, dtype=torch.int64))

        bt = torch.arange(n_blocks, device=device, dtype=torch.int32).unsqueeze(0)
        scale = 1.0 / math.sqrt(head_dim)

        def _check_batch(num_q: int, positions: torch.Tensor, sel_blks: torch.Tensor, split_k: int) -> None:
            q = torch.randn(num_q, h_q, head_dim, device=device, dtype=torch.bfloat16) * 0.4
            gate = torch.randn(num_q, h_q, head_dim, device=device, dtype=torch.bfloat16) * 0.8
            t2r = torch.zeros(num_q, device=device, dtype=torch.int32)
            out = torch.empty_like(q)
            pool.paged_token_sparse_attention(
                q, sel_blks, valid_counts=positions, block_tables=bt, token_to_req=t2r,
                output_gate=gate, softmax_scale=scale, output=out,
                split_k=split_k, enable_promotion=(split_k > 1), compress_ratio=cr,
            )
            torch.cuda.synchronize()
            assert torch.isfinite(out).all()
            gqa = h_q // h_kv
            for r in range(num_q):
                pos = int(positions[r].item())
                s_len = pos + 1
                vis = s_len // cr
                toks: list[int] = []
                for bi in sel_blks[r].tolist():
                    if 0 <= bi < vis:
                        toks.extend(range(bi * cr, bi * cr + cr))
                toks.extend(range(vis * cr, s_len))
                idx = torch.tensor(toks, device=device)
                kr = k[idx].float().repeat_interleave(gqa, dim=1)
                vr = v[idx].float().repeat_interleave(gqa, dim=1)
                scores = torch.einsum("hd,thd->ht", q[r].float(), kr) * scale
                probs = torch.softmax(scores, dim=-1)
                att = torch.einsum("ht,thd->hd", probs, vr).to(torch.bfloat16).float()
                ref = (att * torch.sigmoid(gate[r].float())).to(torch.bfloat16).float()
                cos = F.cosine_similarity(out[r].float().flatten(), ref.flatten(), dim=0).item()
                if kv_format == "bf16":
                    assert cos > 0.9999, f"GQA=12 bf16 cos={cos}"
                    assert (out[r].float() - ref).abs().max().item() < 2.5e-2
                else:
                    assert cos > 0.985, f"GQA=12 q4_0 cos={cos}"

        # Decode (2 queries, split_k=4)
        sel_dec = torch.stack([
            torch.randperm(256, device=device, dtype=torch.int32)[:64],
            torch.cat([
                torch.tensor([0, 1, 2], device=device, dtype=torch.int32),
                torch.full((61,), -1, device=device, dtype=torch.int32),
            ]),
        ], dim=0)
        _check_batch(2, torch.tensor([seq_len - 1, 13], device=device, dtype=torch.int32), sel_dec, split_k=4)

        # Q-tiled prefill (24 queries >= 16, split_k=1)
        sel_pre = torch.stack(
            [torch.randperm(240, device=device, dtype=torch.int32)[:64] for _ in range(24)],
            dim=0,
        )
        pos_pre = torch.arange(seq_len - 24, seq_len, device=device, dtype=torch.int32)
        _check_batch(24, pos_pre, sel_pre, split_k=1)
    finally:
        pool.close()
