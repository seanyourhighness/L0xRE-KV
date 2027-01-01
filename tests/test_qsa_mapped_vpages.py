# Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
"""Unit, coarse/fine parity, boundary/causality, incremental build, and recall tests for MappedAttention NVFP4 QSA."""

from __future__ import annotations

import pytest
import torch

from l0xre_kv import _C


@pytest.mark.parametrize(
    "num_heads,dq,vp_size,window_vpages",
    [
        (4, 1, 8, 4),    # H=4, vp_size=8, single decode token
        (4, 5, 16, 4),   # H=4, odd multi-tile dq=5, vp_size=16
        (8, 3, 16, 4),   # H=8, odd dq=3, vp_size=16
        (8, 9, 32, 2),   # H=8, multi-chunk dq=9 > kMaxQPerChunk=8, vp_size=32
    ],
)
def test_mapped_vpages_coarse_and_fine_parity_full_coverage(
    num_heads: int, dq: int, vp_size: int, window_vpages: int
) -> None:
    """Verify both Stage-1 coarse scores (against stock decode scorer on vp_k) AND Stage-2 fine
    scores + exact unique coverage [0, vis) across H={4,8}, vp_size={8,16,32}, and dq={1,3,5,9}."""
    torch.manual_seed(700 + num_heads * 100 + dq * 10 + vp_size)
    dev = torch.device("cuda")
    num_reqs = 3
    page_size = 64
    max_pages = 8
    num_blocks = 32
    cols = max_pages * page_size  # 512

    # Non-contiguous k_cache stride
    slab = torch.zeros((num_blocks, 2, page_size, 1, 72), dtype=torch.uint8, device=dev)
    k_cache = slab[:, 1]

    all_keys = torch.randn((num_blocks * page_size, 1, 128), dtype=torch.bfloat16, device=dev)
    all_keys = all_keys / (all_keys.float().pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6).to(torch.bfloat16)
    _C.qsa_idx_nvfp4_write(all_keys, torch.arange(num_blocks * page_size, dtype=torch.int64, device=dev), k_cache)

    pt = torch.randint(0, num_blocks, (num_reqs, max_pages), dtype=torch.int32, device=dev)
    q = torch.randn((num_reqs * dq, num_heads, 128), dtype=torch.bfloat16, device=dev)
    q = q / (q.float().pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6).to(torch.bfloat16)

    num_cols_req = torch.tensor([cols, cols - 27, 293], dtype=torch.int32, device=dev)
    vis_vals = []
    for r in range(num_reqs):
        base = int(num_cols_req[r].item()) - dq - 11
        for i in range(dq):
            vis_vals.append(max(1, min(cols, base + i)))
    visible_blocks = torch.tensor(vis_vals, dtype=torch.int32, device=dev)

    max_vpages = cols // vp_size
    vp_k = torch.zeros((num_reqs, max_vpages, 1, 72), dtype=torch.uint8, device=dev)
    vp_members = torch.full((num_reqs, max_vpages, vp_size), -1, dtype=torch.int32, device=dev)
    vp_meta = torch.zeros((num_reqs, 2), dtype=torch.int32, device=dev)

    _C.qsa_idx_nvfp4_build_vpages(
        k_cache, pt, num_cols_req, vp_k, vp_members, vp_meta,
        vp_size=vp_size, window_vpages=window_vpages, first_window=0, adj_bonus=0.15,
    )

    # Direct Stage-1 coarse reference using stock decode scorer on vp_k (treated as 1 page of max_vpages cols per req)
    vp_pt = torch.arange(num_reqs, dtype=torch.int32, device=dev).unsqueeze(1)
    window_cols = window_vpages * vp_size
    vis_vp_list = []
    for row in range(num_reqs * dq):
        r = row // dq
        bvp = int(vp_meta[r, 0].item())
        vc = int(visible_blocks[row].item())
        vis_vp_list.append(min(bvp, (vc // window_cols) * window_vpages))
    vis_vp_tensor = torch.tensor(vis_vp_list, dtype=torch.int32, device=dev)
    ref_coarse = torch.full((num_reqs * dq, max_vpages), -999.0, dtype=torch.float32, device=dev)
    _C.qsa_idx_nvfp4_score_decode(q, vp_k, vp_pt, vis_vp_tensor, ref_coarse, dq)

    # Stock fine reference
    full_logits = torch.full((num_reqs * dq, cols), -999.0, dtype=torch.float32, device=dev)
    _C.qsa_idx_nvfp4_score_decode(q, k_cache, pt, visible_blocks, full_logits, dq)

    # Mapped decode scoring with full coverage
    coarse_scores = torch.full((num_reqs * dq, max_vpages), -999.0, dtype=torch.float32, device=dev)
    sel_vpages = torch.empty((num_reqs * dq, max_vpages), dtype=torch.int32, device=dev)
    out_cols = torch.full((num_reqs * dq, cols), -1, dtype=torch.int32, device=dev)
    out_logits = torch.full((num_reqs * dq, cols), -999.0, dtype=torch.float32, device=dev)
    out_counts = torch.zeros((num_reqs * dq,), dtype=torch.int32, device=dev)

    _C.qsa_idx_nvfp4_score_mapped_decode(
        q, k_cache, pt, vp_k, vp_members, vp_meta, visible_blocks,
        coarse_scores, sel_vpages, out_cols, out_logits, out_counts,
        decode_query_len=dq,
    )
    torch.cuda.synchronize()

    for row in range(num_reqs * dq):
        # 1) Stage-1 coarse parity (exact MMA match vs stock decode scorer on vp_k!)
        nvp = vis_vp_list[row]
        if nvp > 0:
            cdiff = (coarse_scores[row, :nvp] - ref_coarse[row, :nvp]).abs().max().item()
            assert cdiff < 1e-4, f"row={row}: Stage-1 coarse mismatch vs stock decode: {cdiff}"

        # 2) Stage-2 fine coverage + exact fine parity
        v = int(visible_blocks[row].item())
        cnt = int(out_counts[row].item())
        assert cnt == v, f"row={row}: expected {v} unique visible cols, got {cnt}"
        emitted_cols = out_cols[row, :cnt]
        assert emitted_cols.min().item() == 0 and emitted_cols.max().item() == v - 1
        assert emitted_cols.unique().numel() == v, f"Duplicate column emitted in row={row}"
        ref_for_cols = full_logits[row, emitted_cols.long()]
        got_for_cols = out_logits[row, :cnt]
        max_diff = (got_for_cols - ref_for_cols).abs().max().item()
        assert max_diff < 1e-4, f"row={row}: fine score mismatch vs full decode: {max_diff}"
        if cnt < cols:
            assert (out_cols[row, cnt:] == -1).all()
            assert torch.isneginf(out_logits[row, cnt:]).all()


def test_mapped_vpages_partial_capacity_boundaries_incremental_and_validation() -> None:
    """Exercise all boundary & safety invariants:
    1) max_vpages not a multiple of window_vpages (e.g. max_vpages=5, wv=4 -> builds 4, never publishes 5!)
    2) max_vpages < window_vpages (builds 0, falls back cleanly to exact causal tail)
    3) visible_blocks=0 and sub-window visible_blocks=7
    4) tight max_out_cols truncation preserves most recent causal tail without OOB
    5) incremental first_window > 0 produces bit-identical vp_k / vp_members / vp_meta
    6) NaN adj_bonus, misaligned sliced q, and OOB positive page_table IDs handled safely
    """
    torch.manual_seed(909)
    dev = torch.device("cuda")
    page_size = 64
    max_pages = 4
    cols = max_pages * page_size  # 256
    k_cache = torch.zeros((max_pages, page_size, 1, 72), dtype=torch.uint8, device=dev)
    keys = torch.randn((cols, 1, 128), dtype=torch.bfloat16, device=dev)
    _C.qsa_idx_nvfp4_write(keys, torch.arange(cols, dtype=torch.int64, device=dev), k_cache)
    pt = torch.arange(max_pages, dtype=torch.int32, device=dev).unsqueeze(0)
    q = torch.randn((1, 8, 128), dtype=torch.bfloat16, device=dev)
    full_logits = torch.full((1, cols), -999.0, dtype=torch.float32, device=dev)
    _C.qsa_idx_nvfp4_score_decode(q, k_cache, pt, torch.tensor([cols], dtype=torch.int32, device=dev), full_logits, 1)

    # 1 & 2) Non-multiple capacity (max_vpages=5, wv=4 -> must publish 4) AND sub-window capacity (max_vpages=3 -> 0)
    for max_vp, expected_built in [(5, 4), (3, 0)]:
        vp_k = torch.full((1, max_vp, 1, 72), 0xAB, dtype=torch.uint8, device=dev)
        vp_m = torch.full((1, max_vp, 16), 99999, dtype=torch.int32, device=dev)
        vp_meta = torch.zeros((1, 2), dtype=torch.int32, device=dev)
        n_cols = torch.tensor([128], dtype=torch.int32, device=dev)
        _C.qsa_idx_nvfp4_build_vpages(
            k_cache, pt, n_cols, vp_k, vp_m, vp_meta,
            vp_size=16, window_vpages=4, first_window=0, adj_bonus=0.15,
        )
        torch.cuda.synchronize()
        assert int(vp_meta[0, 0].item()) == expected_built
        assert int(vp_meta[0, 1].item()) == 4

        cs = torch.empty((1, max_vp), dtype=torch.float32, device=dev)
        sv = torch.empty((1, max_vp), dtype=torch.int32, device=dev)
        oc = torch.full((1, 128), -1, dtype=torch.int32, device=dev)
        ol = torch.full((1, 128), -999.0, dtype=torch.float32, device=dev)
        on = torch.zeros((1,), dtype=torch.int32, device=dev)
        _C.qsa_idx_nvfp4_score_mapped_decode(
            q, k_cache, pt, vp_k, vp_m, vp_meta, n_cols, cs, sv, oc, ol, on, decode_query_len=1,
        )
        torch.cuda.synchronize()
        assert int(on[0].item()) == 128
        assert oc[0].unique().numel() == 128 and oc[0].min().item() == 0 and oc[0].max().item() == 127
        assert (ol[0] - full_logits[0, oc[0].long()]).abs().max().item() < 1e-4

    # 3) visible_blocks = 0 and sub-window visible_blocks = 7
    max_vp = cols // 16
    vp_k = torch.zeros((1, max_vp, 1, 72), dtype=torch.uint8, device=dev)
    vp_m = torch.full((1, max_vp, 16), -1, dtype=torch.int32, device=dev)
    vp_meta = torch.zeros((1, 2), dtype=torch.int32, device=dev)
    _C.qsa_idx_nvfp4_build_vpages(
        k_cache, pt, torch.tensor([cols], dtype=torch.int32, device=dev),
        vp_k, vp_m, vp_meta, vp_size=16, window_vpages=4, first_window=0, adj_bonus=0.15,
    )
    for vis_val in (0, 7):
        cs = torch.empty((1, max_vp), dtype=torch.float32, device=dev)
        sv = torch.empty((1, 4), dtype=torch.int32, device=dev)
        oc = torch.full((1, 64), -1, dtype=torch.int32, device=dev)
        # Pre-poison output logits with +999.0 to verify unused suffix is overwritten with -inf (even at vis=0!)
        ol = torch.full((1, 64), 999.0, dtype=torch.float32, device=dev)
        on = torch.zeros((1,), dtype=torch.int32, device=dev)
        _C.qsa_idx_nvfp4_score_mapped_decode(
            q, k_cache, pt, vp_k, vp_m, vp_meta,
            torch.tensor([vis_val], dtype=torch.int32, device=dev),
            cs, sv, oc, ol, on, decode_query_len=1,
        )
        torch.cuda.synchronize()
        assert int(on[0].item()) == vis_val
        assert (oc[0, vis_val:] == -1).all()
        assert torch.isneginf(ol[0, vis_val:]).all(), f"Expected -inf padded logits for vis={vis_val}"
        if vis_val > 0:
            assert oc[0, :vis_val].tolist() == list(range(vis_val))
            assert (ol[0, :vis_val] - full_logits[0, :vis_val]).abs().max().item() < 1e-4

    # 4) Tight max_out_cols truncation (vis=256, built=128 -> tail=128; max_out_cols=40 keeps last 40 tail cols!)
    vp_meta_half = torch.tensor([[8, 4]], dtype=torch.int32, device=dev)
    oc_t = torch.full((1, 40), -1, dtype=torch.int32, device=dev)
    ol_t = torch.full((1, 40), -999.0, dtype=torch.float32, device=dev)
    on_t = torch.zeros((1,), dtype=torch.int32, device=dev)
    _C.qsa_idx_nvfp4_score_mapped_decode(
        q, k_cache, pt, vp_k, vp_m, vp_meta_half,
        torch.tensor([256], dtype=torch.int32, device=dev),
        torch.empty((1, max_vp), dtype=torch.float32, device=dev),
        torch.empty((1, 4), dtype=torch.int32, device=dev),
        oc_t, ol_t, on_t, decode_query_len=1,
    )
    torch.cuda.synchronize()
    assert int(on_t[0].item()) == 40
    assert oc_t[0].tolist() == list(range(216, 256))

    # 5) Heterogeneous multi-request incremental build + slot reuse + window_vpages change
    #    Req 0 previously built to 128 cols (2 wins), Req 1 to 64 cols (1 win), Req 2 slot reset (0 wins);
    #    grow all 3 to 256 cols with first_window=2 -> lagging/reset requests must rewind and build missing windows!
    pt3 = pt.repeat(3, 1).contiguous()
    vp_k_full3 = torch.zeros((3, max_vp, 1, 72), dtype=torch.uint8, device=dev)
    vp_m_full3 = torch.full((3, max_vp, 16), -1, dtype=torch.int32, device=dev)
    vp_meta_full3 = torch.zeros((3, 2), dtype=torch.int32, device=dev)
    _C.qsa_idx_nvfp4_build_vpages(
        k_cache, pt3, torch.tensor([256, 256, 256], dtype=torch.int32, device=dev),
        vp_k_full3, vp_m_full3, vp_meta_full3, vp_size=16, window_vpages=4, first_window=0, adj_bonus=0.15,
    )

    vp_k_inc3 = torch.full_like(vp_k_full3, 0xEE)
    vp_m_inc3 = torch.full_like(vp_m_full3, 77777)
    vp_meta_inc3 = torch.zeros_like(vp_meta_full3)
    _C.qsa_idx_nvfp4_build_vpages(
        k_cache, pt3, torch.tensor([128, 64, 0], dtype=torch.int32, device=dev),
        vp_k_inc3, vp_m_inc3, vp_meta_inc3, vp_size=16, window_vpages=4, first_window=0, adj_bonus=0.15,
    )
    # Also verify changing window_vpages from 2 -> 4 with first_window=2 forces clean full rebuild on req 2
    vp_meta_inc3[2, 0] = 8
    vp_meta_inc3[2, 1] = 2
    _C.qsa_idx_nvfp4_build_vpages(
        k_cache, pt3, torch.tensor([256, 256, 256], dtype=torch.int32, device=dev),
        vp_k_inc3, vp_m_inc3, vp_meta_inc3, vp_size=16, window_vpages=4, first_window=2, adj_bonus=0.15,
    )
    torch.cuda.synchronize()
    assert torch.equal(vp_k_inc3, vp_k_full3)
    assert torch.equal(vp_m_inc3, vp_m_full3)
    assert torch.equal(vp_meta_inc3, vp_meta_full3)

    # Same-geometry slot reuse: after zeroing vp_meta[0] per API contract, incremental first_window=2
    # rebuilds all windows from 0 cleanly for the new occupant without stale keys from the prior request.
    keys_b = torch.randn((cols, 1, 128), dtype=torch.bfloat16, device=dev)
    k_cache_b = torch.zeros_like(k_cache)
    _C.qsa_idx_nvfp4_write(keys_b, torch.arange(cols, dtype=torch.int64, device=dev), k_cache_b)
    vp_k_ref_b = torch.zeros_like(vp_k)
    vp_m_ref_b = torch.full_like(vp_m, -1)
    vp_meta_ref_b = torch.zeros_like(vp_meta)
    _C.qsa_idx_nvfp4_build_vpages(
        k_cache_b, pt, torch.tensor([256], dtype=torch.int32, device=dev),
        vp_k_ref_b, vp_m_ref_b, vp_meta_ref_b, vp_size=16, window_vpages=4, first_window=0, adj_bonus=0.15,
    )
    vp_k_reuse = vp_k.clone()
    vp_m_reuse = vp_m.clone()
    vp_meta_reuse = vp_meta.clone()
    vp_meta_reuse[0].zero_()  # caller resets reused slot metadata before incremental build
    _C.qsa_idx_nvfp4_build_vpages(
        k_cache_b, pt, torch.tensor([256], dtype=torch.int32, device=dev),
        vp_k_reuse, vp_m_reuse, vp_meta_reuse, vp_size=16, window_vpages=4, first_window=2, adj_bonus=0.15,
    )
    torch.cuda.synchronize()
    assert torch.equal(vp_k_reuse, vp_k_ref_b)
    assert torch.equal(vp_m_reuse, vp_m_ref_b)
    assert torch.equal(vp_meta_reuse, vp_meta_ref_b)

    # 6) Validation: NaN adj_bonus, int32-overflow window_vpages, zero max_out_cols, misaligned sliced q,
    #    and extreme negative finite adj_bonus / OOB pb
    vp_k_inc = torch.zeros_like(vp_k)
    vp_m_inc = torch.full_like(vp_m, -1)
    vp_meta_inc = torch.zeros_like(vp_meta)
    with pytest.raises(RuntimeError):
        _C.qsa_idx_nvfp4_build_vpages(
            k_cache, pt, torch.tensor([256], dtype=torch.int32, device=dev),
            vp_k_inc, vp_m_inc, vp_meta_inc, vp_size=16, window_vpages=4, first_window=0, adj_bonus=float("nan"),
        )

    # Signed int32 multiplication overflow: vp_size=8 * window_vpages=536870912 == 0 in int32 -> MUST reject!
    vp_m_8 = torch.full((1, max_vp, 8), -1, dtype=torch.int32, device=dev)
    with pytest.raises(RuntimeError):
        _C.qsa_idx_nvfp4_build_vpages(
            k_cache, pt, torch.tensor([256], dtype=torch.int32, device=dev),
            vp_k_inc, vp_m_8, vp_meta_inc, vp_size=8, window_vpages=536_870_912, first_window=0, adj_bonus=0.15,
        )

    # Zero-width max_out_cols must reject rather than silently leaving out_counts dirty
    with pytest.raises(RuntimeError):
        _C.qsa_idx_nvfp4_score_mapped_decode(
            q, k_cache, pt, vp_k, vp_m, vp_meta,
            torch.tensor([256], dtype=torch.int32, device=dev),
            torch.empty((1, max_vp), dtype=torch.float32, device=dev),
            torch.empty((1, 4), dtype=torch.int32, device=dev),
            torch.empty((1, 0), dtype=torch.int32, device=dev),
            torch.empty((1, 0), dtype=torch.float32, device=dev),
            on_t, decode_query_len=1,
        )

    q_misaligned = torch.randn((1, 8, 129), dtype=torch.bfloat16, device=dev)[:, :, :128]
    with pytest.raises(RuntimeError):
        _C.qsa_idx_nvfp4_score_mapped_decode(
            q_misaligned, k_cache, pt, vp_k, vp_m, vp_meta,
            torch.tensor([256], dtype=torch.int32, device=dev),
            torch.empty((1, max_vp), dtype=torch.float32, device=dev),
            torch.empty((1, 4), dtype=torch.int32, device=dev),
            oc_t, ol_t, on_t, decode_query_len=1,
        )

    # Extreme negative finite adj_bonus + positive OOB page_table entry must not crash or OOB
    pt_oob = pt.clone()
    pt_oob[0, 1] = 999999
    _C.qsa_idx_nvfp4_build_vpages(
        k_cache, pt_oob, torch.tensor([256], dtype=torch.int32, device=dev),
        vp_k_inc, vp_m_inc, vp_meta_inc, vp_size=16, window_vpages=4, first_window=0, adj_bonus=-1e35,
    )
    _C.qsa_idx_nvfp4_score_mapped_decode(
        q, k_cache, pt_oob, vp_k_inc, vp_m_inc, vp_meta_inc,
        torch.tensor([256], dtype=torch.int32, device=dev),
        torch.empty((1, max_vp), dtype=torch.float32, device=dev),
        torch.empty((1, 4), dtype=torch.int32, device=dev),
        oc_t, ol_t, on_t, decode_query_len=1,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(ol_t[:1, :int(on_t[0].item())]).all()


def test_mapped_vpages_scattered_cluster_and_topk_recall() -> None:
    """When coherent target keys are scattered across a causal window among unrelated background keys,
    MappedAttention virtual-page grouping concentrates them into coherent virtual pages, beats
    contiguous super-pages by >15%, and recovers >90% of stock top-64 columns."""
    torch.manual_seed(2026)
    dev = torch.device("cuda")
    page_size = 64
    max_pages = 64  # 4096 compressed columns
    cols = max_pages * page_size
    vp_size = 16
    window_vpages = 4  # 64-col span windows
    max_vpages = cols // vp_size  # 256 virtual pages

    k_cache = torch.zeros((max_pages, page_size, 1, 72), dtype=torch.uint8, device=dev)
    q = torch.randn((1, 8, 128), dtype=torch.bfloat16, device=dev)
    q = q / (q.float().pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6).to(torch.bfloat16)
    target_dir = q[0].float().mean(dim=0)
    target_dir = target_dir / (target_dir.norm() + 1e-6)

    keys = torch.randn((cols, 1, 128), dtype=torch.float32, device=dev) * 0.6
    planted_cols: list[int] = []
    for w_idx in (3, 11, 19, 27, 35, 43, 51, 59):
        w_base = w_idx * 64
        for offset in (1, 5, 9, 17, 21, 25, 33, 37, 41, 49, 53, 57):
            c = w_base + offset
            keys[c, 0] = 0.25 * keys[c, 0] + 2.2 * target_dir
            planted_cols.append(c)
    keys = keys / (keys.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6)
    keys_bf16 = keys.to(torch.bfloat16)

    _C.qsa_idx_nvfp4_write(keys_bf16, torch.arange(cols, dtype=torch.int64, device=dev), k_cache)
    pt = torch.arange(max_pages, dtype=torch.int32, device=dev).unsqueeze(0)
    vis = torch.tensor([cols], dtype=torch.int32, device=dev)

    # Stock full-scan top-64 reference
    stock_logits = torch.full((1, cols), -999.0, dtype=torch.float32, device=dev)
    _C.qsa_idx_nvfp4_score_decode(q, k_cache, pt, vis, stock_logits, 1)
    stock_top64 = set(torch.topk(stock_logits[0], 64).indices.tolist())

    def run_budget(wv: int, top_m: int) -> tuple[set[int], set[int]]:
        vp_k = torch.zeros((1, max_vpages, 1, 72), dtype=torch.uint8, device=dev)
        vp_m = torch.empty((1, max_vpages, vp_size), dtype=torch.int32, device=dev)
        vp_meta = torch.zeros((1, 2), dtype=torch.int32, device=dev)
        _C.qsa_idx_nvfp4_build_vpages(
            k_cache, pt, vis, vp_k, vp_m, vp_meta,
            vp_size=vp_size, window_vpages=wv, first_window=0, adj_bonus=0.05 if wv > 1 else 0.0,
        )
        max_out = top_m * vp_size + vp_size * wv
        cs = torch.empty((1, max_vpages), dtype=torch.float32, device=dev)
        sv = torch.empty((1, top_m), dtype=torch.int32, device=dev)
        oc = torch.full((1, max_out), -1, dtype=torch.int32, device=dev)
        ol = torch.empty((1, max_out), dtype=torch.float32, device=dev)
        on = torch.zeros((1,), dtype=torch.int32, device=dev)
        _C.qsa_idx_nvfp4_score_mapped_decode(
            q, k_cache, pt, vp_k, vp_m, vp_meta, vis, cs, sv, oc, ol, on, decode_query_len=1,
        )
        torch.cuda.synchronize()
        cnt = int(on[0].item())
        cands = set(oc[0, :cnt].tolist())
        top64_idx = torch.topk(ol[0, :cnt], min(64, cnt)).indices
        top64_cols = set(oc[0, top64_idx].tolist())
        return cands, top64_cols

    mapped_set, mapped_top64 = run_budget(window_vpages, top_m=12)
    contig_set, _ = run_budget(1, top_m=12)

    planted_set = set(planted_cols)
    mapped_recall = len(mapped_set & planted_set) / len(planted_set)
    contig_recall = len(contig_set & planted_set) / len(planted_set)
    stock_top64_recall = len(mapped_top64 & stock_top64) / len(stock_top64)

    assert mapped_recall >= 0.95, f"MappedAttention recall too low: {mapped_recall:.3f}"
    assert mapped_recall > contig_recall + 0.15, (
        f"Expected MappedAttention ({mapped_recall:.3f}) to beat contiguous super-pages ({contig_recall:.3f})"
    )
    assert stock_top64_recall >= 0.90, f"MappedAttention top-64 recall vs stock too low: {stock_top64_recall:.3f}"
