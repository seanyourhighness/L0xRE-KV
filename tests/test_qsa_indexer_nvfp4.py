# Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
"""Unit, numerical parity, top-K overlap, and overlaid-stride tests for NVFP4 QSAIndexer."""

from __future__ import annotations

import pytest
import torch

from l0xre_kv import _C


def _ref_nvfp4_quant_dequant(keys_bf16: torch.Tensor) -> torch.Tensor:
    """Reference 16-elem OCP E2M1 + E4M3 microblock quant/dequant in FP32."""
    x = keys_bf16.float()
    orig_shape = x.shape
    x = x.reshape(-1, 8, 16)
    amax = x.abs().amax(dim=-1, keepdim=True)
    sc = (amax / 6.0).clamp(max=448.0).to(torch.float8_e4m3fn).float()
    inv_sc = torch.where(sc > 0, 1.0 / sc, torch.zeros_like(sc))
    xn = x * inv_sc
    # OCP E2M1 levels: {0, 0.5, 1, 1.5, 2, 3, 4, 6}
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device)
    sgn = torch.sign(xn)
    a = xn.abs()
    # Tie-to-even midpoints: 0.25 (0), 0.75 (1), 1.25 (2), 1.75 (3), 2.5 (4), 3.5 (5), 5.0 (6)
    idx = (
        (a > 0.25).long()
        + (a >= 0.75).long()
        + (a > 1.25).long()
        + (a >= 1.75).long()
        + (a > 2.50).long()
        + (a >= 3.50).long()
        + (a > 5.00).long()
    )
    q = sgn * levels[idx]
    return (q * sc).reshape(orig_shape)


def _ref_qsa_scores(
    q_bf16: torch.Tensor,  # [R, 8, 128]
    k_deq: torch.Tensor,   # [num_cols, 128]
) -> torch.Tensor:
    # Exact formula: sum_{h=0..7} ReLU(q_h . k)
    dots = torch.einsum("rhd,cd->rhc", q_bf16.float(), k_deq.float())
    return torch.relu(dots).sum(dim=1)  # [R, num_cols]


@pytest.mark.parametrize("num_heads", [4, 8])
@pytest.mark.parametrize("dq", [1, 2, 3, 4, 5, 6, 7, 8, 10])
@pytest.mark.parametrize("overlaid", [False, True])
def test_qsa_idx_nvfp4_decode_parity(num_heads: int, dq: int, overlaid: bool) -> None:
    torch.manual_seed(42 + dq + num_heads * 1000 + (100 if overlaid else 0))
    dev = torch.device("cuda")
    num_reqs = 4
    page_size = 64
    max_pages = 5
    num_blocks = 32

    if overlaid:
        # Simulate packed/overlaid vLLM block stride (e.g. 10 indexer layers interleaved in 1 slab)
        slab = torch.zeros((num_blocks, 3, page_size, 1, 72), dtype=torch.uint8, device=dev)
        k_cache = slab[:, 1]  # non-contiguous dim 0 stride!
    else:
        k_cache = torch.zeros((num_blocks, page_size, 1, 72), dtype=torch.uint8, device=dev)

    # Create random RMSNorm-like compressed keys (unit-RMS scale)
    total_slots = num_blocks * page_size
    all_keys = torch.randn((total_slots, 1, 128), dtype=torch.bfloat16, device=dev)
    all_keys = all_keys / (all_keys.float().pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6).to(torch.bfloat16)

    # Write with some negative slots skipped
    slots = torch.arange(total_slots, dtype=torch.int64, device=dev)
    perm = torch.randperm(total_slots, device=dev)
    write_slots = slots[perm]
    write_keys = all_keys[perm]
    # Also test negative padding slots mixed in
    pad_keys = torch.randn((7, 1, 128), dtype=torch.bfloat16, device=dev)
    pad_slots = torch.full((7,), -1, dtype=torch.int64, device=dev)
    _C.qsa_idx_nvfp4_write(
        torch.cat([write_keys, pad_keys], dim=0),
        torch.cat([write_slots, pad_slots], dim=0),
        k_cache,
    )

    page_table = torch.randint(0, num_blocks, (num_reqs, max_pages), dtype=torch.int32, device=dev)
    q = torch.randn((num_reqs * dq, num_heads, 128), dtype=torch.bfloat16, device=dev)
    q = q / (q.float().pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6).to(torch.bfloat16)

    vis_vals = []
    for r in range(num_reqs):
        base = 50 + r * 67
        for i in range(dq):
            vis_vals.append(min(max_pages * page_size, base + i))
    visible_blocks = torch.tensor(vis_vals, dtype=torch.int32, device=dev)

    cols = max_pages * page_size
    logits = torch.full((num_reqs * dq, cols), -999.0, dtype=torch.float32, device=dev)
    _C.qsa_idx_nvfp4_score_decode(q, k_cache, page_table, visible_blocks, logits, dq)

    # Verify against exact dequantized reference
    k_deq_all = _ref_nvfp4_quant_dequant(all_keys[:, 0, :]).reshape(num_blocks, page_size, 128)
    for r in range(num_reqs):
        req_k = k_deq_all[page_table[r].long()].reshape(cols, 128)
        ref = _ref_qsa_scores(q[r * dq : (r + 1) * dq], req_k)
        for i in range(dq):
            row = r * dq + i
            v = int(visible_blocks[row].item())
            got = logits[row, :v]
            exp = ref[i, :v]
            max_abs = (got - exp).abs().max().item()
            rel = max_abs / (exp.abs().max().item() + 1e-6)
            assert rel < 1.5e-2, f"dq={dq} r={r} i={i}: max_abs={max_abs:.4f}, rel={rel:.4f}"
            # Columns >= visible must remain untouched (-999.0)
            if v < cols:
                assert (logits[row, v:] == -999.0).all()


@pytest.mark.parametrize("num_heads", [4, 8])
@pytest.mark.parametrize("chunk_rows", [5, 13, 64])
def test_qsa_idx_nvfp4_prefill_parity(num_heads: int, chunk_rows: int) -> None:
    torch.manual_seed(123 + chunk_rows + num_heads * 1000)
    dev = torch.device("cuda")
    page_size = 64
    max_pages = 6
    num_blocks = 24
    k_cache = torch.zeros((num_blocks, page_size, 1, 72), dtype=torch.uint8, device=dev)

    total_slots = num_blocks * page_size
    all_keys = torch.randn((total_slots, 1, 128), dtype=torch.bfloat16, device=dev)
    all_keys = all_keys / (all_keys.float().pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6).to(torch.bfloat16)
    _C.qsa_idx_nvfp4_write(
        all_keys, torch.arange(total_slots, dtype=torch.int64, device=dev), k_cache
    )

    # 3 prefill requests with non-zero query_start_loc[0] (simulating decode prefix slice!)
    q_lens = [11, 25, 9]
    total_q = sum(q_lens)
    qsl_base = 16
    qsl = torch.tensor(
        [qsl_base, qsl_base + 11, qsl_base + 36, qsl_base + 45],
        dtype=torch.int32,
        device=dev,
    )
    page_table = torch.randint(0, num_blocks, (3, max_pages), dtype=torch.int32, device=dev)
    q = torch.randn((total_q, num_heads, 128), dtype=torch.bfloat16, device=dev)
    q = q / (q.float().pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6).to(torch.bfloat16)

    vis = []
    for r, ql in enumerate(q_lens):
        for i in range(ql):
            vis.append(min(max_pages * page_size, 40 + r * 70 + i * 3))
    visible_blocks = torch.tensor(vis, dtype=torch.int32, device=dev)

    logits_width = 320  # narrower than max_pages * page_size = 384
    k_deq_all = _ref_nvfp4_quant_dequant(all_keys[:, 0, :]).reshape(num_blocks, page_size, 128)
    refs = []
    for r, ql in enumerate(q_lens):
        s = sum(q_lens[:r])
        req_k = k_deq_all[page_table[r].long()].reshape(max_pages * page_size, 128)[:logits_width]
        refs.append(_ref_qsa_scores(q[s : s + ql], req_k))
    ref_all = torch.cat(refs, dim=0)

    for q_off in range(0, total_q, chunk_rows):
        n_chunk = min(chunk_rows, total_q - q_off)
        logits = torch.full((n_chunk, logits_width), -999.0, dtype=torch.float32, device=dev)
        _C.qsa_idx_nvfp4_score_prefill(
            q, k_cache, page_table, qsl, visible_blocks, logits, q_off, n_chunk, max(q_lens)
        )
        for i in range(n_chunk):
            g = q_off + i
            v = min(int(visible_blocks[g].item()), logits_width)
            got = logits[i, :v]
            exp = ref_all[g, :v]
            max_abs = (got - exp).abs().max().item()
            rel = max_abs / (exp.abs().max().item() + 1e-6)
            assert rel < 1.5e-2, f"chunk={chunk_rows} g={g}: max_abs={max_abs:.4f}, rel={rel:.4f}"
            if v < logits_width:
                assert (logits[i, v:] == -999.0).all()


def test_qsa_idx_nvfp4_topk_recall_vs_bf16() -> None:
    """Verify Top-512 compressed-block recall of NVFP4 indexer vs exact BF16 on planted needles."""
    torch.manual_seed(777)
    dev = torch.device("cuda")
    page_size = 256
    max_pages = 16  # 4096 compressed blocks = 16,384 tokens
    cols = max_pages * page_size
    k_cache = torch.zeros((max_pages, page_size, 1, 72), dtype=torch.uint8, device=dev)

    keys = torch.randn((cols, 1, 128), dtype=torch.bfloat16, device=dev)
    q = torch.randn((6, 8, 128), dtype=torch.bfloat16, device=dev)
    # Plant 16 strong needle blocks that align with q
    needle_cols = [17, 123, 511, 1024, 2047, 3001, 3999, 4050]
    for nc in needle_cols:
        keys[nc, 0] = (keys[nc, 0].float() + 2.5 * q[0].float().mean(dim=0)).to(torch.bfloat16)
    keys = keys / (keys.float().pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6).to(torch.bfloat16)
    q = q / (q.float().pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6).to(torch.bfloat16)

    _C.qsa_idx_nvfp4_write(keys, torch.arange(cols, dtype=torch.int64, device=dev), k_cache)
    pt = torch.arange(max_pages, dtype=torch.int32, device=dev).unsqueeze(0)
    vis = torch.full((6,), cols, dtype=torch.int32, device=dev)
    logits_nvfp4 = torch.empty((6, cols), dtype=torch.float32, device=dev)
    _C.qsa_idx_nvfp4_score_decode(q, k_cache, pt, vis, logits_nvfp4, 6)

    logits_bf16 = _ref_qsa_scores(q, keys[:, 0])
    top512_nvfp4 = set(torch.topk(logits_nvfp4[0], 512).indices.tolist())
    top512_bf16 = set(torch.topk(logits_bf16[0], 512).indices.tolist())
    overlap = len(top512_nvfp4 & top512_bf16) / 512.0
    # 100% of planted needles must be recovered, and overall top-512 overlap >= 85%
    for nc in needle_cols:
        assert nc in top512_nvfp4, f"Missed planted needle col {nc}"
    assert overlap >= 0.85, f"Top-512 overlap too low: {overlap:.3f}"


def test_auto_prefix_block_size_sizing(monkeypatch: pytest.MonkeyPatch) -> None:
    from l0xre_vllm.qwen4_adapter import resolve_auto_prefix_block_size

    monkeypatch.delenv("L0XRE_KV_QWEN4_PREFIX_BLOCK_SIZE", raising=False)
    assert resolve_auto_prefix_block_size(host_gib=6.0) == 1024
    assert resolve_auto_prefix_block_size(host_gib=10.0) == 1024
    assert resolve_auto_prefix_block_size(host_gib=14.0) == 2048
    assert resolve_auto_prefix_block_size(host_gib=18.0) == 2048
    assert resolve_auto_prefix_block_size(host_gib=24.0) == 4096
    assert resolve_auto_prefix_block_size(host_gib=31.0) == 4096

    monkeypatch.setenv("L0XRE_KV_QWEN4_PREFIX_BLOCK_SIZE", "auto")
    assert resolve_auto_prefix_block_size(host_gib=8.0) == 1024
    assert resolve_auto_prefix_block_size(host_gib=31.0) == 4096

    # Explicit override always wins
    monkeypatch.setenv("L0XRE_KV_QWEN4_PREFIX_BLOCK_SIZE", "1024")
    assert resolve_auto_prefix_block_size(host_gib=31.0) == 1024
    monkeypatch.setenv("L0XRE_KV_QWEN4_PREFIX_BLOCK_SIZE", "4096")
    assert resolve_auto_prefix_block_size(host_gib=6.0) == 4096
