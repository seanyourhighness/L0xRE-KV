# Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
"""Standalone RTX 5090 microbenchmark for libl0xre_kv:
Measures cold host-RAM vs warm 4-way VRAM hot-cache decode latency, hit rate, and memory footprint
across BF16, FP8 E4M3, and Q4_0 at 64K-256K context and multi-user concurrency.
"""

from __future__ import annotations

import argparse
import math
import time
import torch

from l0xre_kv import L0xRELayerPool, L0xREPoolConfig


def run_bench(
    kv_format: str,
    batch_size: int,
    ctx_tokens: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    hot_ratio: float,
    top_k_pages: int,
    iters: int,
) -> None:
    device = torch.device("cuda:0")
    block_size = 16
    pages_per_seq = ctx_tokens // block_size
    total_pages = batch_size * pages_per_seq
    hot_blocks = max(16, int(total_pages * hot_ratio))
    # Round hot_blocks to multiple of 4
    hot_blocks = (hot_blocks // 4) * 4

    pool = L0xRELayerPool(L0xREPoolConfig(
        device_id=0,
        num_blocks=total_pages + 16,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_format=kv_format,
        hot_blocks=hot_blocks,
        pin_blocks=min(16, hot_blocks),
        hot_ways=4,
        host_headroom_bytes=2 << 30,
    ))
    try:
        info = pool.info()
        # Populate host RAM pages in chunks
        chunk_tok = 4096
        k_chunk = torch.randn(chunk_tok, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.25
        v_chunk = torch.randn(chunk_tok, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.25
        total_toks = total_pages * block_size
        for start in range(0, total_toks, chunk_tok):
            n = min(chunk_tok, total_toks - start)
            slots = torch.arange(start, start + n, dtype=torch.int64, device=device)
            pool.kv_write_and_index(k_chunk[:n], v_chunk[:n], slots)

        block_tables = torch.arange(total_pages, dtype=torch.int32, device=device).view(batch_size, pages_per_seq)
        q = torch.randn(batch_size, num_q_heads, head_dim, dtype=torch.bfloat16, device=device)
        q_seq = torch.arange(batch_size, dtype=torch.int32, device=device)
        q_pos = torch.full((batch_size,), ctx_tokens - 1, dtype=torch.int32, device=device)
        sink_pages, window_pages = 4, 32
        max_sel = sink_pages + window_pages + top_k_pages
        sel_pages = torch.full((batch_size, num_kv_heads, max_sel), -1, dtype=torch.int32, device=device)
        sel_counts = torch.zeros((batch_size, num_kv_heads), dtype=torch.int32, device=device)
        out = torch.empty_like(q)
        scale = 1.0 / math.sqrt(head_dim)

        def step() -> None:
            pool.select_pages_universal(
                q, block_tables, q_seq, q_pos,
                sink_pages=sink_pages, window_pages=window_pages,
                top_k_pages=top_k_pages, dense_threshold_pages=max_sel,
                selected_logical_pages=sel_pages, selected_counts=sel_counts,
            )
            pool.paged_sparse_attention(
                q, block_tables, q_seq, q_pos,
                selected_logical_pages=sel_pages, selected_counts=sel_counts,
                softmax_scale=scale, output=out, split_k=0, enable_promotion=True,
            )

        # Cold step (reads from host RAM + populates hot cache)
        pool.reset_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        step()
        torch.cuda.synchronize()
        cold_ms = (time.perf_counter() - t0) * 1000.0
        cold_st = pool.stats()

        # Warm steady steps
        for _ in range(3):
            step()
        torch.cuda.synchronize()
        pool.reset_stats()
        t1 = time.perf_counter()
        for _ in range(iters):
            step()
        torch.cuda.synchronize()
        warm_ms = (time.perf_counter() - t1) * 1000.0 / iters
        warm_st = pool.stats()
        tot_w = warm_st["hits"] + warm_st["misses"]
        hit_pct = 100.0 * warm_st["hits"] / tot_w if tot_w > 0 else 0.0

        print(
            f"fmt={kv_format:<4} B={batch_size:<2} ctx={ctx_tokens:<6} total_tok={total_toks:<7} "
            f"alloc={info['alloc_mode_name']:<10} host={info['host_bytes']/(1<<20):6.1f}MiB "
            f"vram={info['vram_bytes']/(1<<20):5.1f}MiB | cold={cold_ms:6.2f}ms "
            f"warm={warm_ms:5.2f}ms/layer hit={hit_pct:5.1f}% (cold_prom={cold_st['promotions']})"
        )
    finally:
        pool.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--q-heads", type=int, default=32)
    ap.add_argument("--kv-heads", type=int, default=4)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--hot-ratio", type=float, default=0.10)
    ap.add_argument("--topk-pages", type=int, default=128)
    ap.add_argument("--iters", type=int, default=30)
    args = ap.parse_args()

    for fmt in ("bf16", "fp8", "q4_0"):
        run_bench(
            fmt, args.batch, args.ctx, args.q_heads, args.kv_heads,
            args.head_dim, args.hot_ratio, args.topk_pages, args.iters,
        )


if __name__ == "__main__":
    main()
