// Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
// Universal training-free sparse page selector (per-KV-head Quest upper-bound scoring
// + 4-pass 8-bit MSB shared-memory radix top-K).

#include "l0xre_internal.cuh"

#include <algorithm>

namespace {

template <int HEAD_DIM>
__global__ void l0xre_select_pages_universal_kernel(
        const __nv_bfloat16 * __restrict__ query_bf16,
        int32_t query_stride_tok,
        const __half * __restrict__ k_min,
        const __half * __restrict__ k_max,
        const int32_t * __restrict__ block_tables,
        const int32_t * __restrict__ query_seq_idx,
        const int32_t * __restrict__ query_positions,
        float * __restrict__ scratch_scores,
        int32_t * __restrict__ out_pages,
        int32_t * __restrict__ out_counts,
        int32_t q_offset,
        int32_t q_chunk,
        int32_t num_q_heads,
        int32_t num_kv_heads,
        int32_t block_size,
        int32_t num_blocks,
        int32_t max_blocks_per_seq,
        int32_t sink_pages,
        int32_t window_pages,
        int32_t top_k_pages,
        int32_t dense_threshold_pages,
        int32_t max_selected_pages) {
    const int32_t local_row = blockIdx.x;
    const int32_t h_kv = blockIdx.y;
    const int32_t tid = threadIdx.x; // 0..255
    if (local_row >= q_chunk || h_kv >= num_kv_heads) {
        return;
    }

    const int32_t row = q_offset + local_row;
    const int32_t seq = query_seq_idx[row];
    const int32_t q_pos = query_positions[row];
    int32_t num_pages = (q_pos + block_size) / block_size;
    if (num_pages < 1) {
        num_pages = 1;
    }
    if (num_pages > max_blocks_per_seq) {
        num_pages = max_blocks_per_seq;
    }

    const size_t out_base = (size_t(row) * size_t(num_kv_heads) + size_t(h_kv)) * size_t(max_selected_pages);
    int32_t * my_out = out_pages + out_base;

    const int32_t budget = sink_pages + window_pages + top_k_pages;
    if (num_pages <= dense_threshold_pages || num_pages <= budget) {
        const int32_t emit = num_pages < max_selected_pages ? num_pages : max_selected_pages;
        for (int32_t p = tid; p < emit; p += blockDim.x) {
            my_out[p] = p;
        }
        if (tid == 0) {
            out_counts[size_t(row) * size_t(num_kv_heads) + size_t(h_kv)] = emit;
        }
        return;
    }

    const int32_t eff_sink = sink_pages < num_pages ? sink_pages : num_pages;
    int32_t win_start = num_pages - window_pages;
    if (win_start < eff_sink) {
        win_start = eff_sink;
    }
    const int32_t n_win = num_pages - win_start;
    const int32_t n_mid = win_start - eff_sink;
    int32_t k_sel = top_k_pages < n_mid ? top_k_pages : n_mid;
    if (eff_sink + k_sel + n_win > max_selected_pages) {
        k_sel = max(0, max_selected_pages - eff_sink - n_win);
    }

    // Emit guaranteed sink pages and local window pages
    for (int32_t i = tid; i < eff_sink; i += blockDim.x) {
        my_out[i] = i;
    }
    for (int32_t i = tid; i < n_win; i += blockDim.x) {
        my_out[eff_sink + k_sel + i] = win_start + i;
    }
    if (k_sel <= 0 || n_mid <= 0) {
        if (tid == 0) {
            out_counts[size_t(row) * size_t(num_kv_heads) + size_t(h_kv)] = eff_sink + n_win;
        }
        return;
    }

    const int32_t gqa = num_q_heads / num_kv_heads;
    const int32_t h_q_base = h_kv * gqa;

    // Dynamic shared memory holds query group vectors: float s_q[gqa * HEAD_DIM]
    extern __shared__ float s_q[];
    const int32_t q_elems = gqa * HEAD_DIM;
    const __nv_bfloat16 * q_row = query_bf16 + size_t(row) * size_t(query_stride_tok) + size_t(h_q_base) * HEAD_DIM;
    for (int32_t i = tid; i < q_elems; i += blockDim.x) {
        s_q[i] = __bfloat162float(q_row[i]);
    }
    __syncthreads();

    // Score every middle page via warp-coalesced Quest upper-bound dot product:
    // Each of the 8 warps cooperatively scores one page at a time, loading (k_min, k_max)
    // ONCE with 100% coalesced 32-lane transactions and reusing them across all `gqa` Q heads.
    float * my_scores = scratch_scores +
        (size_t(local_row) * size_t(num_kv_heads) + size_t(h_kv)) * size_t(max_blocks_per_seq);
    const int32_t * seq_bt = block_tables + size_t(seq) * size_t(max_blocks_per_seq);

    constexpr int NBLKS = HEAD_DIM / 32;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int32_t idx = warp; idx < n_mid; idx += 8) {
        const int32_t log_p = eff_sink + idx;
        const int32_t phys_b = seq_bt[log_p];
        if (phys_b < 0 || phys_b >= num_blocks) {
            if (lane == 0) {
                my_scores[idx] = -1e30f;
            }
            continue;
        }
        const size_t lm_base = (size_t(phys_b) * size_t(num_kv_heads) + size_t(h_kv)) * HEAD_DIM;
        const __half * pmin = k_min + lm_base;
        const __half * pmax = k_max + lm_base;

        float lo_v[NBLKS];
        float hi_v[NBLKS];
#pragma unroll
        for (int b = 0; b < NBLKS; ++b) {
            lo_v[b] = __half2float(__ldg(&pmin[b * 32 + lane]));
            hi_v[b] = __half2float(__ldg(&pmax[b * 32 + lane]));
        }

        float best_g = -1e30f;
        for (int32_t g = 0; g < gqa; ++g) {
            const float * qg = s_q + g * HEAD_DIM;
            float acc = 0.0f;
#pragma unroll
            for (int b = 0; b < NBLKS; ++b) {
                const float qv = qg[b * 32 + lane];
                acc += fmaxf(qv * lo_v[b], qv * hi_v[b]);
            }
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                acc += __shfl_xor_sync(0xffffffffu, acc, mask);
            }
            best_g = fmaxf(best_g, acc);
        }
        if (lane == 0) {
            my_scores[idx] = best_g;
        }
    }
    __syncthreads();

    // Exact 4-pass 8-bit MSB radix select in shared memory to find the k_sel-th largest score
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int32_t  s_rem_k;
    __shared__ int32_t  s_out_cnt;

    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_rem_k = k_sel;
        s_out_cnt = 0;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = uint32_t(24 - 8 * pass);
        s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t prefix = s_prefix;
        const uint32_t mask = s_mask;
        for (int32_t idx = tid; idx < n_mid; idx += blockDim.x) {
            const uint32_t key = l0xre_float_to_ordered(my_scores[idx]);
            if ((key & mask) == prefix) {
                atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int32_t rem = s_rem_k;
            uint32_t chosen = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                const int32_t c = int32_t(s_hist[bin]);
                if (c >= rem) {
                    chosen = uint32_t(bin);
                    break;
                }
                rem -= c;
            }
            s_prefix = prefix | (chosen << shift);
            s_mask = mask | (0xFFu << shift);
            s_rem_k = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    // Pass A: emit strictly greater than threshold
    for (int32_t idx = tid; idx < n_mid; idx += blockDim.x) {
        const uint32_t key = l0xre_float_to_ordered(my_scores[idx]);
        if (key > thresh) {
            const int32_t pos = atomicAdd(&s_out_cnt, 1);
            if (pos < k_sel) {
                my_out[eff_sink + pos] = eff_sink + idx;
            }
        }
    }
    __syncthreads();

    // Pass B: fill ties == threshold up to k_sel
    for (int32_t idx = tid; idx < n_mid; idx += blockDim.x) {
        const uint32_t key = l0xre_float_to_ordered(my_scores[idx]);
        if (key == thresh) {
            const int32_t pos = atomicAdd(&s_out_cnt, 1);
            if (pos < k_sel) {
                my_out[eff_sink + pos] = eff_sink + idx;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        out_counts[size_t(row) * size_t(num_kv_heads) + size_t(h_kv)] = eff_sink + k_sel + n_win;
    }
}

template <int HEAD_DIM>
l0xre_status_t launch_selector(
        l0xre_layer_pool_t * pool,
        const __nv_bfloat16 * q_ptr,
        int32_t query_stride_tok,
        const int32_t * d_block_tables,
        const int32_t * d_query_seq_idx,
        const int32_t * d_query_positions,
        const l0xre_select_params_t * p,
        int32_t * d_selected_logical_pages,
        int32_t * d_selected_counts,
        cudaStream_t stream) {
    const int32_t gqa = p->num_q_heads / pool->cfg.num_kv_heads;
    const size_t smem_bytes = size_t(gqa) * size_t(HEAD_DIM) * sizeof(float);
    constexpr int32_t Q_CHUNK = 64;

    const int32_t chunk_max = std::min(p->num_queries, Q_CHUNK);
    const size_t need_scores = size_t(chunk_max) * size_t(pool->cfg.num_kv_heads) * size_t(p->max_blocks_per_seq);
    l0xre_status_t st = l0xre_ensure_selector_scratch(pool, need_scores);
    if (st != L0XRE_OK) {
        return st;
    }

    for (int32_t q_off = 0; q_off < p->num_queries; q_off += Q_CHUNK) {
        const int32_t cur_q = std::min(Q_CHUNK, p->num_queries - q_off);
        const dim3 grid(cur_q, pool->cfg.num_kv_heads);
        l0xre_select_pages_universal_kernel<HEAD_DIM><<<grid, 256, smem_bytes, stream>>>(
            q_ptr, query_stride_tok,
            pool->k_min, pool->k_max,
            d_block_tables, d_query_seq_idx, d_query_positions,
            pool->selector_scores,
            d_selected_logical_pages, d_selected_counts,
            q_off, cur_q,
            p->num_q_heads, pool->cfg.num_kv_heads,
            pool->cfg.block_size, pool->cfg.num_blocks,
            p->max_blocks_per_seq,
            p->sink_pages, p->window_pages, p->top_k_pages,
            p->dense_threshold_pages, p->max_selected_pages);
        if (cudaGetLastError() != cudaSuccess) {
            return L0XRE_ERR_CUDA;
        }
    }
    return L0XRE_OK;
}

} // namespace

extern "C" {

l0xre_status_t l0xre_select_pages_universal_bf16(
        const l0xre_layer_pool_t * pool_const,
        const void * d_query_bf16,
        int32_t query_stride_tok,
        const int32_t * d_block_tables,
        const int32_t * d_query_seq_idx,
        const int32_t * d_query_positions,
        const l0xre_select_params_t * params,
        int32_t * d_selected_logical_pages,
        int32_t * d_selected_counts,
        cudaStream_t stream) {
    if (!pool_const || !params || !d_query_bf16 || !d_block_tables ||
        !d_query_seq_idx || !d_query_positions || !d_selected_logical_pages || !d_selected_counts) {
        return L0XRE_ERR_INVALID_ARG;
    }
    if (params->num_queries <= 0) {
        return L0XRE_OK;
    }
    auto * pool = const_cast<l0xre_layer_pool_t *>(pool_const);
    if (!pool->k_min || !pool->k_max) {
        return L0XRE_ERR_UNSUPPORTED;
    }
    if (params->num_q_heads % pool->cfg.num_kv_heads != 0) {
        return L0XRE_ERR_INVALID_ARG;
    }

    const auto * q_ptr = static_cast<const __nv_bfloat16 *>(d_query_bf16);
    switch (pool->cfg.head_dim) {
        case 64:
            return launch_selector<64>(pool, q_ptr, query_stride_tok, d_block_tables,
                d_query_seq_idx, d_query_positions, params, d_selected_logical_pages, d_selected_counts, stream);
        case 128:
            return launch_selector<128>(pool, q_ptr, query_stride_tok, d_block_tables,
                d_query_seq_idx, d_query_positions, params, d_selected_logical_pages, d_selected_counts, stream);
        case 256:
            return launch_selector<256>(pool, q_ptr, query_stride_tok, d_block_tables,
                d_query_seq_idx, d_query_positions, params, d_selected_logical_pages, d_selected_counts, stream);
        default:
            return L0XRE_ERR_UNSUPPORTED;
    }
}

} // extern "C"
