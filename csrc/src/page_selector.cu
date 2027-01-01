// Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
// Universal training-free sparse page selector (per-KV-head Quest upper-bound scoring
// + 4-pass 8-bit MSB shared-memory radix top-K) and certified exact route reuse
// (Rebase / Lease, arXiv:2612.23896 & 2612.21489).

#include "l0xre_internal.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>

static constexpr int32_t L0XRE_LEASE_SCORE_BINS = 4;
static constexpr int32_t L0XRE_LEASE_NORM_BINS = 4;
static constexpr int32_t L0XRE_LEASE_NUM_BUCKETS = L0XRE_LEASE_SCORE_BINS * L0XRE_LEASE_NORM_BINS;
static constexpr int32_t L0XRE_SELECTOR_Q_CHUNK = 64;
// Conservative FP32 forward-error multiplier (>6.5x worst-case IEEE gamma_256 ~= 1.53e-5)
// covering both anchor and current dot-product reductions under --use_fast_math.
static constexpr float L0XRE_CERT_FP32_GAMMA = 1.0e-4f;

struct l0xre_lease_slot_meta {
    int32_t  valid;
    int32_t  eff_sink;
    int32_t  win_start;
    int32_t  k_sel;
    int32_t  lease_len;
    int32_t  gqa;
    float    anchor_q_norm;
    uint64_t bt_ver_h0; // 128-bit order-independent fingerprint over anchored middle (lp, phys_b, ver)
    uint64_t bt_ver_h1;
    float    env_u[L0XRE_LEASE_NUM_BUCKETS];
    float    env_m[L0XRE_LEASE_NUM_BUCKETS];
    uint32_t env_cnt[L0XRE_LEASE_NUM_BUCKETS];
};

struct l0xre_route_lease {
    uint64_t owner_pool_uid = 0;
    int32_t device_id = 0;
    int32_t num_kv_heads = 0;
    int32_t head_dim = 0;
    int32_t max_seqs = 0;
    int32_t max_q_heads = 0;
    int32_t max_gqa = 0;
    int32_t max_top_k_pages = 0;
    int32_t slack_pages = 0;
    int32_t max_lease_pages = 0;
    int32_t max_new_pages = 16;
    int32_t max_cand_pages = 0;

    // Per-(seq, h_kv) anchored state in device VRAM
    l0xre_lease_slot_meta * meta = nullptr;          // [max_seqs * num_kv_heads]
    float *                 anchor_q = nullptr;      // [max_seqs * num_kv_heads, max_gqa * head_dim]
    int32_t *               leased_pages = nullptr;  // [max_seqs * num_kv_heads, max_lease_pages]
    uint32_t *              claim_flag = nullptr;    // [max_seqs * num_kv_heads], cleared per chunk on stream

    // Per-chunk scratch buffers for Kernel A -> Kernel B handoff (zero CPU sync)
    uint8_t *               row_hit = nullptr;       // [Q_CHUNK * num_kv_heads]
    float *                 cand_scores = nullptr;   // [Q_CHUNK * num_kv_heads, max_cand_pages]
    int32_t *               cand_pages = nullptr;    // [Q_CHUNK * num_kv_heads, max_cand_pages]

    // Device stats
    l0xre_route_lease_stats_t * stats_dev = nullptr;
};

namespace {

__device__ __forceinline__ uint64_t l0xre_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Cooperatively compute a 128-bit order-independent fingerprint over all anchored middle
// logical pages lp in [eff_sink, win_start): hashes (lp, seq_bt[lp], lm_block_ver[pb]).
// Requires 256 threads (8 warps); outputs are valid in thread 0 after return.
__device__ __forceinline__ void l0xre_compute_mid_bt_fingerprint(
        const int32_t * __restrict__ seq_bt,
        const uint32_t * __restrict__ lm_block_ver,
        int32_t eff_sink,
        int32_t win_start,
        int32_t num_blocks,
        int32_t tid,
        uint64_t s_h0[8],
        uint64_t s_h1[8],
        uint64_t & out_h0,
        uint64_t & out_h1) {
    const int32_t n_mid = win_start - eff_sink;
    uint64_t lx = 0ULL;
    uint64_t ls = 0ULL;
    for (int32_t idx = tid; idx < n_mid; idx += blockDim.x) {
        const int32_t lp = eff_sink + idx;
        const int32_t pb = __ldg(&seq_bt[lp]);
        const uint32_t ver = (lm_block_ver && pb >= 0 && pb < num_blocks) ? __ldg(&lm_block_ver[pb]) : 0u;
        // Mix each field non-linearly so simultaneous changes to (pb, ver) cannot cancel linearly
        const uint64_t m0 = l0xre_mix64(uint64_t(uint32_t(lp)) ^ 0x9e3779b97f4a7c15ULL);
        const uint64_t m1 = l0xre_mix64(m0 ^ (uint64_t(uint32_t(pb)) + 0xbf58476d1ce4e5b9ULL));
        const uint64_t m  = l0xre_mix64(m1 ^ (uint64_t(ver) + 0x94d049bb133111ebULL));
        lx ^= m;
        ls += l0xre_mix64(m ^ 0x517cc1b727220a95ULL);
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        lx ^= __shfl_xor_sync(0xffffffffu, lx, mask);
        ls += __shfl_xor_sync(0xffffffffu, ls, mask);
    }
    if (lane == 0) {
        s_h0[warp] = lx;
        s_h1[warp] = ls;
    }
    __syncthreads();

    if (tid == 0) {
        uint64_t h0 = 0ULL;
        uint64_t h1 = 0ULL;
        for (int w = 0; w < 8; ++w) {
            h0 ^= s_h0[w];
            h1 += s_h1[w];
        }
        out_h0 = h0;
        out_h1 = h1;
    }
}

template <int HEAD_DIM, bool COMPUTE_NORM>
__device__ __forceinline__ float l0xre_quest_score_page(
        const float * __restrict__ s_q,
        const __half * __restrict__ pmin,
        const __half * __restrict__ pmax,
        int32_t gqa,
        int lane,
        float * out_m_norm) {
    constexpr int NBLKS = HEAD_DIM / 32;
    float lo_v[NBLKS];
    float hi_v[NBLKS];
    float m2 = 0.0f;
#pragma unroll
    for (int b = 0; b < NBLKS; ++b) {
        const float lo = __half2float(__ldg(&pmin[b * 32 + lane]));
        const float hi = __half2float(__ldg(&pmax[b * 32 + lane]));
        lo_v[b] = lo;
        hi_v[b] = hi;
        if constexpr (COMPUTE_NORM) {
            const float mv = fmaxf(fabsf(lo), fabsf(hi));
            m2 = fmaf(mv, mv, m2);
        }
    }

    if constexpr (COMPUTE_NORM) {
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            m2 += __shfl_xor_sync(0xffffffffu, m2, mask);
        }
        *out_m_norm = sqrtf(m2);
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
    return best_g;
}

// Shared-memory exact 4-pass 8-bit MSB radix selection for the k_sel-th largest float.
// Requires 256 threads per CTA.
__device__ __forceinline__ uint32_t l0xre_block_radix_select_k(
        const float * __restrict__ scores,
        int32_t n,
        int32_t k_sel,
        uint32_t s_hist[256],
        uint32_t & s_prefix,
        uint32_t & s_mask,
        int32_t & s_rem_k,
        int32_t tid) {
    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_rem_k = k_sel;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = uint32_t(24 - 8 * pass);
        s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t prefix = s_prefix;
        const uint32_t mask = s_mask;
        for (int32_t idx = tid; idx < n; idx += blockDim.x) {
            const uint32_t key = l0xre_float_to_ordered(scores[idx]);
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
    return s_prefix;
}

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
    if (seq < 0) {
        if (tid == 0) {
            out_counts[size_t(row) * size_t(num_kv_heads) + size_t(h_kv)] = 0;
        }
        return;
    }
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

    const int64_t budget = int64_t(sink_pages) + int64_t(window_pages) + int64_t(top_k_pages);
    if (num_pages <= dense_threshold_pages || int64_t(num_pages) <= budget) {
        const int32_t emit = min(num_pages, max_selected_pages);
        for (int32_t p = tid; p < emit; p += blockDim.x) {
            my_out[p] = p;
        }
        if (tid == 0) {
            out_counts[size_t(row) * size_t(num_kv_heads) + size_t(h_kv)] = emit;
        }
        return;
    }

    const int32_t eff_sink = min(min(sink_pages, num_pages), max_selected_pages);
    int32_t win_start = num_pages - window_pages;
    if (win_start < eff_sink) {
        win_start = eff_sink;
    }
    const int32_t n_win_raw = num_pages - win_start;
    const int32_t n_win = min(n_win_raw, max_selected_pages - eff_sink);
    const int32_t win_emit_start = num_pages - n_win;
    const int32_t n_mid = win_start - eff_sink;
    int32_t k_sel = min(top_k_pages, n_mid);
    if (eff_sink + k_sel + n_win > max_selected_pages) {
        k_sel = max(0, max_selected_pages - eff_sink - n_win);
    }

    // Emit guaranteed sink pages and local window pages (strictly within max_selected_pages)
    for (int32_t i = tid; i < eff_sink; i += blockDim.x) {
        my_out[i] = i;
    }
    for (int32_t i = tid; i < n_win; i += blockDim.x) {
        my_out[eff_sink + k_sel + i] = win_emit_start + i;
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

    float * my_scores = scratch_scores +
        (size_t(local_row) * size_t(num_kv_heads) + size_t(h_kv)) * size_t(max_blocks_per_seq);
    const int32_t * seq_bt = block_tables + size_t(seq) * size_t(max_blocks_per_seq);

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
        const float best_g = l0xre_quest_score_page<HEAD_DIM, false>(
            s_q, k_min + lm_base, k_max + lm_base, gqa, lane, nullptr);
        if (lane == 0) {
            my_scores[idx] = best_g;
        }
    }
    __syncthreads();

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int32_t  s_rem_k;
    __shared__ int32_t  s_out_cnt;

    const uint32_t thresh = l0xre_block_radix_select_k(
        my_scores, n_mid, k_sel, s_hist, s_prefix, s_mask, s_rem_k, tid);

    if (tid == 0) {
        s_out_cnt = 0;
    }
    __syncthreads();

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

// ---------------------------------------------------------------------------
// Kernel A (Read-only fast certified lease check):
//   - Zero writes to lease state -> safe for concurrent multi-query rows sharing a seq_id
//     (e.g. speculative decode / DFlash2 verification batches).
//   - Verifies 128-bit (block_id, lm_block_ver) fingerprint across ALL anchored middle pages
//     (catches any interior block-table remap or per-block landmark write with zero global churn).
//   - Certifies separation using conservative FP32 forward-error bounds proportional to
//     (||Q^(0)|| + ||Q|| + delta_max) * M_b and falls back on any straddling cutoff tie.
// ---------------------------------------------------------------------------
template <int HEAD_DIM>
__global__ void l0xre_lease_check_kernel(
        const __nv_bfloat16 * __restrict__ query_bf16,
        int32_t query_stride_tok,
        const __half * __restrict__ k_min,
        const __half * __restrict__ k_max,
        const uint32_t * __restrict__ lm_block_ver,
        const int32_t * __restrict__ block_tables,
        const int32_t * __restrict__ query_seq_idx,
        const int32_t * __restrict__ query_positions,
        const l0xre_lease_slot_meta * __restrict__ lease_meta,
        const float * __restrict__ anchor_q_all,
        const int32_t * __restrict__ leased_pages_all,
        uint8_t * __restrict__ row_hit,
        float * __restrict__ cand_scores_all,
        int32_t * __restrict__ cand_pages_all,
        l0xre_route_lease_stats_t * __restrict__ lease_stats,
        int32_t * __restrict__ out_pages,
        int32_t * __restrict__ out_counts,
        int32_t q_offset,
        int32_t q_chunk,
        int32_t num_q_heads,
        int32_t num_kv_heads,
        int32_t block_size,
        int32_t num_blocks,
        int32_t num_seqs,
        int32_t max_blocks_per_seq,
        int32_t sink_pages,
        int32_t window_pages,
        int32_t top_k_pages,
        int32_t dense_threshold_pages,
        int32_t max_selected_pages,
        int32_t max_seqs,
        int32_t max_gqa,
        int32_t max_lease_pages,
        int32_t max_new_pages,
        int32_t max_cand_pages) {
    const int32_t local_row = blockIdx.x;
    const int32_t h_kv = blockIdx.y;
    const int32_t tid = threadIdx.x;
    if (local_row >= q_chunk || h_kv >= num_kv_heads) {
        return;
    }

    const int32_t row = q_offset + local_row;
    const int32_t hit_idx = local_row * num_kv_heads + h_kv;
    const int32_t seq = query_seq_idx[row];
    if (seq < 0 || seq >= num_seqs) {
        if (tid == 0) {
            out_counts[size_t(row) * size_t(num_kv_heads) + size_t(h_kv)] = 0;
            row_hit[hit_idx] = 1u;
        }
        return;
    }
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

    const int64_t budget = int64_t(sink_pages) + int64_t(window_pages) + int64_t(top_k_pages);
    if (num_pages <= dense_threshold_pages || int64_t(num_pages) <= budget) {
        const int32_t emit = min(num_pages, max_selected_pages);
        for (int32_t p = tid; p < emit; p += blockDim.x) {
            my_out[p] = p;
        }
        if (tid == 0) {
            out_counts[size_t(row) * size_t(num_kv_heads) + size_t(h_kv)] = emit;
            row_hit[hit_idx] = 1u;
            if (lease_stats) {
                atomicAdd(reinterpret_cast<unsigned long long *>(&lease_stats->dense_skips), 1ULL);
            }
        }
        return;
    }

    const int32_t eff_sink = min(min(sink_pages, num_pages), max_selected_pages);
    int32_t win_start = num_pages - window_pages;
    if (win_start < eff_sink) {
        win_start = eff_sink;
    }
    const int32_t n_win_raw = num_pages - win_start;
    const int32_t n_win = min(n_win_raw, max_selected_pages - eff_sink);
    const int32_t win_emit_start = num_pages - n_win;
    const int32_t n_mid = win_start - eff_sink;
    int32_t k_sel = min(top_k_pages, n_mid);
    if (eff_sink + k_sel + n_win > max_selected_pages) {
        k_sel = max(0, max_selected_pages - eff_sink - n_win);
    }

    if (k_sel <= 0 || n_mid <= 0) {
        for (int32_t i = tid; i < eff_sink; i += blockDim.x) {
            my_out[i] = i;
        }
        for (int32_t i = tid; i < n_win; i += blockDim.x) {
            my_out[eff_sink + i] = win_emit_start + i;
        }
        if (tid == 0) {
            out_counts[size_t(row) * size_t(num_kv_heads) + size_t(h_kv)] = eff_sink + n_win;
            row_hit[hit_idx] = 1u;
            if (lease_stats) {
                atomicAdd(reinterpret_cast<unsigned long long *>(&lease_stats->dense_skips), 1ULL);
            }
        }
        return;
    }

    const int32_t gqa = num_q_heads / num_kv_heads;
    if (seq >= max_seqs || gqa > max_gqa) {
        if (tid == 0) {
            row_hit[hit_idx] = 0u;
        }
        return;
    }

    const size_t slot = size_t(seq) * size_t(num_kv_heads) + size_t(h_kv);
    __shared__ l0xre_lease_slot_meta s_meta;
    if (tid == 0) {
        s_meta = lease_meta[slot];
    }
    __syncthreads();

    const int32_t n_new = win_start - s_meta.win_start;
    const int32_t n_cand = s_meta.lease_len + n_new;
    if (!s_meta.valid ||
        s_meta.eff_sink != eff_sink ||
        s_meta.k_sel != k_sel ||
        s_meta.gqa != gqa ||
        n_new < 0 ||
        n_new > max_new_pages ||
        s_meta.lease_len < k_sel ||
        s_meta.lease_len > max_lease_pages ||
        n_cand > max_cand_pages) {
        if (tid == 0) {
            row_hit[hit_idx] = 0u;
        }
        return;
    }

    // Verify 128-bit fingerprint over ALL anchored middle (lp, phys_b, lm_block_ver[pb]) entries
    const int32_t * seq_bt = block_tables + size_t(seq) * size_t(max_blocks_per_seq);
    __shared__ uint64_t s_fp_h0[8];
    __shared__ uint64_t s_fp_h1[8];
    __shared__ int32_t  s_fp_ok;
    uint64_t cur_h0 = 0ULL;
    uint64_t cur_h1 = 0ULL;
    l0xre_compute_mid_bt_fingerprint(
        seq_bt, lm_block_ver, eff_sink, s_meta.win_start, num_blocks,
        tid, s_fp_h0, s_fp_h1, cur_h0, cur_h1);
    if (tid == 0) {
        s_fp_ok = (cur_h0 == s_meta.bt_ver_h0 && cur_h1 == s_meta.bt_ver_h1) ? 1 : 0;
    }
    __syncthreads();
    if (s_fp_ok == 0) {
        if (tid == 0) {
            row_hit[hit_idx] = 0u;
        }
        return;
    }

    const int32_t * my_leased_pages = leased_pages_all + slot * size_t(max_lease_pages);
    const float * my_anchor_q = anchor_q_all + slot * size_t(max_gqa) * HEAD_DIM;

    // Load current query into shared memory
    extern __shared__ float s_q[];
    const int32_t q_elems = gqa * HEAD_DIM;
    const int32_t h_q_base = h_kv * gqa;
    const __nv_bfloat16 * q_row = query_bf16 + size_t(row) * size_t(query_stride_tok) + size_t(h_q_base) * HEAD_DIM;
    for (int32_t i = tid; i < q_elems; i += blockDim.x) {
        s_q[i] = __bfloat162float(q_row[i]);
    }

    __shared__ int32_t s_nonfinite;
    __shared__ float   s_warp_delta[8];
    __shared__ float   s_warp_qnorm[8];
    __shared__ float   s_delta_max;
    __shared__ float   s_cur_q_norm;
    if (tid == 0) {
        s_nonfinite = 0;
    }
    __syncthreads();

    // Compute exact max_g ||q_g - anchor_q_g||_2 and max_g ||q_g||_2 across GQA heads
    constexpr int NBLKS = HEAD_DIM / 32;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float warp_max_d = 0.0f;
    float warp_max_q = 0.0f;
    for (int32_t g = warp; g < gqa; g += 8) {
        float d2 = 0.0f;
        float q2 = 0.0f;
        const float * qg = s_q + g * HEAD_DIM;
        const float * ag = my_anchor_q + g * HEAD_DIM;
#pragma unroll
        for (int b = 0; b < NBLKS; ++b) {
            const float qv = qg[b * 32 + lane];
            const float av = ag[b * 32 + lane];
            const float diff = qv - av;
            if (!isfinite(qv) || !isfinite(av) || !isfinite(diff)) {
                atomicOr(&s_nonfinite, 1);
            }
            d2 = fmaf(diff, diff, d2);
            q2 = fmaf(qv, qv, q2);
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            d2 += __shfl_xor_sync(0xffffffffu, d2, mask);
            q2 += __shfl_xor_sync(0xffffffffu, q2, mask);
        }
        const float dist = sqrtf(d2);
        const float qn = sqrtf(q2);
        if (!isfinite(dist) || !isfinite(qn)) {
            atomicOr(&s_nonfinite, 1);
        }
        warp_max_d = fmaxf(warp_max_d, dist);
        warp_max_q = fmaxf(warp_max_q, qn);
    }
    if (lane == 0) {
        s_warp_delta[warp] = warp_max_d;
        s_warp_qnorm[warp] = warp_max_q;
    }
    __syncthreads();

    if (tid == 0) {
        float dm = 0.0f;
        float qm = 0.0f;
        for (int w = 0; w < 8; ++w) {
            dm = fmaxf(dm, s_warp_delta[w]);
            qm = fmaxf(qm, s_warp_qnorm[w]);
        }
        s_delta_max = dm;
        s_cur_q_norm = qm;
    }
    __syncthreads();

    if (s_nonfinite != 0) {
        if (tid == 0) {
            row_hit[hit_idx] = 0u;
        }
        return;
    }

    // Score ONLY the leased candidates + up to n_new newly graduated middle pages
    float * my_cand_scores = cand_scores_all + size_t(hit_idx) * size_t(max_cand_pages);
    int32_t * my_cand_pages = cand_pages_all + size_t(hit_idx) * size_t(max_cand_pages);

    for (int32_t ci = warp; ci < n_cand; ci += 8) {
        const int32_t log_p = (ci < s_meta.lease_len)
            ? my_leased_pages[ci]
            : (s_meta.win_start + (ci - s_meta.lease_len));
        const int32_t phys_b = seq_bt[log_p];
        if (phys_b < 0 || phys_b >= num_blocks) {
            if (lane == 0) {
                my_cand_pages[ci] = log_p;
                my_cand_scores[ci] = -1e30f;
            }
            continue;
        }
        const size_t lm_base = (size_t(phys_b) * size_t(num_kv_heads) + size_t(h_kv)) * HEAD_DIM;
        const float best_g = l0xre_quest_score_page<HEAD_DIM, false>(
            s_q, k_min + lm_base, k_max + lm_base, gqa, lane, nullptr);
        if (lane == 0) {
            my_cand_pages[ci] = log_p;
            my_cand_scores[ci] = best_g;
            if (!isfinite(best_g)) {
                atomicOr(&s_nonfinite, 1);
            }
        }
    }
    __syncthreads();

    // Exact k_sel-th largest score inside the candidate set
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int32_t  s_rem_k;
    __shared__ int32_t  s_out_cnt;
    __shared__ int32_t  s_n_gt;
    __shared__ int32_t  s_n_eq;
    __shared__ int32_t  s_certified;

    const uint32_t thresh = l0xre_block_radix_select_k(
        my_cand_scores, n_cand, k_sel, s_hist, s_prefix, s_mask, s_rem_k, tid);

    if (tid == 0) {
        s_n_gt = 0;
        s_n_eq = 0;
        s_out_cnt = 0;
    }
    __syncthreads();

    // Count strictly-greater and tied candidates to detect any straddling tie at the cutoff
    for (int32_t ci = tid; ci < n_cand; ci += blockDim.x) {
        const uint32_t key = l0xre_float_to_ordered(my_cand_scores[ci]);
        if (key > thresh) {
            atomicAdd(&s_n_gt, 1);
        } else if (key == thresh) {
            atomicAdd(&s_n_eq, 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        const float tau_k = l0xre_ordered_to_float(thresh);
        const float delta_max = s_delta_max;
        const float cur_q_norm = s_cur_q_norm;
        // Require no straddling tie at the k_sel boundary so candidate emission is set-unique
        bool ok = (s_nonfinite == 0) &&
                  (s_n_gt + s_n_eq <= k_sel) &&
                  isfinite(delta_max) &&
                  isfinite(cur_q_norm) &&
                  isfinite(s_meta.anchor_q_norm) &&
                  isfinite(tau_k);
        bool has_omit = false;
        float u_omit = -FLT_MAX;
        const float q_err_scale = s_meta.anchor_q_norm + cur_q_norm + delta_max;
        if (!isfinite(q_err_scale)) {
            ok = false;
        }
        for (int b = 0; ok && b < L0XRE_LEASE_NUM_BUCKETS; ++b) {
            if (s_meta.env_cnt[b] > 0u) {
                has_omit = true;
                const float ub = s_meta.env_u[b];
                const float mb = s_meta.env_m[b];
                const float prod = delta_max * mb;
                // Forward-error bound proportional to (||Q^(0)|| + ||Q|| + delta_max) * ||m_p||_2
                // remains sound even under catastrophic cancellation in FP32 dot products.
                const float fp_err = L0XRE_CERT_FP32_GAMMA * (q_err_scale * mb) + 1e-5f;
                const float padded = ub + prod + fp_err;
                if (!isfinite(prod) || !isfinite(fp_err) || !isfinite(padded)) {
                    ok = false;
                    break;
                }
                u_omit = fmaxf(u_omit, padded);
            }
        }
        if (ok && has_omit) {
            ok = isfinite(u_omit) && (u_omit < tau_k);
        }
        s_certified = ok ? 1 : 0;
        if (!ok) {
            row_hit[hit_idx] = 0u;
        }
    }
    __syncthreads();

    if (s_certified == 0) {
        return;
    }

    // Certified exact HIT: emit sink, top-k_sel from candidates (zero straddling ties), and window
    for (int32_t i = tid; i < eff_sink; i += blockDim.x) {
        my_out[i] = i;
    }
    for (int32_t i = tid; i < n_win; i += blockDim.x) {
        my_out[eff_sink + k_sel + i] = win_emit_start + i;
    }

    for (int32_t ci = tid; ci < n_cand; ci += blockDim.x) {
        const uint32_t key = l0xre_float_to_ordered(my_cand_scores[ci]);
        if (key >= thresh) {
            const int32_t pos = atomicAdd(&s_out_cnt, 1);
            if (pos < k_sel) {
                my_out[eff_sink + pos] = my_cand_pages[ci];
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        out_counts[size_t(row) * size_t(num_kv_heads) + size_t(h_kv)] = eff_sink + k_sel + n_win;
        row_hit[hit_idx] = 1u;
        if (lease_stats) {
            atomicAdd(reinterpret_cast<unsigned long long *>(&lease_stats->hits), 1ULL);
            atomicAdd(reinterpret_cast<unsigned long long *>(&lease_stats->pages_scored_leased),
                      static_cast<unsigned long long>(n_cand));
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel B (Exact full-scan fallback + 16-cell 2D envelope re-anchor):
//   - Immediate no-op exit when Kernel A already certified row_hit == 1.
//   - Uses per-chunk cudaMemsetAsync-reset claim_flag[slot] (100% CUDA-graph safe across replays)
//     so at most one missing query row per (seq, h_kv) writes the new anchor.
// ---------------------------------------------------------------------------
template <int HEAD_DIM>
__global__ void l0xre_lease_anchor_kernel(
        const __nv_bfloat16 * __restrict__ query_bf16,
        int32_t query_stride_tok,
        const __half * __restrict__ k_min,
        const __half * __restrict__ k_max,
        const uint32_t * __restrict__ lm_block_ver,
        const int32_t * __restrict__ block_tables,
        const int32_t * __restrict__ query_seq_idx,
        const int32_t * __restrict__ query_positions,
        float * __restrict__ scratch_scores,
        float * __restrict__ scratch_norms,
        const uint8_t * __restrict__ row_hit,
        l0xre_lease_slot_meta * __restrict__ lease_meta,
        float * __restrict__ anchor_q_all,
        int32_t * __restrict__ leased_pages_all,
        uint32_t * __restrict__ claim_flag,
        l0xre_route_lease_stats_t * __restrict__ lease_stats,
        int32_t * __restrict__ out_pages,
        int32_t * __restrict__ out_counts,
        int32_t q_offset,
        int32_t q_chunk,
        int32_t num_q_heads,
        int32_t num_kv_heads,
        int32_t block_size,
        int32_t num_blocks,
        int32_t num_seqs,
        int32_t max_blocks_per_seq,
        int32_t sink_pages,
        int32_t window_pages,
        int32_t top_k_pages,
        int32_t dense_threshold_pages,
        int32_t max_selected_pages,
        int32_t max_seqs,
        int32_t max_gqa,
        int32_t slack_pages,
        int32_t max_lease_pages) {
    const int32_t local_row = blockIdx.x;
    const int32_t h_kv = blockIdx.y;
    const int32_t tid = threadIdx.x;
    if (local_row >= q_chunk || h_kv >= num_kv_heads) {
        return;
    }

    const int32_t hit_idx = local_row * num_kv_heads + h_kv;
    if (row_hit[hit_idx] != 0u) {
        return;
    }

    const int32_t row = q_offset + local_row;
    const int32_t seq = query_seq_idx[row];
    if (seq < 0 || seq >= num_seqs) {
        if (tid == 0) {
            out_counts[size_t(row) * size_t(num_kv_heads) + size_t(h_kv)] = 0;
        }
        return;
    }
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

    const int32_t eff_sink = min(min(sink_pages, num_pages), max_selected_pages);
    int32_t win_start = num_pages - window_pages;
    if (win_start < eff_sink) {
        win_start = eff_sink;
    }
    const int32_t n_win_raw = num_pages - win_start;
    const int32_t n_win = min(n_win_raw, max_selected_pages - eff_sink);
    const int32_t win_emit_start = num_pages - n_win;
    const int32_t n_mid = win_start - eff_sink;
    int32_t k_sel = min(top_k_pages, n_mid);
    if (eff_sink + k_sel + n_win > max_selected_pages) {
        k_sel = max(0, max_selected_pages - eff_sink - n_win);
    }

    for (int32_t i = tid; i < eff_sink; i += blockDim.x) {
        my_out[i] = i;
    }
    for (int32_t i = tid; i < n_win; i += blockDim.x) {
        my_out[eff_sink + k_sel + i] = win_emit_start + i;
    }
    if (k_sel <= 0 || n_mid <= 0) {
        if (tid == 0) {
            out_counts[size_t(row) * size_t(num_kv_heads) + size_t(h_kv)] = eff_sink + n_win;
        }
        return;
    }

    const int32_t gqa = num_q_heads / num_kv_heads;
    const int32_t h_q_base = h_kv * gqa;

    extern __shared__ float s_q[];
    const int32_t q_elems = gqa * HEAD_DIM;
    const __nv_bfloat16 * q_row = query_bf16 + size_t(row) * size_t(query_stride_tok) + size_t(h_q_base) * HEAD_DIM;

    __shared__ int32_t  s_nonfinite;
    __shared__ uint32_t s_max_norm_ord;
    __shared__ int32_t  s_won_anchor;
    __shared__ float    s_warp_qnorm[8];
    __shared__ float    s_anchor_q_norm;
    if (tid == 0) {
        s_nonfinite = 0;
        s_max_norm_ord = l0xre_float_to_ordered(0.0f);
        const bool eligible = (seq < max_seqs &&
                               gqa <= max_gqa &&
                               k_sel <= max_lease_pages &&
                               lm_block_ver != nullptr);
        if (eligible) {
            const size_t slot = size_t(seq) * size_t(num_kv_heads) + size_t(h_kv);
            s_won_anchor = (atomicExch(&claim_flag[slot], 1u) == 0u) ? 1 : 0;
        } else {
            s_won_anchor = 0;
        }
    }
    __syncthreads();

    for (int32_t i = tid; i < q_elems; i += blockDim.x) {
        const float qv = __bfloat162float(q_row[i]);
        s_q[i] = qv;
        if (!isfinite(qv)) {
            atomicOr(&s_nonfinite, 1);
        }
    }
    __syncthreads();

    float * my_scores = scratch_scores + size_t(hit_idx) * size_t(max_blocks_per_seq);
    float * my_norms = scratch_norms + size_t(hit_idx) * size_t(max_blocks_per_seq);
    const int32_t * seq_bt = block_tables + size_t(seq) * size_t(max_blocks_per_seq);

    constexpr int NBLKS = HEAD_DIM / 32;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool do_anchor = (s_won_anchor != 0);

    // Compute anchor_q_norm = max_g ||q_g||_2 when anchoring
    if (do_anchor) {
        float wmax = 0.0f;
        for (int32_t g = warp; g < gqa; g += 8) {
            const float * qg = s_q + g * HEAD_DIM;
            float q2 = 0.0f;
#pragma unroll
            for (int b = 0; b < NBLKS; ++b) {
                const float qv = qg[b * 32 + lane];
                q2 = fmaf(qv, qv, q2);
            }
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                q2 += __shfl_xor_sync(0xffffffffu, q2, mask);
            }
            const float qn = sqrtf(q2);
            if (!isfinite(qn)) {
                atomicOr(&s_nonfinite, 1);
            }
            wmax = fmaxf(wmax, qn);
        }
        if (lane == 0) {
            s_warp_qnorm[warp] = wmax;
        }
        __syncthreads();
        if (tid == 0) {
            float qm = 0.0f;
            for (int w = 0; w < 8; ++w) {
                qm = fmaxf(qm, s_warp_qnorm[w]);
            }
            s_anchor_q_norm = qm;
        }
    }

    for (int32_t idx = warp; idx < n_mid; idx += 8) {
        const int32_t log_p = eff_sink + idx;
        const int32_t phys_b = seq_bt[log_p];
        if (phys_b < 0 || phys_b >= num_blocks) {
            if (lane == 0) {
                my_scores[idx] = -1e30f;
                if (do_anchor) {
                    my_norms[idx] = 0.0f;
                }
            }
            continue;
        }
        const size_t lm_base = (size_t(phys_b) * size_t(num_kv_heads) + size_t(h_kv)) * HEAD_DIM;
        float m_norm = 0.0f;
        const float best_g = do_anchor
            ? l0xre_quest_score_page<HEAD_DIM, true>(s_q, k_min + lm_base, k_max + lm_base, gqa, lane, &m_norm)
            : l0xre_quest_score_page<HEAD_DIM, false>(s_q, k_min + lm_base, k_max + lm_base, gqa, lane, nullptr);
        if (lane == 0) {
            my_scores[idx] = best_g;
            if (do_anchor) {
                my_norms[idx] = m_norm;
                if (!isfinite(best_g) || !isfinite(m_norm)) {
                    atomicOr(&s_nonfinite, 1);
                } else {
                    atomicMax(&s_max_norm_ord, l0xre_float_to_ordered(m_norm));
                }
            }
        }
    }
    __syncthreads();

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int32_t  s_rem_k;
    __shared__ int32_t  s_out_cnt;

    const uint32_t thresh_k = l0xre_block_radix_select_k(
        my_scores, n_mid, k_sel, s_hist, s_prefix, s_mask, s_rem_k, tid);

    if (tid == 0) {
        s_out_cnt = 0;
    }
    __syncthreads();

    for (int32_t idx = tid; idx < n_mid; idx += blockDim.x) {
        const uint32_t key = l0xre_float_to_ordered(my_scores[idx]);
        if (key > thresh_k) {
            const int32_t pos = atomicAdd(&s_out_cnt, 1);
            if (pos < k_sel) {
                my_out[eff_sink + pos] = eff_sink + idx;
            }
        }
    }
    __syncthreads();

    for (int32_t idx = tid; idx < n_mid; idx += blockDim.x) {
        const uint32_t key = l0xre_float_to_ordered(my_scores[idx]);
        if (key == thresh_k) {
            const int32_t pos = atomicAdd(&s_out_cnt, 1);
            if (pos < k_sel) {
                my_out[eff_sink + pos] = eff_sink + idx;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        out_counts[size_t(row) * size_t(num_kv_heads) + size_t(h_kv)] = eff_sink + k_sel + n_win;
        if (lease_stats) {
            atomicAdd(reinterpret_cast<unsigned long long *>(&lease_stats->misses), 1ULL);
            atomicAdd(reinterpret_cast<unsigned long long *>(&lease_stats->pages_scored_full),
                      static_cast<unsigned long long>(n_mid));
        }
    }

    if (!do_anchor) {
        return;
    }

    const size_t slot = size_t(seq) * size_t(num_kv_heads) + size_t(h_kv);
    if (s_nonfinite != 0) {
        if (tid == 0) {
            lease_meta[slot].valid = 0;
        }
        return;
    }

    // Compute 128-bit fingerprint over anchored middle (lp, phys_b, lm_block_ver[pb]) entries
    __shared__ uint64_t s_fp_h0[8];
    __shared__ uint64_t s_fp_h1[8];
    uint64_t anchor_h0 = 0ULL;
    uint64_t anchor_h1 = 0ULL;
    l0xre_compute_mid_bt_fingerprint(
        seq_bt, lm_block_ver, eff_sink, win_start, num_blocks,
        tid, s_fp_h0, s_fp_h1, anchor_h0, anchor_h1);

    // Build anchored top-(k_sel + slack) candidate set and 16-cell 2D omitted upper envelope
    const int32_t desired_lease = min(max_lease_pages, k_sel + slack_pages);
    const int32_t lease_len = min(n_mid, desired_lease);
    const uint32_t thresh_l = (lease_len < n_mid)
        ? ((lease_len == k_sel) ? thresh_k
                                : l0xre_block_radix_select_k(my_scores, n_mid, lease_len, s_hist, s_prefix, s_mask, s_rem_k, tid))
        : 0u;

    __shared__ int32_t  s_lease_cnt;
    __shared__ uint32_t s_env_u_ord[L0XRE_LEASE_NUM_BUCKETS];
    __shared__ uint32_t s_env_m_ord[L0XRE_LEASE_NUM_BUCKETS];
    __shared__ uint32_t s_env_cnt[L0XRE_LEASE_NUM_BUCKETS];

    if (tid == 0) {
        s_lease_cnt = 0;
    }
    if (tid < L0XRE_LEASE_NUM_BUCKETS) {
        s_env_u_ord[tid] = 0u;
        s_env_m_ord[tid] = l0xre_float_to_ordered(0.0f);
        s_env_cnt[tid] = 0u;
    }
    __syncthreads();

    int32_t * my_leased_pages = leased_pages_all + slot * size_t(max_lease_pages);
    const float max_norm = l0xre_ordered_to_float(s_max_norm_ord);
    const float inv_max_norm = (max_norm > 0.0f) ? (float(L0XRE_LEASE_NORM_BINS) / max_norm) : 0.0f;
    const float tau_l_f = l0xre_ordered_to_float(thresh_l);
    const float score_span = fmaxf(fabsf(tau_l_f), 1.0f);

    // 2D (score_gap x norm) bucketing avoids pairing near-threshold omitted pages with
    // far-below-threshold high-norm outliers, tightening the certified upper envelope.
    auto fold_omitted = [&](int32_t idx) {
        const float sc = my_scores[idx];
        const float mn = my_norms[idx];
        int nb = (max_norm > 0.0f) ? int(mn * inv_max_norm) : 0;
        if (nb < 0) nb = 0;
        if (nb >= L0XRE_LEASE_NORM_BINS) nb = L0XRE_LEASE_NORM_BINS - 1;
        const float gap = fmaxf(0.0f, tau_l_f - sc);
        int sb = int((gap / score_span) * float(L0XRE_LEASE_SCORE_BINS));
        if (sb < 0) sb = 0;
        if (sb >= L0XRE_LEASE_SCORE_BINS) sb = L0XRE_LEASE_SCORE_BINS - 1;
        const int b = sb * L0XRE_LEASE_NORM_BINS + nb;
        atomicAdd(&s_env_cnt[b], 1u);
        atomicMax(&s_env_u_ord[b], l0xre_float_to_ordered(sc));
        atomicMax(&s_env_m_ord[b], l0xre_float_to_ordered(mn));
    };

    if (lease_len == n_mid) {
        for (int32_t idx = tid; idx < n_mid; idx += blockDim.x) {
            my_leased_pages[idx] = eff_sink + idx;
        }
    } else {
        for (int32_t idx = tid; idx < n_mid; idx += blockDim.x) {
            const uint32_t key = l0xre_float_to_ordered(my_scores[idx]);
            if (key > thresh_l) {
                const int32_t pos = atomicAdd(&s_lease_cnt, 1);
                if (pos < lease_len) {
                    my_leased_pages[pos] = eff_sink + idx;
                } else {
                    fold_omitted(idx);
                }
            } else if (key < thresh_l) {
                fold_omitted(idx);
            }
        }
        __syncthreads();

        for (int32_t idx = tid; idx < n_mid; idx += blockDim.x) {
            const uint32_t key = l0xre_float_to_ordered(my_scores[idx]);
            if (key == thresh_l) {
                const int32_t pos = atomicAdd(&s_lease_cnt, 1);
                if (pos < lease_len) {
                    my_leased_pages[pos] = eff_sink + idx;
                } else {
                    fold_omitted(idx);
                }
            }
        }
    }

    float * my_anchor_q = anchor_q_all + slot * size_t(max_gqa) * HEAD_DIM;
    for (int32_t i = tid; i < q_elems; i += blockDim.x) {
        my_anchor_q[i] = s_q[i];
    }
    __syncthreads();

    if (tid == 0) {
        l0xre_lease_slot_meta m{};
        m.valid = 1;
        m.eff_sink = eff_sink;
        m.win_start = win_start;
        m.k_sel = k_sel;
        m.lease_len = lease_len;
        m.gqa = gqa;
        m.anchor_q_norm = s_anchor_q_norm;
        m.bt_ver_h0 = anchor_h0;
        m.bt_ver_h1 = anchor_h1;
        for (int b = 0; b < L0XRE_LEASE_NUM_BUCKETS; ++b) {
            m.env_cnt[b] = s_env_cnt[b];
            m.env_u[b] = (s_env_cnt[b] > 0u) ? l0xre_ordered_to_float(s_env_u_ord[b]) : -FLT_MAX;
            m.env_m[b] = (s_env_cnt[b] > 0u) ? l0xre_ordered_to_float(s_env_m_ord[b]) : 0.0f;
        }
        lease_meta[slot] = m;
    }
}

__global__ void l0xre_lease_invalidate_seqs_kernel(
        l0xre_lease_slot_meta * __restrict__ meta,
        const int32_t * __restrict__ seq_ids,
        int32_t num_seqs,
        int32_t max_seqs,
        int32_t num_kv_heads) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t total = num_seqs * num_kv_heads;
    if (i >= total) {
        return;
    }
    const int32_t s_idx = i / num_kv_heads;
    const int32_t h_kv = i % num_kv_heads;
    const int32_t seq = seq_ids[s_idx];
    if (seq >= 0 && seq < max_seqs) {
        meta[size_t(seq) * size_t(num_kv_heads) + size_t(h_kv)].valid = 0;
    }
}

__global__ void l0xre_lease_invalidate_all_kernel(
        l0xre_lease_slot_meta * __restrict__ meta,
        int32_t total_slots) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_slots) {
        meta[i].valid = 0;
    }
}

bool validate_select_params(const l0xre_layer_pool_t * pool, const l0xre_select_params_t * p) {
    if (!p || p->num_q_heads <= 0 || p->num_q_heads % pool->cfg.num_kv_heads != 0) {
        return false;
    }
    if (p->max_blocks_per_seq <= 0 || p->max_selected_pages <= 0 ||
        p->sink_pages < 0 || p->window_pages < 0 ||
        p->top_k_pages < 0 || p->dense_threshold_pages < 0) {
        return false;
    }
    return true;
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

    const int32_t chunk_max = std::min(p->num_queries, L0XRE_SELECTOR_Q_CHUNK);
    const size_t need_scores = size_t(chunk_max) * size_t(pool->cfg.num_kv_heads) * size_t(p->max_blocks_per_seq);
    l0xre_status_t st = l0xre_ensure_selector_scratch(pool, need_scores);
    if (st != L0XRE_OK) {
        return st;
    }

    for (int32_t q_off = 0; q_off < p->num_queries; q_off += L0XRE_SELECTOR_Q_CHUNK) {
        const int32_t cur_q = std::min(L0XRE_SELECTOR_Q_CHUNK, p->num_queries - q_off);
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

template <int HEAD_DIM>
l0xre_status_t launch_leased_selector(
        l0xre_layer_pool_t * pool,
        l0xre_route_lease_t * lease,
        const __nv_bfloat16 * q_ptr,
        int32_t query_stride_tok,
        const int32_t * d_block_tables,
        int32_t num_seqs,
        const int32_t * d_query_seq_idx,
        const int32_t * d_query_positions,
        const l0xre_select_params_t * p,
        int32_t * d_selected_logical_pages,
        int32_t * d_selected_counts,
        cudaStream_t stream) {
    const int32_t gqa = p->num_q_heads / pool->cfg.num_kv_heads;
    const size_t smem_bytes = size_t(gqa) * size_t(HEAD_DIM) * sizeof(float);

    const int32_t chunk_max = std::min(p->num_queries, L0XRE_SELECTOR_Q_CHUNK);
    const size_t need_scores = size_t(chunk_max) * size_t(pool->cfg.num_kv_heads) * size_t(p->max_blocks_per_seq);
    l0xre_status_t st = l0xre_ensure_selector_scratch(pool, need_scores);
    if (st != L0XRE_OK) {
        return st;
    }
    st = l0xre_ensure_selector_norms_scratch(pool, need_scores);
    if (st != L0XRE_OK) {
        return st;
    }

    const size_t claim_bytes = size_t(lease->max_seqs) * size_t(lease->num_kv_heads) * sizeof(uint32_t);

    for (int32_t q_off = 0; q_off < p->num_queries; q_off += L0XRE_SELECTOR_Q_CHUNK) {
        const int32_t cur_q = std::min(L0XRE_SELECTOR_Q_CHUNK, p->num_queries - q_off);
        const dim3 grid(cur_q, pool->cfg.num_kv_heads);

        // Phase A: Read-only certified lease check
        l0xre_lease_check_kernel<HEAD_DIM><<<grid, 256, smem_bytes, stream>>>(
            q_ptr, query_stride_tok,
            pool->k_min, pool->k_max, pool->lm_block_ver,
            d_block_tables, d_query_seq_idx, d_query_positions,
            lease->meta, lease->anchor_q, lease->leased_pages,
            lease->row_hit, lease->cand_scores, lease->cand_pages, lease->stats_dev,
            d_selected_logical_pages, d_selected_counts,
            q_off, cur_q,
            p->num_q_heads, pool->cfg.num_kv_heads,
            pool->cfg.block_size, pool->cfg.num_blocks,
            num_seqs, p->max_blocks_per_seq,
            p->sink_pages, p->window_pages, p->top_k_pages,
            p->dense_threshold_pages, p->max_selected_pages,
            lease->max_seqs, lease->max_gqa,
            lease->max_lease_pages, lease->max_new_pages, lease->max_cand_pages);
        if (cudaGetLastError() != cudaSuccess) {
            return L0XRE_ERR_CUDA;
        }

        // Clear per-slot anchor claims on device stream (100% fresh on every CUDA graph replay)
        if (cudaMemsetAsync(lease->claim_flag, 0, claim_bytes, stream) != cudaSuccess) {
            return L0XRE_ERR_CUDA;
        }

        // Phase B: Exact full scan + re-anchor only on rows where Phase A missed
        l0xre_lease_anchor_kernel<HEAD_DIM><<<grid, 256, smem_bytes, stream>>>(
            q_ptr, query_stride_tok,
            pool->k_min, pool->k_max, pool->lm_block_ver,
            d_block_tables, d_query_seq_idx, d_query_positions,
            pool->selector_scores, pool->selector_norms,
            lease->row_hit,
            lease->meta, lease->anchor_q, lease->leased_pages,
            lease->claim_flag, lease->stats_dev,
            d_selected_logical_pages, d_selected_counts,
            q_off, cur_q,
            p->num_q_heads, pool->cfg.num_kv_heads,
            pool->cfg.block_size, pool->cfg.num_blocks,
            num_seqs, p->max_blocks_per_seq,
            p->sink_pages, p->window_pages, p->top_k_pages,
            p->dense_threshold_pages, p->max_selected_pages,
            lease->max_seqs, lease->max_gqa,
            lease->slack_pages, lease->max_lease_pages);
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
    if (!validate_select_params(pool, params)) {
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

l0xre_status_t l0xre_route_lease_create(
        const l0xre_layer_pool_t * pool,
        const l0xre_route_lease_config_t * cfg,
        l0xre_route_lease_t ** out_lease) {
    if (!pool || !cfg || !out_lease) {
        return L0XRE_ERR_INVALID_ARG;
    }
    *out_lease = nullptr;
    if (!pool->k_min || !pool->k_max) {
        return L0XRE_ERR_UNSUPPORTED;
    }
    if (cfg->max_seqs <= 0 || cfg->max_q_heads <= 0 ||
        cfg->max_q_heads % pool->cfg.num_kv_heads != 0 ||
        cfg->max_top_k_pages <= 0 || cfg->slack_pages < 0 || cfg->max_new_pages < 0) {
        return L0XRE_ERR_INVALID_ARG;
    }
    const int64_t lease_pages64 = int64_t(cfg->max_top_k_pages) + int64_t(cfg->slack_pages);
    const int64_t new_pages64 = (cfg->max_new_pages > 0) ? int64_t(cfg->max_new_pages) : 16;
    const int64_t cand_pages64 = lease_pages64 + new_pages64;
    if (lease_pages64 > int64_t(INT32_MAX) || cand_pages64 > int64_t(INT32_MAX) ||
        int64_t(cfg->max_seqs) * int64_t(pool->cfg.num_kv_heads) > int64_t(INT32_MAX)) {
        return L0XRE_ERR_INVALID_ARG;
    }
    auto checked_mul_sz = [](size_t a, size_t b, size_t & out) -> bool {
        if (a != 0u && b > (SIZE_MAX / a)) {
            return false;
        }
        out = a * b;
        return true;
    };

    const size_t total_slots = size_t(cfg->max_seqs) * size_t(pool->cfg.num_kv_heads);
    const size_t chunk_slots = size_t(L0XRE_SELECTOR_Q_CHUNK) * size_t(pool->cfg.num_kv_heads);
    const size_t max_gqa_sz = size_t(cfg->max_q_heads / pool->cfg.num_kv_heads);

    size_t meta_bytes = 0, anchor_elems = 0, anchor_bytes = 0;
    size_t lp_elems = 0, lp_bytes = 0, claim_bytes = 0, hit_bytes = 0;
    size_t cand_elems = 0, cand_score_bytes = 0, cand_page_bytes = 0;
    if (!checked_mul_sz(total_slots, sizeof(l0xre_lease_slot_meta), meta_bytes) ||
        !checked_mul_sz(total_slots, max_gqa_sz, anchor_elems) ||
        !checked_mul_sz(anchor_elems, size_t(pool->cfg.head_dim), anchor_elems) ||
        !checked_mul_sz(anchor_elems, sizeof(float), anchor_bytes) ||
        !checked_mul_sz(total_slots, size_t(lease_pages64), lp_elems) ||
        !checked_mul_sz(lp_elems, sizeof(int32_t), lp_bytes) ||
        !checked_mul_sz(total_slots, sizeof(uint32_t), claim_bytes) ||
        !checked_mul_sz(chunk_slots, sizeof(uint8_t), hit_bytes) ||
        !checked_mul_sz(chunk_slots, size_t(cand_pages64), cand_elems) ||
        !checked_mul_sz(cand_elems, sizeof(float), cand_score_bytes) ||
        !checked_mul_sz(cand_elems, sizeof(int32_t), cand_page_bytes)) {
        return L0XRE_ERR_INVALID_ARG;
    }

    if (cudaSetDevice(pool->cfg.device_id) != cudaSuccess) {
        return L0XRE_ERR_CUDA;
    }

    auto * lease = new l0xre_route_lease();
    lease->owner_pool_uid = pool->pool_uid;
    lease->device_id = pool->cfg.device_id;
    lease->num_kv_heads = pool->cfg.num_kv_heads;
    lease->head_dim = pool->cfg.head_dim;
    lease->max_seqs = cfg->max_seqs;
    lease->max_q_heads = cfg->max_q_heads;
    lease->max_gqa = cfg->max_q_heads / pool->cfg.num_kv_heads;
    lease->max_top_k_pages = cfg->max_top_k_pages;
    lease->slack_pages = cfg->slack_pages;
    lease->max_lease_pages = int32_t(lease_pages64);
    lease->max_new_pages = int32_t(new_pages64);
    lease->max_cand_pages = int32_t(cand_pages64);

    if (cudaMalloc(&lease->meta, meta_bytes) != cudaSuccess ||
        cudaMalloc(&lease->anchor_q, anchor_bytes) != cudaSuccess ||
        cudaMalloc(&lease->leased_pages, lp_bytes) != cudaSuccess ||
        cudaMalloc(&lease->claim_flag, claim_bytes) != cudaSuccess ||
        cudaMalloc(&lease->row_hit, hit_bytes) != cudaSuccess ||
        cudaMalloc(&lease->cand_scores, cand_score_bytes) != cudaSuccess ||
        cudaMalloc(&lease->cand_pages, cand_page_bytes) != cudaSuccess ||
        cudaMalloc(&lease->stats_dev, sizeof(l0xre_route_lease_stats_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        l0xre_route_lease_destroy(lease);
        return L0XRE_ERR_OOM_DEVICE;
    }

    if (cudaMemset(lease->meta, 0, meta_bytes) != cudaSuccess ||
        cudaMemset(lease->claim_flag, 0, claim_bytes) != cudaSuccess ||
        cudaMemset(lease->stats_dev, 0, sizeof(l0xre_route_lease_stats_t)) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
        l0xre_route_lease_destroy(lease);
        return L0XRE_ERR_CUDA;
    }

    *out_lease = lease;
    return L0XRE_OK;
}

void l0xre_route_lease_destroy(l0xre_route_lease_t * lease) {
    if (!lease) {
        return;
    }
    (void) cudaSetDevice(lease->device_id);
    if (lease->meta)         (void) cudaFree(lease->meta);
    if (lease->anchor_q)     (void) cudaFree(lease->anchor_q);
    if (lease->leased_pages) (void) cudaFree(lease->leased_pages);
    if (lease->claim_flag)   (void) cudaFree(lease->claim_flag);
    if (lease->row_hit)      (void) cudaFree(lease->row_hit);
    if (lease->cand_scores)  (void) cudaFree(lease->cand_scores);
    if (lease->cand_pages)   (void) cudaFree(lease->cand_pages);
    if (lease->stats_dev)    (void) cudaFree(lease->stats_dev);
    delete lease;
}

int32_t l0xre_route_lease_device_id(const l0xre_route_lease_t * lease) {
    return lease ? lease->device_id : -1;
}

l0xre_status_t l0xre_route_lease_invalidate(
        l0xre_route_lease_t * lease,
        const int32_t * d_seq_ids,
        int32_t num_seqs,
        cudaStream_t stream) {
    if (!lease) {
        return L0XRE_ERR_INVALID_ARG;
    }
    constexpr int threads = 256;
    if (!d_seq_ids || num_seqs <= 0) {
        const int32_t total = lease->max_seqs * lease->num_kv_heads;
        const int blocks = (total + threads - 1) / threads;
        l0xre_lease_invalidate_all_kernel<<<blocks, threads, 0, stream>>>(lease->meta, total);
    } else {
        const int32_t total = num_seqs * lease->num_kv_heads;
        const int blocks = (total + threads - 1) / threads;
        l0xre_lease_invalidate_seqs_kernel<<<blocks, threads, 0, stream>>>(
            lease->meta, d_seq_ids, num_seqs, lease->max_seqs, lease->num_kv_heads);
    }
    return cudaGetLastError() == cudaSuccess ? L0XRE_OK : L0XRE_ERR_CUDA;
}

l0xre_status_t l0xre_route_lease_get_stats(
        const l0xre_route_lease_t * lease,
        l0xre_route_lease_stats_t * out) {
    if (!lease || !out) {
        return L0XRE_ERR_INVALID_ARG;
    }
    if (cudaMemcpy(out, lease->stats_dev, sizeof(l0xre_route_lease_stats_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return L0XRE_ERR_CUDA;
    }
    return L0XRE_OK;
}

l0xre_status_t l0xre_route_lease_reset_stats(l0xre_route_lease_t * lease) {
    if (!lease) {
        return L0XRE_ERR_INVALID_ARG;
    }
    if (cudaMemset(lease->stats_dev, 0, sizeof(l0xre_route_lease_stats_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        return L0XRE_ERR_CUDA;
    }
    return L0XRE_OK;
}

l0xre_status_t l0xre_select_pages_leased_bf16(
        l0xre_layer_pool_t * pool,
        l0xre_route_lease_t * lease,
        const void * d_query_bf16,
        int32_t query_stride_tok,
        const int32_t * d_block_tables,
        int32_t num_seqs,
        const int32_t * d_query_seq_idx,
        const int32_t * d_query_positions,
        const l0xre_select_params_t * params,
        int32_t * d_selected_logical_pages,
        int32_t * d_selected_counts,
        cudaStream_t stream) {
    if (!pool || !lease || !params || !d_query_bf16 || !d_block_tables ||
        !d_query_seq_idx || !d_query_positions || !d_selected_logical_pages || !d_selected_counts ||
        num_seqs <= 0) {
        return L0XRE_ERR_INVALID_ARG;
    }
    if (params->num_queries <= 0) {
        return L0XRE_OK;
    }
    if (!pool->k_min || !pool->k_max) {
        return L0XRE_ERR_UNSUPPORTED;
    }
    // Enforce strict binding to the creating pool so another same-shaped layer cannot reuse stale envelopes
    if (lease->owner_pool_uid != pool->pool_uid ||
        lease->device_id != pool->cfg.device_id ||
        lease->num_kv_heads != pool->cfg.num_kv_heads ||
        lease->head_dim != pool->cfg.head_dim) {
        return L0XRE_ERR_INVALID_ARG;
    }
    if (!validate_select_params(pool, params)) {
        return L0XRE_ERR_INVALID_ARG;
    }

    const auto * q_ptr = static_cast<const __nv_bfloat16 *>(d_query_bf16);
    switch (pool->cfg.head_dim) {
        case 64:
            return launch_leased_selector<64>(pool, lease, q_ptr, query_stride_tok, d_block_tables,
                num_seqs, d_query_seq_idx, d_query_positions, params, d_selected_logical_pages, d_selected_counts, stream);
        case 128:
            return launch_leased_selector<128>(pool, lease, q_ptr, query_stride_tok, d_block_tables,
                num_seqs, d_query_seq_idx, d_query_positions, params, d_selected_logical_pages, d_selected_counts, stream);
        case 256:
            return launch_leased_selector<256>(pool, lease, q_ptr, query_stride_tok, d_block_tables,
                num_seqs, d_query_seq_idx, d_query_positions, params, d_selected_logical_pages, d_selected_counts, stream);
        default:
            return L0XRE_ERR_UNSUPPORTED;
    }
}

} // extern "C"
