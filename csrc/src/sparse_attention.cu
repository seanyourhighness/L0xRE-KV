// Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
// Direct-Host + 4-Way Set-Associative VRAM Hot-Cache Indirect Paged FlashAttention
// + Compact Deferred Promotion Kernel.
// Supports BF16, FP8 E4M3, and Q4_0 across head_dim in {64, 128, 256} and arbitrary GQA ratios.

#include "l0xre_internal.cuh"
#include "wavefit_splitk.cuh"

#include <algorithm>
#include <cfloat>

namespace {

constexpr int32_t ATTN_NWARPS = 4;
constexpr int32_t ATTN_GTILE = 4;

constexpr int32_t UPREFILL_NWARPS = 8;
constexpr int32_t UPREFILL_QT = 16;
constexpr int32_t UPREFILL_HT_SIZE = 2048;
constexpr int32_t UPREFILL_HT_MASK = UPREFILL_HT_SIZE - 1;
constexpr int32_t UPREFILL_BK_TOKS = 16;
constexpr int32_t MAX_SPARSE_SPLIT_K = 64;

template <int HEAD_DIM, l0xre_kv_format_t FMT, bool HOT_ENABLED, bool SPLIT_K>
__global__ void l0xre_paged_sparse_fattn_kernel(
        const __nv_bfloat16 * __restrict__ q_base,
        int32_t query_stride_tok,
        const char * __restrict__ host_k_dev,
        const char * __restrict__ host_v_dev,
        const char * __restrict__ hot_k,
        const char * __restrict__ hot_v,
        int32_t * __restrict__ hot_tags,
        const int32_t * __restrict__ block_tables,
        const int32_t * __restrict__ query_seq_idx,
        const int32_t * __restrict__ query_positions,
        const int32_t * __restrict__ selected_logical_pages,
        const int32_t * __restrict__ selected_counts,
        int32_t num_queries,
        int32_t num_q_heads,
        int32_t num_kv_heads,
        int32_t q_tiles_per_kv,
        int32_t block_size,
        int32_t num_blocks,
        int32_t max_blocks_per_seq,
        int32_t max_selected_pages,
        size_t  head_row_bytes,
        size_t  page_bytes,
        float   softmax_scale,
        int32_t pin_blocks,
        int32_t num_sets,
        int32_t hot_ways,
        bool    enable_promotion,
        uint32_t * __restrict__ promote_bm,
        int32_t * __restrict__ promote_count,
        int32_t * __restrict__ promote_slots,
        int32_t * __restrict__ promote_blocks,
        int32_t max_q,
        l0xre_hot_stats_t * __restrict__ stats,
        __nv_bfloat16 * __restrict__ out_bf16,
        int32_t out_stride_tok,
        float * __restrict__ part_o,
        float2 * __restrict__ part_ml,
        int32_t k_splits) {
    constexpr int NBLKS = HEAD_DIM / 32;

    const int32_t h_kv = int32_t(blockIdx.x) / q_tiles_per_kv;
    const int32_t q_tile = int32_t(blockIdx.x) % q_tiles_per_kv;
    const int32_t row = int32_t(blockIdx.y);
    const int32_t split_id = SPLIT_K ? int32_t(blockIdx.z) : 0;
    const int32_t lane = threadIdx.x;
    const int32_t warp = threadIdx.y;

    const int32_t gqa = num_q_heads / num_kv_heads;
    const int32_t g_start = q_tile * ATTN_GTILE;
    const int32_t g_count = min(ATTN_GTILE, gqa - g_start);
    const int32_t h_q_base = h_kv * gqa + g_start;

    const int32_t seq = query_seq_idx[row];
    const int32_t q_pos = query_positions[row];
    const int32_t total_seq_pages = min(max_blocks_per_seq, max(1, (q_pos + block_size) / block_size));

    int32_t n_sel = total_seq_pages;
    const int32_t * row_sel_pages = nullptr;
    if (selected_logical_pages != nullptr && selected_counts != nullptr) {
        n_sel = selected_counts[size_t(row) * size_t(num_kv_heads) + size_t(h_kv)];
        row_sel_pages = selected_logical_pages +
            (size_t(row) * size_t(num_kv_heads) + size_t(h_kv)) * size_t(max_selected_pages);
    }

    // Load scaled query vectors into registers
    float q_reg[ATTN_GTILE][NBLKS];
#pragma unroll
    for (int g = 0; g < ATTN_GTILE; ++g) {
        if (g < g_count) {
            const __nv_bfloat16 * qp = q_base + size_t(row) * size_t(query_stride_tok) +
                size_t(h_q_base + g) * HEAD_DIM;
#pragma unroll
            for (int b = 0; b < NBLKS; ++b) {
                q_reg[g][b] = __bfloat162float(__ldg(&qp[b * 32 + lane])) * softmax_scale;
            }
        } else {
#pragma unroll
            for (int b = 0; b < NBLKS; ++b) {
                q_reg[g][b] = 0.0f;
            }
        }
    }

    float acc[ATTN_GTILE][NBLKS];
    float m[ATTN_GTILE];
    float l[ATTN_GTILE];
#pragma unroll
    for (int g = 0; g < ATTN_GTILE; ++g) {
        m[g] = -FLT_MAX * 0.5f;
        l[g] = 0.0f;
#pragma unroll
        for (int b = 0; b < NBLKS; ++b) {
            acc[g][b] = 0.0f;
        }
    }

    const int32_t split_chunk = SPLIT_K ? ((n_sel + k_splits - 1) / k_splits) : n_sel;
    const int32_t j_begin = SPLIT_K ? (split_id * split_chunk) : 0;
    const int32_t j_end = SPLIT_K ? min(n_sel, j_begin + split_chunk) : n_sel;

    const int32_t * seq_bt = block_tables + size_t(seq) * size_t(max_blocks_per_seq);
    const bool can_update_meta = (q_tile == 0);

    uint32_t my_hits = 0;
    uint32_t my_misses = 0;

    for (int32_t j = j_begin + warp; j < j_end; j += ATTN_NWARPS) {
        const int32_t log_p = row_sel_pages ? row_sel_pages[j] : j;
        if (log_p < 0 || log_p >= max_blocks_per_seq) {
            continue;
        }
        const int32_t page_tok_start = log_p * block_size;
        if (page_tok_start > q_pos) {
            continue;
        }
        const int32_t phys_b = seq_bt[log_p];
        if (phys_b < 0 || phys_b >= num_blocks) {
            continue;
        }

        int32_t hot_slot = -1;
        if constexpr (HOT_ENABLED) {
            if (lane == 0) {
                bool is_hit = false;
                hot_slot = l0xre_probe_hot_page(
                    phys_b, hot_tags, pin_blocks, num_sets, hot_ways,
                    can_update_meta, enable_promotion,
                    promote_bm, promote_count, promote_slots, promote_blocks, max_q,
                    is_hit);
                if (can_update_meta && stats != nullptr) {
                    if (is_hit) {
                        ++my_hits;
                    } else {
                        ++my_misses;
                    }
                }
            }
            hot_slot = __shfl_sync(0xffffffffu, hot_slot, 0);
        }

        const char * k_page = (HOT_ENABLED && hot_slot >= 0)
            ? (hot_k + size_t(hot_slot) * page_bytes)
            : (host_k_dev + size_t(phys_b) * page_bytes);
        const char * v_page = (HOT_ENABLED && hot_slot >= 0)
            ? (hot_v + size_t(hot_slot) * page_bytes)
            : (host_v_dev + size_t(phys_b) * page_bytes);

        const int32_t tok_end = min(block_size, q_pos - page_tok_start + 1);
        for (int32_t t = 0; t < tok_end; ++t) {
            const size_t row_off = (size_t(t) * size_t(num_kv_heads) + size_t(h_kv)) * head_row_bytes;
            float k_vec[NBLKS];
            l0xre_load_kv_vec<HEAD_DIM, FMT>(k_page + row_off, lane, k_vec);

            float w_g[ATTN_GTILE];
            float max_w = 0.0f;
#pragma unroll
            for (int g = 0; g < ATTN_GTILE; ++g) {
                if (g < g_count) {
                    float dot = 0.0f;
#pragma unroll
                    for (int b = 0; b < NBLKS; ++b) {
                        dot = fmaf(q_reg[g][b], k_vec[b], dot);
                    }
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1) {
                        dot += __shfl_xor_sync(0xffffffffu, dot, mask);
                    }
                    if (dot > m[g]) {
                        const float alpha = __expf(m[g] - dot);
                        l[g] = l[g] * alpha + 1.0f;
#pragma unroll
                        for (int b = 0; b < NBLKS; ++b) {
                            acc[g][b] *= alpha;
                        }
                        m[g] = dot;
                        w_g[g] = 1.0f;
                        max_w = 1.0f;
                    } else {
                        const float diff = dot - m[g];
                        if (diff > -16.118095f) {
                            const float wt = __expf(diff);
                            l[g] += wt;
                            w_g[g] = wt;
                            max_w = fmaxf(max_w, wt);
                        } else {
                            w_g[g] = 0.0f;
                        }
                    }
                } else {
                    w_g[g] = 0.0f;
                }
            }

            // Skip V load entirely when softmax weight is negligible (huge PCIe traffic savings on cold pages!)
            if (max_w > 1e-7f) {
                float v_vec[NBLKS];
                l0xre_load_kv_vec<HEAD_DIM, FMT>(v_page + row_off, lane, v_vec);
#pragma unroll
                for (int g = 0; g < ATTN_GTILE; ++g) {
                    if (g < g_count && w_g[g] > 1e-7f) {
#pragma unroll
                        for (int b = 0; b < NBLKS; ++b) {
                            acc[g][b] = fmaf(w_g[g], v_vec[b], acc[g][b]);
                        }
                    }
                }
            }
        }
    }

    // Merge warp accumulators in shared memory via exact online log-sum-exp
    __shared__ float smem_m[ATTN_GTILE][ATTN_NWARPS];
    __shared__ float smem_l[ATTN_GTILE][ATTN_NWARPS];
    __shared__ float smem_acc[ATTN_NWARPS][NBLKS][32];
    __shared__ uint32_t smem_hits[ATTN_NWARPS];
    __shared__ uint32_t smem_misses[ATTN_NWARPS];

    if (lane == 0) {
#pragma unroll
        for (int g = 0; g < ATTN_GTILE; ++g) {
            smem_m[g][warp] = m[g];
            smem_l[g][warp] = l[g];
        }
        if constexpr (HOT_ENABLED) {
            smem_hits[warp] = my_hits;
            smem_misses[warp] = my_misses;
        }
    }

    for (int g = 0; g < g_count; ++g) {
        __syncthreads();
#pragma unroll
        for (int b = 0; b < NBLKS; ++b) {
            smem_acc[warp][b][lane] = acc[g][b];
        }
        __syncthreads();

        if (warp == 0) {
            float m_all = -INFINITY;
            for (int w = 0; w < ATTN_NWARPS; ++w) {
                if (smem_l[g][w] > 0.0f) {
                    m_all = fmaxf(m_all, smem_m[g][w]);
                }
            }
            float sw[ATTN_NWARPS];
            float l_all = 0.0f;
            for (int w = 0; w < ATTN_NWARPS; ++w) {
                sw[w] = (smem_l[g][w] > 0.0f) ? expf(smem_m[g][w] - m_all) : 0.0f;
                l_all += smem_l[g][w] * sw[w];
            }
            const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            const int32_t h_q = h_q_base + g;

            if constexpr (SPLIT_K) {
                const size_t head_slot = (size_t(split_id) * size_t(num_queries) + size_t(row)) * size_t(num_q_heads) + size_t(h_q);
                float * po = part_o + head_slot * HEAD_DIM;
#pragma unroll
                for (int b = 0; b < NBLKS; ++b) {
                    float val = 0.0f;
                    for (int w = 0; w < ATTN_NWARPS; ++w) {
                        val = fmaf(sw[w], smem_acc[w][b][lane], val);
                    }
                    po[b * 32 + lane] = val * inv_l;
                }
                if (lane == 0) {
                    part_ml[head_slot] = make_float2(m_all, l_all);
                }
            } else {
                __nv_bfloat16 * out_head = out_bf16 + size_t(row) * size_t(out_stride_tok) + size_t(h_q) * HEAD_DIM;
#pragma unroll
                for (int b = 0; b < NBLKS; ++b) {
                    float val = 0.0f;
                    for (int w = 0; w < ATTN_NWARPS; ++w) {
                        val = fmaf(sw[w], smem_acc[w][b][lane], val);
                    }
                    out_head[b * 32 + lane] = __float2bfloat16_rn(val * inv_l);
                }
            }
        }
    }

    if constexpr (HOT_ENABLED) {
        if (can_update_meta && stats != nullptr && warp == 0 && lane == 0) {
            unsigned long long th = 0, tm = 0;
            for (int w = 0; w < ATTN_NWARPS; ++w) {
                th += smem_hits[w];
                tm += smem_misses[w];
            }
            if (th) atomicAdd(reinterpret_cast<unsigned long long *>(&stats->hits), th);
            if (tm) atomicAdd(reinterpret_cast<unsigned long long *>(&stats->misses), tm);
        }
    }
}

template <int HEAD_DIM>
__global__ void l0xre_splitk_reduce_kernel(
        const float * __restrict__ part_o,
        const float2 * __restrict__ part_ml,
        __nv_bfloat16 * __restrict__ out_bf16,
        int32_t out_stride_tok,
        int32_t num_queries,
        int32_t num_q_heads,
        int32_t k_splits) {
    const int32_t h_q = blockIdx.x;
    const int32_t row = blockIdx.y;
    const int32_t d = threadIdx.x; // 0 .. HEAD_DIM - 1

    __shared__ float smem_w[MAX_SPARSE_SPLIT_K];
    __shared__ float smem_warp_m[2];
    __shared__ float smem_warp_l[2];
    __shared__ float smem_inv_l;

    // First 2 warps (d < 64) compute global softmax weights for up to 64 splits
    // (HEAD_DIM is guaranteed >= 64, so both warps are always full).
    float my_m = -INFINITY;
    float my_l = 0.0f;
    if (d < 64) {
        if (d < k_splits) {
            const size_t idx = (size_t(d) * size_t(num_queries) + size_t(row)) * size_t(num_q_heads) + size_t(h_q);
            const float2 ml = part_ml[idx];
            if (ml.y > 0.0f) {
                my_m = ml.x;
                my_l = ml.y;
            }
        }
        float wm = my_m;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, mask));
        }
        if ((d & 31) == 0) {
            smem_warp_m[d >> 5] = wm;
        }
    }
    __syncthreads();

    if (d < 64) {
        const float m_all = fmaxf(smem_warp_m[0], smem_warp_m[1]);
        const float w = (my_l > 0.0f) ? (my_l * expf(my_m - m_all)) : 0.0f;
        smem_w[d] = w;
        float wl = w;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            wl += __shfl_xor_sync(0xffffffffu, wl, mask);
        }
        if ((d & 31) == 0) {
            smem_warp_l[d >> 5] = wl;
        }
    }
    __syncthreads();

    if (d == 0) {
        const float l_all = smem_warp_l[0] + smem_warp_l[1];
        smem_inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    }
    __syncthreads();

    const float inv_l = smem_inv_l;
    float v = 0.0f;
    for (int s = 0; s < k_splits; ++s) {
        const float ws = smem_w[s];
        if (ws > 0.0f) {
            const size_t idx = (size_t(s) * size_t(num_queries) + size_t(row)) * size_t(num_q_heads) + size_t(h_q);
            v = fmaf(ws, part_o[idx * HEAD_DIM + d], v);
        }
    }
    __nv_bfloat16 * out_head = out_bf16 + size_t(row) * size_t(out_stride_tok) + size_t(h_q) * HEAD_DIM;
    out_head[d] = __float2bfloat16_rn(v * inv_l);
}

// Compact deferred promotion: 1 CTA per promoted page (loops over queue), vectorized 128-bit int4 copy
// of both K and V pages from host-mapped RAM into VRAM hot slots, then publishes tag and ages peer ways.
__global__ void l0xre_hot_promote_compact_kernel(
        const uint32_t * __restrict__ promote_bm,
        const int32_t * __restrict__ promote_count,
        const int32_t * __restrict__ promote_slots,
        const int32_t * __restrict__ promote_blocks,
        const int4 * __restrict__ host_k_dev,
        const int4 * __restrict__ host_v_dev,
        int4 * __restrict__ hot_k,
        int4 * __restrict__ hot_v,
        int32_t * __restrict__ hot_tags,
        size_t  page_int4s,
        int32_t pin_blocks,
        int32_t hot_ways,
        int32_t max_q,
        l0xre_hot_stats_t * __restrict__ stats) {
    const int32_t raw_total = *promote_count;
    const int32_t total = raw_total < max_q ? raw_total : max_q;
    if (total <= 0) {
        return;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0 && stats != nullptr) {
        atomicAdd(reinterpret_cast<unsigned long long *>(&stats->promotions), (unsigned long long)(total));
    }

    for (int32_t qidx = blockIdx.x; qidx < total; qidx += gridDim.x) {
        const int32_t slot = promote_slots[qidx];
        const int32_t blk = promote_blocks[qidx];

        const int4 * sk = host_k_dev + size_t(blk) * page_int4s;
        const int4 * sv = host_v_dev + size_t(blk) * page_int4s;
        int4 * dk = hot_k + size_t(slot) * page_int4s;
        int4 * dv = hot_v + size_t(slot) * page_int4s;

        for (size_t i = threadIdx.x; i < page_int4s; i += blockDim.x) {
            dk[i] = sk[i];
            dv[i] = sv[i];
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            hot_tags[slot] = l0xre_tag_pack(1, blk);
            if (slot >= pin_blocks && hot_ways > 1) {
                const int32_t rel = slot - pin_blocks;
                const int32_t set_base = pin_blocks + (rel / hot_ways) * hot_ways;
                for (int w = 0; w < hot_ways; ++w) {
                    const int32_t peer = set_base + w;
                    if (peer != slot &&
                        (promote_bm[uint32_t(peer) >> 5] & (1u << (uint32_t(peer) & 31u))) == 0u) {
                        const int32_t ptag = hot_tags[peer];
                        if (ptag >= 0) {
                            const int32_t ph = l0xre_tag_hot(ptag);
                            if (ph > 0) {
                                atomicCAS(&hot_tags[peer], ptag, l0xre_tag_pack(ph - 1, l0xre_tag_blk(ptag)));
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Universal SM80+/SM120 BF16 Tensor Core (mma.sync.aligned.m16n8k16) Q-Tiled Prefill Kernel
// for arbitrary Transformer models (--attention-backend L0XRE_HOST_SPARSE):
//   - 1 CTA = 8 warps (256 threads), processes UPREFILL_QT=16 query rows x up to 8 GQA heads.
//   - Works for BOTH dense mode (selected_logical_pages == nullptr) and universal sparse mode
//     (cooperative hash-union over the 16 rows' selected logical pages with chunked overflow fallback).
//   - Probes the 4-way VRAM hot cache ONCE per unique physical page and stages 16 KV tokens
//     at a time via l0xre_load_kv_vec<HEAD_DIM, FMT> (BF16 / FP8_E4M3 / Q4_0 / NVFP4 / NVFP4_SCALED).
template <int HEAD_DIM, l0xre_kv_format_t FMT, bool HOT_ENABLED>
__global__ void l0xre_paged_sparse_prefill_qtiled_kernel(
        const __nv_bfloat16 * __restrict__ q_base,
        int32_t query_stride_tok,
        const char * __restrict__ host_k_dev,
        const char * __restrict__ host_v_dev,
        const char * __restrict__ hot_k,
        const char * __restrict__ hot_v,
        int32_t * __restrict__ hot_tags,
        const int32_t * __restrict__ block_tables,
        const int32_t * __restrict__ query_seq_idx,
        const int32_t * __restrict__ query_positions,
        const int32_t * __restrict__ selected_logical_pages,
        const int32_t * __restrict__ selected_counts,
        int32_t num_queries,
        int32_t num_q_heads,
        int32_t num_kv_heads,
        int32_t q_tiles_per_kv,
        int32_t block_size,
        int32_t num_blocks,
        int32_t max_blocks_per_seq,
        int32_t max_selected_pages,
        size_t  head_row_bytes,
        size_t  page_bytes,
        float   softmax_scale,
        int32_t pin_blocks,
        int32_t num_sets,
        int32_t hot_ways,
        bool    enable_promotion,
        uint32_t * __restrict__ promote_bm,
        int32_t * __restrict__ promote_count,
        int32_t * __restrict__ promote_slots,
        int32_t * __restrict__ promote_blocks,
        int32_t max_q,
        l0xre_hot_stats_t * __restrict__ stats,
        __nv_bfloat16 * __restrict__ out_bf16,
        int32_t out_stride_tok) {
    constexpr int NBLKS = HEAD_DIM / 32;
    constexpr int K_STEPS = HEAD_DIM / 16;
    constexpr int D_TILES = HEAD_DIM / 8;
    constexpr int K_PAD = HEAD_DIM + 8;
    constexpr int V_PAD = 18;
    constexpr int32_t NTHREADS = UPREFILL_NWARPS * 32;

    const int32_t h_kv = int32_t(blockIdx.x) / q_tiles_per_kv;
    const int32_t q_tile = int32_t(blockIdx.x) % q_tiles_per_kv;
    const int32_t row_base = int32_t(blockIdx.y) * UPREFILL_QT;
    const int32_t lane = threadIdx.x;
    const int32_t warp = threadIdx.y;
    const int32_t tid = warp * 32 + lane;

    const int32_t group = lane >> 2;
    const int32_t t_in = lane & 3;

    const int32_t gqa = num_q_heads / num_kv_heads;
    const int32_t g_local = q_tile * UPREFILL_NWARPS + warp;
    const bool warp_active = (g_local < gqa);
    const int32_t h_q = h_kv * gqa + g_local;
    const bool can_update_meta = (q_tile == 0);
    const bool is_sparse = (selected_logical_pages != nullptr && selected_counts != nullptr);

    __shared__ alignas(16) union {
        struct {
            int32_t  ht_key[UPREFILL_HT_SIZE];
            uint32_t ht_mask[UPREFILL_HT_SIZE];
        } hash;
        __nv_bfloat16 smem_k[UPREFILL_BK_TOKS][K_PAD];
    } u_hk;
    __shared__ alignas(16) union {
        uint16_t      unique_slots[UPREFILL_HT_SIZE];
        __nv_bfloat16 smem_v_t[HEAD_DIM][V_PAD];
    } u_sv;
    __shared__ int32_t  s_unique_keys[UPREFILL_HT_SIZE];
    __shared__ uint16_t s_unique_masks[UPREFILL_HT_SIZE];
    __shared__ uint16_t s_tok_masks[UPREFILL_BK_TOKS];
    __shared__ int32_t  s_num_unique;
    __shared__ int32_t  s_overflow;
    __shared__ int32_t  s_page_hot_slot;

    __shared__ int32_t  s_req_ids[UPREFILL_QT];
    __shared__ int32_t  s_req_max_pos[UPREFILL_QT];
    __shared__ int32_t  s_num_uniq_reqs;
    __shared__ int8_t   s_row_req_local[UPREFILL_QT];
    __shared__ int32_t  s_row_pos[UPREFILL_QT];
    __shared__ int32_t  s_row_nsel[UPREFILL_QT];

    if (tid < UPREFILL_QT) {
        const int32_t r = row_base + tid;
        if (r < num_queries) {
            const int32_t seq = query_seq_idx[r];
            const int32_t pos = query_positions[r];
            s_req_ids[tid] = seq;
            s_row_pos[tid] = pos;
            if (is_sparse && seq >= 0) {
                s_row_nsel[tid] = selected_counts[size_t(r) * size_t(num_kv_heads) + size_t(h_kv)];
            } else {
                s_row_nsel[tid] = 0;
            }
        } else {
            s_req_ids[tid] = -1;
            s_row_pos[tid] = -1;
            s_row_nsel[tid] = 0;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int32_t uniq_reqs[UPREFILL_QT];
        int32_t uniq_maxp[UPREFILL_QT];
        int32_t n_uniq = 0;
        for (int i = 0; i < UPREFILL_QT; ++i) {
            const int32_t req = s_req_ids[i];
            if (req < 0) {
                s_row_req_local[i] = -1;
                continue;
            }
            int found = -1;
            for (int j = 0; j < n_uniq; ++j) {
                if (uniq_reqs[j] == req) {
                    found = j;
                    break;
                }
            }
            if (found < 0) {
                found = n_uniq;
                uniq_reqs[n_uniq] = req;
                uniq_maxp[n_uniq] = s_row_pos[i];
                ++n_uniq;
            } else {
                uniq_maxp[found] = max(uniq_maxp[found], s_row_pos[i]);
            }
            s_row_req_local[i] = int8_t(found);
        }
        s_num_uniq_reqs = n_uniq;
        for (int j = 0; j < n_uniq; ++j) {
            s_req_ids[j] = uniq_reqs[j];
            s_req_max_pos[j] = uniq_maxp[j];
        }
    }
    __syncthreads();

    const int32_t r0_abs = row_base + group;
    const int32_t r1_abs = row_base + group + 8;
    const bool r0_valid = (r0_abs < num_queries && s_row_req_local[group] >= 0);
    const bool r1_valid = (r1_abs < num_queries && s_row_req_local[group + 8] >= 0);

    uint32_t q_frag[K_STEPS][4];
    float o_acc[D_TILES][4];
    float m0 = -FLT_MAX * 0.5f;
    float m1 = -FLT_MAX * 0.5f;
    float l0 = 0.0f;
    float l1 = 0.0f;

    if (warp_active) {
        const __nv_bfloat16 * qp0 = r0_valid
            ? (q_base + size_t(r0_abs) * size_t(query_stride_tok) + size_t(h_q) * HEAD_DIM)
            : nullptr;
        const __nv_bfloat16 * qp1 = r1_valid
            ? (q_base + size_t(r1_abs) * size_t(query_stride_tok) + size_t(h_q) * HEAD_DIM)
            : nullptr;
#pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            const int k_base = ks * 16;
            if (qp0) {
                q_frag[ks][0] = l0xre_load_bf16x2_u32(&qp0[k_base + 2 * t_in]);
                q_frag[ks][2] = l0xre_load_bf16x2_u32(&qp0[k_base + 8 + 2 * t_in]);
            } else {
                q_frag[ks][0] = 0u;
                q_frag[ks][2] = 0u;
            }
            if (qp1) {
                q_frag[ks][1] = l0xre_load_bf16x2_u32(&qp1[k_base + 2 * t_in]);
                q_frag[ks][3] = l0xre_load_bf16x2_u32(&qp1[k_base + 8 + 2 * t_in]);
            } else {
                q_frag[ks][1] = 0u;
                q_frag[ks][3] = 0u;
            }
        }
#pragma unroll
        for (int dn = 0; dn < D_TILES; ++dn) {
            o_acc[dn][0] = 0.0f;
            o_acc[dn][1] = 0.0f;
            o_acc[dn][2] = 0.0f;
            o_acc[dn][3] = 0.0f;
        }
    }

    uint64_t my_hits = 0;
    uint64_t my_misses = 0;

    auto run_mma_stage = [&](int32_t stage_toks) __attribute__((always_inline)) {
        if (!warp_active || stage_toks <= 0) {
            return;
        }
        float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
        float s02 = 0.0f, s03 = 0.0f, s12 = 0.0f, s13 = 0.0f;
#pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            const int k_base = ks * 16;
            const uint32_t kb0_0 = l0xre_load_bf16x2_u32(&u_hk.smem_k[group][k_base + 2 * t_in]);
            const uint32_t kb0_1 = l0xre_load_bf16x2_u32(&u_hk.smem_k[group][k_base + 8 + 2 * t_in]);
            l0xre_mma_m16n8k16_bf16_acc(
                s00, s01, s10, s11,
                q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                kb0_0, kb0_1);

            const uint32_t kb1_0 = l0xre_load_bf16x2_u32(&u_hk.smem_k[group + 8][k_base + 2 * t_in]);
            const uint32_t kb1_1 = l0xre_load_bf16x2_u32(&u_hk.smem_k[group + 8][k_base + 8 + 2 * t_in]);
            l0xre_mma_m16n8k16_bf16_acc(
                s02, s03, s12, s13,
                q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                kb1_0, kb1_1);
        }

        const uint16_t r0_bit = uint16_t(1u << group);
        const uint16_t r1_bit = uint16_t(1u << (group + 8));
        const int c0 = 2 * t_in;
        const int c1 = c0 + 1;
        const int c2 = 8 + c0;
        const int c3 = 8 + c1;

        const bool v00 = r0_valid && (c0 < stage_toks) && ((s_tok_masks[c0] & r0_bit) != 0);
        const bool v01 = r0_valid && (c1 < stage_toks) && ((s_tok_masks[c1] & r0_bit) != 0);
        const bool v02 = r0_valid && (c2 < stage_toks) && ((s_tok_masks[c2] & r0_bit) != 0);
        const bool v03 = r0_valid && (c3 < stage_toks) && ((s_tok_masks[c3] & r0_bit) != 0);

        const bool v10 = r1_valid && (c0 < stage_toks) && ((s_tok_masks[c0] & r1_bit) != 0);
        const bool v11 = r1_valid && (c1 < stage_toks) && ((s_tok_masks[c1] & r1_bit) != 0);
        const bool v12 = r1_valid && (c2 < stage_toks) && ((s_tok_masks[c2] & r1_bit) != 0);
        const bool v13 = r1_valid && (c3 < stage_toks) && ((s_tok_masks[c3] & r1_bit) != 0);

        const float neg_inf = -FLT_MAX * 0.5f;
        const float sc00 = v00 ? (s00 * softmax_scale) : neg_inf;
        const float sc01 = v01 ? (s01 * softmax_scale) : neg_inf;
        const float sc02 = v02 ? (s02 * softmax_scale) : neg_inf;
        const float sc03 = v03 ? (s03 * softmax_scale) : neg_inf;

        const float sc10 = v10 ? (s10 * softmax_scale) : neg_inf;
        const float sc11 = v11 ? (s11 * softmax_scale) : neg_inf;
        const float sc12 = v12 ? (s12 * softmax_scale) : neg_inf;
        const float sc13 = v13 ? (s13 * softmax_scale) : neg_inf;

        float mt0 = fmaxf(fmaxf(sc00, sc01), fmaxf(sc02, sc03));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));

        float mt1 = fmaxf(fmaxf(sc10, sc11), fmaxf(sc12, sc13));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));

        const bool any0 = (mt0 > neg_inf * 0.5f);
        const bool any1 = (mt1 > neg_inf * 0.5f);

        float p00 = 0.0f, p01 = 0.0f, p02 = 0.0f, p03 = 0.0f;
        float alpha0 = 1.0f;
        float m_new0 = m0;
        if (any0) {
            m_new0 = fmaxf(m0, mt0);
            alpha0 = (l0 > 0.0f) ? __expf(m0 - m_new0) : 0.0f;
            if (l0 > 0.0f && alpha0 != 1.0f) {
#pragma unroll
                for (int dn = 0; dn < D_TILES; ++dn) {
                    o_acc[dn][0] *= alpha0;
                    o_acc[dn][1] *= alpha0;
                }
            }
            p00 = v00 ? __expf(sc00 - m_new0) : 0.0f;
            p01 = v01 ? __expf(sc01 - m_new0) : 0.0f;
            p02 = v02 ? __expf(sc02 - m_new0) : 0.0f;
            p03 = v03 ? __expf(sc03 - m_new0) : 0.0f;
        }
        float lt0 = (p00 + p01) + (p02 + p03);
        lt0 += __shfl_xor_sync(0xffffffffu, lt0, 1);
        lt0 += __shfl_xor_sync(0xffffffffu, lt0, 2);
        if (any0) {
            l0 = l0 * alpha0 + lt0;
            m0 = m_new0;
        }

        float p10 = 0.0f, p11 = 0.0f, p12 = 0.0f, p13 = 0.0f;
        float alpha1 = 1.0f;
        float m_new1 = m1;
        if (any1) {
            m_new1 = fmaxf(m1, mt1);
            alpha1 = (l1 > 0.0f) ? __expf(m1 - m_new1) : 0.0f;
            if (l1 > 0.0f && alpha1 != 1.0f) {
#pragma unroll
                for (int dn = 0; dn < D_TILES; ++dn) {
                    o_acc[dn][2] *= alpha1;
                    o_acc[dn][3] *= alpha1;
                }
            }
            p10 = v10 ? __expf(sc10 - m_new1) : 0.0f;
            p11 = v11 ? __expf(sc11 - m_new1) : 0.0f;
            p12 = v12 ? __expf(sc12 - m_new1) : 0.0f;
            p13 = v13 ? __expf(sc13 - m_new1) : 0.0f;
        }
        float lt1 = (p10 + p11) + (p12 + p13);
        lt1 += __shfl_xor_sync(0xffffffffu, lt1, 1);
        lt1 += __shfl_xor_sync(0xffffffffu, lt1, 2);
        if (any1) {
            l1 = l1 * alpha1 + lt1;
            m1 = m_new1;
        }

        if (!__any_sync(0xffffffffu, any0 || any1)) {
            return;
        }

        const uint32_t pa0 = l0xre_pack_bf162(p00, p01);
        const uint32_t pa1 = l0xre_pack_bf162(p10, p11);
        const uint32_t pa2 = l0xre_pack_bf162(p02, p03);
        const uint32_t pa3 = l0xre_pack_bf162(p12, p13);

#pragma unroll
        for (int dn = 0; dn < D_TILES; ++dn) {
            const int d_row = dn * 8 + group;
            const uint32_t vb0 = l0xre_load_bf16x2_u32(&u_sv.smem_v_t[d_row][2 * t_in]);
            const uint32_t vb1 = l0xre_load_bf16x2_u32(&u_sv.smem_v_t[d_row][8 + 2 * t_in]);
            l0xre_mma_m16n8k16_bf16_acc(
                o_acc[dn][0], o_acc[dn][1], o_acc[dn][2], o_acc[dn][3],
                pa0, pa1, pa2, pa3,
                vb0, vb1);
        }
    };

    // Process one physical KV page (probing the 4-way hot cache ONCE per page!)
    auto process_page = [&](int32_t req_loc, int32_t log_page, uint16_t page_mask) __attribute__((always_inline)) {
        if (page_mask == 0u || log_page < 0 || log_page >= max_blocks_per_seq) {
            return;
        }
        const int32_t req_id = s_req_ids[req_loc];
        if (req_id < 0) {
            return;
        }
        const int32_t phys_b = __ldg(&block_tables[size_t(req_id) * size_t(max_blocks_per_seq) + size_t(log_page)]);
        if (phys_b < 0 || phys_b >= num_blocks) {
            return;
        }

        if constexpr (HOT_ENABLED) {
            if (tid == 0) {
                bool is_hit = false;
                const int32_t hs = l0xre_probe_hot_page(
                    phys_b, hot_tags, pin_blocks, num_sets, hot_ways,
                    can_update_meta, enable_promotion,
                    promote_bm, promote_count, promote_slots, promote_blocks, max_q,
                    is_hit);
                s_page_hot_slot = hs;
                if (can_update_meta && stats != nullptr) {
                    if (is_hit) {
                        ++my_hits;
                    } else {
                        ++my_misses;
                    }
                }
            }
            __syncthreads();
        }
        const int32_t hot_slot = HOT_ENABLED ? s_page_hot_slot : -1;
        const char * page_k = (HOT_ENABLED && hot_slot >= 0)
            ? (hot_k + size_t(hot_slot) * page_bytes)
            : (host_k_dev + size_t(phys_b) * page_bytes);
        const char * page_v = (HOT_ENABLED && hot_slot >= 0)
            ? (hot_v + size_t(hot_slot) * page_bytes)
            : (host_v_dev + size_t(phys_b) * page_bytes);

        const int32_t page_tok_base = log_page * block_size;
        for (int32_t off_base = 0; off_base < block_size; off_base += UPREFILL_BK_TOKS) {
            const int32_t chunk_toks = min(UPREFILL_BK_TOKS, block_size - off_base);
            if (tid < UPREFILL_BK_TOKS) {
                uint16_t tm = 0u;
                if (tid < chunk_toks) {
                    const int32_t tok_pos = page_tok_base + off_base + tid;
                    tm = page_mask;
#pragma unroll
                    for (int r = 0; r < UPREFILL_QT; ++r) {
                        if ((tm & uint16_t(1u << r)) && tok_pos > s_row_pos[r]) {
                            tm &= uint16_t(~(1u << r));
                        }
                    }
                }
                s_tok_masks[tid] = tm;
            }
            __syncthreads();

            uint16_t any_mask = 0u;
#pragma unroll
            for (int t = 0; t < UPREFILL_BK_TOKS; ++t) {
                any_mask |= s_tok_masks[t];
            }
            if (any_mask == 0u) {
                break;
            }

            // Cooperatively stage up to 16 K and 16 V rows across all 8 warps
            for (int32_t st = warp; st < UPREFILL_BK_TOKS * 2; st += UPREFILL_NWARPS) {
                const bool is_v = (st >= UPREFILL_BK_TOKS);
                const int32_t t_idx = is_v ? (st - UPREFILL_BK_TOKS) : st;
                float vec[NBLKS];
                if (t_idx < chunk_toks && s_tok_masks[t_idx] != 0u) {
                    const int32_t off = off_base + t_idx;
                    const size_t row_off = (size_t(off) * size_t(num_kv_heads) + size_t(h_kv)) * head_row_bytes;
                    l0xre_load_kv_vec<HEAD_DIM, FMT>((is_v ? page_v : page_k) + row_off, lane, vec);
                } else {
#pragma unroll
                    for (int b = 0; b < NBLKS; ++b) {
                        vec[b] = 0.0f;
                    }
                }
                if (!is_v) {
                    __nv_bfloat16 * dst_k = &u_hk.smem_k[t_idx][0];
#pragma unroll
                    for (int b = 0; b < NBLKS; ++b) {
                        dst_k[b * 32 + lane] = __float2bfloat16_rn(vec[b]);
                    }
                } else {
#pragma unroll
                    for (int b = 0; b < NBLKS; ++b) {
                        u_sv.smem_v_t[b * 32 + lane][t_idx] = __float2bfloat16_rn(vec[b]);
                    }
                }
            }
            __syncthreads();
            asm volatile("" ::: "memory");

            run_mma_stage(chunk_toks);
            __syncthreads();
        }
    };

    if (!is_sparse) {
        // Dense mode: enumerate every logical page for each unique request in this 16-row tile
        for (int32_t req_loc = 0; req_loc < s_num_uniq_reqs; ++req_loc) {
            const int32_t max_p = s_req_max_pos[req_loc];
            const int32_t total_pages = min(max_blocks_per_seq, max(1, (max_p + block_size) / block_size));
            uint16_t req_rows_mask = 0u;
#pragma unroll
            for (int r = 0; r < UPREFILL_QT; ++r) {
                if (s_row_req_local[r] == req_loc) {
                    req_rows_mask |= uint16_t(1u << r);
                }
            }
            for (int32_t lp = 0; lp < total_pages; ++lp) {
                const int32_t p_start = lp * block_size;
                uint16_t pm = req_rows_mask;
#pragma unroll
                for (int r = 0; r < UPREFILL_QT; ++r) {
                    if ((pm & uint16_t(1u << r)) && s_row_pos[r] < p_start) {
                        pm &= uint16_t(~(1u << r));
                    }
                }
                if (pm != 0u) {
                    process_page(req_loc, lp, pm);
                }
            }
        }
    } else {
        // Universal sparse mode: cooperative shared-memory hash-union over selected logical pages
        auto hash_union_pages = [&](int32_t r_lo, int32_t r_hi, int32_t c_lo, int32_t c_hi) __attribute__((always_inline)) {
            if (tid == 0) {
                s_num_unique = 0;
                s_overflow = 0;
            }
            for (int i = tid; i < UPREFILL_HT_SIZE; i += NTHREADS) {
                u_hk.hash.ht_key[i] = -1;
                u_hk.hash.ht_mask[i] = 0u;
            }
            __syncthreads();

            for (int32_t lr = r_lo + warp; lr < r_hi; lr += UPREFILL_NWARPS) {
                const int8_t req_loc = s_row_req_local[lr];
                if (req_loc < 0) {
                    continue;
                }
                const int32_t nsel = min(s_row_nsel[lr], c_hi);
                if (c_lo >= nsel) {
                    continue;
                }
                const uint32_t rbit = 1u << uint32_t(lr);
                const int32_t * row_sel = selected_logical_pages +
                    (size_t(row_base + lr) * size_t(num_kv_heads) + size_t(h_kv)) * size_t(max_selected_pages);
                for (int32_t c = c_lo + lane; c < nsel; c += 32) {
                    const int32_t lp = __ldg(&row_sel[c]);
                    if (lp < 0 || lp >= max_blocks_per_seq) {
                        continue;
                    }
                    const int32_t hkey = int32_t((uint32_t(req_loc) << 24) | (uint32_t(lp) & 0x00FFFFFFu));
                    uint32_t slot = (uint32_t(hkey) * 2654435761u) & uint32_t(UPREFILL_HT_MASK);
                    bool inserted = false;
                    const volatile int32_t * v_ht_key = u_hk.hash.ht_key;
                    for (int probe = 0; probe < 256; ++probe) {
                        const int32_t cur = v_ht_key[slot];
                        if (cur == hkey) {
                            atomicOr(&u_hk.hash.ht_mask[slot], rbit);
                            inserted = true;
                            break;
                        }
                        if (cur == -1) {
                            const int32_t prev = atomicCAS(&u_hk.hash.ht_key[slot], -1, hkey);
                            if (prev == -1) {
                                const int32_t uidx = atomicAdd(&s_num_unique, 1);
                                if (uidx < UPREFILL_HT_SIZE) {
                                    s_unique_keys[uidx] = hkey;
                                    u_sv.unique_slots[uidx] = uint16_t(slot);
                                } else {
                                    atomicExch(&s_overflow, 1);
                                }
                                atomicOr(&u_hk.hash.ht_mask[slot], rbit);
                                inserted = true;
                                break;
                            } else if (prev == hkey) {
                                atomicOr(&u_hk.hash.ht_mask[slot], rbit);
                                inserted = true;
                                break;
                            }
                        }
                        slot = (slot + 1u) & uint32_t(UPREFILL_HT_MASK);
                    }
                    if (!inserted) {
                        atomicExch(&s_overflow, 1);
                    }
                }
            }
            __syncthreads();
            asm volatile("" ::: "memory");
        };

        auto drain_unique_pages = [&]() __attribute__((always_inline)) {
            const int32_t num_unique = min(s_num_unique, UPREFILL_HT_SIZE);
            for (int i = tid; i < num_unique; i += NTHREADS) {
                s_unique_masks[i] = uint16_t(u_hk.hash.ht_mask[u_sv.unique_slots[i]]);
            }
            __syncthreads();
            for (int32_t u = 0; u < num_unique; ++u) {
                const uint32_t hkey = uint32_t(s_unique_keys[u]);
                const int32_t req_loc = int32_t(hkey >> 24);
                const int32_t lp = int32_t(hkey & 0x00FFFFFFu);
                process_page(req_loc, lp, s_unique_masks[u]);
            }
        };

        hash_union_pages(0, UPREFILL_QT, 0, max_selected_pages);
        const int32_t ovf0 = s_overflow;
        __syncthreads();

        if (ovf0 == 0) {
            drain_unique_pages();
        } else {
            // Chunked fallback keeps all 16 rows on Tensor Cores without dropping any page
            constexpr int32_t CHUNK_C = 128;
            for (int32_t c_lo = 0; c_lo < max_selected_pages; c_lo += CHUNK_C) {
                const int32_t c_hi = min(max_selected_pages, c_lo + CHUNK_C);
                hash_union_pages(0, UPREFILL_QT, c_lo, c_hi);
                const int32_t ovf_c = s_overflow;
                __syncthreads();
                if (ovf_c == 0) {
                    drain_unique_pages();
                } else {
                    // Per-row fallback guarantees 0 overflow (max 128 pages/row << 2048 HT)
                    for (int32_t lr = 0; lr < UPREFILL_QT; ++lr) {
                        if (s_row_req_local[lr] < 0 || c_lo >= s_row_nsel[lr]) {
                            continue;
                        }
                        hash_union_pages(lr, lr + 1, c_lo, c_hi);
                        drain_unique_pages();
                    }
                }
            }
        }
    }

    if (HOT_ENABLED && can_update_meta && stats != nullptr && tid == 0) {
        if (my_hits > 0) {
            atomicAdd(reinterpret_cast<unsigned long long *>(&stats->hits), my_hits);
        }
        if (my_misses > 0) {
            atomicAdd(reinterpret_cast<unsigned long long *>(&stats->misses), my_misses);
        }
    }

    if (warp_active) {
        const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        if (r0_valid) {
            __nv_bfloat16 * out0 = out_bf16 + size_t(r0_abs) * size_t(out_stride_tok) + size_t(h_q) * HEAD_DIM;
#pragma unroll
            for (int dn = 0; dn < D_TILES; ++dn) {
                const int d0 = dn * 8 + 2 * t_in;
                out0[d0]     = __float2bfloat16_rn(o_acc[dn][0] * inv_l0);
                out0[d0 + 1] = __float2bfloat16_rn(o_acc[dn][1] * inv_l0);
            }
        }
        if (r1_valid) {
            __nv_bfloat16 * out1 = out_bf16 + size_t(r1_abs) * size_t(out_stride_tok) + size_t(h_q) * HEAD_DIM;
#pragma unroll
            for (int dn = 0; dn < D_TILES; ++dn) {
                const int d0 = dn * 8 + 2 * t_in;
                out1[d0]     = __float2bfloat16_rn(o_acc[dn][2] * inv_l1);
                out1[d0 + 1] = __float2bfloat16_rn(o_acc[dn][3] * inv_l1);
            }
        }
    }
}

template <int HEAD_DIM, l0xre_kv_format_t FMT, bool HOT_ENABLED, bool SPLIT_K>
l0xre_status_t dispatch_attn_impl(
        l0xre_layer_pool_t * pool,
        const __nv_bfloat16 * q_ptr,
        int32_t query_stride_tok,
        const int32_t * d_block_tables,
        const int32_t * d_query_seq_idx,
        const int32_t * d_query_positions,
        const int32_t * d_selected_logical_pages,
        const int32_t * d_selected_counts,
        const l0xre_attn_params_t * p,
        __nv_bfloat16 * out_ptr,
        int32_t out_stride_tok,
        int32_t k_splits,
        cudaStream_t stream) {
    const int32_t gqa = p->num_q_heads / pool->cfg.num_kv_heads;

    if constexpr (!SPLIT_K) {
        if (p->num_queries >= UPREFILL_QT && (p->max_query_len == 0 || p->max_query_len >= 8)) {
            const int32_t q_tiles = (gqa + UPREFILL_NWARPS - 1) / UPREFILL_NWARPS;
            const int32_t row_tiles = (p->num_queries + UPREFILL_QT - 1) / UPREFILL_QT;
            const dim3 grid(pool->cfg.num_kv_heads * q_tiles, row_tiles, 1);
            const dim3 block(32, UPREFILL_NWARPS);
            l0xre_paged_sparse_prefill_qtiled_kernel<HEAD_DIM, FMT, HOT_ENABLED><<<grid, block, 0, stream>>>(
                q_ptr, query_stride_tok,
                pool->host_k.dev_ptr, pool->host_v.dev_ptr,
                pool->hot_k, pool->hot_v, pool->hot_tags,
                d_block_tables, d_query_seq_idx, d_query_positions,
                d_selected_logical_pages, d_selected_counts,
                p->num_queries, p->num_q_heads, pool->cfg.num_kv_heads, q_tiles,
                pool->cfg.block_size, pool->cfg.num_blocks,
                p->max_blocks_per_seq, p->max_selected_pages,
                pool->head_row_bytes, pool->page_bytes,
                p->softmax_scale,
                pool->pin_blocks, pool->num_sets, pool->hot_ways,
                p->enable_promotion != 0,
                pool->promote_bm, pool->promote_count, pool->promote_slots, pool->promote_blocks,
                pool->promote_max_queue,
                pool->stats_dev,
                out_ptr, out_stride_tok);
            return cudaGetLastError() == cudaSuccess ? L0XRE_OK : L0XRE_ERR_CUDA;
        }
    }

    const int32_t q_tiles = (gqa + ATTN_GTILE - 1) / ATTN_GTILE;

    const dim3 grid(pool->cfg.num_kv_heads * q_tiles, p->num_queries, SPLIT_K ? k_splits : 1);
    const dim3 block(32, ATTN_NWARPS);

    l0xre_paged_sparse_fattn_kernel<HEAD_DIM, FMT, HOT_ENABLED, SPLIT_K><<<grid, block, 0, stream>>>(
        q_ptr, query_stride_tok,
        pool->host_k.dev_ptr, pool->host_v.dev_ptr,
        pool->hot_k, pool->hot_v, pool->hot_tags,
        d_block_tables, d_query_seq_idx, d_query_positions,
        d_selected_logical_pages, d_selected_counts,
        p->num_queries, p->num_q_heads, pool->cfg.num_kv_heads, q_tiles,
        pool->cfg.block_size, pool->cfg.num_blocks,
        p->max_blocks_per_seq, p->max_selected_pages,
        pool->head_row_bytes, pool->page_bytes,
        p->softmax_scale,
        pool->pin_blocks, pool->num_sets, pool->hot_ways,
        p->enable_promotion != 0,
        pool->promote_bm, pool->promote_count, pool->promote_slots, pool->promote_blocks,
        pool->promote_max_queue,
        pool->stats_dev,
        out_ptr, out_stride_tok,
        pool->splitk_o, pool->splitk_ml, k_splits);

    if (cudaGetLastError() != cudaSuccess) {
        return L0XRE_ERR_CUDA;
    }

    if constexpr (SPLIT_K) {
        const dim3 rgrid(p->num_q_heads, p->num_queries);
        l0xre_splitk_reduce_kernel<HEAD_DIM><<<rgrid, HEAD_DIM, 0, stream>>>(
            pool->splitk_o, pool->splitk_ml,
            out_ptr, out_stride_tok,
            p->num_queries, p->num_q_heads, k_splits);
        if (cudaGetLastError() != cudaSuccess) {
            return L0XRE_ERR_CUDA;
        }
    }
    return L0XRE_OK;
}

template <int HEAD_DIM, l0xre_kv_format_t FMT>
l0xre_status_t dispatch_attn_hot_split(
        l0xre_layer_pool_t * pool,
        const __nv_bfloat16 * q_ptr,
        int32_t query_stride_tok,
        const int32_t * d_block_tables,
        const int32_t * d_query_seq_idx,
        const int32_t * d_query_positions,
        const int32_t * d_selected_logical_pages,
        const int32_t * d_selected_counts,
        const l0xre_attn_params_t * p,
        __nv_bfloat16 * out_ptr,
        int32_t out_stride_tok,
        int32_t k_splits,
        cudaStream_t stream) {
    const bool hot = (pool->hot_blocks > 0);
    const bool split = (k_splits > 1);
    if (hot && split) {
        return dispatch_attn_impl<HEAD_DIM, FMT, true, true>(
            pool, q_ptr, query_stride_tok, d_block_tables, d_query_seq_idx, d_query_positions,
            d_selected_logical_pages, d_selected_counts, p, out_ptr, out_stride_tok, k_splits, stream);
    } else if (hot && !split) {
        return dispatch_attn_impl<HEAD_DIM, FMT, true, false>(
            pool, q_ptr, query_stride_tok, d_block_tables, d_query_seq_idx, d_query_positions,
            d_selected_logical_pages, d_selected_counts, p, out_ptr, out_stride_tok, 1, stream);
    } else if (!hot && split) {
        return dispatch_attn_impl<HEAD_DIM, FMT, false, true>(
            pool, q_ptr, query_stride_tok, d_block_tables, d_query_seq_idx, d_query_positions,
            d_selected_logical_pages, d_selected_counts, p, out_ptr, out_stride_tok, k_splits, stream);
    } else {
        return dispatch_attn_impl<HEAD_DIM, FMT, false, false>(
            pool, q_ptr, query_stride_tok, d_block_tables, d_query_seq_idx, d_query_positions,
            d_selected_logical_pages, d_selected_counts, p, out_ptr, out_stride_tok, 1, stream);
    }
}

template <int HEAD_DIM>
l0xre_status_t dispatch_attn_fmt(
        l0xre_layer_pool_t * pool,
        const __nv_bfloat16 * q_ptr,
        int32_t query_stride_tok,
        const int32_t * d_block_tables,
        const int32_t * d_query_seq_idx,
        const int32_t * d_query_positions,
        const int32_t * d_selected_logical_pages,
        const int32_t * d_selected_counts,
        const l0xre_attn_params_t * p,
        __nv_bfloat16 * out_ptr,
        int32_t out_stride_tok,
        int32_t k_splits,
        cudaStream_t stream) {
    switch (pool->cfg.kv_format) {
        case L0XRE_KV_FMT_BF16:
            return dispatch_attn_hot_split<HEAD_DIM, L0XRE_KV_FMT_BF16>(
                pool, q_ptr, query_stride_tok, d_block_tables, d_query_seq_idx, d_query_positions,
                d_selected_logical_pages, d_selected_counts, p, out_ptr, out_stride_tok, k_splits, stream);
        case L0XRE_KV_FMT_FP8_E4M3:
            return dispatch_attn_hot_split<HEAD_DIM, L0XRE_KV_FMT_FP8_E4M3>(
                pool, q_ptr, query_stride_tok, d_block_tables, d_query_seq_idx, d_query_positions,
                d_selected_logical_pages, d_selected_counts, p, out_ptr, out_stride_tok, k_splits, stream);
        case L0XRE_KV_FMT_Q4_0:
            return dispatch_attn_hot_split<HEAD_DIM, L0XRE_KV_FMT_Q4_0>(
                pool, q_ptr, query_stride_tok, d_block_tables, d_query_seq_idx, d_query_positions,
                d_selected_logical_pages, d_selected_counts, p, out_ptr, out_stride_tok, k_splits, stream);
        case L0XRE_KV_FMT_NVFP4:
            return dispatch_attn_hot_split<HEAD_DIM, L0XRE_KV_FMT_NVFP4>(
                pool, q_ptr, query_stride_tok, d_block_tables, d_query_seq_idx, d_query_positions,
                d_selected_logical_pages, d_selected_counts, p, out_ptr, out_stride_tok, k_splits, stream);
        case L0XRE_KV_FMT_NVFP4_SCALED:
            return dispatch_attn_hot_split<HEAD_DIM, L0XRE_KV_FMT_NVFP4_SCALED>(
                pool, q_ptr, query_stride_tok, d_block_tables, d_query_seq_idx, d_query_positions,
                d_selected_logical_pages, d_selected_counts, p, out_ptr, out_stride_tok, k_splits, stream);
        default:
            return L0XRE_ERR_UNSUPPORTED;
    }
}

} // namespace

extern "C" {

l0xre_status_t l0xre_paged_sparse_attention_bf16(
        l0xre_layer_pool_t * pool,
        const void * d_query_bf16,
        int32_t query_stride_tok,
        const int32_t * d_block_tables,
        const int32_t * d_query_seq_idx,
        const int32_t * d_query_positions,
        const int32_t * d_selected_logical_pages,
        const int32_t * d_selected_counts,
        const l0xre_attn_params_t * params,
        void * d_out_bf16,
        int32_t out_stride_tok,
        cudaStream_t stream) {
    if (!pool || !params || !d_query_bf16 || !d_block_tables ||
        !d_query_seq_idx || !d_query_positions || !d_out_bf16) {
        return L0XRE_ERR_INVALID_ARG;
    }
    if (params->num_queries <= 0) {
        return L0XRE_OK;
    }
    if (params->num_q_heads % pool->cfg.num_kv_heads != 0) {
        return L0XRE_ERR_INVALID_ARG;
    }

    // Choose Split-K factor via WaveFit (arXiv:2612.48034) wave-aware cost model using the
    // GPU's cached CTA wave capacity (sm_count * active_blocks_per_sm). Keep k_splits=1 for
    // bulk prefill >= 128 queries so BF16 Tensor Core Q-tiled prefill fires, and cap auto splits
    // to preallocated Split-K scratch capacity so auto mode never reallocates under CUDA graphs.
    int32_t k_splits = params->split_k;
    if (k_splits <= 0) {
        if (params->num_queries >= 128 && (params->max_query_len == 0 || params->max_query_len >= 8)) {
            k_splits = 1;
        } else {
            const int32_t gqa = params->num_q_heads / pool->cfg.num_kv_heads;
            const int32_t q_tiles = (gqa + ATTN_GTILE - 1) / ATTN_GTILE;
            const int32_t base_ctas = pool->cfg.num_kv_heads * q_tiles * params->num_queries;
            const int32_t est_pages = d_selected_logical_pages ? params->max_selected_pages : params->max_blocks_per_seq;
            // Express work in unified 16-token tiles while maintaining >= 4 pages per split (1/warp)
            const int64_t est_tokens = int64_t(std::max<int32_t>(0, est_pages)) * int64_t(pool->cfg.block_size);
            const int32_t work_tiles = int32_t(std::min<int64_t>(int64_t(INT32_MAX), (est_tokens + 15) / 16));
            const int32_t min_tiles_per_split = std::max<int32_t>(
                L0XRE_WAVEFIT_DEFAULT_MIN_WORK,
                int32_t((int64_t(4) * int64_t(pool->cfg.block_size) + 15) / 16));
            const int32_t scratch_max_s = l0xre_wavefit_scratch_max_splits(
                pool->splitk_o_cap_floats,
                pool->splitk_ml_cap_elems,
                params->num_queries,
                params->num_q_heads,
                pool->cfg.head_dim,
                MAX_SPARSE_SPLIT_K);
            const int32_t wave_cap = pool->wave_cap_sparse > 0
                ? pool->wave_cap_sparse
                : (std::max<int32_t>(1, pool->sm_count) * 4);
            k_splits = l0xre_wavefit_select_splits_impl(
                base_ctas,
                work_tiles,
                min_tiles_per_split,
                scratch_max_s,
                wave_cap,
                0,
                1);
        }
    }
    k_splits = std::max(1, std::min(MAX_SPARSE_SPLIT_K, k_splits));

    if (k_splits > 1) {
        const size_t ml_elems = size_t(k_splits) * size_t(params->num_queries) * size_t(params->num_q_heads);
        const size_t o_floats = ml_elems * size_t(pool->cfg.head_dim);
        l0xre_status_t st = l0xre_ensure_splitk_scratch(pool, o_floats, ml_elems);
        if (st != L0XRE_OK) {
            return st;
        }
    }

    // Clear compact promotion bitmap and counter before attention
    const bool do_promote = (pool->hot_blocks > 0 && params->enable_promotion != 0);
    if (do_promote) {
        if (cudaMemsetAsync(pool->promote_bm, 0, size_t(pool->promote_bm_words) * sizeof(uint32_t), stream) != cudaSuccess ||
            cudaMemsetAsync(pool->promote_count, 0, sizeof(int32_t), stream) != cudaSuccess) {
            return L0XRE_ERR_CUDA;
        }
    }

    const auto * q_ptr = static_cast<const __nv_bfloat16 *>(d_query_bf16);
    auto * out_ptr = static_cast<__nv_bfloat16 *>(d_out_bf16);

    l0xre_status_t st = L0XRE_ERR_UNSUPPORTED;
    switch (pool->cfg.head_dim) {
        case 64:
            st = dispatch_attn_fmt<64>(pool, q_ptr, query_stride_tok, d_block_tables,
                d_query_seq_idx, d_query_positions, d_selected_logical_pages, d_selected_counts,
                params, out_ptr, out_stride_tok, k_splits, stream);
            break;
        case 128:
            st = dispatch_attn_fmt<128>(pool, q_ptr, query_stride_tok, d_block_tables,
                d_query_seq_idx, d_query_positions, d_selected_logical_pages, d_selected_counts,
                params, out_ptr, out_stride_tok, k_splits, stream);
            break;
        case 256:
            st = dispatch_attn_fmt<256>(pool, q_ptr, query_stride_tok, d_block_tables,
                d_query_seq_idx, d_query_positions, d_selected_logical_pages, d_selected_counts,
                params, out_ptr, out_stride_tok, k_splits, stream);
            break;
        default:
            return L0XRE_ERR_UNSUPPORTED;
    }
    if (st != L0XRE_OK) {
        return st;
    }

    // Subsequent compact deferred promotion of admitted miss pages into VRAM hot cache
    if (do_promote) {
        return l0xre_launch_hot_promote_compact(pool, stream);
    }

    return L0XRE_OK;
}

} // extern "C"

l0xre_status_t l0xre_launch_hot_promote_compact(l0xre_layer_pool_t * pool, cudaStream_t stream) {
    if (!pool || pool->hot_blocks <= 0) {
        return L0XRE_OK;
    }
    const size_t page_int4s = pool->page_bytes / sizeof(int4);
    const int grid_blocks = std::min(pool->promote_max_queue, 256);
    l0xre_hot_promote_compact_kernel<<<grid_blocks, 256, 0, stream>>>(
        pool->promote_bm, pool->promote_count, pool->promote_slots, pool->promote_blocks,
        reinterpret_cast<const int4 *>(pool->host_k.dev_ptr),
        reinterpret_cast<const int4 *>(pool->host_v.dev_ptr),
        reinterpret_cast<int4 *>(pool->hot_k),
        reinterpret_cast<int4 *>(pool->hot_v),
        pool->hot_tags,
        page_int4s,
        pool->pin_blocks,
        pool->hot_ways,
        pool->promote_max_queue,
        pool->stats_dev);
    return cudaGetLastError() == cudaSuccess ? L0XRE_OK : L0XRE_ERR_CUDA;
}

namespace {

template <int HEAD_DIM, l0xre_kv_format_t FMT, bool HOT_ENABLED>
int32_t query_sparse_bpsm() {
    int bpsm = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &bpsm,
            l0xre_paged_sparse_fattn_kernel<HEAD_DIM, FMT, HOT_ENABLED, true>,
            32 * ATTN_NWARPS,
            0) != cudaSuccess || bpsm <= 0) {
        (void) cudaGetLastError();
        return 4;
    }
    return bpsm;
}

template <int HEAD_DIM, l0xre_kv_format_t FMT>
int32_t query_sparse_bpsm_hot(bool hot) {
    return hot ? query_sparse_bpsm<HEAD_DIM, FMT, true>()
               : query_sparse_bpsm<HEAD_DIM, FMT, false>();
}

template <int HEAD_DIM>
int32_t query_sparse_bpsm_fmt(l0xre_kv_format_t fmt, bool hot) {
    switch (fmt) {
        case L0XRE_KV_FMT_BF16:         return query_sparse_bpsm_hot<HEAD_DIM, L0XRE_KV_FMT_BF16>(hot);
        case L0XRE_KV_FMT_FP8_E4M3:     return query_sparse_bpsm_hot<HEAD_DIM, L0XRE_KV_FMT_FP8_E4M3>(hot);
        case L0XRE_KV_FMT_Q4_0:         return query_sparse_bpsm_hot<HEAD_DIM, L0XRE_KV_FMT_Q4_0>(hot);
        case L0XRE_KV_FMT_NVFP4:        return query_sparse_bpsm_hot<HEAD_DIM, L0XRE_KV_FMT_NVFP4>(hot);
        case L0XRE_KV_FMT_NVFP4_SCALED: return query_sparse_bpsm_hot<HEAD_DIM, L0XRE_KV_FMT_NVFP4_SCALED>(hot);
        default:                        return 4;
    }
}

} // namespace

int32_t l0xre_query_sparse_attn_wave_capacity(const l0xre_layer_pool_t * pool) {
    if (!pool) {
        return 256;
    }
    const int32_t sms = std::max<int32_t>(1, pool->sm_count);
    const bool hot = (pool->hot_blocks > 0);
    int32_t bpsm = 4;
    switch (pool->cfg.head_dim) {
        case 64:  bpsm = query_sparse_bpsm_fmt<64>(pool->cfg.kv_format, hot); break;
        case 128: bpsm = query_sparse_bpsm_fmt<128>(pool->cfg.kv_format, hot); break;
        case 256: bpsm = query_sparse_bpsm_fmt<256>(pool->cfg.kv_format, hot); break;
        default:  bpsm = 4; break;
    }
    return sms * std::max<int32_t>(1, bpsm);
}
