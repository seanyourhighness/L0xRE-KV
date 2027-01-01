// Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
// Token-indexed Direct-Host + 4-Way Hot-Cache Indirect Paged Sparse Attention
// with optional fused output gating (`bf16_round(attn_out) * sigmoid(output_gate)`).
// Supports native sparse indexers: Qwen4 QSA, DeepSeek DSA, Inkling-2, MiniMax M3.

#include "l0xre_internal.cuh"
#include "wavefit_splitk.cuh"

#include <algorithm>
#include <cfloat>

namespace {

constexpr int32_t TOK_NWARPS = 4;
constexpr int32_t TOK_GTILE = 4;

constexpr int32_t PREFILL_TC_NWARPS = 8;   // 1 warp per GQA head (8 heads/CTA -> q_tiles=1 on Qwen4!)
constexpr int32_t PREFILL_QT = 16;         // 16 query rows/CTA (exact m16 MMA tile!)
constexpr int32_t PREFILL_HT_SIZE = 2048;
constexpr int32_t PREFILL_HT_MASK = PREFILL_HT_SIZE - 1;
constexpr int32_t PREFILL_BK_TOKS = 16;    // 16 KV tokens/stage (exact 2 x n8 MMA tiles!)

constexpr int32_t SPEC_QT = 8;             // max 8 query rows/CTA for Split-K spec-decode (request-aligned tile_q in 2..8!)
constexpr int32_t SPEC_HT_SIZE = 512;
constexpr int32_t SPEC_HT_MASK = SPEC_HT_SIZE - 1;
constexpr int32_t MAX_TOK_SPLIT_K = 64;

__device__ __forceinline__ __nv_bfloat16 l0xre_apply_output_gate(
        float attn_val,
        const __nv_bfloat16 * gate_head,
        int32_t dim_idx) {
    // Match Qwen4 QSA unfused rounding: BF16-round attention output, then apply FP32 sigmoid gate.
    const __nv_bfloat16 rounded = __float2bfloat16_rn(attn_val);
    if (!gate_head) {
        return rounded;
    }
    const float g = __bfloat162float(__ldg(&gate_head[dim_idx]));
    const float sig = 1.0f / (1.0f + __expf(-g));
    return __float2bfloat16_rn(__bfloat162float(rounded) * sig);
}

template <int HEAD_DIM, l0xre_kv_format_t FMT, bool HOT_ENABLED, bool SPLIT_K>
__global__ void l0xre_paged_token_sparse_fattn_kernel(
        const __nv_bfloat16 * __restrict__ q_base,
        int32_t query_stride_tok,
        const char * __restrict__ host_k_dev,
        const char * __restrict__ host_v_dev,
        const char * __restrict__ hot_k,
        const char * __restrict__ hot_v,
        int32_t * __restrict__ hot_tags,
        const int32_t * __restrict__ selected_tokens,
        const int32_t * __restrict__ valid_counts,
        const int32_t * __restrict__ block_tables,
        const int32_t * __restrict__ token_to_req,
        const __nv_bfloat16 * __restrict__ output_gate_base,
        int32_t output_gate_stride_tok,
        int32_t num_queries,
        int32_t num_q_heads,
        int32_t num_kv_heads,
        int32_t q_tiles_per_kv,
        int32_t block_size,
        int32_t num_blocks,
        int32_t max_blocks_per_seq,
        int32_t topk_width,
        int32_t selected_stride,
        int32_t compress_ratio,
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
    const int32_t g_start = q_tile * TOK_GTILE;
    const int32_t g_count = min(TOK_GTILE, gqa - g_start);
    const int32_t h_q_base = h_kv * gqa + g_start;

    const int32_t req = token_to_req[row];
    int32_t n_valid = topk_width;
    int32_t expanded_count = 0;
    int32_t tail_start = 0;
    const bool compressed_mode = (compress_ratio > 1 && valid_counts != nullptr);
    if (compressed_mode) {
        const int32_t pos = valid_counts[row];
        const int32_t seq_len = max(pos + 1, 0);
        const int32_t visible = seq_len / compress_ratio;
        expanded_count = min(visible, topk_width) * compress_ratio;
        tail_start = visible * compress_ratio;
        const int32_t tail_count = seq_len - tail_start;
        n_valid = expanded_count + tail_count;
    } else if (valid_counts != nullptr) {
        const int32_t vc = valid_counts[row];
        n_valid = max(0, min(vc, topk_width));
    }

    // Load scaled query vectors into registers
    float q_reg[TOK_GTILE][NBLKS];
#pragma unroll
    for (int g = 0; g < TOK_GTILE; ++g) {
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

    float acc[TOK_GTILE][NBLKS];
    float m[TOK_GTILE];
    float l[TOK_GTILE];
#pragma unroll
    for (int g = 0; g < TOK_GTILE; ++g) {
        m[g] = -FLT_MAX * 0.5f;
        l[g] = 0.0f;
#pragma unroll
        for (int b = 0; b < NBLKS; ++b) {
            acc[g][b] = 0.0f;
        }
    }

    // Partition selected tokens in contiguous 4-token quads per warp so consecutive quad members
    // live in the same physical page and reuse the warp-local cached hot-slot lookup!
    const int32_t split_chunk = SPLIT_K ? (((n_valid + k_splits - 1) / k_splits + 3) & ~3) : n_valid;
    const int32_t j_begin = SPLIT_K ? min(n_valid, split_id * split_chunk) : 0;
    const int32_t j_end = SPLIT_K ? min(n_valid, j_begin + split_chunk) : n_valid;

    const int32_t * row_sel = selected_tokens + size_t(row) * size_t(selected_stride);
    const int32_t * seq_bt = (req >= 0) ? (block_tables + size_t(req) * size_t(max_blocks_per_seq)) : nullptr;
    const bool can_update_meta = (h_kv == 0 && q_tile == 0);

    uint32_t my_hits = 0;
    uint32_t my_misses = 0;

    // Warp-local page cache avoids re-probing hot_tags across consecutive tokens in the same page
    int32_t cached_phys_b = -1;
    int32_t cached_hot_slot = -1;

    if (seq_bt != nullptr) {
        for (int32_t qbase = j_begin + warp * 4; qbase < j_end; qbase += TOK_NWARPS * 4) {
            const int32_t qend = min(qbase + 4, j_end);
            for (int32_t j = qbase; j < qend; ++j) {
                int32_t log_tok;
                if (compressed_mode) {
                    if (j < expanded_count) {
                        const int32_t blk_id = __ldg(&row_sel[j / compress_ratio]);
                        log_tok = (blk_id >= 0) ? (blk_id * compress_ratio + (j % compress_ratio)) : -1;
                    } else {
                        log_tok = tail_start + (j - expanded_count);
                    }
                } else {
                    log_tok = __ldg(&row_sel[j]);
                }
                if (log_tok < 0) {
                    continue;
                }
                const int32_t log_page = log_tok / block_size;
                const int32_t off = log_tok - log_page * block_size;
                if (log_page >= max_blocks_per_seq) {
                    continue;
                }
                const int32_t phys_b = __ldg(&seq_bt[log_page]);
                if (phys_b < 0 || phys_b >= num_blocks) {
                    continue;
                }

                int32_t hot_slot = -1;
                if constexpr (HOT_ENABLED) {
                    if (phys_b == cached_phys_b) {
                        hot_slot = cached_hot_slot;
                    } else {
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
                        cached_phys_b = phys_b;
                        cached_hot_slot = hot_slot;
                    }
                }

                const char * k_page = (HOT_ENABLED && hot_slot >= 0)
                    ? (hot_k + size_t(hot_slot) * page_bytes)
                    : (host_k_dev + size_t(phys_b) * page_bytes);
                const char * v_page = (HOT_ENABLED && hot_slot >= 0)
                    ? (hot_v + size_t(hot_slot) * page_bytes)
                    : (host_v_dev + size_t(phys_b) * page_bytes);

                const size_t row_off = (size_t(off) * size_t(num_kv_heads) + size_t(h_kv)) * head_row_bytes;
                float k_vec[NBLKS];
                l0xre_load_kv_vec<HEAD_DIM, FMT>(k_page + row_off, lane, k_vec);

                float w_g[TOK_GTILE];
                float max_w = 0.0f;
#pragma unroll
                for (int g = 0; g < TOK_GTILE; ++g) {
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

                if (max_w > 1e-7f) {
                    float v_vec[NBLKS];
                    l0xre_load_kv_vec<HEAD_DIM, FMT>(v_page + row_off, lane, v_vec);
#pragma unroll
                    for (int g = 0; g < TOK_GTILE; ++g) {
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
    }

    // Merge warp accumulators in shared memory
    __shared__ float smem_m[TOK_GTILE][TOK_NWARPS];
    __shared__ float smem_l[TOK_GTILE][TOK_NWARPS];
    __shared__ float smem_acc[TOK_NWARPS][NBLKS][32];
    __shared__ uint32_t smem_hits[TOK_NWARPS];
    __shared__ uint32_t smem_misses[TOK_NWARPS];

    if (lane == 0) {
#pragma unroll
        for (int g = 0; g < TOK_GTILE; ++g) {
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
            for (int w = 0; w < TOK_NWARPS; ++w) {
                if (smem_l[g][w] > 0.0f) {
                    m_all = fmaxf(m_all, smem_m[g][w]);
                }
            }
            float sw[TOK_NWARPS];
            float l_all = 0.0f;
            for (int w = 0; w < TOK_NWARPS; ++w) {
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
                    for (int w = 0; w < TOK_NWARPS; ++w) {
                        val = fmaf(sw[w], smem_acc[w][b][lane], val);
                    }
                    po[b * 32 + lane] = val * inv_l;
                }
                if (lane == 0) {
                    part_ml[head_slot] = make_float2(m_all, l_all);
                }
            } else {
                __nv_bfloat16 * out_head = out_bf16 + size_t(row) * size_t(out_stride_tok) + size_t(h_q) * HEAD_DIM;
                const __nv_bfloat16 * gate_head = output_gate_base
                    ? (output_gate_base + size_t(row) * size_t(output_gate_stride_tok) + size_t(h_q) * HEAD_DIM)
                    : nullptr;
#pragma unroll
                for (int b = 0; b < NBLKS; ++b) {
                    float val = 0.0f;
                    for (int w = 0; w < TOK_NWARPS; ++w) {
                        val = fmaf(sw[w], smem_acc[w][b][lane], val);
                    }
                    const int32_t d = b * 32 + lane;
                    out_head[d] = l0xre_apply_output_gate(val * inv_l, gate_head, d);
                }
            }
        }
    }

    if constexpr (HOT_ENABLED) {
        if (can_update_meta && stats != nullptr && warp == 0 && lane == 0) {
            unsigned long long th = 0, tm = 0;
            for (int w = 0; w < TOK_NWARPS; ++w) {
                th += smem_hits[w];
                tm += smem_misses[w];
            }
            if (th) atomicAdd(reinterpret_cast<unsigned long long *>(&stats->hits), th);
            if (tm) atomicAdd(reinterpret_cast<unsigned long long *>(&stats->misses), tm);
        }
    }
}

template <int HEAD_DIM>
__global__ void l0xre_token_splitk_reduce_kernel(
        const float * __restrict__ part_o,
        const float2 * __restrict__ part_ml,
        const __nv_bfloat16 * __restrict__ output_gate_base,
        int32_t output_gate_stride_tok,
        __nv_bfloat16 * __restrict__ out_bf16,
        int32_t out_stride_tok,
        int32_t num_queries,
        int32_t num_q_heads,
        int32_t k_splits) {
    const int32_t h_q = blockIdx.x;
    const int32_t row = blockIdx.y;
    const int32_t d = threadIdx.x;

    __shared__ float smem_w[MAX_TOK_SPLIT_K];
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
    const __nv_bfloat16 * gate_head = output_gate_base
        ? (output_gate_base + size_t(row) * size_t(output_gate_stride_tok) + size_t(h_q) * HEAD_DIM)
        : nullptr;
    out_head[d] = l0xre_apply_output_gate(v * inv_l, gate_head, d);
}

// SM80+/SM120 BF16 Tensor Core (mma.sync.aligned.m16n8k16) Q-Tiled Prefill Kernel
// for compressed-block native sparse attention (Qwen4 QSA / DeepSeek DSA):
//   - 1 CTA = 8 warps (256 threads), processes PREFILL_QT=16 queries x up to 8 GQA heads (q_tiles=1 on Qwen4!).
//   - Each warp owns 1 GQA head across all 16 query rows (exact m16 MMA tile!).
//   - Cooperative shared-memory hash-union deduplicates KV blocks across all 16 queries (including mixed requests!).
//   - Stages 16 BF16 KV tokens ONCE into bank-conflict-free shared memory (K[16][D+8], V_T[D][18]) shared by all
//     8 GQA heads, runs mma.sync Q@K^T -> 4-thread exact masked online softmax -> zero-smem-shuffle P@V!
//   - Handles >2048 unique blocks via automatic sub-passes and open-group causal tail via the exact same MMA path.
template <int HEAD_DIM, l0xre_kv_format_t FMT, bool HOT_ENABLED>
__global__ void l0xre_paged_token_sparse_prefill_qtiled_kernel(
        const __nv_bfloat16 * __restrict__ q_base,
        int32_t query_stride_tok,
        const char * __restrict__ host_k_dev,
        const char * __restrict__ host_v_dev,
        const char * __restrict__ hot_k,
        const char * __restrict__ hot_v,
        int32_t * __restrict__ hot_tags,
        const int32_t * __restrict__ selected_blocks,
        const int32_t * __restrict__ query_positions,
        const int32_t * __restrict__ block_tables,
        const int32_t * __restrict__ token_to_req,
        const __nv_bfloat16 * __restrict__ output_gate_base,
        int32_t output_gate_stride_tok,
        int32_t num_queries,
        int32_t num_q_heads,
        int32_t num_kv_heads,
        int32_t q_tiles_per_kv,
        int32_t block_size,
        int32_t num_blocks,
        int32_t max_blocks_per_seq,
        int32_t topk_width,
        int32_t selected_stride,
        int32_t compress_ratio,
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
    constexpr int K_PAD = HEAD_DIM + 8;     // +8 bf16 = +16B avoids smem bank conflicts
    constexpr int V_PAD = 18;               // 18 bf16 = 36B = 9 banks (gcd(9,32)=1 -> 0 bank conflicts!)
    constexpr int32_t NTHREADS = PREFILL_TC_NWARPS * 32;

    const int32_t h_kv = int32_t(blockIdx.x) / q_tiles_per_kv;
    const int32_t q_tile = int32_t(blockIdx.x) % q_tiles_per_kv;
    const int32_t row_base = int32_t(blockIdx.y) * PREFILL_QT;
    const int32_t lane = threadIdx.x;
    const int32_t warp = threadIdx.y;
    const int32_t tid = warp * 32 + lane;

    const int32_t group = lane >> 2;  // 0..7
    const int32_t t_in  = lane & 3;   // 0..3

    const int32_t gqa = num_q_heads / num_kv_heads;
    const int32_t g_local = q_tile * PREFILL_TC_NWARPS + warp;
    const bool warp_active = (g_local < gqa);
    const int32_t h_q = h_kv * gqa + g_local;
    const bool can_update_meta = (h_kv == 0 && q_tile == 0);

    // 37 KiB static shared memory for HEAD_DIM=256 (fits <=48 KiB default static smem!)
    __shared__ alignas(16) union {
        struct {
            int32_t  ht_key[PREFILL_HT_SIZE];
            uint32_t ht_mask[PREFILL_HT_SIZE];
        } hash;
        __nv_bfloat16 smem_k[PREFILL_BK_TOKS][K_PAD];
    } u_hk;
    __shared__ alignas(16) union {
        uint16_t      unique_slots[PREFILL_HT_SIZE];
        __nv_bfloat16 smem_v_t[HEAD_DIM][V_PAD];
    } u_sv;
    __shared__ int32_t  s_unique_keys[PREFILL_HT_SIZE];
    __shared__ uint16_t s_unique_masks[PREFILL_HT_SIZE];
    __shared__ uint16_t s_tok_masks[PREFILL_BK_TOKS];
    __shared__ int32_t  s_num_unique;
    __shared__ int32_t  s_overflow;

    __shared__ int32_t  s_req_ids[PREFILL_QT];
    __shared__ int8_t   s_row_req_local[PREFILL_QT];
    __shared__ int32_t  s_row_cb[PREFILL_QT];
    __shared__ int32_t  s_row_tail_start[PREFILL_QT];
    __shared__ int32_t  s_row_tail_cnt[PREFILL_QT];

    // Load per-row metadata for all 16 query rows in this tile
    if (tid < PREFILL_QT) {
        const int32_t r = row_base + tid;
        if (r < num_queries) {
            const int32_t req = token_to_req[r];
            const int32_t pos = query_positions[r];
            const int32_t seq_len = max(pos + 1, 0);
            const int32_t vis = seq_len / compress_ratio;
            s_req_ids[tid] = req;
            s_row_cb[tid] = (req >= 0) ? min(vis, topk_width) : 0;
            s_row_tail_start[tid] = vis * compress_ratio;
            s_row_tail_cnt[tid] = (req >= 0) ? (seq_len - vis * compress_ratio) : 0;
        } else {
            s_req_ids[tid] = -1;
            s_row_cb[tid] = 0;
            s_row_tail_start[tid] = 0;
            s_row_tail_cnt[tid] = 0;
        }
    }
    __syncthreads();

    // Compact distinct request IDs in this 16-row tile (supports mixed requests natively!)
    if (tid == 0) {
        int32_t uniq_reqs[PREFILL_QT];
        int32_t n_uniq = 0;
        for (int i = 0; i < PREFILL_QT; ++i) {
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
                uniq_reqs[n_uniq++] = req;
            }
            s_row_req_local[i] = int8_t(found);
        }
        for (int j = 0; j < n_uniq; ++j) {
            s_req_ids[j] = uniq_reqs[j];
        }
    }
    __syncthreads();

    // Load Q fragment for this warp's GQA head across all 16 query rows into registers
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

    uint32_t my_hits = 0;
    uint32_t my_misses = 0;
    int32_t cached_phys_b = -1;
    int32_t cached_hot_slot = -1;

    // Reusable inline lambda: run Tensor Core Q@K^T -> 4-thread masked online softmax -> P@V
    auto run_mma_stage = [&](int32_t stage_toks) __attribute__((always_inline)) {
        if (!warp_active || stage_toks <= 0) {
            return;
        }
        float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
        float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;

#pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            const int k_base = ks * 16;
            const uint32_t a0 = q_frag[ks][0];
            const uint32_t a1 = q_frag[ks][1];
            const uint32_t a2 = q_frag[ks][2];
            const uint32_t a3 = q_frag[ks][3];

            const uint32_t kb0_0 = l0xre_load_bf16x2_u32(&u_hk.smem_k[group][k_base + 2 * t_in]);
            const uint32_t kb0_1 = l0xre_load_bf16x2_u32(&u_hk.smem_k[group][k_base + 8 + 2 * t_in]);
            l0xre_mma_m16n8k16_bf16_acc(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, kb0_0, kb0_1);

            const uint32_t kb1_0 = l0xre_load_bf16x2_u32(&u_hk.smem_k[8 + group][k_base + 2 * t_in]);
            const uint32_t kb1_1 = l0xre_load_bf16x2_u32(&u_hk.smem_k[8 + group][k_base + 8 + 2 * t_in]);
            l0xre_mma_m16n8k16_bf16_acc(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, kb1_0, kb1_1);
        }

        // Apply exact sparse membership mask + softmax_scale in FP32
        const int c0 = 2 * t_in;
        const int c1 = c0 + 1;
        const int c2 = 8 + c0;
        const int c3 = c2 + 1;
        const uint16_t mk0 = (c0 < stage_toks) ? s_tok_masks[c0] : 0u;
        const uint16_t mk1 = (c1 < stage_toks) ? s_tok_masks[c1] : 0u;
        const uint16_t mk2 = (c2 < stage_toks) ? s_tok_masks[c2] : 0u;
        const uint16_t mk3 = (c3 < stage_toks) ? s_tok_masks[c3] : 0u;
        const uint16_t bit0 = uint16_t(1u << uint32_t(group));
        const uint16_t bit1 = uint16_t(1u << uint32_t(group + 8));

        const bool v00 = r0_valid && ((mk0 & bit0) != 0u);
        const bool v01 = r0_valid && ((mk1 & bit0) != 0u);
        const bool v02 = r0_valid && ((mk2 & bit0) != 0u);
        const bool v03 = r0_valid && ((mk3 & bit0) != 0u);

        const bool v10 = r1_valid && ((mk0 & bit1) != 0u);
        const bool v11 = r1_valid && ((mk1 & bit1) != 0u);
        const bool v12 = r1_valid && ((mk2 & bit1) != 0u);
        const bool v13 = r1_valid && ((mk3 & bit1) != 0u);

        constexpr float NEG_INF = -FLT_MAX * 0.5f;
        const float sc00 = v00 ? (s0_0 * softmax_scale) : NEG_INF;
        const float sc01 = v01 ? (s0_1 * softmax_scale) : NEG_INF;
        const float sc02 = v02 ? (s1_0 * softmax_scale) : NEG_INF;
        const float sc03 = v03 ? (s1_1 * softmax_scale) : NEG_INF;

        const float sc10 = v10 ? (s0_2 * softmax_scale) : NEG_INF;
        const float sc11 = v11 ? (s0_3 * softmax_scale) : NEG_INF;
        const float sc12 = v12 ? (s1_2 * softmax_scale) : NEG_INF;
        const float sc13 = v13 ? (s1_3 * softmax_scale) : NEG_INF;

        // 4-thread butterfly row max reduction across columns 0..15
        float mt0 = fmaxf(fmaxf(sc00, sc01), fmaxf(sc02, sc03));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));

        float mt1 = fmaxf(fmaxf(sc10, sc11), fmaxf(sc12, sc13));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));

        const bool any0 = (mt0 > NEG_INF * 0.5f);
        const bool any1 = (mt1 > NEG_INF * 0.5f);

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

        // Skip P@V MMAs entirely if no row in this warp attended to any token in this stage!
        if (!__any_sync(0xffffffffu, any0 || any1)) {
            return;
        }

        // Pack P directly into m16n8k16 A-fragment registers (exact 1-to-1 register identity!)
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

    // Helper: cooperatively stage up to 16 KV tokens (compressed blocks or raw tail tokens)
    auto stage_kv_tokens = [&](int32_t u_base, int32_t stage_items, bool is_compressed) __attribute__((always_inline)) {
        const int32_t stage_toks = is_compressed ? (stage_items * compress_ratio) : stage_items;
        if (tid < PREFILL_BK_TOKS) {
            if (tid < stage_toks) {
                const int32_t item = is_compressed ? (tid / compress_ratio) : tid;
                s_tok_masks[tid] = s_unique_masks[u_base + item];
            } else {
                s_tok_masks[tid] = 0u;
            }
        }
        // Fused adjacent-token K+V staging (4x fewer block_table & hot_tags probes during prefill!)
        for (int32_t p = 0; p < 2; ++p) {
            const int32_t t_idx = warp * 2 + p;
            float vec[NBLKS];
            const char * k_row = nullptr;
            const char * v_row = nullptr;
            if (t_idx < stage_toks) {
                const int32_t item = is_compressed ? (t_idx / compress_ratio) : t_idx;
                const int32_t in_blk = is_compressed ? (t_idx - item * compress_ratio) : 0;
                const uint32_t hkey = uint32_t(s_unique_keys[u_base + item]);
                const int32_t req_loc = int32_t(hkey >> 24);
                const int32_t raw_id = int32_t(hkey & 0x00FFFFFFu);
                const int32_t log_tok = is_compressed ? (raw_id * compress_ratio + in_blk) : raw_id;
                const int32_t req_id = s_req_ids[req_loc];
                const int32_t log_page = log_tok / block_size;
                const int32_t off = log_tok - log_page * block_size;

                if (req_id >= 0 && log_tok >= 0 && log_page < max_blocks_per_seq) {
                    const int32_t phys_b = __ldg(&block_tables[size_t(req_id) * size_t(max_blocks_per_seq) + size_t(log_page)]);
                    if (phys_b >= 0 && phys_b < num_blocks) {
                        int32_t hot_slot = -1;
                        if constexpr (HOT_ENABLED) {
                            if (phys_b == cached_phys_b) {
                                hot_slot = cached_hot_slot;
                            } else {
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
                                cached_phys_b = phys_b;
                                cached_hot_slot = hot_slot;
                            }
                        }
                        const size_t row_off = (size_t(off) * size_t(num_kv_heads) + size_t(h_kv)) * head_row_bytes;
                        k_row = ((HOT_ENABLED && hot_slot >= 0)
                            ? (hot_k + size_t(hot_slot) * page_bytes)
                            : (host_k_dev + size_t(phys_b) * page_bytes)) + row_off;
                        v_row = ((HOT_ENABLED && hot_slot >= 0)
                            ? (hot_v + size_t(hot_slot) * page_bytes)
                            : (host_v_dev + size_t(phys_b) * page_bytes)) + row_off;
                    }
                }
            }
            if (k_row) {
                l0xre_load_kv_vec<HEAD_DIM, FMT>(k_row, lane, vec);
            } else {
#pragma unroll
                for (int b = 0; b < NBLKS; ++b) {
                    vec[b] = 0.0f;
                }
            }
            __nv_bfloat16 * dst_k = &u_hk.smem_k[t_idx][0];
#pragma unroll
            for (int b = 0; b < NBLKS; ++b) {
                dst_k[b * 32 + lane] = __float2bfloat16_rn(vec[b]);
            }
            if (v_row) {
                l0xre_load_kv_vec<HEAD_DIM, FMT>(v_row, lane, vec);
            }
#pragma unroll
            for (int b = 0; b < NBLKS; ++b) {
                u_sv.smem_v_t[b * 32 + lane][t_idx] = __float2bfloat16_rn(vec[b]);
            }
        }
        __syncthreads();
        asm volatile("" ::: "memory");
    };

    // Helper: hash-union compressed blocks for rows [r_lo, r_hi) and cols [c_lo, c_hi)
    auto hash_union_range = [&](int32_t r_lo, int32_t r_hi, int32_t c_lo, int32_t c_hi) __attribute__((always_inline)) {
        if (tid == 0) {
            s_num_unique = 0;
            s_overflow = 0;
        }
        for (int i = tid; i < PREFILL_HT_SIZE; i += NTHREADS) {
            u_hk.hash.ht_key[i] = -1;
            u_hk.hash.ht_mask[i] = 0u;
        }
        __syncthreads();

        for (int32_t lr = r_lo + warp; lr < r_hi; lr += PREFILL_TC_NWARPS) {
            const int8_t req_loc = s_row_req_local[lr];
            if (req_loc < 0) {
                continue;
            }
            const int32_t cb = min(s_row_cb[lr], c_hi);
            if (c_lo >= cb) {
                continue;
            }
            const uint32_t rbit = 1u << uint32_t(lr);
            const int32_t * row_sel = selected_blocks + size_t(row_base + lr) * size_t(selected_stride);
            for (int32_t c = c_lo + lane; c < cb; c += 32) {
                const int32_t blk_id = __ldg(&row_sel[c]);
                if (blk_id < 0) {
                    continue;
                }
                const int32_t hkey = int32_t((uint32_t(req_loc) << 24) | (uint32_t(blk_id) & 0x00FFFFFFu));
                uint32_t slot = (uint32_t(hkey) * 2654435761u) & uint32_t(PREFILL_HT_MASK);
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
                            if (uidx < PREFILL_HT_SIZE) {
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
                    slot = (slot + 1u) & uint32_t(PREFILL_HT_MASK);
                }
                if (!inserted) {
                    atomicExch(&s_overflow, 1);
                }
            }
        }
        __syncthreads();
        asm volatile("" ::: "memory");
    };

    const int32_t bk_blks = max(1, PREFILL_BK_TOKS / compress_ratio);

    // Phase 1: Try full 16-row cooperative hash-union (succeeds in 1 pass for 99.99% of prefill tiles)
    hash_union_range(0, PREFILL_QT, 0, topk_width);
    const int32_t ovf0 = s_overflow;
    __syncthreads();  // Ensure ALL warps read s_overflow before tid==0 resets it in the else branch!

    if (ovf0 == 0) {
        const int32_t num_unique = min(s_num_unique, PREFILL_HT_SIZE);
        for (int i = tid; i < num_unique; i += NTHREADS) {
            s_unique_masks[i] = uint16_t(u_hk.hash.ht_mask[u_sv.unique_slots[i]]);
        }
        __syncthreads();

        for (int32_t u_base = 0; u_base < num_unique; u_base += bk_blks) {
            const int32_t stage_blks = min(bk_blks, num_unique - u_base);
            stage_kv_tokens(u_base, stage_blks, true);
            run_mma_stage(stage_blks * compress_ratio);
            __syncthreads();
        }
    } else {
        // Keep ALL 16 rows active on Tensor Cores by chunking topk_width (try 256 first,
        // and fall back to 64 if a half-chunk still exceeds 2048 unique blocks -> 16*64=1024 <= 2048 guaranteed!)
        for (int32_t c_half = 0; c_half < topk_width; c_half += 256) {
            const int32_t c_half_end = min(topk_width, c_half + 256);
            hash_union_range(0, PREFILL_QT, c_half, c_half_end);
            const int32_t ovf1 = s_overflow;
            __syncthreads();  // Ensure ALL warps read s_overflow before tid==0 resets it in c_sub!
            if (ovf1 == 0) {
                const int32_t num_unique = min(s_num_unique, PREFILL_HT_SIZE);
                for (int i = tid; i < num_unique; i += NTHREADS) {
                    s_unique_masks[i] = uint16_t(u_hk.hash.ht_mask[u_sv.unique_slots[i]]);
                }
                __syncthreads();
                for (int32_t u_base = 0; u_base < num_unique; u_base += bk_blks) {
                    const int32_t stage_blks = min(bk_blks, num_unique - u_base);
                    stage_kv_tokens(u_base, stage_blks, true);
                    run_mma_stage(stage_blks * compress_ratio);
                    __syncthreads();
                }
            } else {
                for (int32_t c_sub = c_half; c_sub < c_half_end; c_sub += 64) {
                    hash_union_range(0, PREFILL_QT, c_sub, min(c_half_end, c_sub + 64));
                    const int32_t num_unique = min(s_num_unique, PREFILL_HT_SIZE);
                    for (int i = tid; i < num_unique; i += NTHREADS) {
                        s_unique_masks[i] = uint16_t(u_hk.hash.ht_mask[u_sv.unique_slots[i]]);
                    }
                    __syncthreads();
                    for (int32_t u_base = 0; u_base < num_unique; u_base += bk_blks) {
                        const int32_t stage_blks = min(bk_blks, num_unique - u_base);
                        stage_kv_tokens(u_base, stage_blks, true);
                        run_mma_stage(stage_blks * compress_ratio);
                        __syncthreads();
                    }
                }
            }
        }
    }

    // Phase 3: Open-group causal tail (0 .. compress_ratio - 1 tokens per row) via the exact same MMA path!
    if (tid == 0) {
        int32_t n_tail = 0;
        for (int lr = 0; lr < PREFILL_QT; ++lr) {
            const int8_t req_loc = s_row_req_local[lr];
            const int32_t tc = s_row_tail_cnt[lr];
            if (req_loc < 0 || tc <= 0) {
                continue;
            }
            const int32_t t_start = s_row_tail_start[lr];
            const uint16_t rbit = uint16_t(1u << uint32_t(lr));
            for (int32_t tt = 0; tt < tc; ++tt) {
                const int32_t log_tok = t_start + tt;
                const int32_t hkey = int32_t((uint32_t(req_loc) << 24) | (uint32_t(log_tok) & 0x00FFFFFFu));
                int found = -1;
                for (int j = 0; j < n_tail; ++j) {
                    if (s_unique_keys[j] == hkey) {
                        found = j;
                        break;
                    }
                }
                if (found >= 0) {
                    s_unique_masks[found] |= rbit;
                } else if (n_tail < PREFILL_HT_SIZE) {
                    s_unique_keys[n_tail] = hkey;
                    s_unique_masks[n_tail] = rbit;
                    ++n_tail;
                }
            }
        }
        s_num_unique = n_tail;
    }
    __syncthreads();

    const int32_t num_tail = s_num_unique;
    for (int32_t t_base = 0; t_base < num_tail; t_base += PREFILL_BK_TOKS) {
        const int32_t stage_toks = min(PREFILL_BK_TOKS, num_tail - t_base);
        stage_kv_tokens(t_base, stage_toks, false);
        run_mma_stage(stage_toks);
        __syncthreads();
    }

    // Phase 4: Write final gated BF16 outputs directly from each warp's MMA accumulators!
    if (warp_active) {
        if (r0_valid) {
            const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            __nv_bfloat16 * out_head = out_bf16 + size_t(r0_abs) * size_t(out_stride_tok) + size_t(h_q) * HEAD_DIM;
            const __nv_bfloat16 * gate_head = output_gate_base
                ? (output_gate_base + size_t(r0_abs) * size_t(output_gate_stride_tok) + size_t(h_q) * HEAD_DIM)
                : nullptr;
#pragma unroll
            for (int dn = 0; dn < D_TILES; ++dn) {
                const int32_t d0 = dn * 8 + 2 * t_in;
                const int32_t d1 = d0 + 1;
                out_head[d0] = l0xre_apply_output_gate(o_acc[dn][0] * inv_l0, gate_head, d0);
                out_head[d1] = l0xre_apply_output_gate(o_acc[dn][1] * inv_l0, gate_head, d1);
            }
        }
        if (r1_valid) {
            const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            __nv_bfloat16 * out_head = out_bf16 + size_t(r1_abs) * size_t(out_stride_tok) + size_t(h_q) * HEAD_DIM;
            const __nv_bfloat16 * gate_head = output_gate_base
                ? (output_gate_base + size_t(r1_abs) * size_t(output_gate_stride_tok) + size_t(h_q) * HEAD_DIM)
                : nullptr;
#pragma unroll
            for (int dn = 0; dn < D_TILES; ++dn) {
                const int32_t d0 = dn * 8 + 2 * t_in;
                const int32_t d1 = d0 + 1;
                out_head[d0] = l0xre_apply_output_gate(o_acc[dn][2] * inv_l1, gate_head, d0);
                out_head[d1] = l0xre_apply_output_gate(o_acc[dn][3] * inv_l1, gate_head, d1);
            }
        }
    }

    if constexpr (HOT_ENABLED) {
        if (can_update_meta && stats != nullptr && lane == 0) {
            if (my_hits) atomicAdd(reinterpret_cast<unsigned long long *>(&stats->hits), (unsigned long long)(my_hits));
            if (my_misses) atomicAdd(reinterpret_cast<unsigned long long *>(&stats->misses), (unsigned long long)(my_misses));
        }
    }
}

// Clean-room Split-K Q-Tiled Tensor Core Spec-Decode Kernel (SPEC_QT=8, 8 warps = 8 GQA heads/CTA).
// Eliminates BOTH the 2x GQA reload (tc_q_tiles=1 on Qwen4) AND the 4-8x redundant KV reads/dequants
// across consecutive speculative draft queries of the same request!
// Uses disjoint block-group modulo partitioning `((blk_id >> 2) & (k_splits - 1)) == split_id` for:
//   - 100% cross-query block deduplication regardless of top-k rank order
//   - Mathematically zero double-counting across splits
//   - Page-local 4-block (16-token) affinity for warp hot-slot caching and L2 coalescing
//   - Half the register pressure and ~24 KiB smem vs PREFILL_QT=16 for 2-3 CTAs/SM occupancy!
template <int HEAD_DIM, l0xre_kv_format_t FMT, bool HOT_ENABLED>
__global__ void __launch_bounds__(256, 1) l0xre_paged_token_sparse_spec_qtiled_splitk_kernel(
        const __nv_bfloat16 * __restrict__ q_base,
        int32_t query_stride_tok,
        const char * __restrict__ host_k_dev,
        const char * __restrict__ host_v_dev,
        const char * __restrict__ hot_k,
        const char * __restrict__ hot_v,
        int32_t * __restrict__ hot_tags,
        const int32_t * __restrict__ selected_blocks,
        const int32_t * __restrict__ query_positions,
        const int32_t * __restrict__ block_tables,
        const int32_t * __restrict__ token_to_req,
        int32_t num_queries,
        int32_t num_q_heads,
        int32_t num_kv_heads,
        int32_t q_tiles_per_kv,
        int32_t block_size,
        int32_t num_blocks,
        int32_t max_blocks_per_seq,
        int32_t topk_width,
        int32_t selected_stride,
        int32_t compress_ratio,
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
        float * __restrict__ part_o,
        float2 * __restrict__ part_ml,
        int32_t k_splits,
        int32_t tile_q) {
    constexpr int NBLKS = HEAD_DIM / 32;
    constexpr int K_STEPS = HEAD_DIM / 16;
    constexpr int D_TILES = HEAD_DIM / 8;
    constexpr int K_PAD = HEAD_DIM + 8;
    constexpr int V_PAD = 18;
    constexpr int32_t NTHREADS = PREFILL_TC_NWARPS * 32;

    const int32_t h_kv = int32_t(blockIdx.x) / q_tiles_per_kv;
    const int32_t q_tile = int32_t(blockIdx.x) % q_tiles_per_kv;
    const int32_t row_base = int32_t(blockIdx.y) * tile_q;
    const int32_t split_id = int32_t(blockIdx.z);
    const uint32_t split_mask = uint32_t(k_splits - 1);
    const int32_t lane = threadIdx.x;
    const int32_t warp = threadIdx.y;
    const int32_t tid = warp * 32 + lane;

    const int32_t group = lane >> 2;  // 0..7
    const int32_t t_in  = lane & 3;   // 0..3

    const int32_t gqa = num_q_heads / num_kv_heads;
    const int32_t g_local = q_tile * PREFILL_TC_NWARPS + warp;
    const bool warp_active = (g_local < gqa);
    const int32_t h_q = h_kv * gqa + g_local;
    const bool can_update_meta = (h_kv == 0 && q_tile == 0);

    // ~24 KiB static shared memory for HEAD_DIM=256 (enables >=2 CTAs/SM occupancy!)
    __shared__ alignas(16) union {
        struct {
            int32_t  ht_key[SPEC_HT_SIZE];
            uint32_t ht_mask[SPEC_HT_SIZE];
        } hash;
        __nv_bfloat16 smem_k[PREFILL_BK_TOKS][K_PAD];
    } u_hk;
    __shared__ alignas(16) union {
        uint16_t      unique_slots[SPEC_HT_SIZE];
        __nv_bfloat16 smem_v_t[HEAD_DIM][V_PAD];
    } u_sv;
    __shared__ int32_t  s_unique_keys[SPEC_HT_SIZE];
    __shared__ uint16_t s_unique_masks[SPEC_HT_SIZE];
    __shared__ uint16_t s_tok_masks[PREFILL_BK_TOKS];
    __shared__ int32_t  s_num_unique;
    __shared__ int32_t  s_overflow;

    __shared__ int32_t  s_req_ids[SPEC_QT];
    __shared__ int8_t   s_row_req_local[SPEC_QT];
    __shared__ int32_t  s_row_cb[SPEC_QT];
    __shared__ int32_t  s_row_tail_start[SPEC_QT];
    __shared__ int32_t  s_row_tail_cnt[SPEC_QT];

    if (tid < SPEC_QT) {
        const int32_t r = row_base + tid;
        if (tid < tile_q && r < num_queries) {
            const int32_t req = token_to_req[r];
            const int32_t pos = query_positions[r];
            const int32_t seq_len = max(pos + 1, 0);
            const int32_t vis = seq_len / compress_ratio;
            s_req_ids[tid] = req;
            s_row_cb[tid] = (req >= 0) ? min(vis, topk_width) : 0;
            s_row_tail_start[tid] = vis * compress_ratio;
            s_row_tail_cnt[tid] = (req >= 0) ? (seq_len - vis * compress_ratio) : 0;
        } else {
            s_req_ids[tid] = -1;
            s_row_cb[tid] = 0;
            s_row_tail_start[tid] = 0;
            s_row_tail_cnt[tid] = 0;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int32_t uniq_reqs[SPEC_QT];
        int32_t n_uniq = 0;
        for (int i = 0; i < SPEC_QT; ++i) {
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
                uniq_reqs[n_uniq++] = req;
            }
            s_row_req_local[i] = int8_t(found);
        }
        for (int j = 0; j < n_uniq; ++j) {
            s_req_ids[j] = uniq_reqs[j];
        }
    }
    __syncthreads();

    // Keep Q in L1 cache via __ldg (0 persistent q_frag regs!) so o_acc[32][2] (64 regs)
    // stays 100% register-resident under __launch_bounds__(256, 2) with STACK:0!
    const int32_t r0_abs = row_base + group;
    const bool r0_valid = (group < tile_q && r0_abs < num_queries && s_row_req_local[group] >= 0);

    const __nv_bfloat16 * const qp0 = (warp_active && r0_valid)
        ? (q_base + size_t(r0_abs) * size_t(query_stride_tok) + size_t(h_q) * HEAD_DIM)
        : nullptr;
    float o_acc[D_TILES][2];
    float m0 = -FLT_MAX * 0.5f;
    float l0 = 0.0f;

    if (warp_active) {
#pragma unroll
        for (int dn = 0; dn < D_TILES; ++dn) {
            o_acc[dn][0] = 0.0f;
            o_acc[dn][1] = 0.0f;
        }
    }

    uint32_t my_hits = 0;
    uint32_t my_misses = 0;
    int32_t cached_phys_b = -1;
    int32_t cached_hot_slot = -1;

    auto run_mma_stage = [&](int32_t stage_toks) __attribute__((always_inline)) {
        if (!warp_active || stage_toks <= 0) {
            return;
        }
        float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
        float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;

#pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            const int k_base = ks * 16;
            const uint32_t a0 = qp0 ? __ldg(reinterpret_cast<const uint32_t *>(&qp0[k_base + 2 * t_in])) : 0u;
            const uint32_t a2 = qp0 ? __ldg(reinterpret_cast<const uint32_t *>(&qp0[k_base + 8 + 2 * t_in])) : 0u;

            const uint32_t kb0_0 = l0xre_load_bf16x2_u32(&u_hk.smem_k[group][k_base + 2 * t_in]);
            const uint32_t kb0_1 = l0xre_load_bf16x2_u32(&u_hk.smem_k[group][k_base + 8 + 2 * t_in]);
            l0xre_mma_m16n8k16_bf16_acc(s0_0, s0_1, s0_2, s0_3, a0, 0u, a2, 0u, kb0_0, kb0_1);

            const uint32_t kb1_0 = l0xre_load_bf16x2_u32(&u_hk.smem_k[8 + group][k_base + 2 * t_in]);
            const uint32_t kb1_1 = l0xre_load_bf16x2_u32(&u_hk.smem_k[8 + group][k_base + 8 + 2 * t_in]);
            l0xre_mma_m16n8k16_bf16_acc(s1_0, s1_1, s1_2, s1_3, a0, 0u, a2, 0u, kb1_0, kb1_1);
        }

        const int c0 = 2 * t_in;
        const int c1 = c0 + 1;
        const int c2 = 8 + c0;
        const int c3 = c2 + 1;
        const uint16_t mk0 = (c0 < stage_toks) ? s_tok_masks[c0] : 0u;
        const uint16_t mk1 = (c1 < stage_toks) ? s_tok_masks[c1] : 0u;
        const uint16_t mk2 = (c2 < stage_toks) ? s_tok_masks[c2] : 0u;
        const uint16_t mk3 = (c3 < stage_toks) ? s_tok_masks[c3] : 0u;
        const uint16_t bit0 = uint16_t(1u << uint32_t(group));

        const bool v00 = r0_valid && ((mk0 & bit0) != 0u);
        const bool v01 = r0_valid && ((mk1 & bit0) != 0u);
        const bool v02 = r0_valid && ((mk2 & bit0) != 0u);
        const bool v03 = r0_valid && ((mk3 & bit0) != 0u);

        constexpr float NEG_INF = -FLT_MAX * 0.5f;
        const float sc00 = v00 ? (s0_0 * softmax_scale) : NEG_INF;
        const float sc01 = v01 ? (s0_1 * softmax_scale) : NEG_INF;
        const float sc02 = v02 ? (s1_0 * softmax_scale) : NEG_INF;
        const float sc03 = v03 ? (s1_1 * softmax_scale) : NEG_INF;

        float mt0 = fmaxf(fmaxf(sc00, sc01), fmaxf(sc02, sc03));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));

        const bool any0 = (mt0 > NEG_INF * 0.5f);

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

        if (!__any_sync(0xffffffffu, any0)) {
            return;
        }

        const uint32_t pa0 = l0xre_pack_bf162(p00, p01);
        const uint32_t pa2 = l0xre_pack_bf162(p02, p03);

#pragma unroll
        for (int dn = 0; dn < D_TILES; ++dn) {
            const int d_row = dn * 8 + group;
            const uint32_t vb0 = l0xre_load_bf16x2_u32(&u_sv.smem_v_t[d_row][2 * t_in]);
            const uint32_t vb1 = l0xre_load_bf16x2_u32(&u_sv.smem_v_t[d_row][8 + 2 * t_in]);
            float z2 = 0.0f, z3 = 0.0f;
            l0xre_mma_m16n8k16_bf16_acc(
                o_acc[dn][0], o_acc[dn][1], z2, z3,
                pa0, 0u, pa2, 0u,
                vb0, vb1);
        }
    };

    auto stage_kv_tokens = [&](int32_t u_base, int32_t stage_items, bool is_compressed) __attribute__((always_inline)) {
        const int32_t stage_toks = is_compressed ? (stage_items * compress_ratio) : stage_items;
        if (tid < PREFILL_BK_TOKS) {
            if (tid < stage_toks) {
                const int32_t item = is_compressed ? (tid / compress_ratio) : tid;
                s_tok_masks[tid] = s_unique_masks[u_base + item];
            } else {
                s_tok_masks[tid] = 0u;
            }
        }
        // Fused adjacent-token K+V staging with single vec[NBLKS] buffer (zero reg spill!):
        // each warp handles 2 contiguous tokens (warp*2, warp*2+1) from the same compressed block.
        for (int32_t p = 0; p < 2; ++p) {
            const int32_t t_idx = warp * 2 + p;
            float vec[NBLKS];
            const char * k_row = nullptr;
            const char * v_row = nullptr;
            if (t_idx < stage_toks) {
                const int32_t item = is_compressed ? (t_idx / compress_ratio) : t_idx;
                const int32_t in_blk = is_compressed ? (t_idx - item * compress_ratio) : 0;
                const uint32_t hkey = uint32_t(s_unique_keys[u_base + item]);
                const int32_t req_loc = int32_t(hkey >> 24);
                const int32_t raw_id = int32_t(hkey & 0x00FFFFFFu);
                const int32_t log_tok = is_compressed ? (raw_id * compress_ratio + in_blk) : raw_id;
                const int32_t req_id = s_req_ids[req_loc];
                const int32_t log_page = log_tok / block_size;
                const int32_t off = log_tok - log_page * block_size;

                if (req_id >= 0 && log_tok >= 0 && log_page < max_blocks_per_seq) {
                    const int32_t phys_b = __ldg(&block_tables[size_t(req_id) * size_t(max_blocks_per_seq) + size_t(log_page)]);
                    if (phys_b >= 0 && phys_b < num_blocks) {
                        int32_t hot_slot = -1;
                        if constexpr (HOT_ENABLED) {
                            if (phys_b == cached_phys_b) {
                                hot_slot = cached_hot_slot;
                            } else {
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
                                cached_phys_b = phys_b;
                                cached_hot_slot = hot_slot;
                            }
                        }
                        const size_t row_off = (size_t(off) * size_t(num_kv_heads) + size_t(h_kv)) * head_row_bytes;
                        k_row = ((HOT_ENABLED && hot_slot >= 0)
                            ? (hot_k + size_t(hot_slot) * page_bytes)
                            : (host_k_dev + size_t(phys_b) * page_bytes)) + row_off;
                        v_row = ((HOT_ENABLED && hot_slot >= 0)
                            ? (hot_v + size_t(hot_slot) * page_bytes)
                            : (host_v_dev + size_t(phys_b) * page_bytes)) + row_off;
                    }
                }
            }
            if (k_row) {
                l0xre_load_kv_vec<HEAD_DIM, FMT>(k_row, lane, vec);
            } else {
#pragma unroll
                for (int b = 0; b < NBLKS; ++b) {
                    vec[b] = 0.0f;
                }
            }
            __nv_bfloat16 * dst_k = &u_hk.smem_k[t_idx][0];
#pragma unroll
            for (int b = 0; b < NBLKS; ++b) {
                dst_k[b * 32 + lane] = __float2bfloat16_rn(vec[b]);
            }
            if (v_row) {
                l0xre_load_kv_vec<HEAD_DIM, FMT>(v_row, lane, vec);
            }
#pragma unroll
            for (int b = 0; b < NBLKS; ++b) {
                u_sv.smem_v_t[b * 32 + lane][t_idx] = __float2bfloat16_rn(vec[b]);
            }
        }
        __syncthreads();
        asm volatile("" ::: "memory");
    };

    // Hash-union compressed blocks for all 8 rows in this Split-K slice:
    // ONLY blocks where `((blk_id >> 2) & (k_splits - 1)) == split_id` are inserted.
    auto hash_union_range = [&](int32_t c_lo, int32_t c_hi) __attribute__((always_inline)) {
        if (tid == 0) {
            s_num_unique = 0;
            s_overflow = 0;
        }
        for (int i = tid; i < SPEC_HT_SIZE; i += NTHREADS) {
            u_hk.hash.ht_key[i] = -1;
            u_hk.hash.ht_mask[i] = 0u;
        }
        __syncthreads();

        // SPEC_QT == PREFILL_TC_NWARPS == 8 -> 1 warp per query row directly!
        const int32_t lr = warp;
        const int8_t req_loc = (lr < tile_q) ? s_row_req_local[lr] : int8_t(-1);
        if (req_loc >= 0) {
            const int32_t cb = min(s_row_cb[lr], c_hi);
            if (c_lo < cb) {
                const uint32_t rbit = 1u << uint32_t(lr);
                const int32_t * row_sel = selected_blocks + size_t(row_base + lr) * size_t(selected_stride);
                for (int32_t c = c_lo + lane; c < cb; c += 32) {
                    const int32_t blk_id = __ldg(&row_sel[c]);
                    if (blk_id < 0) {
                        continue;
                    }
                    if (((uint32_t(blk_id) >> 2) & split_mask) != uint32_t(split_id)) {
                        continue;
                    }
                    const int32_t hkey = int32_t((uint32_t(req_loc) << 24) | (uint32_t(blk_id) & 0x00FFFFFFu));
                    uint32_t slot = (uint32_t(hkey) * 2654435761u) & uint32_t(SPEC_HT_MASK);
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
                                if (uidx < SPEC_HT_SIZE) {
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
                        slot = (slot + 1u) & uint32_t(SPEC_HT_MASK);
                    }
                    if (!inserted) {
                        atomicExch(&s_overflow, 1);
                    }
                }
            }
        }
        __syncthreads();
        asm volatile("" ::: "memory");
    };

    const int32_t bk_blks = max(1, PREFILL_BK_TOKS / compress_ratio);

    hash_union_range(0, topk_width);
    const int32_t ovf0 = s_overflow;
    __syncthreads();

    if (ovf0 == 0) {
        const int32_t num_unique = min(s_num_unique, SPEC_HT_SIZE);
        for (int i = tid; i < num_unique; i += NTHREADS) {
            s_unique_masks[i] = uint16_t(u_hk.hash.ht_mask[u_sv.unique_slots[i]]);
        }
        __syncthreads();
        for (int32_t u_base = 0; u_base < num_unique; u_base += bk_blks) {
            const int32_t stage_blks = min(bk_blks, num_unique - u_base);
            stage_kv_tokens(u_base, stage_blks, true);
            run_mma_stage(stage_blks * compress_ratio);
            __syncthreads();
        }
    } else {
        for (int32_t c_half = 0; c_half < topk_width; c_half += 64) {
            const int32_t c_half_end = min(topk_width, c_half + 64);
            hash_union_range(c_half, c_half_end);
            const int32_t ovf1 = s_overflow;
            __syncthreads();
            if (ovf1 == 0) {
                const int32_t num_unique = min(s_num_unique, SPEC_HT_SIZE);
                for (int i = tid; i < num_unique; i += NTHREADS) {
                    s_unique_masks[i] = uint16_t(u_hk.hash.ht_mask[u_sv.unique_slots[i]]);
                }
                __syncthreads();
                for (int32_t u_base = 0; u_base < num_unique; u_base += bk_blks) {
                    const int32_t stage_blks = min(bk_blks, num_unique - u_base);
                    stage_kv_tokens(u_base, stage_blks, true);
                    run_mma_stage(stage_blks * compress_ratio);
                    __syncthreads();
                }
            } else {
                for (int32_t c_sub = c_half; c_sub < c_half_end; c_sub += 32) {
                    hash_union_range(c_sub, min(c_half_end, c_sub + 32));
                    const int32_t num_unique = min(s_num_unique, SPEC_HT_SIZE);
                    for (int i = tid; i < num_unique; i += NTHREADS) {
                        s_unique_masks[i] = uint16_t(u_hk.hash.ht_mask[u_sv.unique_slots[i]]);
                    }
                    __syncthreads();
                    for (int32_t u_base = 0; u_base < num_unique; u_base += bk_blks) {
                        const int32_t stage_blks = min(bk_blks, num_unique - u_base);
                        stage_kv_tokens(u_base, stage_blks, true);
                        run_mma_stage(stage_blks * compress_ratio);
                        __syncthreads();
                    }
                }
            }
        }
    }

    // Open-group causal tail runs ONCE on split_id == 0 only
    if (split_id == 0) {
        if (tid == 0) {
            int32_t n_tail = 0;
            for (int lr = 0; lr < SPEC_QT; ++lr) {
                const int8_t req_loc = s_row_req_local[lr];
                const int32_t tc = s_row_tail_cnt[lr];
                if (req_loc < 0 || tc <= 0) {
                    continue;
                }
                const int32_t t_start = s_row_tail_start[lr];
                const uint16_t rbit = uint16_t(1u << uint32_t(lr));
                for (int32_t tt = 0; tt < tc; ++tt) {
                    const int32_t log_tok = t_start + tt;
                    const int32_t hkey = int32_t((uint32_t(req_loc) << 24) | (uint32_t(log_tok) & 0x00FFFFFFu));
                    int found = -1;
                    for (int j = 0; j < n_tail; ++j) {
                        if (s_unique_keys[j] == hkey) {
                            found = j;
                            break;
                        }
                    }
                    if (found >= 0) {
                        s_unique_masks[found] |= rbit;
                    } else if (n_tail < SPEC_HT_SIZE) {
                        s_unique_keys[n_tail] = hkey;
                        s_unique_masks[n_tail] = rbit;
                        ++n_tail;
                    }
                }
            }
            s_num_unique = n_tail;
        }
        __syncthreads();

        const int32_t num_tail = s_num_unique;
        for (int32_t t_base = 0; t_base < num_tail; t_base += PREFILL_BK_TOKS) {
            const int32_t stage_toks = min(PREFILL_BK_TOKS, num_tail - t_base);
            stage_kv_tokens(t_base, stage_toks, false);
            run_mma_stage(stage_toks);
            __syncthreads();
        }
    }

    // Write normalized Split-K partial outputs + (m, l) for shared l0xre_token_splitk_reduce_kernel
    if (warp_active && r0_valid) {
        const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const size_t head_slot =
            (size_t(split_id) * size_t(num_queries) + size_t(r0_abs)) * size_t(num_q_heads) + size_t(h_q);
        float * po = part_o + head_slot * HEAD_DIM;
#pragma unroll
        for (int dn = 0; dn < D_TILES; ++dn) {
            const int32_t d0 = dn * 8 + 2 * t_in;
            po[d0] = o_acc[dn][0] * inv_l0;
            po[d0 + 1] = o_acc[dn][1] * inv_l0;
        }
        if (t_in == 0) {
            part_ml[head_slot] = make_float2((l0 > 0.0f) ? m0 : -INFINITY, l0);
        }
    }

    if constexpr (HOT_ENABLED) {
        if (can_update_meta && stats != nullptr && lane == 0) {
            if (my_hits) atomicAdd(reinterpret_cast<unsigned long long *>(&stats->hits), (unsigned long long)(my_hits));
            if (my_misses) atomicAdd(reinterpret_cast<unsigned long long *>(&stats->misses), (unsigned long long)(my_misses));
        }
    }
}

template <int HEAD_DIM, l0xre_kv_format_t FMT, bool HOT_ENABLED, bool SPLIT_K>
l0xre_status_t dispatch_tok_impl(
        l0xre_layer_pool_t * pool,
        const __nv_bfloat16 * q_ptr,
        int32_t query_stride_tok,
        const int32_t * d_selected_tokens,
        const int32_t * d_valid_counts,
        const int32_t * d_block_tables,
        const int32_t * d_token_to_req,
        const __nv_bfloat16 * gate_ptr,
        const l0xre_token_attn_params_t * p,
        __nv_bfloat16 * out_ptr,
        int32_t out_stride_tok,
        int32_t k_splits,
        cudaStream_t stream) {
    const int32_t gqa = p->num_q_heads / pool->cfg.num_kv_heads;
    const int32_t q_tiles = (gqa + TOK_GTILE - 1) / TOK_GTILE;
    const int32_t cr = p->compress_ratio > 1 ? p->compress_ratio : 1;

    // Route compressed-block prefill batches (num_queries >= 16, k_splits == 1, spec_tile_q != 1)
    // to SM80+/SM120 Tensor Core Q-tiled kernel. Honor spec_tile_q == 1 (non-spec fattn) and
    // limit cr <= PREFILL_BK_TOKS so staged blocks fit the 16-token shared-memory tile.
    if constexpr (!SPLIT_K) {
        if (p->num_queries >= PREFILL_QT && p->spec_tile_q != 1 &&
            cr > 1 && cr <= PREFILL_BK_TOKS && d_valid_counts != nullptr) {
            const int32_t tc_q_tiles = (gqa + PREFILL_TC_NWARPS - 1) / PREFILL_TC_NWARPS;
            const int32_t num_qtiles = (p->num_queries + PREFILL_QT - 1) / PREFILL_QT;
            const dim3 pgrid(pool->cfg.num_kv_heads * tc_q_tiles, num_qtiles, 1);
            const dim3 pblock(32, PREFILL_TC_NWARPS);
            l0xre_paged_token_sparse_prefill_qtiled_kernel<HEAD_DIM, FMT, HOT_ENABLED><<<pgrid, pblock, 0, stream>>>(
                q_ptr, query_stride_tok,
                pool->host_k.dev_ptr, pool->host_v.dev_ptr,
                pool->hot_k, pool->hot_v, pool->hot_tags,
                d_selected_tokens, d_valid_counts,
                d_block_tables, d_token_to_req,
                gate_ptr, p->output_gate_stride_tok,
                p->num_queries, p->num_q_heads, pool->cfg.num_kv_heads, tc_q_tiles,
                pool->cfg.block_size, pool->cfg.num_blocks,
                p->max_blocks_per_seq, p->topk_width, p->selected_stride,
                cr,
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

    // Route compressed-block Split-K decode / spec-decode batches (num_queries >= 2, pow2 k_splits)
    // to the Split-K Q-Tiled Tensor Core kernel (eliminates 2x GQA + 4-8x spec-query redundant KV loads!).
    // When spec_tile_q == 1 (non-spec decode, 1 query/req), fall through to fattn directly.
    if constexpr (SPLIT_K) {
        if (p->num_queries >= 2 && p->spec_tile_q != 1 && cr > 1 && cr <= PREFILL_BK_TOKS &&
            d_valid_counts != nullptr && (k_splits & (k_splits - 1)) == 0) {
            const int32_t tile_q = (p->spec_tile_q >= 2 && p->spec_tile_q <= SPEC_QT)
                ? p->spec_tile_q
                : SPEC_QT;
            const int32_t tc_q_tiles = (gqa + PREFILL_TC_NWARPS - 1) / PREFILL_TC_NWARPS;
            const int32_t num_qtiles = (p->num_queries + tile_q - 1) / tile_q;
            const dim3 sgrid(pool->cfg.num_kv_heads * tc_q_tiles, num_qtiles, k_splits);
            const dim3 sblock(32, PREFILL_TC_NWARPS);
            l0xre_paged_token_sparse_spec_qtiled_splitk_kernel<HEAD_DIM, FMT, HOT_ENABLED><<<sgrid, sblock, 0, stream>>>(
                q_ptr, query_stride_tok,
                pool->host_k.dev_ptr, pool->host_v.dev_ptr,
                pool->hot_k, pool->hot_v, pool->hot_tags,
                d_selected_tokens, d_valid_counts,
                d_block_tables, d_token_to_req,
                p->num_queries, p->num_q_heads, pool->cfg.num_kv_heads, tc_q_tiles,
                pool->cfg.block_size, pool->cfg.num_blocks,
                p->max_blocks_per_seq, p->topk_width, p->selected_stride,
                cr,
                pool->head_row_bytes, pool->page_bytes,
                p->softmax_scale,
                pool->pin_blocks, pool->num_sets, pool->hot_ways,
                p->enable_promotion != 0,
                pool->promote_bm, pool->promote_count, pool->promote_slots, pool->promote_blocks,
                pool->promote_max_queue,
                pool->stats_dev,
                pool->splitk_o, pool->splitk_ml, k_splits, tile_q);
            if (cudaGetLastError() != cudaSuccess) {
                return L0XRE_ERR_CUDA;
            }
            const dim3 rgrid(p->num_q_heads, p->num_queries);
            l0xre_token_splitk_reduce_kernel<HEAD_DIM><<<rgrid, HEAD_DIM, 0, stream>>>(
                pool->splitk_o, pool->splitk_ml,
                gate_ptr, p->output_gate_stride_tok,
                out_ptr, out_stride_tok,
                p->num_queries, p->num_q_heads, k_splits);
            return cudaGetLastError() == cudaSuccess ? L0XRE_OK : L0XRE_ERR_CUDA;
        }
    }

    const dim3 grid(pool->cfg.num_kv_heads * q_tiles, p->num_queries, SPLIT_K ? k_splits : 1);
    const dim3 block(32, TOK_NWARPS);

    l0xre_paged_token_sparse_fattn_kernel<HEAD_DIM, FMT, HOT_ENABLED, SPLIT_K><<<grid, block, 0, stream>>>(
        q_ptr, query_stride_tok,
        pool->host_k.dev_ptr, pool->host_v.dev_ptr,
        pool->hot_k, pool->hot_v, pool->hot_tags,
        d_selected_tokens, d_valid_counts,
        d_block_tables, d_token_to_req,
        gate_ptr, p->output_gate_stride_tok,
        p->num_queries, p->num_q_heads, pool->cfg.num_kv_heads, q_tiles,
        pool->cfg.block_size, pool->cfg.num_blocks,
        p->max_blocks_per_seq, p->topk_width, p->selected_stride,
        p->compress_ratio > 1 ? p->compress_ratio : 1,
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
        l0xre_token_splitk_reduce_kernel<HEAD_DIM><<<rgrid, HEAD_DIM, 0, stream>>>(
            pool->splitk_o, pool->splitk_ml,
            gate_ptr, p->output_gate_stride_tok,
            out_ptr, out_stride_tok,
            p->num_queries, p->num_q_heads, k_splits);
        if (cudaGetLastError() != cudaSuccess) {
            return L0XRE_ERR_CUDA;
        }
    }
    return L0XRE_OK;
}

template <int HEAD_DIM, l0xre_kv_format_t FMT>
l0xre_status_t dispatch_tok_hot_split(
        l0xre_layer_pool_t * pool,
        const __nv_bfloat16 * q_ptr,
        int32_t query_stride_tok,
        const int32_t * d_selected_tokens,
        const int32_t * d_valid_counts,
        const int32_t * d_block_tables,
        const int32_t * d_token_to_req,
        const __nv_bfloat16 * gate_ptr,
        const l0xre_token_attn_params_t * p,
        __nv_bfloat16 * out_ptr,
        int32_t out_stride_tok,
        int32_t k_splits,
        cudaStream_t stream) {
    const bool hot = (pool->hot_blocks > 0);
    const bool split = (k_splits > 1);
    if (hot && split) {
        return dispatch_tok_impl<HEAD_DIM, FMT, true, true>(
            pool, q_ptr, query_stride_tok, d_selected_tokens, d_valid_counts,
            d_block_tables, d_token_to_req, gate_ptr, p, out_ptr, out_stride_tok, k_splits, stream);
    } else if (hot && !split) {
        return dispatch_tok_impl<HEAD_DIM, FMT, true, false>(
            pool, q_ptr, query_stride_tok, d_selected_tokens, d_valid_counts,
            d_block_tables, d_token_to_req, gate_ptr, p, out_ptr, out_stride_tok, 1, stream);
    } else if (!hot && split) {
        return dispatch_tok_impl<HEAD_DIM, FMT, false, true>(
            pool, q_ptr, query_stride_tok, d_selected_tokens, d_valid_counts,
            d_block_tables, d_token_to_req, gate_ptr, p, out_ptr, out_stride_tok, k_splits, stream);
    } else {
        return dispatch_tok_impl<HEAD_DIM, FMT, false, false>(
            pool, q_ptr, query_stride_tok, d_selected_tokens, d_valid_counts,
            d_block_tables, d_token_to_req, gate_ptr, p, out_ptr, out_stride_tok, 1, stream);
    }
}

template <int HEAD_DIM>
l0xre_status_t dispatch_tok_fmt(
        l0xre_layer_pool_t * pool,
        const __nv_bfloat16 * q_ptr,
        int32_t query_stride_tok,
        const int32_t * d_selected_tokens,
        const int32_t * d_valid_counts,
        const int32_t * d_block_tables,
        const int32_t * d_token_to_req,
        const __nv_bfloat16 * gate_ptr,
        const l0xre_token_attn_params_t * p,
        __nv_bfloat16 * out_ptr,
        int32_t out_stride_tok,
        int32_t k_splits,
        cudaStream_t stream) {
    switch (pool->cfg.kv_format) {
        case L0XRE_KV_FMT_BF16:
            return dispatch_tok_hot_split<HEAD_DIM, L0XRE_KV_FMT_BF16>(
                pool, q_ptr, query_stride_tok, d_selected_tokens, d_valid_counts,
                d_block_tables, d_token_to_req, gate_ptr, p, out_ptr, out_stride_tok, k_splits, stream);
        case L0XRE_KV_FMT_FP8_E4M3:
            return dispatch_tok_hot_split<HEAD_DIM, L0XRE_KV_FMT_FP8_E4M3>(
                pool, q_ptr, query_stride_tok, d_selected_tokens, d_valid_counts,
                d_block_tables, d_token_to_req, gate_ptr, p, out_ptr, out_stride_tok, k_splits, stream);
        case L0XRE_KV_FMT_Q4_0:
            return dispatch_tok_hot_split<HEAD_DIM, L0XRE_KV_FMT_Q4_0>(
                pool, q_ptr, query_stride_tok, d_selected_tokens, d_valid_counts,
                d_block_tables, d_token_to_req, gate_ptr, p, out_ptr, out_stride_tok, k_splits, stream);
        case L0XRE_KV_FMT_NVFP4:
            return dispatch_tok_hot_split<HEAD_DIM, L0XRE_KV_FMT_NVFP4>(
                pool, q_ptr, query_stride_tok, d_selected_tokens, d_valid_counts,
                d_block_tables, d_token_to_req, gate_ptr, p, out_ptr, out_stride_tok, k_splits, stream);
        case L0XRE_KV_FMT_NVFP4_SCALED:
            return dispatch_tok_hot_split<HEAD_DIM, L0XRE_KV_FMT_NVFP4_SCALED>(
                pool, q_ptr, query_stride_tok, d_selected_tokens, d_valid_counts,
                d_block_tables, d_token_to_req, gate_ptr, p, out_ptr, out_stride_tok, k_splits, stream);
        default:
            return L0XRE_ERR_UNSUPPORTED;
    }
}

} // namespace

extern "C" {

l0xre_status_t l0xre_paged_token_sparse_attention_bf16(
        l0xre_layer_pool_t * pool,
        const void * d_query_bf16,
        int32_t query_stride_tok,
        const int32_t * d_selected_tokens,
        const int32_t * d_valid_counts,
        const int32_t * d_block_tables,
        const int32_t * d_token_to_req,
        const void * d_output_gate_bf16,
        const l0xre_token_attn_params_t * params,
        void * d_out_bf16,
        int32_t out_stride_tok,
        cudaStream_t stream) {
    if (!pool || !params || !d_query_bf16 || !d_selected_tokens ||
        !d_block_tables || !d_token_to_req || !d_out_bf16) {
        return L0XRE_ERR_INVALID_ARG;
    }
    if (params->num_queries <= 0) {
        return L0XRE_OK;
    }
    if (params->num_q_heads % pool->cfg.num_kv_heads != 0) {
        return L0XRE_ERR_INVALID_ARG;
    }

    int32_t k_splits = params->split_k;
    if (k_splits <= 0) {
        const int32_t gqa = params->num_q_heads / pool->cfg.num_kv_heads;
        const int32_t q_tiles = (gqa + TOK_GTILE - 1) / TOK_GTILE;
        const int32_t base_ctas = pool->cfg.num_kv_heads * q_tiles * params->num_queries;
        const int32_t eff_cr = params->compress_ratio > 1 ? params->compress_ratio : 1;
        const int64_t eff_topk64 = int64_t(std::max<int32_t>(0, params->topk_width)) * int64_t(eff_cr);
        const int32_t work_tiles = int32_t(std::min<int64_t>(int64_t(INT32_MAX), (eff_topk64 + 15) / 16));
        const int32_t scratch_max_s = l0xre_wavefit_scratch_max_splits(
            pool->splitk_o_cap_floats,
            pool->splitk_ml_cap_elems,
            params->num_queries,
            params->num_q_heads,
            pool->cfg.head_dim,
            MAX_TOK_SPLIT_K);
        // Keep large prefills (nq > 256 regardless of cr) and small compressed prefill chunks
        // (nq >= 16, eff_topk < 512, spec_tile_q != 1) at k_splits = 1 so Q-tiled prefill fires
        // and auto mode never blows up Split-K scratch memory.
        if (params->num_queries > 256 || scratch_max_s <= 1) {
            k_splits = 1;
        } else if (eff_cr > 1 && eff_cr <= PREFILL_BK_TOKS && d_valid_counts != nullptr &&
                   params->spec_tile_q != 1 && params->num_queries >= PREFILL_QT && eff_topk64 < 512) {
            k_splits = 1;
        } else if (eff_cr > 1 && eff_cr <= PREFILL_BK_TOKS && d_valid_counts != nullptr &&
                   params->num_queries >= 2 && params->spec_tile_q != 1 &&
                   params->num_queries <= 256 && eff_topk64 >= 512 && scratch_max_s >= 2) {
            const int32_t tile_q = (params->spec_tile_q >= 2 && params->spec_tile_q <= SPEC_QT)
                ? params->spec_tile_q
                : SPEC_QT;
            const int32_t tc_q_tiles = (gqa + PREFILL_TC_NWARPS - 1) / PREFILL_TC_NWARPS;
            const int32_t nqt = (params->num_queries + tile_q - 1) / tile_q;
            const int32_t spec_base_ctas = pool->cfg.num_kv_heads * tc_q_tiles * nqt;
            const int32_t raw_spec_cap = pool->wave_cap_spec > 0
                ? pool->wave_cap_spec
                : (std::max<int32_t>(1, pool->sm_count) * 2);
            // spec_qtiled_splitk often runs at 1-2 CTAs/SM due to register/smem footprint;
            // target at least 4*SM wave capacity so pow2 splits hide host-backed PCIe latency.
            const int32_t wave_cap = std::max<int32_t>(
                raw_spec_cap,
                std::max<int32_t>(1, pool->sm_count) * 4);
            // Search eligible pow2 split counts [2..scratch_max_s] directly for spec_qtiled_splitk_kernel
            k_splits = l0xre_wavefit_select_splits_impl(
                spec_base_ctas,
                work_tiles,
                2,
                scratch_max_s,
                wave_cap,
                1,
                2);
        } else {
            const int32_t wave_cap = pool->wave_cap_tok > 0
                ? pool->wave_cap_tok
                : (std::max<int32_t>(1, pool->sm_count) * 4);
            // 2 tiles (32 tokens) per split keeps low-batch k=512 decode able to fill a full wave
            k_splits = l0xre_wavefit_select_splits_impl(
                base_ctas,
                work_tiles,
                2,
                scratch_max_s,
                wave_cap,
                0,
                1);
        }
    }
    k_splits = std::max(1, std::min(MAX_TOK_SPLIT_K, k_splits));

    if (k_splits > 1) {
        const size_t ml_elems = size_t(k_splits) * size_t(params->num_queries) * size_t(params->num_q_heads);
        const size_t o_floats = ml_elems * size_t(pool->cfg.head_dim);
        l0xre_status_t st = l0xre_ensure_splitk_scratch(pool, o_floats, ml_elems);
        if (st != L0XRE_OK) {
            return st;
        }
    }

    const bool do_promote = (pool->hot_blocks > 0 && params->enable_promotion != 0);
    if (do_promote) {
        if (cudaMemsetAsync(pool->promote_bm, 0, size_t(pool->promote_bm_words) * sizeof(uint32_t), stream) != cudaSuccess ||
            cudaMemsetAsync(pool->promote_count, 0, sizeof(int32_t), stream) != cudaSuccess) {
            return L0XRE_ERR_CUDA;
        }
    }

    const auto * q_ptr = static_cast<const __nv_bfloat16 *>(d_query_bf16);
    const auto * gate_ptr = static_cast<const __nv_bfloat16 *>(d_output_gate_bf16);
    auto * out_ptr = static_cast<__nv_bfloat16 *>(d_out_bf16);

    l0xre_status_t st = L0XRE_ERR_UNSUPPORTED;
    switch (pool->cfg.head_dim) {
        case 64:
            st = dispatch_tok_fmt<64>(pool, q_ptr, query_stride_tok, d_selected_tokens, d_valid_counts,
                d_block_tables, d_token_to_req, gate_ptr, params, out_ptr, out_stride_tok, k_splits, stream);
            break;
        case 128:
            st = dispatch_tok_fmt<128>(pool, q_ptr, query_stride_tok, d_selected_tokens, d_valid_counts,
                d_block_tables, d_token_to_req, gate_ptr, params, out_ptr, out_stride_tok, k_splits, stream);
            break;
        case 256:
            st = dispatch_tok_fmt<256>(pool, q_ptr, query_stride_tok, d_selected_tokens, d_valid_counts,
                d_block_tables, d_token_to_req, gate_ptr, params, out_ptr, out_stride_tok, k_splits, stream);
            break;
        default:
            return L0XRE_ERR_UNSUPPORTED;
    }
    if (st != L0XRE_OK) {
        return st;
    }

    if (do_promote) {
        return l0xre_launch_hot_promote_compact(pool, stream);
    }
    return L0XRE_OK;
}

} // extern "C"

namespace {

template <int HEAD_DIM, l0xre_kv_format_t FMT, bool HOT_ENABLED>
int32_t query_tok_bpsm(bool spec_qtiled) {
    int bpsm = 0;
    cudaError_t err = spec_qtiled
        ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &bpsm,
            l0xre_paged_token_sparse_spec_qtiled_splitk_kernel<HEAD_DIM, FMT, HOT_ENABLED>,
            32 * PREFILL_TC_NWARPS,
            0)
        : cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &bpsm,
            l0xre_paged_token_sparse_fattn_kernel<HEAD_DIM, FMT, HOT_ENABLED, true>,
            32 * TOK_NWARPS,
            0);
    if (err != cudaSuccess || bpsm <= 0) {
        (void) cudaGetLastError();
        return spec_qtiled ? 2 : 4;
    }
    return bpsm;
}

template <int HEAD_DIM, l0xre_kv_format_t FMT>
int32_t query_tok_bpsm_hot(bool hot, bool spec_qtiled) {
    return hot ? query_tok_bpsm<HEAD_DIM, FMT, true>(spec_qtiled)
               : query_tok_bpsm<HEAD_DIM, FMT, false>(spec_qtiled);
}

template <int HEAD_DIM>
int32_t query_tok_bpsm_fmt(l0xre_kv_format_t fmt, bool hot, bool spec_qtiled) {
    switch (fmt) {
        case L0XRE_KV_FMT_BF16:         return query_tok_bpsm_hot<HEAD_DIM, L0XRE_KV_FMT_BF16>(hot, spec_qtiled);
        case L0XRE_KV_FMT_FP8_E4M3:     return query_tok_bpsm_hot<HEAD_DIM, L0XRE_KV_FMT_FP8_E4M3>(hot, spec_qtiled);
        case L0XRE_KV_FMT_Q4_0:         return query_tok_bpsm_hot<HEAD_DIM, L0XRE_KV_FMT_Q4_0>(hot, spec_qtiled);
        case L0XRE_KV_FMT_NVFP4:        return query_tok_bpsm_hot<HEAD_DIM, L0XRE_KV_FMT_NVFP4>(hot, spec_qtiled);
        case L0XRE_KV_FMT_NVFP4_SCALED: return query_tok_bpsm_hot<HEAD_DIM, L0XRE_KV_FMT_NVFP4_SCALED>(hot, spec_qtiled);
        default:                        return spec_qtiled ? 2 : 4;
    }
}

} // namespace

int32_t l0xre_query_token_attn_wave_capacity(const l0xre_layer_pool_t * pool, bool spec_qtiled) {
    if (!pool) {
        return spec_qtiled ? 128 : 256;
    }
    const int32_t sms = std::max<int32_t>(1, pool->sm_count);
    const bool hot = (pool->hot_blocks > 0);
    int32_t bpsm = spec_qtiled ? 2 : 4;
    switch (pool->cfg.head_dim) {
        case 64:  bpsm = query_tok_bpsm_fmt<64>(pool->cfg.kv_format, hot, spec_qtiled); break;
        case 128: bpsm = query_tok_bpsm_fmt<128>(pool->cfg.kv_format, hot, spec_qtiled); break;
        case 256: bpsm = query_tok_bpsm_fmt<256>(pool->cfg.kv_format, hot, spec_qtiled); break;
        default:  bpsm = spec_qtiled ? 2 : 4; break;
    }
    return sms * std::max<int32_t>(1, bpsm);
}
