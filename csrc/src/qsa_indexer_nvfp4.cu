// Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
// Clean-room NVFP4 (16-elem OCP E2M1 + unsigned E4M3 microblock scales, 72 B/row for D=128)
// write + Tensor Core m16n8k16 decode/prefill scoring kernels for Qwen4-style QSA indexers.

#include "l0xre_internal.cuh"

#include <climits>
#include <cmath>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int32_t kIdxRowBytes = 72; // 64B packed E2M1 + 8B E4M3 scales
constexpr int32_t kSmemQStride = 136; // 128 + 8 BF16 padding -> 0-way smem bank conflicts
constexpr int32_t kMaxQPerChunk = 8;  // up to 8 query tokens per chunk (64 rows @ H=8, 32 rows @ H=4)
constexpr int32_t kWarpsPerCta = 4;   // 128 threads/CTA -> 32 K-cols per inner step
constexpr int32_t kColsPerIter = kWarpsPerCta * 8;

// ---------------------------------------------------------------------------
// Kernel 1: BF16 [num_tokens, 1, 128] -> NVFP4 uint8 [num_blocks, page_size, 1, 72]
// One warp (32 lanes) encodes one compressed key token across 8 microblocks of 16 elems.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4)
l0xre_qsa_idx_nvfp4_write_kernel(
        const __nv_bfloat16 * __restrict__ keys_bf16,
        int64_t keys_stride_tok,
        const int64_t * __restrict__ slot_mapping,
        int32_t num_tokens,
        uint8_t * __restrict__ k_cache_u8,
        int32_t num_blocks,
        int32_t page_size,
        int64_t cache_block_stride,
        int64_t cache_slot_stride) {
    const int32_t warp_in_cta = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t tok = int32_t(blockIdx.x) * (blockDim.x >> 5) + warp_in_cta;
    if (tok >= num_tokens) {
        return;
    }

    const int64_t slot = slot_mapping[tok];
    if (slot < 0) {
        return;
    }
    const int64_t blk = slot / int64_t(page_size);
    const int64_t off = slot % int64_t(page_size);
    if (blk < 0 || blk >= int64_t(num_blocks)) {
        return;
    }

    const __nv_bfloat16 * src = keys_bf16 + int64_t(tok) * keys_stride_tok;
    uint8_t * dst = k_cache_u8 + blk * cache_block_stride + off * cache_slot_stride;

    // 32 lanes * 4 BF16 elements (2 pairs) = 128 elements.
    // Lanes [4*mb .. 4*mb + 3] own microblock `mb` (16 elements = 4 elems/lane).
    const int32_t mb = lane >> 2;          // 0..7
    const int32_t sub = lane & 3;          // 0..3 (pair offsets 0,1 within 4 elems)
    const int32_t elem_base = lane * 4;    // 0, 4, ..., 124

    // Coalesced 8-byte load of 4 contiguous BF16 values per lane.
    uint2 raw_bf16 = *reinterpret_cast<const uint2 *>(src + elem_base);
    const __nv_bfloat162 h0 = *reinterpret_cast<const __nv_bfloat162 *>(&raw_bf16.x);
    const __nv_bfloat162 h1 = *reinterpret_cast<const __nv_bfloat162 *>(&raw_bf16.y);
    const float2 f0 = __bfloat1622float2(h0);
    const float2 f1 = __bfloat1622float2(h1);

    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    // Reduce amax across the 4 lanes owning this 16-element microblock.
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 4));

    float sc_f = amax * (1.0f / 6.0f);
    if (sc_f > 448.0f) {
        sc_f = 448.0f;
    }
    const __nv_fp8_e4m3 sc_fp8(sc_f);
    const float sc_rounded = float(sc_fp8);
    const float inv_sc = (sc_rounded > 0.0f) ? (1.0f / sc_rounded) : 0.0f;

    const uint8_t b0 = l0xre_pack_e2m1x2(f0.x * inv_sc, f0.y * inv_sc);
    const uint8_t b1 = l0xre_pack_e2m1x2(f1.x * inv_sc, f1.y * inv_sc);
    const uint16_t pair16 = uint16_t(b0) | (uint16_t(b1) << 8);

    // Coalesced 2-byte stores across 32 lanes -> 64 contiguous bytes for qs[0..63].
    reinterpret_cast<uint16_t *>(dst)[lane] = pair16;

    // Store the 8 E4M3 microblock scales at dst[64..71] (one lane per microblock).
    if (sub == 0) {
        dst[64 + mb] = sc_fp8.__x;
    }
}

// ---------------------------------------------------------------------------
// Shared Tensor Core m16n8k16 NVFP4 scoring inner helper (NUM_HEADS = 4 or 8):
//   - Q_smem[64][kSmemQStride] holds up to 8 query tokens * NUM_HEADS (bf16).
//   - Scores `q_count` query tokens (1..8) against 8 consecutive compressed K columns
//     starting at `col_base` (which may straddle a page boundary; handled per row `g`).
//   - Writes sum_{h=0..NUM_HEADS-1} ReLU(q_h . k_deq) into `logits_out[qi * logits_stride_row + col]`
//     for each `col < vis[qi] && col < num_columns`.
// ---------------------------------------------------------------------------
template <int32_t NUM_HEADS, int32_t MAX_M_TILES>
__device__ __forceinline__ void l0xre_score_8cols_nvfp4_mma(
        const __nv_bfloat16 (* __restrict__ q_smem)[kSmemQStride],
        const uint8_t * __restrict__ k_cache_u8,
        int64_t cache_block_stride,
        int64_t cache_slot_stride,
        const int32_t * __restrict__ page_table_req,
        int32_t page_size,
        int32_t page_table_width,
        int32_t col_base,
        int32_t max_vis,
        int32_t num_columns,
        int32_t q_count,
        const int32_t vis_q[kMaxQPerChunk],
        float * __restrict__ logits_base,
        int64_t logits_stride_row,
        int32_t lane) {
    static_assert(NUM_HEADS == 4 || NUM_HEADS == 8, "NUM_HEADS must be 4 or 8");
    const int32_t g = lane >> 2; // 0..7 (K-row index for B, row mod 8 for A/D)
    const int32_t t = lane & 3;  // 0..3 (pair-group inside K=16, and 2-col group for D)

    const int32_t col_g = col_base + g;
    uint2 u_lo = make_uint2(0u, 0u);
    uint2 u_hi = make_uint2(0u, 0u);
    uint2 u_sc = make_uint2(0u, 0u);

    if (col_g < max_vis && col_g < num_columns) {
        const int32_t logical_page = col_g / page_size;
        const int32_t page_off = col_g % page_size;
        if (logical_page < page_table_width) {
            const int32_t phys_page = __ldg(page_table_req + logical_page);
            if (phys_page >= 0) {
                const uint8_t * row_ptr =
                    k_cache_u8 + int64_t(phys_page) * cache_block_stride + int64_t(page_off) * cache_slot_stride;
                const uint2 * row_u2 = reinterpret_cast<const uint2 *>(row_ptr);
                // Coalesced 8-byte loads: t=0..3 load microblocks 0..3 and 4..7; t=0 loads all 8 scales.
                u_lo = __ldg(row_u2 + t);
                u_hi = __ldg(row_u2 + 4 + t);
                if (t == 0) {
                    u_sc = __ldg(row_u2 + 8);
                }
            }
        }
    }

    // Broadcast the 8 E4M3 scales of row `g` from t=0 to all 4 lanes in sub-group (width=4).
    const uint32_t sc_w0 = __shfl_sync(0xffffffffu, u_sc.x, 0, 4);
    const uint32_t sc_w1 = __shfl_sync(0xffffffffu, u_sc.y, 0, 4);

    // Accumulators for up to MAX_M_TILES m16n8 tiles.
    float d0[MAX_M_TILES];
    float d1[MAX_M_TILES];
    float d2[MAX_M_TILES];
    float d3[MAX_M_TILES];
#pragma unroll
    for (int32_t m = 0; m < MAX_M_TILES; ++m) {
        d0[m] = 0.0f;
        d1[m] = 0.0f;
        d2[m] = 0.0f;
        d3[m] = 0.0f;
    }

    constexpr int32_t kQPerTile = 16 / NUM_HEADS; // 4 for H=4, 2 for H=8
    const int32_t m_tiles_active = (q_count + kQPerTile - 1) / kQPerTile;

    // 8 k-steps of 16 elements = 128 head_dim; each k-step is exactly 1 NVFP4 microblock!
#pragma unroll
    for (int32_t k_step = 0; k_step < 8; ++k_step) {
        const int32_t src_t = k_step & 3;
        const uint32_t mb_lo = __shfl_sync(0xffffffffu, (k_step < 4) ? u_lo.x : u_hi.x, src_t, 4);
        const uint32_t mb_hi = __shfl_sync(0xffffffffu, (k_step < 4) ? u_lo.y : u_hi.y, src_t, 4);

        const uint32_t sc_word = (k_step < 4) ? sc_w0 : sc_w1;
        const uint8_t sc_byte = uint8_t((sc_word >> ((k_step & 3) * 8)) & 0xFFu);
        const float sc = l0xre_ue4m3_to_f32(sc_byte);

        // Lane t extracts byte t of mb_lo (elems 2*t, 2*t+1) and mb_hi (elems 2*t+8, 2*t+9).
        const uint8_t p0 = uint8_t((mb_lo >> (t * 8)) & 0xFFu);
        const uint8_t p1 = uint8_t((mb_hi >> (t * 8)) & 0xFFu);
        const float2 f0 = l0xre_unpack_e2m1x2(p0);
        const float2 f1 = l0xre_unpack_e2m1x2(p1);
        const uint32_t b0 = l0xre_pack_bf162(f0.x * sc, f0.y * sc);
        const uint32_t b1 = l0xre_pack_bf162(f1.x * sc, f1.y * sc);

        const int32_t k_off = k_step * 16;
#pragma unroll
        for (int32_t m = 0; m < MAX_M_TILES; ++m) {
            if (m < m_tiles_active) {
                const int32_t row0 = m * 16 + g;
                const int32_t row1 = row0 + 8;
                const uint32_t a0 = l0xre_load_bf16x2_u32(&q_smem[row0][k_off + 2 * t]);
                const uint32_t a1 = l0xre_load_bf16x2_u32(&q_smem[row1][k_off + 2 * t]);
                const uint32_t a2 = l0xre_load_bf16x2_u32(&q_smem[row0][k_off + 8 + 2 * t]);
                const uint32_t a3 = l0xre_load_bf16x2_u32(&q_smem[row1][k_off + 8 + 2 * t]);
                l0xre_mma_m16n8k16_bf16_acc(d0[m], d1[m], d2[m], d3[m], a0, a1, a2, a3, b0, b1);
            }
        }
    }

    // ReLU + sum across NUM_HEADS heads keeping t fixed!
    // H=8: xor 4, 8, 16 reduces across all g=0..7 (16 rows = 2 queries).
    // H=4: xor 4, 8 reduces independently within g=0..3 and g=4..7 (16 rows = 4 queries).
    const int32_t c0 = col_base + 2 * t;
    const int32_t c1 = c0 + 1;
#pragma unroll
    for (int32_t m = 0; m < MAX_M_TILES; ++m) {
        if (m < m_tiles_active) {
            float s0 = fmaxf(d0[m], 0.0f);
            float s1 = fmaxf(d1[m], 0.0f);
            float s2 = fmaxf(d2[m], 0.0f);
            float s3 = fmaxf(d3[m], 0.0f);

            s0 += __shfl_xor_sync(0xffffffffu, s0, 4);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
            s2 += __shfl_xor_sync(0xffffffffu, s2, 4);
            s3 += __shfl_xor_sync(0xffffffffu, s3, 4);

            s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
            s2 += __shfl_xor_sync(0xffffffffu, s2, 8);
            s3 += __shfl_xor_sync(0xffffffffu, s3, 8);

            if constexpr (NUM_HEADS == 8) {
                s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
                s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
                s2 += __shfl_xor_sync(0xffffffffu, s2, 16);
                s3 += __shfl_xor_sync(0xffffffffu, s3, 16);

                const int32_t q0 = m * 2;
                const int32_t q1 = q0 + 1;
                if (g == 0) {
                    const int32_t v0 = vis_q[q0];
                    float * row_out = logits_base + int64_t(q0) * logits_stride_row;
                    if (c0 < v0 && c0 < num_columns) row_out[c0] = s0;
                    if (c1 < v0 && c1 < num_columns) row_out[c1] = s1;
                } else if (g == 1 && q1 < q_count) {
                    const int32_t v1 = vis_q[q1];
                    float * row_out = logits_base + int64_t(q1) * logits_stride_row;
                    if (c0 < v1 && c0 < num_columns) row_out[c0] = s2;
                    if (c1 < v1 && c1 < num_columns) row_out[c1] = s3;
                }
            } else {
                // H=4: g in 0..3 -> q_a = 4*m + 0 (d0/d1), q_c = 4*m + 2 (d2/d3)
                //      g in 4..7 -> q_b = 4*m + 1 (d0/d1), q_d = 4*m + 3 (d2/d3)
                const int32_t q_base = m * 4;
                if (g == 0 && (q_base + 0) < q_count) {
                    const int32_t v = vis_q[q_base + 0];
                    float * row_out = logits_base + int64_t(q_base + 0) * logits_stride_row;
                    if (c0 < v && c0 < num_columns) row_out[c0] = s0;
                    if (c1 < v && c1 < num_columns) row_out[c1] = s1;
                } else if (g == 4 && (q_base + 1) < q_count) {
                    const int32_t v = vis_q[q_base + 1];
                    float * row_out = logits_base + int64_t(q_base + 1) * logits_stride_row;
                    if (c0 < v && c0 < num_columns) row_out[c0] = s0;
                    if (c1 < v && c1 < num_columns) row_out[c1] = s1;
                } else if (g == 1 && (q_base + 2) < q_count) {
                    const int32_t v = vis_q[q_base + 2];
                    float * row_out = logits_base + int64_t(q_base + 2) * logits_stride_row;
                    if (c0 < v && c0 < num_columns) row_out[c0] = s2;
                    if (c1 < v && c1 < num_columns) row_out[c1] = s3;
                } else if (g == 5 && (q_base + 3) < q_count) {
                    const int32_t v = vis_q[q_base + 3];
                    float * row_out = logits_base + int64_t(q_base + 3) * logits_stride_row;
                    if (c0 < v && c0 < num_columns) row_out[c0] = s2;
                    if (c1 < v && c1 < num_columns) row_out[c1] = s3;
                }
            }
        }
    }
}

// Helper: cooperatively load `q_count * NUM_HEADS` Q rows (each 128 BF16) into `q_smem`.
template <int32_t NUM_HEADS>
__device__ __forceinline__ void l0xre_load_q_chunk_to_smem(
        __nv_bfloat16 (* __restrict__ q_smem)[kSmemQStride],
        const __nv_bfloat16 * __restrict__ q_bf16,
        int64_t q_row_base,
        int32_t q_count,
        int64_t q_stride_tok,
        int64_t q_stride_h) {
    const int32_t tid = threadIdx.x; // 0..127 (kWarpsPerCta * 32)
    constexpr int32_t kQPerTile = 16 / NUM_HEADS;
    const int32_t total_rows = ((q_count + kQPerTile - 1) / kQPerTile) * 16;
    // Each thread loads 8 BF16 (16 bytes = uint4) per row -> 16 threads per 128-dim row -> 8 rows/iter.
    const int32_t row_in_iter = tid >> 4;   // 0..7
    const int32_t vec_in_row = tid & 15;    // 0..15 (elem offset = vec_in_row * 8)
    for (int32_t r = row_in_iter; r < total_rows; r += 8) {
        const int32_t qi = r / NUM_HEADS;
        const int32_t h = r % NUM_HEADS;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (qi < q_count) {
            const __nv_bfloat16 * src =
                q_bf16 + (q_row_base + int64_t(qi)) * q_stride_tok + int64_t(h) * q_stride_h + vec_in_row * 8;
            v = *reinterpret_cast<const uint4 *>(src);
        }
        *reinterpret_cast<uint4 *>(&q_smem[r][vec_in_row * 8]) = v;
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Decode paged NVFP4 scoring
// Grid: (col_tiles, num_reqs, num_q_chunks)
// ---------------------------------------------------------------------------
template <int32_t NUM_HEADS, int32_t MAX_M_TILES>
__global__ void __launch_bounds__(128, 4)
l0xre_qsa_idx_nvfp4_score_decode_kernel(
        const __nv_bfloat16 * __restrict__ q_bf16,
        int64_t q_stride_tok,
        int64_t q_stride_h,
        const uint8_t * __restrict__ k_cache_u8,
        int64_t cache_block_stride,
        int64_t cache_slot_stride,
        const int32_t * __restrict__ page_table,
        int64_t pt_stride_req,
        const int32_t * __restrict__ visible_blocks,
        float * __restrict__ logits,
        int64_t logits_stride_row,
        int32_t num_reqs,
        int32_t decode_query_len,
        int32_t page_size,
        int32_t page_table_width,
        int32_t num_columns,
        int32_t iters_per_cta) {
    const int32_t req = int32_t(blockIdx.y);
    if (req >= num_reqs) {
        return;
    }
    const int32_t q_off_in_req = int32_t(blockIdx.z) * kMaxQPerChunk;
    const int32_t q_count = min(kMaxQPerChunk, decode_query_len - q_off_in_req);
    if (q_count <= 0) {
        return;
    }

    const int64_t q_row_base = int64_t(req) * int64_t(decode_query_len) + int64_t(q_off_in_req);
    int32_t vis_q[kMaxQPerChunk];
    int32_t max_vis = 0;
#pragma unroll
    for (int32_t i = 0; i < kMaxQPerChunk; ++i) {
        int32_t v = (i < q_count) ? __ldg(visible_blocks + q_row_base + i) : 0;
        if (v < 0) {
            v = 0;
        }
        vis_q[i] = v;
        if (v > max_vis) {
            max_vis = v;
        }
    }

    const int32_t cta_col_start = int32_t(blockIdx.x) * (iters_per_cta * kColsPerIter);
    if (cta_col_start >= max_vis || cta_col_start >= num_columns) {
        return;
    }

    __shared__ __align__(16) __nv_bfloat16 q_smem[kMaxQPerChunk * NUM_HEADS][kSmemQStride];
    l0xre_load_q_chunk_to_smem<NUM_HEADS>(q_smem, q_bf16, q_row_base, q_count, q_stride_tok, q_stride_h);
    __syncthreads();

    const int32_t warp_id = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t * pt_req = page_table + int64_t(req) * pt_stride_req;
    float * logits_base = logits + q_row_base * logits_stride_row;

    for (int32_t it = 0; it < iters_per_cta; ++it) {
        const int32_t col_base = cta_col_start + it * kColsPerIter + warp_id * 8;
        if (col_base >= max_vis || col_base >= num_columns) {
            break;
        }
        l0xre_score_8cols_nvfp4_mma<NUM_HEADS, MAX_M_TILES>(
            q_smem,
            k_cache_u8,
            cache_block_stride,
            cache_slot_stride,
            pt_req,
            page_size,
            page_table_width,
            col_base,
            max_vis,
            num_columns,
            q_count,
            vis_q,
            logits_base,
            logits_stride_row,
            lane);
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Prefill chunked paged NVFP4 scoring
// Grid: (col_tiles, q_tiles_per_req, num_reqs)
// ---------------------------------------------------------------------------
template <int32_t NUM_HEADS>
__global__ void __launch_bounds__(128, 4)
l0xre_qsa_idx_nvfp4_score_prefill_kernel(
        const __nv_bfloat16 * __restrict__ q_bf16,
        int64_t q_stride_tok,
        int64_t q_stride_h,
        const uint8_t * __restrict__ k_cache_u8,
        int64_t cache_block_stride,
        int64_t cache_slot_stride,
        const int32_t * __restrict__ page_table,
        int64_t pt_stride_req,
        const int32_t * __restrict__ query_start_loc,
        const int32_t * __restrict__ visible_blocks,
        float * __restrict__ logits,
        int64_t logits_stride_row,
        int32_t num_reqs,
        int32_t query_offset,
        int32_t num_queries_chunk,
        int32_t page_size,
        int32_t page_table_width,
        int32_t logits_width,
        int32_t iters_per_cta) {
    const int32_t req = int32_t(blockIdx.z);
    if (req >= num_reqs) {
        return;
    }

    const int32_t query_base = __ldg(query_start_loc);
    const int32_t chunk_end = query_offset + num_queries_chunk;
    const int32_t req_start = max(__ldg(query_start_loc + req) - query_base, query_offset);
    const int32_t req_end = min(__ldg(query_start_loc + req + 1) - query_base, chunk_end);
    if (req_start >= req_end) {
        return;
    }

    const int32_t q_global_base = req_start + int32_t(blockIdx.y) * kMaxQPerChunk;
    if (q_global_base >= req_end) {
        return;
    }
    const int32_t q_count = min(kMaxQPerChunk, req_end - q_global_base);

    const int32_t num_columns = min(logits_width, page_table_width * page_size);
    int32_t vis_q[kMaxQPerChunk];
    int32_t max_vis = 0;
#pragma unroll
    for (int32_t i = 0; i < kMaxQPerChunk; ++i) {
        int32_t v = (i < q_count) ? __ldg(visible_blocks + q_global_base + i) : 0;
        if (v < 0) {
            v = 0;
        }
        vis_q[i] = v;
        if (v > max_vis) {
            max_vis = v;
        }
    }

    const int32_t cta_col_start = int32_t(blockIdx.x) * (iters_per_cta * kColsPerIter);
    if (cta_col_start >= max_vis || cta_col_start >= num_columns) {
        return;
    }

    __shared__ __align__(16) __nv_bfloat16 q_smem[kMaxQPerChunk * NUM_HEADS][kSmemQStride];
    l0xre_load_q_chunk_to_smem<NUM_HEADS>(q_smem, q_bf16, int64_t(q_global_base), q_count, q_stride_tok, q_stride_h);
    __syncthreads();

    const int32_t warp_id = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t * pt_req = page_table + int64_t(req) * pt_stride_req;
    float * logits_base = logits + int64_t(q_global_base - query_offset) * logits_stride_row;

    constexpr int32_t kMaxTiles = (kMaxQPerChunk * NUM_HEADS) / 16; // 2 for H=4, 4 for H=8
    for (int32_t it = 0; it < iters_per_cta; ++it) {
        const int32_t col_base = cta_col_start + it * kColsPerIter + warp_id * 8;
        if (col_base >= max_vis || col_base >= num_columns) {
            break;
        }
        l0xre_score_8cols_nvfp4_mma<NUM_HEADS, kMaxTiles>(
            q_smem,
            k_cache_u8,
            cache_block_stride,
            cache_slot_stride,
            pt_req,
            page_size,
            page_table_width,
            col_base,
            max_vis,
            num_columns,
            q_count,
            vis_q,
            logits_base,
            logits_stride_row,
            lane);
    }
}

} // namespace

extern "C" {

l0xre_status_t l0xre_qsa_idx_nvfp4_write_bf16(
        const void * d_keys_bf16,
        int64_t keys_stride_tok,
        const int64_t * d_slot_mapping,
        int32_t num_tokens,
        void * d_k_cache_u8,
        int32_t num_blocks,
        int32_t page_size,
        int64_t cache_block_stride,
        int64_t cache_slot_stride,
        cudaStream_t stream) {
    if (num_tokens <= 0) {
        return L0XRE_OK;
    }
    if (!d_keys_bf16 || !d_slot_mapping || !d_k_cache_u8 || num_blocks <= 0 || page_size <= 0) {
        return L0XRE_ERR_INVALID_ARG;
    }
    if ((cache_block_stride & 7) != 0 || (cache_slot_stride & 7) != 0 || cache_slot_stride < kIdxRowBytes) {
        return L0XRE_ERR_INVALID_ARG;
    }

    constexpr int32_t kThreads = 256; // 8 warps/CTA = 8 tokens/CTA
    constexpr int32_t kWarps = kThreads / 32;
    const dim3 grid((num_tokens + kWarps - 1) / kWarps, 1, 1);
    l0xre_qsa_idx_nvfp4_write_kernel<<<grid, kThreads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(d_keys_bf16),
        keys_stride_tok,
        d_slot_mapping,
        num_tokens,
        reinterpret_cast<uint8_t *>(d_k_cache_u8),
        num_blocks,
        page_size,
        cache_block_stride,
        cache_slot_stride);
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? L0XRE_OK : L0XRE_ERR_CUDA;
}

l0xre_status_t l0xre_qsa_idx_nvfp4_score_decode_bf16(
        const void * d_q_bf16,
        int64_t q_stride_tok,
        int64_t q_stride_h,
        int32_t num_heads,
        const void * d_k_cache_u8,
        int64_t cache_block_stride,
        int64_t cache_slot_stride,
        const int32_t * d_page_table,
        int64_t pt_stride_req,
        const int32_t * d_visible_blocks,
        float * d_logits,
        int64_t logits_stride_row,
        int32_t num_reqs,
        int32_t decode_query_len,
        int32_t page_size,
        int32_t page_table_width,
        cudaStream_t stream) {
    if (num_reqs <= 0 || decode_query_len <= 0 || page_size <= 0 || page_table_width <= 0) {
        return L0XRE_OK;
    }
    if (!d_q_bf16 || !d_k_cache_u8 || !d_page_table || !d_visible_blocks || !d_logits) {
        return L0XRE_ERR_INVALID_ARG;
    }
    if (num_heads != 4 && num_heads != 8) {
        return L0XRE_ERR_UNSUPPORTED;
    }
    if ((cache_block_stride & 7) != 0 || (cache_slot_stride & 7) != 0 || cache_slot_stride < kIdxRowBytes) {
        return L0XRE_ERR_INVALID_ARG;
    }

    const int32_t num_columns = page_table_width * page_size;
    // Scale cols/CTA with batch size & column span to amortize Q_smem loads and keep
    // empty-CTA launch overhead minimal under large max_model_len graphs (e.g. 262K cols).
    int32_t iters_per_cta = 2; // 64 cols/CTA (best SM fill for B=1..2 short ctx)
    if (num_reqs >= 8) {
        iters_per_cta = (num_columns >= 32768) ? 8 : 4; // 256 or 128 cols/CTA
    } else if (num_reqs >= 3 || num_columns > 131072) {
        iters_per_cta = 4; // 128 cols/CTA
    }
    const int32_t cols_per_cta = iters_per_cta * kColsPerIter;
    const int32_t grid_x = (num_columns + cols_per_cta - 1) / cols_per_cta;
    const int32_t grid_z = (decode_query_len + kMaxQPerChunk - 1) / kMaxQPerChunk;
    const dim3 grid(grid_x, num_reqs, grid_z);
    const dim3 block(kWarpsPerCta * 32, 1, 1);

    const auto * q_ptr = reinterpret_cast<const __nv_bfloat16 *>(d_q_bf16);
    const auto * k_ptr = reinterpret_cast<const uint8_t *>(d_k_cache_u8);

    if (num_heads == 4) {
        if (decode_query_len <= 4) {
            l0xre_qsa_idx_nvfp4_score_decode_kernel<4, 1><<<grid, block, 0, stream>>>(
                q_ptr, q_stride_tok, q_stride_h, k_ptr, cache_block_stride, cache_slot_stride,
                d_page_table, pt_stride_req, d_visible_blocks, d_logits, logits_stride_row,
                num_reqs, decode_query_len, page_size, page_table_width, num_columns, iters_per_cta);
        } else {
            l0xre_qsa_idx_nvfp4_score_decode_kernel<4, 2><<<grid, block, 0, stream>>>(
                q_ptr, q_stride_tok, q_stride_h, k_ptr, cache_block_stride, cache_slot_stride,
                d_page_table, pt_stride_req, d_visible_blocks, d_logits, logits_stride_row,
                num_reqs, decode_query_len, page_size, page_table_width, num_columns, iters_per_cta);
        }
    } else {
        if (decode_query_len <= 2) {
            l0xre_qsa_idx_nvfp4_score_decode_kernel<8, 1><<<grid, block, 0, stream>>>(
                q_ptr, q_stride_tok, q_stride_h, k_ptr, cache_block_stride, cache_slot_stride,
                d_page_table, pt_stride_req, d_visible_blocks, d_logits, logits_stride_row,
                num_reqs, decode_query_len, page_size, page_table_width, num_columns, iters_per_cta);
        } else if (decode_query_len <= 4) {
            l0xre_qsa_idx_nvfp4_score_decode_kernel<8, 2><<<grid, block, 0, stream>>>(
                q_ptr, q_stride_tok, q_stride_h, k_ptr, cache_block_stride, cache_slot_stride,
                d_page_table, pt_stride_req, d_visible_blocks, d_logits, logits_stride_row,
                num_reqs, decode_query_len, page_size, page_table_width, num_columns, iters_per_cta);
        } else if (decode_query_len <= 6) {
            l0xre_qsa_idx_nvfp4_score_decode_kernel<8, 3><<<grid, block, 0, stream>>>(
                q_ptr, q_stride_tok, q_stride_h, k_ptr, cache_block_stride, cache_slot_stride,
                d_page_table, pt_stride_req, d_visible_blocks, d_logits, logits_stride_row,
                num_reqs, decode_query_len, page_size, page_table_width, num_columns, iters_per_cta);
        } else {
            l0xre_qsa_idx_nvfp4_score_decode_kernel<8, 4><<<grid, block, 0, stream>>>(
                q_ptr, q_stride_tok, q_stride_h, k_ptr, cache_block_stride, cache_slot_stride,
                d_page_table, pt_stride_req, d_visible_blocks, d_logits, logits_stride_row,
                num_reqs, decode_query_len, page_size, page_table_width, num_columns, iters_per_cta);
        }
    }

    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? L0XRE_OK : L0XRE_ERR_CUDA;
}

l0xre_status_t l0xre_qsa_idx_nvfp4_score_prefill_bf16(
        const void * d_q_bf16,
        int64_t q_stride_tok,
        int64_t q_stride_h,
        int32_t num_heads,
        const void * d_k_cache_u8,
        int64_t cache_block_stride,
        int64_t cache_slot_stride,
        const int32_t * d_page_table,
        int64_t pt_stride_req,
        const int32_t * d_query_start_loc,
        const int32_t * d_visible_blocks,
        float * d_logits,
        int64_t logits_stride_row,
        int32_t num_reqs,
        int32_t query_offset,
        int32_t num_queries_chunk,
        int32_t max_query_len,
        int32_t page_size,
        int32_t page_table_width,
        int32_t logits_width,
        cudaStream_t stream) {
    if (num_reqs <= 0 || num_queries_chunk <= 0 || max_query_len <= 0 || page_size <= 0 ||
        page_table_width <= 0 || logits_width <= 0) {
        return L0XRE_OK;
    }
    if (!d_q_bf16 || !d_k_cache_u8 || !d_page_table || !d_query_start_loc || !d_visible_blocks || !d_logits) {
        return L0XRE_ERR_INVALID_ARG;
    }
    if (num_heads != 4 && num_heads != 8) {
        return L0XRE_ERR_UNSUPPORTED;
    }
    if ((cache_block_stride & 7) != 0 || (cache_slot_stride & 7) != 0 || cache_slot_stride < kIdxRowBytes) {
        return L0XRE_ERR_INVALID_ARG;
    }

    const int32_t num_columns = (logits_width < page_table_width * page_size)
        ? logits_width
        : (page_table_width * page_size);
    const int32_t iters_per_cta = 4; // 128 K-cols/CTA for high prefill arithmetic reuse
    const int32_t cols_per_cta = iters_per_cta * kColsPerIter;
    const int32_t grid_x = (num_columns + cols_per_cta - 1) / cols_per_cta;
    const int32_t max_q_in_chunk = (max_query_len < num_queries_chunk) ? max_query_len : num_queries_chunk;
    const int32_t grid_y = (max_q_in_chunk + kMaxQPerChunk - 1) / kMaxQPerChunk;
    const dim3 grid(grid_x, grid_y, num_reqs);
    const dim3 block(kWarpsPerCta * 32, 1, 1);

    const auto * q_ptr = reinterpret_cast<const __nv_bfloat16 *>(d_q_bf16);
    const auto * k_ptr = reinterpret_cast<const uint8_t *>(d_k_cache_u8);
    if (num_heads == 4) {
        l0xre_qsa_idx_nvfp4_score_prefill_kernel<4><<<grid, block, 0, stream>>>(
            q_ptr, q_stride_tok, q_stride_h, k_ptr, cache_block_stride, cache_slot_stride,
            d_page_table, pt_stride_req, d_query_start_loc, d_visible_blocks,
            d_logits, logits_stride_row, num_reqs, query_offset, num_queries_chunk,
            page_size, page_table_width, logits_width, iters_per_cta);
    } else {
        l0xre_qsa_idx_nvfp4_score_prefill_kernel<8><<<grid, block, 0, stream>>>(
            q_ptr, q_stride_tok, q_stride_h, k_ptr, cache_block_stride, cache_slot_stride,
            d_page_table, pt_stride_req, d_query_start_loc, d_visible_blocks,
            d_logits, logits_stride_row, num_reqs, query_offset, num_queries_chunk,
            page_size, page_table_width, logits_width, iters_per_cta);
    }
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? L0XRE_OK : L0XRE_ERR_CUDA;
}

} // extern "C"

// ===========================================================================
// MappedAttention (arXiv:2612.30315) Virtual-Page Builder & Two-Stage Scorer
// ===========================================================================

namespace {

constexpr int32_t kMappedMaxWindowCols = 64;

__device__ __forceinline__ void l0xre_dequant_nvfp4_row_warp(
        const uint8_t * __restrict__ row_ptr,
        int32_t lane,
        float out4[4]) {
    // 32 lanes * 4 elems = 128 elems; lane owns microblock mb = lane >> 2, sub = lane & 3.
    const int32_t mb = lane >> 2;
    const uint16_t pair16 = __ldg(reinterpret_cast<const uint16_t *>(row_ptr) + lane);
    const uint8_t sc_byte = __ldg(row_ptr + 64 + mb);
    const float sc = l0xre_ue4m3_to_f32(sc_byte);
    const float2 f0 = l0xre_unpack_e2m1x2(uint8_t(pair16 & 0xFFu));
    const float2 f1 = l0xre_unpack_e2m1x2(uint8_t(pair16 >> 8));
    out4[0] = f0.x * sc;
    out4[1] = f0.y * sc;
    out4[2] = f1.x * sc;
    out4[3] = f1.y * sc;
}

__device__ __forceinline__ void l0xre_encode_nvfp4_row_warp(
        const float in4[4],
        int32_t lane,
        uint8_t * __restrict__ dst) {
    const int32_t mb = lane >> 2;
    const int32_t sub = lane & 3;
    float amax = fmaxf(fmaxf(fabsf(in4[0]), fabsf(in4[1])), fmaxf(fabsf(in4[2]), fabsf(in4[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 4));

    float sc_f = amax * (1.0f / 6.0f);
    if (sc_f > 448.0f) {
        sc_f = 448.0f;
    }
    const __nv_fp8_e4m3 sc_fp8(sc_f);
    const float sc_rounded = float(sc_fp8);
    const float inv_sc = (sc_rounded > 0.0f) ? (1.0f / sc_rounded) : 0.0f;

    const uint8_t b0 = l0xre_pack_e2m1x2(in4[0] * inv_sc, in4[1] * inv_sc);
    const uint8_t b1 = l0xre_pack_e2m1x2(in4[2] * inv_sc, in4[3] * inv_sc);
    const uint16_t pair16 = uint16_t(b0) | (uint16_t(b1) << 8);
    reinterpret_cast<uint16_t *>(dst)[lane] = pair16;
    if (sub == 0) {
        dst[64 + mb] = sc_fp8.__x;
    }
}

// Kernel M1: Build causal virtual pages within each local span window of W = window_vpages * vp_size <= 64 cols.
// Reads prior per-request vp_meta read-only so heterogeneous batches, reused slots, and window_vpages
// changes automatically rewind each request's start window to its earliest missing window.
// Metadata publication runs in the follow-up kernel M1b on the same stream (zero race).
// Grid: (max(1, max_fit_windows), num_reqs), Block: 128 threads (4 warps).
__global__ void l0xre_qsa_idx_nvfp4_build_vpages_kernel(
        const uint8_t * __restrict__ k_cache_u8,
        int32_t num_blocks,
        int64_t cache_block_stride,
        int64_t cache_slot_stride,
        const int32_t * __restrict__ page_table,
        int64_t pt_stride_req,
        const int32_t * __restrict__ num_cols_per_req,
        uint8_t * __restrict__ vp_k_cache_u8,
        int32_t * __restrict__ vp_members,
        const int32_t * __restrict__ prev_vp_meta,
        int32_t num_reqs,
        int32_t page_size,
        int32_t page_table_width,
        int32_t max_vpages,
        int32_t vp_size,
        int32_t window_vpages,
        int32_t first_window,
        float   adj_bonus) {
    const int32_t req = int32_t(blockIdx.y);
    const int32_t win_idx = int32_t(blockIdx.x);
    if (req >= num_reqs) {
        return;
    }

    const int32_t total_cap_cols = page_table_width * page_size;
    int32_t n_cols = num_cols_per_req[req];
    if (n_cols < 0) n_cols = 0;
    if (n_cols > total_cap_cols) n_cols = total_cap_cols;

    const int32_t window_cols = window_vpages * vp_size;
    const int32_t full_windows = n_cols / window_cols;
    // Round capacity down to a whole number of complete causal windows so no unbuilt virtual page
    // can ever be published in vp_meta (fixes partial-window capacity hazard).
    const int32_t max_fit_windows = max_vpages / window_vpages;
    const int32_t built_windows = min(full_windows, max_fit_windows);

    // Per-request incremental start window: never skip missing windows for lagging/reused requests
    int32_t req_start_win = 0;
    if (first_window > 0) {
        const int32_t prev_vp = __ldg(prev_vp_meta + int64_t(req) * 2 + 0);
        const int32_t prev_wv = __ldg(prev_vp_meta + int64_t(req) * 2 + 1);
        if (prev_wv == window_vpages && prev_vp > 0) {
            const int32_t prev_built_wins = min(max_fit_windows, prev_vp / window_vpages);
            req_start_win = min(first_window, prev_built_wins);
        }
    }

    if (win_idx < req_start_win || win_idx >= built_windows) {
        return;
    }
    const int32_t vp_base = win_idx * window_vpages;

    const int32_t col_start = win_idx * window_cols;
    const int32_t * pt_req = page_table + int64_t(req) * pt_stride_req;
    const int32_t warp_id = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;

    __shared__ __half s_k_raw[kMappedMaxWindowCols][128];
    __shared__ float  s_inv_norm[kMappedMaxWindowCols];
    __shared__ float  s_cent_raw[128];
    __shared__ float  s_cent_dir[128];
    __shared__ float  s_sim[kMappedMaxWindowCols];
    __shared__ uint64_t s_assigned_mask;
    __shared__ int32_t  s_chosen;

    // Cooperatively dequantize all `window_cols` NVFP4 keys in this causal span window
    for (int32_t j = warp_id; j < window_cols; j += 4) {
        const int32_t col = col_start + j;
        const int32_t lp = col / page_size;
        const int32_t off = col % page_size;
        float v4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (lp < page_table_width) {
            const int32_t pb = __ldg(pt_req + lp);
            if (pb >= 0 && pb < num_blocks) {
                const uint8_t * row_ptr =
                    k_cache_u8 + int64_t(pb) * cache_block_stride + int64_t(off) * cache_slot_stride;
                l0xre_dequant_nvfp4_row_warp(row_ptr, lane, v4);
            }
        }
        float n2 = fmaf(v4[0], v4[0], fmaf(v4[1], v4[1], fmaf(v4[2], v4[2], v4[3] * v4[3])));
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            n2 += __shfl_xor_sync(0xffffffffu, n2, mask);
        }
        const int32_t e0 = lane * 4;
        s_k_raw[j][e0 + 0] = __float2half(v4[0]);
        s_k_raw[j][e0 + 1] = __float2half(v4[1]);
        s_k_raw[j][e0 + 2] = __float2half(v4[2]);
        s_k_raw[j][e0 + 3] = __float2half(v4[3]);
        if (lane == 0) {
            s_inv_norm[j] = (n2 > 1e-12f) ? rsqrtf(n2) : 0.0f;
        }
    }
    if (threadIdx.x == 0) {
        s_assigned_mask = 0ULL;
    }
    __syncthreads();

    uint8_t * vp_k_req = vp_k_cache_u8 + int64_t(req) * int64_t(max_vpages) * kIdxRowBytes;
    int32_t * vp_m_req = vp_members + int64_t(req) * int64_t(max_vpages) * int64_t(vp_size);
    const float inv_vp_size_f = 1.0f / float(vp_size);

    for (int32_t local_vp = 0; local_vp < window_vpages; ++local_vp) {
        const int32_t vp_global = vp_base + local_vp;
        int32_t * my_members = vp_m_req + int64_t(vp_global) * int64_t(vp_size);

        // Pick first unassigned column in window as seed
        if (threadIdx.x == 0) {
            const uint64_t free_mask = (~s_assigned_mask) & ((window_cols == 64) ? ~0ULL : ((1ULL << window_cols) - 1ULL));
            const int32_t seed = __ffsll(static_cast<long long>(free_mask)) - 1;
            s_chosen = seed;
            s_assigned_mask |= (1ULL << seed);
            my_members[0] = col_start + seed;
        }
        __syncthreads();

        const int32_t seed = s_chosen;
        // Initialize centroid from seed
        {
            const float v = __half2float(s_k_raw[seed][threadIdx.x]);
            s_cent_raw[threadIdx.x] = v;
            s_cent_dir[threadIdx.x] = v * s_inv_norm[seed];
        }
        __syncthreads();

        // Greedily gather remaining (vp_size - 1) most similar unassigned columns
        for (int32_t m = 1; m < vp_size; ++m) {
            const uint64_t amask = s_assigned_mask;
            for (int32_t j = warp_id; j < window_cols; j += 4) {
                if ((amask & (1ULL << j)) != 0ULL) {
                    if (lane == 0) {
                        s_sim[j] = -1e30f;
                    }
                    continue;
                }
                const int32_t e0 = lane * 4;
                float dot = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    dot = fmaf(s_cent_dir[e0 + k], __half2float(s_k_raw[j][e0 + k]), dot);
                }
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, mask);
                }
                if (lane == 0) {
                    const float cos_sim = dot * s_inv_norm[j];
                    const float dist = fabsf(float(j - seed)) * inv_vp_size_f;
                    s_sim[j] = cos_sim + adj_bonus * __expf(-dist);
                }
            }
            __syncthreads();

            if (threadIdx.x == 0) {
                const uint64_t win_mask = (window_cols == 64) ? ~0ULL : ((1ULL << window_cols) - 1ULL);
                const uint64_t free_mask = (~s_assigned_mask) & win_mask;
                int32_t best_j = __ffsll(static_cast<long long>(free_mask)) - 1;
                float best_s = s_sim[best_j];
                for (int32_t j = best_j + 1; j < window_cols; ++j) {
                    if ((s_assigned_mask & (1ULL << j)) == 0ULL) {
                        const float cand_s = s_sim[j];
                        if (cand_s > best_s) {
                            best_s = cand_s;
                            best_j = j;
                        }
                    }
                }
                s_chosen = best_j;
                s_assigned_mask |= (1ULL << best_j);
                my_members[m] = col_start + best_j;
            }
            __syncthreads();

            // Update running centroid and unit direction
            const int32_t picked = s_chosen;
            const float new_c = s_cent_raw[threadIdx.x] + __half2float(s_k_raw[picked][threadIdx.x]);
            s_cent_raw[threadIdx.x] = new_c;

            // Compute norm^2 of updated centroid across 4 warps -> s_sim[0..3]
            float c2 = new_c * new_c;
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                c2 += __shfl_xor_sync(0xffffffffu, c2, mask);
            }
            if (lane == 0) {
                s_sim[warp_id] = c2;
            }
            __syncthreads();
            const float tot_c2 = s_sim[0] + s_sim[1] + s_sim[2] + s_sim[3];
            const float inv_cn = (tot_c2 > 1e-12f) ? rsqrtf(tot_c2) : 0.0f;
            s_cent_dir[threadIdx.x] = new_c * inv_cn;
            __syncthreads();
        }

        // Warp 0 encodes mean centroid key into 72B NVFP4 at vp_k_req[vp_global]
        if (warp_id == 0) {
            const int32_t e0 = lane * 4;
            float mean4[4];
            mean4[0] = s_cent_raw[e0 + 0] * inv_vp_size_f;
            mean4[1] = s_cent_raw[e0 + 1] * inv_vp_size_f;
            mean4[2] = s_cent_raw[e0 + 2] * inv_vp_size_f;
            mean4[3] = s_cent_raw[e0 + 3] * inv_vp_size_f;
            l0xre_encode_nvfp4_row_warp(mean4, lane, vp_k_req + int64_t(vp_global) * kIdxRowBytes);
        }
        __syncthreads();
    }
}

// Kernel M1b: Publish updated {built_vpages, window_vpages} metadata after all M1 builder blocks finish.
__global__ void l0xre_qsa_idx_nvfp4_publish_vp_meta_kernel(
        const int32_t * __restrict__ num_cols_per_req,
        int32_t * __restrict__ vp_meta,
        int32_t num_reqs,
        int32_t page_size,
        int32_t page_table_width,
        int32_t max_vpages,
        int32_t vp_size,
        int32_t window_vpages) {
    const int32_t req = int32_t(blockIdx.x) * int32_t(blockDim.x) + int32_t(threadIdx.x);
    if (req >= num_reqs) {
        return;
    }
    const int32_t total_cap_cols = page_table_width * page_size;
    int32_t n_cols = num_cols_per_req[req];
    if (n_cols < 0) n_cols = 0;
    if (n_cols > total_cap_cols) n_cols = total_cap_cols;
    const int32_t window_cols = window_vpages * vp_size;
    const int32_t built_windows = min(n_cols / window_cols, max_vpages / window_vpages);
    vp_meta[int64_t(req) * 2 + 0] = built_windows * window_vpages;
    vp_meta[int64_t(req) * 2 + 1] = window_vpages;
}

// Kernel M2 (Stage 1): Tensor Core m16n8k16 coarse scoring over virtual-page NVFP4 keys.
// Reads built geometry {built_vp_count, built_window_vpages} from vp_meta and only scores
// causal virtual pages whose entire window lies strictly inside [0, vis_q).
template <int32_t NUM_HEADS, int32_t MAX_M_TILES>
__global__ void __launch_bounds__(128, 4)
l0xre_qsa_idx_nvfp4_score_vpages_kernel(
        const __nv_bfloat16 * __restrict__ q_bf16,
        int64_t q_stride_tok,
        int64_t q_stride_h,
        const uint8_t * __restrict__ vp_k_cache_u8,
        const int32_t * __restrict__ vp_meta,
        const int32_t * __restrict__ visible_blocks,
        float * __restrict__ coarse_scores,
        int32_t num_reqs,
        int32_t decode_query_len,
        int32_t max_vpages,
        int32_t vp_size,
        int32_t iters_per_cta) {
    const int32_t req = int32_t(blockIdx.y);
    if (req >= num_reqs) {
        return;
    }
    const int32_t q_off_in_req = int32_t(blockIdx.z) * kMaxQPerChunk;
    const int32_t q_count = min(kMaxQPerChunk, decode_query_len - q_off_in_req);
    if (q_count <= 0) {
        return;
    }

    const int32_t raw_built_vp = __ldg(vp_meta + int64_t(req) * 2 + 0);
    const int32_t built_wv = __ldg(vp_meta + int64_t(req) * 2 + 1);
    const bool valid_meta = (built_wv > 0 && built_wv <= (kMappedMaxWindowCols / vp_size));
    const int32_t eff_wv = valid_meta ? built_wv : 1;
    const int32_t built_vp = valid_meta
        ? ((min(max_vpages, max(0, raw_built_vp)) / eff_wv) * eff_wv)
        : 0;
    const int32_t window_cols = eff_wv * vp_size;
    const int64_t q_row_base = int64_t(req) * int64_t(decode_query_len) + int64_t(q_off_in_req);

    int32_t vis_vp[kMaxQPerChunk];
    int32_t max_vis_vp = 0;
#pragma unroll
    for (int32_t i = 0; i < kMaxQPerChunk; ++i) {
        int32_t v = 0;
        if (i < q_count && built_vp > 0) {
            const int32_t v_cols = max(0, __ldg(visible_blocks + q_row_base + i));
            v = min(built_vp, (v_cols / window_cols) * eff_wv);
        }
        vis_vp[i] = v;
        if (v > max_vis_vp) {
            max_vis_vp = v;
        }
    }

    const int32_t cta_vp_start = int32_t(blockIdx.x) * (iters_per_cta * kColsPerIter);
    if (cta_vp_start >= max_vis_vp || cta_vp_start >= max_vpages) {
        return;
    }

    __shared__ __align__(16) __nv_bfloat16 q_smem[kMaxQPerChunk * NUM_HEADS][kSmemQStride];
    l0xre_load_q_chunk_to_smem<NUM_HEADS>(q_smem, q_bf16, q_row_base, q_count, q_stride_tok, q_stride_h);
    __syncthreads();

    const int32_t warp_id = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t g = lane >> 2;
    const int32_t t = lane & 3;
    const uint8_t * vp_k_req = vp_k_cache_u8 + int64_t(req) * int64_t(max_vpages) * kIdxRowBytes;
    float * scores_base = coarse_scores + q_row_base * int64_t(max_vpages);

    constexpr int32_t kQPerTile = 16 / NUM_HEADS;
    const int32_t m_tiles_active = (q_count + kQPerTile - 1) / kQPerTile;

    for (int32_t it = 0; it < iters_per_cta; ++it) {
        const int32_t col_base = cta_vp_start + it * kColsPerIter + warp_id * 8;
        if (col_base >= max_vis_vp || col_base >= max_vpages) {
            break;
        }

        const int32_t col_g = col_base + g;
        uint2 u_lo = make_uint2(0u, 0u);
        uint2 u_hi = make_uint2(0u, 0u);
        uint2 u_sc = make_uint2(0u, 0u);
        if (col_g < max_vis_vp && col_g < max_vpages) {
            const uint2 * row_u2 = reinterpret_cast<const uint2 *>(vp_k_req + int64_t(col_g) * kIdxRowBytes);
            u_lo = __ldg(row_u2 + t);
            u_hi = __ldg(row_u2 + 4 + t);
            if (t == 0) {
                u_sc = __ldg(row_u2 + 8);
            }
        }

        const uint32_t sc_w0 = __shfl_sync(0xffffffffu, u_sc.x, 0, 4);
        const uint32_t sc_w1 = __shfl_sync(0xffffffffu, u_sc.y, 0, 4);

        float d0[MAX_M_TILES], d1[MAX_M_TILES], d2[MAX_M_TILES], d3[MAX_M_TILES];
#pragma unroll
        for (int32_t m = 0; m < MAX_M_TILES; ++m) {
            d0[m] = 0.0f; d1[m] = 0.0f; d2[m] = 0.0f; d3[m] = 0.0f;
        }

#pragma unroll
        for (int32_t k_step = 0; k_step < 8; ++k_step) {
            const int32_t src_t = k_step & 3;
            const uint32_t mb_lo = __shfl_sync(0xffffffffu, (k_step < 4) ? u_lo.x : u_hi.x, src_t, 4);
            const uint32_t mb_hi = __shfl_sync(0xffffffffu, (k_step < 4) ? u_lo.y : u_hi.y, src_t, 4);
            const uint32_t sc_word = (k_step < 4) ? sc_w0 : sc_w1;
            const float sc = l0xre_ue4m3_to_f32(uint8_t((sc_word >> ((k_step & 3) * 8)) & 0xFFu));

            const float2 f0 = l0xre_unpack_e2m1x2(uint8_t((mb_lo >> (t * 8)) & 0xFFu));
            const float2 f1 = l0xre_unpack_e2m1x2(uint8_t((mb_hi >> (t * 8)) & 0xFFu));
            const uint32_t b0 = l0xre_pack_bf162(f0.x * sc, f0.y * sc);
            const uint32_t b1 = l0xre_pack_bf162(f1.x * sc, f1.y * sc);

            const int32_t k_off = k_step * 16;
#pragma unroll
            for (int32_t m = 0; m < MAX_M_TILES; ++m) {
                if (m < m_tiles_active) {
                    const int32_t row0 = m * 16 + g;
                    const int32_t row1 = row0 + 8;
                    const uint32_t a0 = l0xre_load_bf16x2_u32(&q_smem[row0][k_off + 2 * t]);
                    const uint32_t a1 = l0xre_load_bf16x2_u32(&q_smem[row1][k_off + 2 * t]);
                    const uint32_t a2 = l0xre_load_bf16x2_u32(&q_smem[row0][k_off + 8 + 2 * t]);
                    const uint32_t a3 = l0xre_load_bf16x2_u32(&q_smem[row1][k_off + 8 + 2 * t]);
                    l0xre_mma_m16n8k16_bf16_acc(d0[m], d1[m], d2[m], d3[m], a0, a1, a2, a3, b0, b1);
                }
            }
        }

        const int32_t c0 = col_base + 2 * t;
        const int32_t c1 = c0 + 1;
#pragma unroll
        for (int32_t m = 0; m < MAX_M_TILES; ++m) {
            if (m < m_tiles_active) {
                float s0 = fmaxf(d0[m], 0.0f);
                float s1 = fmaxf(d1[m], 0.0f);
                float s2 = fmaxf(d2[m], 0.0f);
                float s3 = fmaxf(d3[m], 0.0f);
                s0 += __shfl_xor_sync(0xffffffffu, s0, 4);
                s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
                s2 += __shfl_xor_sync(0xffffffffu, s2, 4);
                s3 += __shfl_xor_sync(0xffffffffu, s3, 4);
                s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
                s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
                s2 += __shfl_xor_sync(0xffffffffu, s2, 8);
                s3 += __shfl_xor_sync(0xffffffffu, s3, 8);

                if constexpr (NUM_HEADS == 8) {
                    s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
                    s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
                    s2 += __shfl_xor_sync(0xffffffffu, s2, 16);
                    s3 += __shfl_xor_sync(0xffffffffu, s3, 16);
                    const int32_t q0 = m * 2;
                    const int32_t q1 = q0 + 1;
                    if (g == 0) {
                        const int32_t v0 = vis_vp[q0];
                        float * row_out = scores_base + int64_t(q0) * int64_t(max_vpages);
                        if (c0 < v0 && c0 < max_vpages) row_out[c0] = s0;
                        if (c1 < v0 && c1 < max_vpages) row_out[c1] = s1;
                    } else if (g == 1 && q1 < q_count) {
                        const int32_t v1 = vis_vp[q1];
                        float * row_out = scores_base + int64_t(q1) * int64_t(max_vpages);
                        if (c0 < v1 && c0 < max_vpages) row_out[c0] = s2;
                        if (c1 < v1 && c1 < max_vpages) row_out[c1] = s3;
                    }
                } else {
                    const int32_t q_base = m * 4;
                    if (g == 0 && (q_base + 0) < q_count) {
                        const int32_t v = vis_vp[q_base + 0];
                        float * row_out = scores_base + int64_t(q_base + 0) * int64_t(max_vpages);
                        if (c0 < v && c0 < max_vpages) row_out[c0] = s0;
                        if (c1 < v && c1 < max_vpages) row_out[c1] = s1;
                    } else if (g == 4 && (q_base + 1) < q_count) {
                        const int32_t v = vis_vp[q_base + 1];
                        float * row_out = scores_base + int64_t(q_base + 1) * int64_t(max_vpages);
                        if (c0 < v && c0 < max_vpages) row_out[c0] = s0;
                        if (c1 < v && c1 < max_vpages) row_out[c1] = s1;
                    } else if (g == 1 && (q_base + 2) < q_count) {
                        const int32_t v = vis_vp[q_base + 2];
                        float * row_out = scores_base + int64_t(q_base + 2) * int64_t(max_vpages);
                        if (c0 < v && c0 < max_vpages) row_out[c0] = s2;
                        if (c1 < v && c1 < max_vpages) row_out[c1] = s3;
                    } else if (g == 5 && (q_base + 3) < q_count) {
                        const int32_t v = vis_vp[q_base + 3];
                        float * row_out = scores_base + int64_t(q_base + 3) * int64_t(max_vpages);
                        if (c0 < v && c0 < max_vpages) row_out[c0] = s2;
                        if (c1 < v && c1 < max_vpages) row_out[c1] = s3;
                    }
                }
            }
        }
    }
}

// Kernel M3 (Stage 1b): Exact 4-pass 8-bit MSB radix top-M virtual page selection + compact candidate expansion.
// Grid: (num_reqs * decode_query_len), Block: 256 threads.
__global__ void l0xre_qsa_select_topm_and_expand_kernel(
        const float * __restrict__ coarse_scores,
        const int32_t * __restrict__ vp_members,
        const int32_t * __restrict__ vp_meta,
        const int32_t * __restrict__ visible_blocks,
        int32_t * __restrict__ selected_vpages,
        int32_t * __restrict__ out_cols,
        float * __restrict__ out_logits,
        int32_t * __restrict__ out_counts,
        int32_t num_reqs,
        int32_t decode_query_len,
        int32_t max_columns,
        int32_t max_vpages,
        int32_t vp_size,
        int32_t top_m_vpages,
        int32_t max_out_cols) {
    const int32_t row = int32_t(blockIdx.x);
    const int32_t total_rows = num_reqs * decode_query_len;
    const int32_t tid = int32_t(threadIdx.x);
    if (row >= total_rows) {
        return;
    }

    const int32_t req = row / decode_query_len;
    const int32_t raw_built_vp = __ldg(vp_meta + int64_t(req) * 2 + 0);
    const int32_t built_wv = __ldg(vp_meta + int64_t(req) * 2 + 1);
    const bool valid_meta = (built_wv > 0 && built_wv <= (kMappedMaxWindowCols / vp_size));
    const int32_t eff_wv = valid_meta ? built_wv : 1;
    const int32_t built_vp = valid_meta
        ? ((min(max_vpages, max(0, raw_built_vp)) / eff_wv) * eff_wv)
        : 0;
    const int32_t vis_cols = min(max_columns, max(0, __ldg(visible_blocks + row)));
    const int32_t window_cols = eff_wv * vp_size;
    const int32_t n_elig_vp = (built_vp > 0)
        ? min(built_vp, (vis_cols / window_cols) * eff_wv)
        : 0;
    const int32_t vp_cov_cols = n_elig_vp * vp_size;
    const int32_t tail_cols = max(0, vis_cols - vp_cov_cols);

    int32_t * my_out_cols = out_cols + int64_t(row) * int64_t(max_out_cols);
    int32_t * my_sel_vp = selected_vpages + int64_t(row) * int64_t(top_m_vpages);

    // Reserve room for causal tail first so recent tokens are never truncated
    const int32_t emit_tail = min(tail_cols, max_out_cols);
    const int32_t max_vp_from_out = (max_out_cols - emit_tail) / vp_size;
    const int32_t m_sel = min(n_elig_vp, min(top_m_vpages, max_vp_from_out));

    if (m_sel > 0) {
        if (m_sel == n_elig_vp) {
            for (int32_t i = tid; i < m_sel; i += blockDim.x) {
                my_sel_vp[i] = i;
            }
        } else {
            const float * my_scores = coarse_scores + int64_t(row) * int64_t(max_vpages);
            __shared__ uint32_t s_hist[256];
            __shared__ uint32_t s_prefix;
            __shared__ uint32_t s_mask;
            __shared__ int32_t  s_rem_k;
            __shared__ int32_t  s_out_cnt;

            if (tid == 0) {
                s_prefix = 0u;
                s_mask = 0u;
                s_rem_k = m_sel;
                s_out_cnt = 0;
            }
            __syncthreads();

            for (int pass = 0; pass < 4; ++pass) {
                const uint32_t shift = uint32_t(24 - 8 * pass);
                s_hist[tid] = 0u;
                __syncthreads();
                const uint32_t prefix = s_prefix;
                const uint32_t mask = s_mask;
                for (int32_t idx = tid; idx < n_elig_vp; idx += blockDim.x) {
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
            for (int32_t idx = tid; idx < n_elig_vp; idx += blockDim.x) {
                const uint32_t key = l0xre_float_to_ordered(my_scores[idx]);
                if (key > thresh) {
                    const int32_t pos = atomicAdd(&s_out_cnt, 1);
                    if (pos < m_sel) {
                        my_sel_vp[pos] = idx;
                    }
                }
            }
            __syncthreads();
            for (int32_t idx = tid; idx < n_elig_vp; idx += blockDim.x) {
                const uint32_t key = l0xre_float_to_ordered(my_scores[idx]);
                if (key == thresh) {
                    const int32_t pos = atomicAdd(&s_out_cnt, 1);
                    if (pos < m_sel) {
                        my_sel_vp[pos] = idx;
                    }
                }
            }
        }
    }
    __syncthreads();

    // Expand selected virtual pages' member column IDs + ungrouped causal tail into compact out_cols.
    // Defensively guard every expanded member against [0, vis_cols) to enforce strict causality.
    const int32_t vp_emit_cols = m_sel * vp_size;
    const int32_t * req_members = vp_members + int64_t(req) * int64_t(max_vpages) * int64_t(vp_size);
    for (int32_t idx = tid; idx < vp_emit_cols; idx += blockDim.x) {
        const int32_t vi = idx / vp_size;
        const int32_t mi = idx % vp_size;
        const int32_t vp_id = my_sel_vp[vi];
        int32_t col_id = -1;
        if (vp_id >= 0 && vp_id < n_elig_vp) {
            const int32_t cand = req_members[int64_t(vp_id) * int64_t(vp_size) + mi];
            if (cand >= 0 && cand < vis_cols) {
                col_id = cand;
            }
        }
        my_out_cols[idx] = col_id;
    }
    for (int32_t i = tid; i < emit_tail; i += blockDim.x) {
        my_out_cols[vp_emit_cols + i] = vp_cov_cols + (tail_cols - emit_tail) + i;
    }
    const int32_t total_emit = vp_emit_cols + emit_tail;
    float * my_out_logits = out_logits + int64_t(row) * int64_t(max_out_cols);
    for (int32_t i = total_emit + tid; i < max_out_cols; i += blockDim.x) {
        my_out_cols[i] = -1;
        my_out_logits[i] = -INFINITY;
    }
    if (tid == 0) {
        out_counts[row] = total_emit;
    }
}

// Kernel M4 (Stage 2): Fine NVFP4 Tensor Core m16n8k16 scoring over ONLY the compact candidate columns.
// Grid: (num_reqs * decode_query_len, cand_tiles) so row index uses full 31-bit grid.x range.
template <int32_t NUM_HEADS>
__global__ void __launch_bounds__(128, 4)
l0xre_qsa_idx_nvfp4_score_fine_members_kernel(
        const __nv_bfloat16 * __restrict__ q_bf16,
        int64_t q_stride_tok,
        int64_t q_stride_h,
        const uint8_t * __restrict__ k_cache_u8,
        int32_t num_blocks,
        int64_t cache_block_stride,
        int64_t cache_slot_stride,
        const int32_t * __restrict__ page_table,
        int64_t pt_stride_req,
        const int32_t * __restrict__ out_cols,
        const int32_t * __restrict__ out_counts,
        float * __restrict__ out_logits,
        int32_t num_reqs,
        int32_t decode_query_len,
        int32_t page_size,
        int32_t page_table_width,
        int32_t max_out_cols,
        int32_t iters_per_cta) {
    const int32_t row = int32_t(blockIdx.x);
    const int32_t total_rows = num_reqs * decode_query_len;
    if (row >= total_rows) {
        return;
    }
    const int32_t n_cand = min(max_out_cols, max(0, __ldg(out_counts + row)));
    const int32_t cta_start = int32_t(blockIdx.y) * (iters_per_cta * kColsPerIter);
    if (cta_start >= n_cand) {
        return;
    }

    // Load single query row's NUM_HEADS vectors into q_smem[16][kSmemQStride]
    __shared__ __align__(16) __nv_bfloat16 q_smem[16][kSmemQStride];
    const int32_t tid = int32_t(threadIdx.x);
    const int32_t row_in_iter = tid >> 4;
    const int32_t vec_in_row = tid & 15;
    for (int32_t r = row_in_iter; r < 16; r += 8) {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r < NUM_HEADS) {
            const __nv_bfloat16 * src =
                q_bf16 + int64_t(row) * q_stride_tok + int64_t(r) * q_stride_h + vec_in_row * 8;
            v = *reinterpret_cast<const uint4 *>(src);
        }
        *reinterpret_cast<uint4 *>(&q_smem[r][vec_in_row * 8]) = v;
    }
    __syncthreads();

    const int32_t req = row / decode_query_len;
    const int32_t * pt_req = page_table + int64_t(req) * pt_stride_req;
    const int32_t * my_cols = out_cols + int64_t(row) * int64_t(max_out_cols);
    float * my_logits = out_logits + int64_t(row) * int64_t(max_out_cols);

    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t g = lane >> 2;
    const int32_t t = lane & 3;
    const int32_t max_logical_cols = page_table_width * page_size;

    for (int32_t it = 0; it < iters_per_cta; ++it) {
        const int32_t cand_base = cta_start + it * kColsPerIter + warp_id * 8;
        if (cand_base >= n_cand) {
            break;
        }

        const int32_t cand_g = cand_base + g;
        uint2 u_lo = make_uint2(0u, 0u);
        uint2 u_hi = make_uint2(0u, 0u);
        uint2 u_sc = make_uint2(0u, 0u);
        if (cand_g < n_cand) {
            const int32_t col_g = __ldg(my_cols + cand_g);
            if (col_g >= 0 && col_g < max_logical_cols) {
                const int32_t lp = col_g / page_size;
                const int32_t off = col_g % page_size;
                const int32_t pb = __ldg(pt_req + lp);
                if (pb >= 0 && pb < num_blocks) {
                    const uint8_t * row_ptr =
                        k_cache_u8 + int64_t(pb) * cache_block_stride + int64_t(off) * cache_slot_stride;
                    const uint2 * row_u2 = reinterpret_cast<const uint2 *>(row_ptr);
                    u_lo = __ldg(row_u2 + t);
                    u_hi = __ldg(row_u2 + 4 + t);
                    if (t == 0) {
                        u_sc = __ldg(row_u2 + 8);
                    }
                }
            }
        }

        const uint32_t sc_w0 = __shfl_sync(0xffffffffu, u_sc.x, 0, 4);
        const uint32_t sc_w1 = __shfl_sync(0xffffffffu, u_sc.y, 0, 4);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int32_t k_step = 0; k_step < 8; ++k_step) {
            const int32_t src_t = k_step & 3;
            const uint32_t mb_lo = __shfl_sync(0xffffffffu, (k_step < 4) ? u_lo.x : u_hi.x, src_t, 4);
            const uint32_t mb_hi = __shfl_sync(0xffffffffu, (k_step < 4) ? u_lo.y : u_hi.y, src_t, 4);
            const uint32_t sc_word = (k_step < 4) ? sc_w0 : sc_w1;
            const float sc = l0xre_ue4m3_to_f32(uint8_t((sc_word >> ((k_step & 3) * 8)) & 0xFFu));

            const float2 f0 = l0xre_unpack_e2m1x2(uint8_t((mb_lo >> (t * 8)) & 0xFFu));
            const float2 f1 = l0xre_unpack_e2m1x2(uint8_t((mb_hi >> (t * 8)) & 0xFFu));
            const uint32_t b0 = l0xre_pack_bf162(f0.x * sc, f0.y * sc);
            const uint32_t b1 = l0xre_pack_bf162(f1.x * sc, f1.y * sc);

            const int32_t k_off = k_step * 16;
            const uint32_t a0 = l0xre_load_bf16x2_u32(&q_smem[g][k_off + 2 * t]);
            const uint32_t a1 = l0xre_load_bf16x2_u32(&q_smem[g + 8][k_off + 2 * t]);
            const uint32_t a2 = l0xre_load_bf16x2_u32(&q_smem[g][k_off + 8 + 2 * t]);
            const uint32_t a3 = l0xre_load_bf16x2_u32(&q_smem[g + 8][k_off + 8 + 2 * t]);
            l0xre_mma_m16n8k16_bf16_acc(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }

        // Only rows 0..NUM_HEADS-1 hold valid query heads (rows NUM_HEADS..15 are zero-padded)
        float s0 = fmaxf(d0, 0.0f);
        float s1 = fmaxf(d1, 0.0f);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 4);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
        if constexpr (NUM_HEADS == 8) {
            s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
        }

        if (g == 0) {
            const int32_t c0 = cand_base + 2 * t;
            const int32_t c1 = c0 + 1;
            if (c0 < n_cand) {
                const int32_t col0 = __ldg(my_cols + c0);
                my_logits[c0] = (col0 >= 0 && col0 < max_logical_cols) ? s0 : -INFINITY;
            }
            if (c1 < n_cand) {
                const int32_t col1 = __ldg(my_cols + c1);
                my_logits[c1] = (col1 >= 0 && col1 < max_logical_cols) ? s1 : -INFINITY;
            }
        }
    }
}

} // namespace

extern "C" {

l0xre_status_t l0xre_qsa_idx_nvfp4_build_vpages(
        const void * d_k_cache_u8,
        int32_t num_blocks,
        int64_t cache_block_stride,
        int64_t cache_slot_stride,
        const int32_t * d_page_table,
        int64_t pt_stride_req,
        const int32_t * d_num_cols_per_req,
        void * d_vp_k_cache_u8,
        int32_t * d_vp_members,
        int32_t * d_vp_meta,
        int32_t num_reqs,
        int32_t page_size,
        int32_t page_table_width,
        int32_t max_vpages,
        int32_t vp_size,
        int32_t window_vpages,
        int32_t first_window,
        float   adj_bonus,
        cudaStream_t stream) {
    if (num_reqs <= 0 || max_vpages <= 0) {
        return L0XRE_OK;
    }
    if (!d_k_cache_u8 || !d_page_table || !d_num_cols_per_req ||
        !d_vp_k_cache_u8 || !d_vp_members || !d_vp_meta) {
        return L0XRE_ERR_INVALID_ARG;
    }
    if (num_reqs > 65535 || num_blocks <= 0 || page_size <= 0 || page_table_width <= 0 || first_window < 0 ||
        (vp_size != 8 && vp_size != 16 && vp_size != 32) ||
        window_vpages <= 0 || window_vpages > (kMappedMaxWindowCols / vp_size) ||
        int64_t(page_table_width) * int64_t(page_size) > int64_t(INT32_MAX) ||
        int64_t(max_vpages) * int64_t(vp_size) > int64_t(INT32_MAX) ||
        !std::isfinite(adj_bonus)) {
        return L0XRE_ERR_INVALID_ARG;
    }
    if ((reinterpret_cast<uintptr_t>(d_k_cache_u8) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(d_vp_k_cache_u8) & 7u) != 0u ||
        (cache_block_stride & 7) != 0 || (cache_slot_stride & 7) != 0 ||
        cache_slot_stride < kIdxRowBytes) {
        return L0XRE_ERR_INVALID_ARG;
    }

    const int32_t max_fit_windows = max_vpages / window_vpages;
    if (max_fit_windows > 0) {
        const dim3 grid(max_fit_windows, num_reqs, 1);
        const dim3 block(128, 1, 1);
        l0xre_qsa_idx_nvfp4_build_vpages_kernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint8_t *>(d_k_cache_u8),
            num_blocks,
            cache_block_stride,
            cache_slot_stride,
            d_page_table,
            pt_stride_req,
            d_num_cols_per_req,
            reinterpret_cast<uint8_t *>(d_vp_k_cache_u8),
            d_vp_members,
            d_vp_meta,
            num_reqs,
            page_size,
            page_table_width,
            max_vpages,
            vp_size,
            window_vpages,
            first_window,
            adj_bonus);
        if (cudaGetLastError() != cudaSuccess) {
            return L0XRE_ERR_CUDA;
        }
    }
    const int32_t pub_blocks = (num_reqs + 255) / 256;
    l0xre_qsa_idx_nvfp4_publish_vp_meta_kernel<<<pub_blocks, 256, 0, stream>>>(
        d_num_cols_per_req,
        d_vp_meta,
        num_reqs,
        page_size,
        page_table_width,
        max_vpages,
        vp_size,
        window_vpages);
    return cudaGetLastError() == cudaSuccess ? L0XRE_OK : L0XRE_ERR_CUDA;
}

l0xre_status_t l0xre_qsa_idx_nvfp4_score_mapped_decode_bf16(
        const void * d_q_bf16,
        int64_t q_stride_tok,
        int64_t q_stride_h,
        int32_t num_heads,
        const void * d_k_cache_u8,
        int32_t num_blocks,
        int64_t cache_block_stride,
        int64_t cache_slot_stride,
        const int32_t * d_page_table,
        int64_t pt_stride_req,
        const void * d_vp_k_cache_u8,
        const int32_t * d_vp_members,
        const int32_t * d_vp_meta,
        const int32_t * d_visible_blocks,
        float * d_coarse_scores,
        int32_t * d_selected_vpages,
        int32_t * d_out_cols,
        float * d_out_logits,
        int32_t * d_out_counts,
        int32_t num_reqs,
        int32_t decode_query_len,
        int32_t page_size,
        int32_t page_table_width,
        int32_t max_vpages,
        int32_t vp_size,
        int32_t top_m_vpages,
        int32_t max_out_cols,
        cudaStream_t stream) {
    if (num_reqs <= 0 || decode_query_len <= 0) {
        return L0XRE_OK;
    }
    if (!d_q_bf16 || !d_k_cache_u8 || !d_page_table || !d_vp_k_cache_u8 || !d_vp_members ||
        !d_vp_meta || !d_visible_blocks || !d_coarse_scores || !d_selected_vpages ||
        !d_out_cols || !d_out_logits || !d_out_counts) {
        return L0XRE_ERR_INVALID_ARG;
    }
    if (num_heads != 4 && num_heads != 8) {
        return L0XRE_ERR_UNSUPPORTED;
    }
    if (num_reqs > 65535 || num_blocks <= 0 || page_size <= 0 || page_table_width <= 0 ||
        max_vpages <= 0 || top_m_vpages <= 0 || max_out_cols <= 0 ||
        (vp_size != 8 && vp_size != 16 && vp_size != 32) ||
        int64_t(page_table_width) * int64_t(page_size) > int64_t(INT32_MAX) ||
        int64_t(max_vpages) * int64_t(vp_size) > int64_t(INT32_MAX) ||
        int64_t(num_reqs) * int64_t(decode_query_len) > int64_t(INT32_MAX)) {
        return L0XRE_ERR_INVALID_ARG;
    }
    const int64_t stage1_grid_z = (int64_t(decode_query_len) + kMaxQPerChunk - 1) / kMaxQPerChunk;
    const int32_t stage2_iters = (max_out_cols >= 2048) ? 4 : 2;
    const int64_t stage2_stride = int64_t(stage2_iters) * kColsPerIter;
    const int64_t stage2_cand_tiles = (int64_t(max_out_cols) + stage2_stride - 1) / stage2_stride;
    if (stage1_grid_z > 65535 || stage2_cand_tiles > 65535) {
        return L0XRE_ERR_INVALID_ARG;
    }
    // Enforce 16-byte alignment for vectorized uint4 query loads and 8-byte alignment for uint2 KV loads.
    if ((reinterpret_cast<uintptr_t>(d_q_bf16) & 15u) != 0u ||
        (q_stride_tok & 7) != 0 || (q_stride_h & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(d_k_cache_u8) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(d_vp_k_cache_u8) & 7u) != 0u ||
        (cache_block_stride & 7) != 0 || (cache_slot_stride & 7) != 0 ||
        cache_slot_stride < kIdxRowBytes) {
        return L0XRE_ERR_INVALID_ARG;
    }

    const auto * q_ptr = reinterpret_cast<const __nv_bfloat16 *>(d_q_bf16);
    const auto * k_ptr = reinterpret_cast<const uint8_t *>(d_k_cache_u8);
    const auto * vp_k_ptr = reinterpret_cast<const uint8_t *>(d_vp_k_cache_u8);

    // Stage 1: Coarse Tensor Core NVFP4 scoring over virtual-page representative keys
    {
        const int32_t iters_per_cta = (max_vpages >= 4096 && num_reqs >= 4) ? 4 : 2;
        const int64_t cols_per_cta = int64_t(iters_per_cta) * kColsPerIter;
        const int32_t grid_x = int32_t((int64_t(max_vpages) + cols_per_cta - 1) / cols_per_cta);
        const int32_t grid_z = int32_t(stage1_grid_z);
        const dim3 grid(grid_x, num_reqs, grid_z);
        const dim3 block(kWarpsPerCta * 32, 1, 1);

        if (num_heads == 4) {
            if (decode_query_len <= 4) {
                l0xre_qsa_idx_nvfp4_score_vpages_kernel<4, 1><<<grid, block, 0, stream>>>(
                    q_ptr, q_stride_tok, q_stride_h, vp_k_ptr, d_vp_meta, d_visible_blocks,
                    d_coarse_scores, num_reqs, decode_query_len, max_vpages, vp_size, iters_per_cta);
            } else {
                l0xre_qsa_idx_nvfp4_score_vpages_kernel<4, 2><<<grid, block, 0, stream>>>(
                    q_ptr, q_stride_tok, q_stride_h, vp_k_ptr, d_vp_meta, d_visible_blocks,
                    d_coarse_scores, num_reqs, decode_query_len, max_vpages, vp_size, iters_per_cta);
            }
        } else {
            if (decode_query_len <= 2) {
                l0xre_qsa_idx_nvfp4_score_vpages_kernel<8, 1><<<grid, block, 0, stream>>>(
                    q_ptr, q_stride_tok, q_stride_h, vp_k_ptr, d_vp_meta, d_visible_blocks,
                    d_coarse_scores, num_reqs, decode_query_len, max_vpages, vp_size, iters_per_cta);
            } else if (decode_query_len <= 4) {
                l0xre_qsa_idx_nvfp4_score_vpages_kernel<8, 2><<<grid, block, 0, stream>>>(
                    q_ptr, q_stride_tok, q_stride_h, vp_k_ptr, d_vp_meta, d_visible_blocks,
                    d_coarse_scores, num_reqs, decode_query_len, max_vpages, vp_size, iters_per_cta);
            } else if (decode_query_len <= 6) {
                l0xre_qsa_idx_nvfp4_score_vpages_kernel<8, 3><<<grid, block, 0, stream>>>(
                    q_ptr, q_stride_tok, q_stride_h, vp_k_ptr, d_vp_meta, d_visible_blocks,
                    d_coarse_scores, num_reqs, decode_query_len, max_vpages, vp_size, iters_per_cta);
            } else {
                l0xre_qsa_idx_nvfp4_score_vpages_kernel<8, 4><<<grid, block, 0, stream>>>(
                    q_ptr, q_stride_tok, q_stride_h, vp_k_ptr, d_vp_meta, d_visible_blocks,
                    d_coarse_scores, num_reqs, decode_query_len, max_vpages, vp_size, iters_per_cta);
            }
        }
        if (cudaGetLastError() != cudaSuccess) {
            return L0XRE_ERR_CUDA;
        }
    }

    // Stage 1b: Exact top-M virtual-page radix select + member expansion + causal tail
    const int32_t total_rows = num_reqs * decode_query_len;
    {
        const int32_t max_columns = page_table_width * page_size;
        l0xre_qsa_select_topm_and_expand_kernel<<<total_rows, 256, 0, stream>>>(
            d_coarse_scores, d_vp_members, d_vp_meta, d_visible_blocks,
            d_selected_vpages, d_out_cols, d_out_logits, d_out_counts,
            num_reqs, decode_query_len, max_columns, max_vpages,
            vp_size, top_m_vpages, max_out_cols);
        if (cudaGetLastError() != cudaSuccess) {
            return L0XRE_ERR_CUDA;
        }
    }

    // Stage 2: Fine Tensor Core NVFP4 scoring over ONLY the expanded compact candidate columns
    {
        const int32_t iters_per_cta = stage2_iters;
        const int32_t cand_tiles = int32_t(stage2_cand_tiles);
        const dim3 grid(total_rows, cand_tiles, 1);
        const dim3 block(kWarpsPerCta * 32, 1, 1);
        if (num_heads == 4) {
            l0xre_qsa_idx_nvfp4_score_fine_members_kernel<4><<<grid, block, 0, stream>>>(
                q_ptr, q_stride_tok, q_stride_h, k_ptr, num_blocks, cache_block_stride, cache_slot_stride,
                d_page_table, pt_stride_req, d_out_cols, d_out_counts, d_out_logits,
                num_reqs, decode_query_len, page_size, page_table_width, max_out_cols, iters_per_cta);
        } else {
            l0xre_qsa_idx_nvfp4_score_fine_members_kernel<8><<<grid, block, 0, stream>>>(
                q_ptr, q_stride_tok, q_stride_h, k_ptr, num_blocks, cache_block_stride, cache_slot_stride,
                d_page_table, pt_stride_req, d_out_cols, d_out_counts, d_out_logits,
                num_reqs, decode_query_len, page_size, page_table_width, max_out_cols, iters_per_cta);
        }
        if (cudaGetLastError() != cudaSuccess) {
            return L0XRE_ERR_CUDA;
        }
    }
    return L0XRE_OK;
}

} // extern "C"
