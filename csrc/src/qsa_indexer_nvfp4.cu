// Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
// Clean-room NVFP4 (16-elem OCP E2M1 + unsigned E4M3 microblock scales, 72 B/row for D=128)
// write + Tensor Core m16n8k16 decode/prefill scoring kernels for Qwen4-style QSA indexers.

#include "l0xre_internal.cuh"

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
