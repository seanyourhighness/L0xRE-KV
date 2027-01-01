// Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
// Fused KV write (BF16 / FP8 E4M3 / Q4_0), hot-cache write-through coherence,
// and race-free VRAM per-page (k_min, k_max) landmark maintenance.

#include "l0xre_internal.cuh"

namespace {

// Pass 1: Reset landmarks (if enabled) AND write-allocate fresh pages into the 4-way
// VRAM hot cache whenever a token lands at offset 0 of a physical page, so prefill
// writes-through directly into VRAM and immediately gets ~100% hot-cache hits!
__global__ void l0xre_reset_fresh_pages_kernel(
        const int64_t * __restrict__ slot_mapping,
        int32_t num_tokens,
        int32_t num_blocks,
        int32_t block_size,
        int32_t num_kv_heads,
        int32_t head_dim,
        __half * __restrict__ k_min,
        __half * __restrict__ k_max,
        int32_t * __restrict__ hot_tags,
        int32_t pin_blocks,
        int32_t num_sets,
        int32_t hot_ways,
        uint32_t admit_mode) {
    const int32_t tok = blockIdx.x;
    if (tok >= num_tokens) {
        return;
    }
    const int64_t slot = slot_mapping[tok];
    if (slot < 0) {
        return;
    }
    const int32_t block_id = int32_t(slot / block_size);
    const int32_t off = int32_t(slot % block_size);
    if (off != 0 || block_id < 0 || block_id >= num_blocks) {
        return;
    }
    if (k_min && k_max) {
        const int32_t total = num_kv_heads * head_dim;
        const size_t base = size_t(block_id) * size_t(total);
        for (int32_t i = threadIdx.x; i < total; i += blockDim.x) {
            k_min[base + i] = __float2half(65504.0f);
            k_max[base + i] = __float2half(-65504.0f);
        }
    }
    if (threadIdx.x == 0 && hot_tags != nullptr && block_id <= L0XRE_MAX_BLOCK_ID) {
        if (block_id < pin_blocks) {
            atomicExch(&hot_tags[block_id], l0xre_tag_pack(L0XRE_MAX_HOT, block_id));
        } else if (num_sets > 0 && admit_mode != uint32_t(L0XRE_ADMIT_BYPASS)) {
            const int32_t init_hot = (admit_mode == uint32_t(L0XRE_ADMIT_PROTECT_DECODE)) ? 1 : 2;
            const int32_t max_evict_hot = (admit_mode == uint32_t(L0XRE_ADMIT_PROTECT_DECODE)) ? 3 : 1000;
            const int32_t set_base = l0xre_set_base(block_id, pin_blocks, num_sets, hot_ways);
            const volatile int32_t * v_hot_tags = hot_tags;
            for (int attempt = 0; attempt < hot_ways; ++attempt) {
                int32_t victim = -1;
                int32_t victim_tag = L0XRE_TAG_EMPTY;
                int32_t min_hot = 1000;
                bool already = false;
                for (int w = 0; w < hot_ways; ++w) {
                    const int32_t t = v_hot_tags[set_base + w];
                    if (t >= 0 && l0xre_tag_blk(t) == block_id) {
                        already = true;
                        break;
                    }
                    if (t < 0) {
                        victim = set_base + w;
                        victim_tag = t;
                        break;
                    }
                    const int32_t h = l0xre_tag_hot(t);
                    if (h <= max_evict_hot && h < min_hot) {
                        min_hot = h;
                        victim = set_base + w;
                        victim_tag = t;
                    }
                }
                if (already || victim < 0) {
                    break;
                }
                if (atomicCAS(&hot_tags[victim], victim_tag, l0xre_tag_pack(init_hot, block_id)) == victim_tag) {
                    break;
                }
            }
        }
    }
}

__device__ __forceinline__ int32_t l0xre_find_hot_slot_readonly(
        const int32_t * __restrict__ hot_tags,
        int32_t block_id,
        int32_t pin_blocks,
        int32_t num_sets,
        int32_t hot_ways) {
    if (!hot_tags || block_id < 0 || block_id > L0XRE_MAX_BLOCK_ID) {
        return -1;
    }
    if (block_id < pin_blocks) {
        const int32_t t = __ldg(&hot_tags[block_id]);
        return (t >= 0 && l0xre_tag_blk(t) == block_id) ? block_id : -1;
    }
    if (num_sets <= 0) {
        return -1;
    }
    const int32_t base = l0xre_set_base(block_id, pin_blocks, num_sets, hot_ways);
    for (int w = 0; w < hot_ways; ++w) {
        const int32_t t = __ldg(&hot_tags[base + w]);
        if (t >= 0 && l0xre_tag_blk(t) == block_id) {
            return base + w;
        }
    }
    return -1;
}

template <int HEAD_DIM, l0xre_kv_format_t FMT>
__global__ void l0xre_kv_write_and_index_kernel(
        const __nv_bfloat16 * __restrict__ key_bf16,
        const __nv_bfloat16 * __restrict__ val_bf16,
        const int64_t * __restrict__ slot_mapping,
        int32_t num_tokens,
        int32_t num_blocks,
        int32_t block_size,
        int32_t num_kv_heads,
        int32_t key_stride_tok,
        int32_t val_stride_tok,
        size_t  head_row_bytes,
        size_t  page_bytes,
        char * __restrict__ host_k_dev,
        char * __restrict__ host_v_dev,
        char * __restrict__ hot_k,
        char * __restrict__ hot_v,
        const int32_t * __restrict__ hot_tags,
        int32_t pin_blocks,
        int32_t num_sets,
        int32_t hot_ways,
        __half * __restrict__ k_min,
        __half * __restrict__ k_max,
        uint32_t * __restrict__ lm_block_ver,
        l0xre_hot_stats_t * __restrict__ stats,
        bool writeback_hot_only,
        uint32_t * __restrict__ dirty_bm,
        int32_t * __restrict__ dirty_count,
        int32_t * __restrict__ dirty_slots,
        int32_t * __restrict__ dirty_blocks,
        int32_t dirty_max_q) {
    const int32_t tok = blockIdx.x;
    const int32_t h_kv = blockIdx.y;
    const int32_t tid = threadIdx.x; // 0 .. HEAD_DIM - 1

    if (tok >= num_tokens || h_kv >= num_kv_heads) {
        return;
    }
    const int64_t slot = slot_mapping[tok];
    if (slot < 0) {
        return;
    }
    const int32_t block_id = int32_t(slot / block_size);
    const int32_t off = int32_t(slot % block_size);
    if (block_id < 0 || block_id >= num_blocks) {
        return;
    }

    const float kf = __bfloat162float(key_bf16[size_t(tok) * key_stride_tok + size_t(h_kv) * HEAD_DIM + tid]);
    const float vf = __bfloat162float(val_bf16[size_t(tok) * val_stride_tok + size_t(h_kv) * HEAD_DIM + tid]);

    // Update VRAM per-page key landmarks (exact upper/lower channel bounds)
    if (k_min && k_max) {
        const size_t lm_idx = (size_t(block_id) * size_t(num_kv_heads) + size_t(h_kv)) * HEAD_DIM + tid;
        l0xre_atomic_min_half(&k_min[lm_idx], kf);
        l0xre_atomic_max_half(&k_max[lm_idx], kf);
        if (tid == 0 && h_kv == 0 && lm_block_ver) {
            atomicAdd(&lm_block_ver[block_id], 1u);
        }
    }

    // Check if this page is currently resident in VRAM hot cache (write-through or staged write-back!)
    __shared__ int32_t s_hot_slot;
    if (tid == 0) {
        s_hot_slot = l0xre_find_hot_slot_readonly(hot_tags, block_id, pin_blocks, num_sets, hot_ways);
        if (s_hot_slot >= 0 && h_kv == 0) {
            if (stats != nullptr) {
                atomicAdd(reinterpret_cast<unsigned long long *>(&stats->write_throughs), 1ULL);
            }
            if (writeback_hot_only && dirty_bm != nullptr) {
                l0xre_hot_enqueue_compact(
                    s_hot_slot, block_id, dirty_bm, dirty_count, dirty_slots, dirty_blocks, dirty_max_q);
            }
        }
    }
    __syncthreads();
    const int32_t hot_slot = s_hot_slot;
    const bool skip_host = writeback_hot_only && (hot_slot >= 0);

    const size_t in_page_off = (size_t(off) * size_t(num_kv_heads) + size_t(h_kv)) * head_row_bytes;
    char * dst_k_host = skip_host ? nullptr : (host_k_dev + size_t(block_id) * page_bytes + in_page_off);
    char * dst_v_host = skip_host ? nullptr : (host_v_dev + size_t(block_id) * page_bytes + in_page_off);
    char * dst_k_hot  = (hot_slot >= 0) ? (hot_k + size_t(hot_slot) * page_bytes + in_page_off) : nullptr;
    char * dst_v_hot  = (hot_slot >= 0) ? (hot_v + size_t(hot_slot) * page_bytes + in_page_off) : nullptr;

    if constexpr (FMT == L0XRE_KV_FMT_BF16) {
        const __nv_bfloat16 kb = __float2bfloat16_rn(kf);
        const __nv_bfloat16 vb = __float2bfloat16_rn(vf);
        if (dst_k_host) {
            reinterpret_cast<__nv_bfloat16 *>(dst_k_host)[tid] = kb;
            reinterpret_cast<__nv_bfloat16 *>(dst_v_host)[tid] = vb;
        }
        if (dst_k_hot) {
            reinterpret_cast<__nv_bfloat16 *>(dst_k_hot)[tid] = kb;
            reinterpret_cast<__nv_bfloat16 *>(dst_v_hot)[tid] = vb;
        }
    } else if constexpr (FMT == L0XRE_KV_FMT_FP8_E4M3) {
        // Compute per-(token, kv_head) max-abs across HEAD_DIM using warp + shared reduction
        __shared__ float s_amax_k[8];
        __shared__ float s_amax_v[8];
        const int warp = tid >> 5;
        const int lane = tid & 31;
        constexpr int NWARPS = HEAD_DIM / 32;

        float ak = fabsf(kf);
        float av = fabsf(vf);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, mask));
            av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, mask));
        }
        if (lane == 0) {
            s_amax_k[warp] = ak;
            s_amax_v[warp] = av;
        }
        __syncthreads();
        if (tid == 0) {
            float mk = s_amax_k[0];
            float mv = s_amax_v[0];
#pragma unroll
            for (int w = 1; w < NWARPS; ++w) {
                mk = fmaxf(mk, s_amax_k[w]);
                mv = fmaxf(mv, s_amax_v[w]);
            }
            s_amax_k[0] = fmaxf(mk / 440.0f, 1e-12f);
            s_amax_v[0] = fmaxf(mv / 440.0f, 1e-12f);
        }
        __syncthreads();
        const float sk = s_amax_k[0];
        const float sv = s_amax_v[0];
        const float rk = fminf(448.0f, fmaxf(-448.0f, kf / sk));
        const float rv = fminf(448.0f, fmaxf(-448.0f, vf / sv));
        const __nv_fp8_e4m3 qk(rk);
        const __nv_fp8_e4m3 qv(rv);

        // Stage FP8 row + float scale in shared memory, then burst-write 32-bit words
        // to avoid uncoalesced 1-byte PCIe transactions to host-mapped RAM.
        __shared__ alignas(16) uint8_t s_fp8_k[HEAD_DIM + 4];
        __shared__ alignas(16) uint8_t s_fp8_v[HEAD_DIM + 4];
        reinterpret_cast<__nv_fp8_e4m3 *>(s_fp8_k)[tid] = qk;
        reinterpret_cast<__nv_fp8_e4m3 *>(s_fp8_v)[tid] = qv;
        if (tid == 0) {
            *reinterpret_cast<float *>(s_fp8_k + HEAD_DIM) = sk;
            *reinterpret_cast<float *>(s_fp8_v + HEAD_DIM) = sv;
        }
        __syncthreads();
        constexpr int NWORDS = (HEAD_DIM + 4) / 4;
        if (tid < NWORDS) {
            const uint32_t wk = reinterpret_cast<const uint32_t *>(s_fp8_k)[tid];
            const uint32_t wv = reinterpret_cast<const uint32_t *>(s_fp8_v)[tid];
            if (dst_k_host) {
                reinterpret_cast<uint32_t *>(dst_k_host)[tid] = wk;
                reinterpret_cast<uint32_t *>(dst_v_host)[tid] = wv;
            }
            if (dst_k_hot) {
                reinterpret_cast<uint32_t *>(dst_k_hot)[tid] = wk;
                reinterpret_cast<uint32_t *>(dst_v_hot)[tid] = wv;
            }
        }
    } else if constexpr (FMT == L0XRE_KV_FMT_Q4_0) {
        // Each warp (32 lanes) encodes exactly one 32-element Q4_0 block!
        const int blk = tid >> 5;
        const int lane = tid & 31;

        float ak = fabsf(kf);
        float av = fabsf(vf);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, mask));
            av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, mask));
        }
        const float dk = ak / 7.0f;
        const float dv = av / 7.0f;
        const float inv_dk = dk > 0.0f ? (1.0f / dk) : 0.0f;
        const float inv_dv = dv > 0.0f ? (1.0f / dv) : 0.0f;

        int qk_i = __float2int_rn(kf * inv_dk) + 8;
        int qv_i = __float2int_rn(vf * inv_dv) + 8;
        qk_i = max(0, min(15, qk_i));
        qv_i = max(0, min(15, qv_i));

        // Pair lane (0..15) with lane+16 (16..31) via warp shuffle
        const int qk_hi = __shfl_down_sync(0xffffffffu, qk_i, 16);
        const int qv_hi = __shfl_down_sync(0xffffffffu, qv_i, 16);

        // Stage the entire Q4_0 row in shared memory (e.g. 144 bytes for HEAD_DIM=256),
        // then flush to PCIe mapped host RAM and VRAM hot cache in coalesced 128-bit/32-bit bursts!
        constexpr int ROW_BYTES = (HEAD_DIM / 32) * int(sizeof(l0xre_q4_0_block));
        __shared__ alignas(16) uint8_t s_q4_k[ROW_BYTES];
        __shared__ alignas(16) uint8_t s_q4_v[ROW_BYTES];

        l0xre_q4_0_block * sbk = reinterpret_cast<l0xre_q4_0_block *>(s_q4_k) + blk;
        l0xre_q4_0_block * sbv = reinterpret_cast<l0xre_q4_0_block *>(s_q4_v) + blk;
        if (lane == 0) {
            sbk->d = __float2half(dk);
            sbv->d = __float2half(dv);
        }
        if (lane < 16) {
            sbk->qs[lane] = uint8_t((qk_i & 0xF) | ((qk_hi & 0xF) << 4));
            sbv->qs[lane] = uint8_t((qv_i & 0xF) | ((qv_hi & 0xF) << 4));
        }
        __syncthreads();

        if constexpr (ROW_BYTES % 16 == 0) {
            constexpr int N16 = ROW_BYTES / 16;
            if (tid < N16) {
                const uint4 vk = reinterpret_cast<const uint4 *>(s_q4_k)[tid];
                const uint4 vv = reinterpret_cast<const uint4 *>(s_q4_v)[tid];
                if (dst_k_host) {
                    reinterpret_cast<uint4 *>(dst_k_host)[tid] = vk;
                    reinterpret_cast<uint4 *>(dst_v_host)[tid] = vv;
                }
                if (dst_k_hot) {
                    reinterpret_cast<uint4 *>(dst_k_hot)[tid] = vk;
                    reinterpret_cast<uint4 *>(dst_v_hot)[tid] = vv;
                }
            }
        } else {
            constexpr int N4 = ROW_BYTES / 4;
            if (tid < N4) {
                const uint32_t wk = reinterpret_cast<const uint32_t *>(s_q4_k)[tid];
                const uint32_t wv = reinterpret_cast<const uint32_t *>(s_q4_v)[tid];
                if (dst_k_host) {
                    reinterpret_cast<uint32_t *>(dst_k_host)[tid] = wk;
                    reinterpret_cast<uint32_t *>(dst_v_host)[tid] = wv;
                }
                if (dst_k_hot) {
                    reinterpret_cast<uint32_t *>(dst_k_hot)[tid] = wk;
                    reinterpret_cast<uint32_t *>(dst_v_hot)[tid] = wv;
                }
            }
        }
    } else if constexpr (FMT == L0XRE_KV_FMT_NVFP4 || FMT == L0XRE_KV_FMT_NVFP4_SCALED) {
        // Clean-room SoA NVFP4 pack:
        //   qs[HEAD_DIM/2] (E2M1 pairs) + sc[HEAD_DIM/16] (unsigned E4M3) [+ float g]
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int mb = tid >> 4;        // 16-elem microblock index (0 .. HEAD_DIM/16 - 1)
        const int mb_lane = tid & 15;   // lane within 16-elem microblock
        constexpr int NWARPS = HEAD_DIM / 32;
        constexpr int QS_BYTES = HEAD_DIM / 2;
        constexpr int SC_BYTES = HEAD_DIM / 16;
        constexpr int ROW_BYTES = QS_BYTES + SC_BYTES + (FMT == L0XRE_KV_FMT_NVFP4_SCALED ? 4 : 0);

        // 16-lane half-warp amax reduction for each 16-element microblock
        float ak = fabsf(kf);
        float av = fabsf(vf);
#pragma unroll
        for (int mask = 8; mask > 0; mask >>= 1) {
            ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, mask));
            av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, mask));
        }

        float gk = 1.0f;
        float gv = 1.0f;
        if constexpr (FMT == L0XRE_KV_FMT_NVFP4_SCALED) {
            // 2-level canonical NVFP4: compute row-wide FP32 global scale g = row_amax / (448 * 6)
            __shared__ float s_amax_k[8];
            __shared__ float s_amax_v[8];
            float wak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, 16));
            float wav = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, 16));
            if (lane == 0) {
                s_amax_k[warp] = wak;
                s_amax_v[warp] = wav;
            }
            __syncthreads();
            if (tid == 0) {
                float mk = s_amax_k[0];
                float mv = s_amax_v[0];
#pragma unroll
                for (int w = 1; w < NWARPS; ++w) {
                    mk = fmaxf(mk, s_amax_k[w]);
                    mv = fmaxf(mv, s_amax_v[w]);
                }
                s_amax_k[0] = fmaxf(mk / (448.0f * 6.0f), 1e-12f);
                s_amax_v[0] = fmaxf(mv / (448.0f * 6.0f), 1e-12f);
            }
            __syncthreads();
            gk = s_amax_k[0];
            gv = s_amax_v[0];
        }

        const float min_e4m3 = 1.0f / 512.0f; // 2^-9 smallest positive E4M3 subnormal
        const float raw_sk = (ak > 0.0f) ? fminf(448.0f, fmaxf(ak / (6.0f * gk), min_e4m3)) : 0.0f;
        const float raw_sv = (av > 0.0f) ? fminf(448.0f, fmaxf(av / (6.0f * gv), min_e4m3)) : 0.0f;
        const __nv_fp8_e4m3 fp8_sk(raw_sk);
        const __nv_fp8_e4m3 fp8_sv(raw_sv);
        const uint8_t sc_k_byte = static_cast<uint8_t>(fp8_sk.__x);
        const uint8_t sc_v_byte = static_cast<uint8_t>(fp8_sv.__x);

        // Divide by the exact quantized E4M3 scale * g using hardware FP8 conversion
        const float eff_sk = float(fp8_sk) * gk;
        const float eff_sv = float(fp8_sv) * gv;
        const float inv_sk = (eff_sk > 0.0f) ? (1.0f / eff_sk) : 0.0f;
        const float inv_sv = (eff_sv > 0.0f) ? (1.0f / eff_sv) : 0.0f;
        const float rk = kf * inv_sk;
        const float rv = vf * inv_sv;

        const float rk_hi = __shfl_down_sync(0xffffffffu, rk, 1);
        const float rv_hi = __shfl_down_sync(0xffffffffu, rv, 1);

        __shared__ alignas(16) uint8_t s_fp4_k[ROW_BYTES];
        __shared__ alignas(16) uint8_t s_fp4_v[ROW_BYTES];

        if ((tid & 1) == 0) {
            s_fp4_k[tid >> 1] = l0xre_pack_e2m1x2(rk, rk_hi);
            s_fp4_v[tid >> 1] = l0xre_pack_e2m1x2(rv, rv_hi);
        }
        if (mb_lane == 0) {
            s_fp4_k[QS_BYTES + mb] = sc_k_byte;
            s_fp4_v[QS_BYTES + mb] = sc_v_byte;
        }
        if constexpr (FMT == L0XRE_KV_FMT_NVFP4_SCALED) {
            if (tid == 0) {
                *reinterpret_cast<float *>(s_fp4_k + QS_BYTES + SC_BYTES) = gk;
                *reinterpret_cast<float *>(s_fp4_v + QS_BYTES + SC_BYTES) = gv;
            }
        }
        __syncthreads();

        if constexpr (ROW_BYTES % 16 == 0) {
            constexpr int N16 = ROW_BYTES / 16;
            if (tid < N16) {
                const uint4 vk = reinterpret_cast<const uint4 *>(s_fp4_k)[tid];
                const uint4 vv = reinterpret_cast<const uint4 *>(s_fp4_v)[tid];
                if (dst_k_host) {
                    reinterpret_cast<uint4 *>(dst_k_host)[tid] = vk;
                    reinterpret_cast<uint4 *>(dst_v_host)[tid] = vv;
                }
                if (dst_k_hot) {
                    reinterpret_cast<uint4 *>(dst_k_hot)[tid] = vk;
                    reinterpret_cast<uint4 *>(dst_v_hot)[tid] = vv;
                }
            }
        } else {
            constexpr int N4 = ROW_BYTES / 4;
            if (tid < N4) {
                const uint32_t wk = reinterpret_cast<const uint32_t *>(s_fp4_k)[tid];
                const uint32_t wv = reinterpret_cast<const uint32_t *>(s_fp4_v)[tid];
                if (dst_k_host) {
                    reinterpret_cast<uint32_t *>(dst_k_host)[tid] = wk;
                    reinterpret_cast<uint32_t *>(dst_v_host)[tid] = wv;
                }
                if (dst_k_hot) {
                    reinterpret_cast<uint32_t *>(dst_k_hot)[tid] = wk;
                    reinterpret_cast<uint32_t *>(dst_v_hot)[tid] = wv;
                }
            }
        }
    }
}

// Coalesced 128-bit sequential PCIe burst flush for eager-prefill write-back mode.
// Copies every touched hot-cache page to its host-mapped backing block before returning,
// guaranteeing 100% host coherence before attention/eviction/CoW with zero CPU sync.
__global__ void l0xre_flush_writeback_pages_kernel(
        const char * __restrict__ hot_k,
        const char * __restrict__ hot_v,
        char * __restrict__ host_k_dev,
        char * __restrict__ host_v_dev,
        const int32_t * __restrict__ dirty_count,
        const int32_t * __restrict__ dirty_slots,
        const int32_t * __restrict__ dirty_blocks,
        int32_t max_q,
        size_t page_bytes) {
    const int32_t total = min(*dirty_count, max_q);
    const size_t vecs = page_bytes / sizeof(uint4);
    for (int32_t q = int32_t(blockIdx.x); q < total; q += int32_t(gridDim.x)) {
        const int32_t slot = dirty_slots[q];
        const int32_t blk = dirty_blocks[q];
        if (slot < 0 || blk < 0) {
            continue;
        }
        const uint4 * sk = reinterpret_cast<const uint4 *>(hot_k + size_t(slot) * page_bytes);
        const uint4 * sv = reinterpret_cast<const uint4 *>(hot_v + size_t(slot) * page_bytes);
        uint4 * dk = reinterpret_cast<uint4 *>(host_k_dev + size_t(blk) * page_bytes);
        uint4 * dv = reinterpret_cast<uint4 *>(host_v_dev + size_t(blk) * page_bytes);
        for (size_t i = threadIdx.x; i < vecs; i += blockDim.x) {
            dk[i] = sk[i];
            dv[i] = sv[i];
        }
    }
}

template <int HEAD_DIM>
l0xre_status_t launch_kv_write_fmt(
        l0xre_layer_pool_t * pool,
        const __nv_bfloat16 * key_bf16,
        const __nv_bfloat16 * val_bf16,
        const int64_t * slot_mapping,
        int32_t num_tokens,
        int32_t key_stride_tok,
        int32_t val_stride_tok,
        bool writeback_hot_only,
        cudaStream_t stream) {
    const dim3 grid(num_tokens, pool->cfg.num_kv_heads);
    const dim3 block(HEAD_DIM);
    switch (pool->cfg.kv_format) {
        case L0XRE_KV_FMT_BF16:
            l0xre_kv_write_and_index_kernel<HEAD_DIM, L0XRE_KV_FMT_BF16><<<grid, block, 0, stream>>>(
                key_bf16, val_bf16, slot_mapping, num_tokens,
                pool->cfg.num_blocks, pool->cfg.block_size, pool->cfg.num_kv_heads,
                key_stride_tok, val_stride_tok, pool->head_row_bytes, pool->page_bytes,
                pool->host_k.dev_ptr, pool->host_v.dev_ptr,
                pool->hot_k, pool->hot_v, pool->hot_tags,
                pool->pin_blocks, pool->num_sets, pool->hot_ways,
                pool->k_min, pool->k_max, pool->lm_block_ver, pool->stats_dev,
                writeback_hot_only, pool->promote_bm, pool->promote_count,
                pool->promote_slots, pool->promote_blocks, pool->promote_max_queue);
            break;
        case L0XRE_KV_FMT_FP8_E4M3:
            l0xre_kv_write_and_index_kernel<HEAD_DIM, L0XRE_KV_FMT_FP8_E4M3><<<grid, block, 0, stream>>>(
                key_bf16, val_bf16, slot_mapping, num_tokens,
                pool->cfg.num_blocks, pool->cfg.block_size, pool->cfg.num_kv_heads,
                key_stride_tok, val_stride_tok, pool->head_row_bytes, pool->page_bytes,
                pool->host_k.dev_ptr, pool->host_v.dev_ptr,
                pool->hot_k, pool->hot_v, pool->hot_tags,
                pool->pin_blocks, pool->num_sets, pool->hot_ways,
                pool->k_min, pool->k_max, pool->lm_block_ver, pool->stats_dev,
                writeback_hot_only, pool->promote_bm, pool->promote_count,
                pool->promote_slots, pool->promote_blocks, pool->promote_max_queue);
            break;
        case L0XRE_KV_FMT_Q4_0:
            l0xre_kv_write_and_index_kernel<HEAD_DIM, L0XRE_KV_FMT_Q4_0><<<grid, block, 0, stream>>>(
                key_bf16, val_bf16, slot_mapping, num_tokens,
                pool->cfg.num_blocks, pool->cfg.block_size, pool->cfg.num_kv_heads,
                key_stride_tok, val_stride_tok, pool->head_row_bytes, pool->page_bytes,
                pool->host_k.dev_ptr, pool->host_v.dev_ptr,
                pool->hot_k, pool->hot_v, pool->hot_tags,
                pool->pin_blocks, pool->num_sets, pool->hot_ways,
                pool->k_min, pool->k_max, pool->lm_block_ver, pool->stats_dev,
                writeback_hot_only, pool->promote_bm, pool->promote_count,
                pool->promote_slots, pool->promote_blocks, pool->promote_max_queue);
            break;
        case L0XRE_KV_FMT_NVFP4:
            l0xre_kv_write_and_index_kernel<HEAD_DIM, L0XRE_KV_FMT_NVFP4><<<grid, block, 0, stream>>>(
                key_bf16, val_bf16, slot_mapping, num_tokens,
                pool->cfg.num_blocks, pool->cfg.block_size, pool->cfg.num_kv_heads,
                key_stride_tok, val_stride_tok, pool->head_row_bytes, pool->page_bytes,
                pool->host_k.dev_ptr, pool->host_v.dev_ptr,
                pool->hot_k, pool->hot_v, pool->hot_tags,
                pool->pin_blocks, pool->num_sets, pool->hot_ways,
                pool->k_min, pool->k_max, pool->lm_block_ver, pool->stats_dev,
                writeback_hot_only, pool->promote_bm, pool->promote_count,
                pool->promote_slots, pool->promote_blocks, pool->promote_max_queue);
            break;
        case L0XRE_KV_FMT_NVFP4_SCALED:
            l0xre_kv_write_and_index_kernel<HEAD_DIM, L0XRE_KV_FMT_NVFP4_SCALED><<<grid, block, 0, stream>>>(
                key_bf16, val_bf16, slot_mapping, num_tokens,
                pool->cfg.num_blocks, pool->cfg.block_size, pool->cfg.num_kv_heads,
                key_stride_tok, val_stride_tok, pool->head_row_bytes, pool->page_bytes,
                pool->host_k.dev_ptr, pool->host_v.dev_ptr,
                pool->hot_k, pool->hot_v, pool->hot_tags,
                pool->pin_blocks, pool->num_sets, pool->hot_ways,
                pool->k_min, pool->k_max, pool->lm_block_ver, pool->stats_dev,
                writeback_hot_only, pool->promote_bm, pool->promote_count,
                pool->promote_slots, pool->promote_blocks, pool->promote_max_queue);
            break;
        default:
            return L0XRE_ERR_UNSUPPORTED;
    }
    return cudaGetLastError() == cudaSuccess ? L0XRE_OK : L0XRE_ERR_CUDA;
}

__global__ void l0xre_expand_query_metadata_kernel(
        const int32_t * __restrict__ query_start_loc,
        const int32_t * __restrict__ seq_lens,
        int32_t num_reqs,
        int32_t num_queries,
        int32_t * __restrict__ query_seq_idx,
        int32_t * __restrict__ query_positions) {
    const int32_t q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= num_queries) {
        return;
    }
    // Binary search in query_start_loc[0..num_reqs] for largest req with query_start_loc[req] <= q
    int32_t lo = 0;
    int32_t hi = num_reqs;
    while (lo + 1 < hi) {
        const int32_t mid = (lo + hi) >> 1;
        if (query_start_loc[mid] <= q) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const int32_t req = lo;
    const int32_t q_start = query_start_loc[req];
    const int32_t q_end = query_start_loc[req + 1];
    const int32_t q_len = q_end - q_start;
    const int32_t seq_len = seq_lens[req];
    const int32_t ctx_len = seq_len - q_len;
    const int32_t pos = ctx_len + (q - q_start);
    query_seq_idx[q] = req;
    query_positions[q] = pos >= 0 ? pos : 0;
}

} // namespace

extern "C" {

l0xre_status_t l0xre_kv_write_and_index_ex_bf16(
        l0xre_layer_pool_t * pool,
        const void * d_key_bf16,
        const void * d_val_bf16,
        const int64_t * d_slot_mapping,
        int32_t num_tokens,
        int32_t key_stride_tok,
        int32_t val_stride_tok,
        uint32_t admit_mode,
        cudaStream_t stream) {
    if (!pool || (num_tokens > 0 && (!d_key_bf16 || !d_val_bf16 || !d_slot_mapping))) {
        return L0XRE_ERR_INVALID_ARG;
    }
    if (num_tokens <= 0) {
        return L0XRE_OK;
    }

    const uint32_t base_admit = admit_mode & 0xFFu;
    const bool want_wb = ((admit_mode & uint32_t(L0XRE_WRITE_FLAG_WRITEBACK_DMA)) != 0u);
    const bool use_wb = want_wb
        && pool->hot_blocks > 0
        && pool->promote_bm != nullptr
        && pool->promote_max_queue > 0
        && (num_tokens <= pool->promote_max_queue);

    // Pass 1: Reset landmarks and write-allocate fresh pages (offset 0) into 4-way VRAM hot cache
    if ((pool->k_min && pool->k_max) || pool->hot_blocks > 0) {
        const int threads = (pool->k_min && pool->k_max) ? 256 : 32;
        l0xre_reset_fresh_pages_kernel<<<num_tokens, threads, 0, stream>>>(
                d_slot_mapping, num_tokens,
                pool->cfg.num_blocks, pool->cfg.block_size,
                pool->cfg.num_kv_heads, pool->cfg.head_dim,
                pool->k_min, pool->k_max,
                pool->hot_tags, pool->pin_blocks, pool->num_sets, pool->hot_ways,
                base_admit);
        if (cudaGetLastError() != cudaSuccess) {
            return L0XRE_ERR_CUDA;
        }
    }

    if (use_wb) {
        if (cudaMemsetAsync(pool->promote_bm, 0, size_t(pool->promote_bm_words) * sizeof(uint32_t), stream) != cudaSuccess ||
            cudaMemsetAsync(pool->promote_count, 0, sizeof(int32_t), stream) != cudaSuccess) {
            return L0XRE_ERR_CUDA;
        }
    }

    const auto * k_ptr = static_cast<const __nv_bfloat16 *>(d_key_bf16);
    const auto * v_ptr = static_cast<const __nv_bfloat16 *>(d_val_bf16);
    l0xre_status_t st = L0XRE_ERR_UNSUPPORTED;
    switch (pool->cfg.head_dim) {
        case 64:
            st = launch_kv_write_fmt<64>(pool, k_ptr, v_ptr, d_slot_mapping, num_tokens, key_stride_tok, val_stride_tok, use_wb, stream);
            break;
        case 128:
            st = launch_kv_write_fmt<128>(pool, k_ptr, v_ptr, d_slot_mapping, num_tokens, key_stride_tok, val_stride_tok, use_wb, stream);
            break;
        case 256:
            st = launch_kv_write_fmt<256>(pool, k_ptr, v_ptr, d_slot_mapping, num_tokens, key_stride_tok, val_stride_tok, use_wb, stream);
            break;
        default:
            return L0XRE_ERR_UNSUPPORTED;
    }
    if (st != L0XRE_OK) {
        return st;
    }
    if (use_wb) {
        const int flush_blocks = min(128, max(1, min(pool->hot_blocks, pool->promote_max_queue)));
        l0xre_flush_writeback_pages_kernel<<<flush_blocks, 256, 0, stream>>>(
                pool->hot_k, pool->hot_v,
                pool->host_k.dev_ptr, pool->host_v.dev_ptr,
                pool->promote_count, pool->promote_slots, pool->promote_blocks,
                pool->promote_max_queue, pool->page_bytes);
        if (cudaGetLastError() != cudaSuccess) {
            return L0XRE_ERR_CUDA;
        }
    }
    return L0XRE_OK;
}

l0xre_status_t l0xre_kv_write_and_index_bf16(
        l0xre_layer_pool_t * pool,
        const void * d_key_bf16,
        const void * d_val_bf16,
        const int64_t * d_slot_mapping,
        int32_t num_tokens,
        int32_t key_stride_tok,
        int32_t val_stride_tok,
        cudaStream_t stream) {
    return l0xre_kv_write_and_index_ex_bf16(
            pool, d_key_bf16, d_val_bf16, d_slot_mapping,
            num_tokens, key_stride_tok, val_stride_tok,
            uint32_t(L0XRE_ADMIT_ALWAYS), stream);
}

l0xre_status_t l0xre_expand_query_metadata(
        const int32_t * d_query_start_loc,
        const int32_t * d_seq_lens,
        int32_t num_reqs,
        int32_t num_queries,
        int32_t * d_query_seq_idx,
        int32_t * d_query_positions,
        cudaStream_t stream) {
    if (num_queries <= 0) {
        return L0XRE_OK;
    }
    if (!d_query_start_loc || !d_seq_lens || !d_query_seq_idx || !d_query_positions || num_reqs <= 0) {
        return L0XRE_ERR_INVALID_ARG;
    }
    const int threads = 256;
    const int blocks = (num_queries + threads - 1) / threads;
    l0xre_expand_query_metadata_kernel<<<blocks, threads, 0, stream>>>(
            d_query_start_loc, d_seq_lens, num_reqs, num_queries,
            d_query_seq_idx, d_query_positions);
    return cudaGetLastError() == cudaSuccess ? L0XRE_OK : L0XRE_ERR_CUDA;
}

} // extern "C"
