// Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
// Internal data structures and inline device helpers for libl0xre_kv.

#pragma once

#include "l0xre_kv.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <stddef.h>
#include <vector>

static constexpr int32_t L0XRE_TAG_EMPTY = -1;
static constexpr int32_t L0XRE_MAX_BLOCK_ID = (1 << 24) - 1;
static constexpr int32_t L0XRE_MAX_HOT = 15;

struct __align__(2) l0xre_q4_0_block {
    __half  d;
    uint8_t qs[16];
};
static_assert(sizeof(l0xre_q4_0_block) == 18, "l0xre_q4_0_block must be 18 bytes");

struct l0xre_host_region {
    char *             host_ptr = nullptr;
    char *             dev_ptr = nullptr;
    size_t             bytes = 0;
    l0xre_alloc_mode_t mode = L0XRE_ALLOC_CUDA_HOST;
    size_t             chunk_bytes = 0;  // non-zero when chunked cudaHostRegister was used
};

struct l0xre_layer_pool {
    l0xre_layer_config_t cfg{};

    size_t head_row_bytes = 0;   // bytes per (token, kv_head)
    size_t page_bytes = 0;       // 16-byte aligned bytes per physical page
    int32_t hot_blocks = 0;      // effective hot slots (pin_blocks + num_sets * hot_ways)
    int32_t pin_blocks = 0;
    int32_t hot_ways = 4;
    int32_t num_sets = 0;

    // Host-mapped KV backing storage (device-accessible over PCIe via dev_ptr)
    l0xre_host_region host_k;
    l0xre_host_region host_v;

    // VRAM 4-way set-associative hot cache
    char *    hot_k = nullptr;          // [hot_blocks, page_bytes]
    char *    hot_v = nullptr;          // [hot_blocks, page_bytes]
    int32_t * hot_tags = nullptr;       // [hot_blocks]

    // Compact deferred-promotion queue in VRAM
    uint32_t * promote_bm = nullptr;    // [(hot_blocks + 31) / 32]
    int32_t *  promote_count = nullptr; // [1]
    int32_t *  promote_slots = nullptr; // [promote_max_queue]
    int32_t *  promote_blocks = nullptr;// [promote_max_queue]
    int32_t    promote_bm_words = 0;
    int32_t    promote_max_queue = 4096;

    // Universal sparse selector VRAM landmarks: [num_blocks, num_kv_heads, head_dim]
    __half * k_min = nullptr;
    __half * k_max = nullptr;

    // Per-block landmark version counter for certified route leases (allocated when landmarks enabled).
    // Monotonically incremented on kv_write_and_index / copy_blocks touching block b so leases
    // verify exact (block_id, version) integrity per sequence without global cross-sequence churn.
    uint32_t * lm_block_ver = nullptr; // [num_blocks]
    uint64_t   pool_uid = 0;           // Unique monotonic identity binding leases to this pool

    // Zero-copy mapped stats struct
    l0xre_hot_stats_t * stats_host = nullptr;
    l0xre_hot_stats_t * stats_dev = nullptr;

    // Reusable device scratch buffers (grown lazily, never shrunk during run)
    float *  splitk_o = nullptr;
    float2 * splitk_ml = nullptr;
    size_t   splitk_o_cap_floats = 0;
    size_t   splitk_ml_cap_elems = 0;

    float *  selector_scores = nullptr;
    size_t   selector_scores_cap_floats = 0;

    float *  selector_norms = nullptr;
    size_t   selector_norms_cap_floats = 0;

    // Retired selector scratch buffers kept live until pool destruction so captured CUDA
    // graphs referencing earlier scratch pointers remain valid even after later eager growth.
    std::vector<void *> retired_selector_allocs;

    size_t total_vram_bytes = 0;
};

__host__ __device__ __forceinline__ size_t l0xre_align16(size_t n) {
    return (n + 15u) & ~size_t(15u);
}

__device__ __forceinline__ int32_t l0xre_tag_pack(int32_t hot, int32_t blk) {
    return ((hot & 0xF) << 24) | (blk & 0x00FFFFFF);
}

__device__ __forceinline__ int32_t l0xre_tag_blk(int32_t tag) {
    return tag & 0x00FFFFFF;
}

__device__ __forceinline__ int32_t l0xre_tag_hot(int32_t tag) {
    return (tag >> 24) & 0xF;
}

__device__ __forceinline__ uint32_t l0xre_hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ int32_t l0xre_set_base(
        int32_t block_id, int32_t pin_blocks, int32_t num_sets, int32_t hot_ways) {
    // Modulo striping guarantees ZERO conflict misses across any (num_sets * hot_ways)
    // consecutive physical blocks (avoids birthday-paradox evictions under multi-user prefill!).
    const uint32_t set_idx = uint32_t(block_id) % uint32_t(num_sets);
    return pin_blocks + int32_t(set_idx) * hot_ways;
}

// Convert IEEE float32 to a monotonic uint32 order key (higher float -> higher uint32).
__device__ __forceinline__ uint32_t l0xre_float_to_ordered(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float l0xre_ordered_to_float(uint32_t u) {
    const uint32_t mask = (u & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(u ^ mask);
}

// Atomic min/max on __half using 32-bit aligned CAS (race-free across concurrent token writes).
__device__ __forceinline__ void l0xre_atomic_min_half(__half * addr, float val) {
    uintptr_t raw = reinterpret_cast<uintptr_t>(addr);
    const bool is_hi = (raw & 2u) != 0;
    uint32_t * word_addr = reinterpret_cast<uint32_t *>(raw & ~uintptr_t(3u));
    uint32_t old_word = *word_addr;
    while (true) {
        const uint16_t old_bits = is_hi ? uint16_t(old_word >> 16) : uint16_t(old_word & 0xFFFFu);
        const float old_f = __half2float(__ushort_as_half(old_bits));
        if (!(val < old_f)) {
            return;
        }
        const uint16_t new_bits = __half_as_ushort(__float2half_rd(val));
        const uint32_t new_word = is_hi
            ? ((old_word & 0x0000FFFFu) | (uint32_t(new_bits) << 16))
            : ((old_word & 0xFFFF0000u) | uint32_t(new_bits));
        const uint32_t prev = atomicCAS(word_addr, old_word, new_word);
        if (prev == old_word) {
            return;
        }
        old_word = prev;
    }
}

__device__ __forceinline__ void l0xre_atomic_max_half(__half * addr, float val) {
    uintptr_t raw = reinterpret_cast<uintptr_t>(addr);
    const bool is_hi = (raw & 2u) != 0;
    uint32_t * word_addr = reinterpret_cast<uint32_t *>(raw & ~uintptr_t(3u));
    uint32_t old_word = *word_addr;
    while (true) {
        const uint16_t old_bits = is_hi ? uint16_t(old_word >> 16) : uint16_t(old_word & 0xFFFFu);
        const float old_f = __half2float(__ushort_as_half(old_bits));
        if (!(val > old_f)) {
            return;
        }
        const uint16_t new_bits = __half_as_ushort(__float2half_ru(val));
        const uint32_t new_word = is_hi
            ? ((old_word & 0x0000FFFFu) | (uint32_t(new_bits) << 16))
            : ((old_word & 0xFFFF0000u) | uint32_t(new_bits));
        const uint32_t prev = atomicCAS(word_addr, old_word, new_word);
        if (prev == old_word) {
            return;
        }
        old_word = prev;
    }
}

// Per-slot atomic bitmap deduplication into the compact promotion queue.
__device__ __forceinline__ void l0xre_hot_enqueue_compact(
        int32_t victim_slot,
        int32_t block_id,
        uint32_t * __restrict__ promote_bm,
        int32_t * __restrict__ promote_count,
        int32_t * __restrict__ promote_slots,
        int32_t * __restrict__ promote_blocks,
        int32_t max_q) {
    const uint32_t word_idx = uint32_t(victim_slot) >> 5;
    const uint32_t bit_mask = 1u << (uint32_t(victim_slot) & 31u);
    if ((atomicOr(&promote_bm[word_idx], bit_mask) & bit_mask) == 0u) {
        const int32_t qidx = atomicAdd(promote_count, 1);
        if (qidx < max_q) {
            promote_slots[qidx] = victim_slot;
            promote_blocks[qidx] = block_id;
        }
    }
}

// Helper to ensure Split-K and selector scratch buffers are large enough.
l0xre_status_t l0xre_ensure_splitk_scratch(
        l0xre_layer_pool_t * pool, size_t need_o_floats, size_t need_ml_elems);

l0xre_status_t l0xre_ensure_selector_scratch(
        l0xre_layer_pool_t * pool, size_t need_floats);

l0xre_status_t l0xre_ensure_selector_norms_scratch(
        l0xre_layer_pool_t * pool, size_t need_floats);

__device__ __forceinline__ void l0xre_mma_m16n8k16_bf16_acc(
        float & d0, float & d1, float & d2, float & d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t l0xre_load_bf16x2_u32(const __nv_bfloat16 * ptr) {
    uint32_t v;
    memcpy(&v, ptr, sizeof(uint32_t));
    return v;
}

__device__ __forceinline__ uint32_t l0xre_pack_bf162(float lo, float hi) {
    const __nv_bfloat162 h2 = __floats2bfloat162_rn(lo, hi);
    uint32_t v;
    memcpy(&v, &h2, sizeof(uint32_t));
    return v;
}

// Clean-room OCP FP8 E4M3 (unsigned positive microblock scale) -> FP32 decode.
// Works uniformly across SM80..SM120a with zero branches and zero constant-memory bank conflicts.
__device__ __forceinline__ float l0xre_ue4m3_to_f32(uint8_t u) {
    const uint32_t exp = (uint32_t(u) >> 3) & 0xFu;
    const uint32_t man = uint32_t(u) & 0x7u;
    if (exp == 0u) {
        return float(man) * (1.0f / 512.0f); // 2^-9 subnormals
    }
    return __uint_as_float(((exp + 120u) << 23) | (man << 20));
}

__device__ __forceinline__ uint32_t l0xre_pack_e2m1_scalar(float v) {
    const uint32_t sgn = (__float_as_uint(v) >> 28) & 8u;
    const float a = fabsf(v);
    // OCP E2M1 magnitudes: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    // Round-to-nearest-even ties break toward even codes (0, 2, 4, 6).
    const uint32_t mag =
        uint32_t(a > 0.25f) +
        uint32_t(a >= 0.75f) +
        uint32_t(a > 1.25f) +
        uint32_t(a >= 1.75f) +
        uint32_t(a > 2.50f) +
        uint32_t(a >= 3.50f) +
        uint32_t(a > 5.00f);
    return sgn | mag;
}

// Clean-room OCP E2M1 pair pack: (lo -> bits [3:0], hi -> bits [7:4]).
// Blackwell SM100a/SM120a emits native `cvt.rn.satfinite.e2m1x2.f32`;
// SM80..SM90 executes an exact branchless round-to-nearest-even 7-midpoint ladder.
__device__ __forceinline__ uint8_t l0xre_pack_e2m1x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    uint16_t packed16 = 0;
    asm(
        "{\n"
        "  .reg .b8 p;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 p, %2, %1;\n"
        "  mov.b16 %0, {p, 0};\n"
        "}\n"
        : "=h"(packed16)
        : "f"(lo), "f"(hi));
    return uint8_t(packed16 & 0xFFu);
#else
    return uint8_t(l0xre_pack_e2m1_scalar(lo) | (l0xre_pack_e2m1_scalar(hi) << 4));
#endif
}

// Clean-room OCP E2M1 pair unpack: byte -> float2(lo, hi).
// Blackwell SM100a/SM120a emits native `cvt.rn.f16x2.e2m1x2`;
// SM80..SM90 uses an exact register magnitude table + IEEE sign-bit OR.
__device__ __forceinline__ float2 l0xre_unpack_e2m1x2(uint8_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    uint32_t h2_raw = 0;
    const uint16_t tmp = uint16_t(packed);
    asm(
        "{\n"
        "  .reg .b8 b0, b1;\n"
        "  mov.b16 {b0, b1}, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "}\n"
        : "=r"(h2_raw)
        : "h"(tmp));
    const __half2 h2 = *reinterpret_cast<const __half2 *>(&h2_raw);
    return __half22float2(h2);
#else
    constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const uint32_t n0 = uint32_t(packed) & 0xFu;
    const uint32_t n1 = uint32_t(packed) >> 4;
    const float f0 = __uint_as_float(__float_as_uint(kMag[n0 & 7u]) | ((n0 & 8u) << 28));
    const float f1 = __uint_as_float(__float_as_uint(kMag[n1 & 7u]) | ((n1 & 8u) << 28));
    return make_float2(f0, f1);
#endif
}

// Shared KV vector loader for BF16, FP8_E4M3, Q4_0, NVFP4, and NVFP4_SCALED (1 warp = 32 lanes).
template <int HEAD_DIM, l0xre_kv_format_t FMT>
__device__ __forceinline__ void l0xre_load_kv_vec(
        const char * __restrict__ row_ptr,
        int lane,
        float out[HEAD_DIM / 32]) {
    constexpr int NBLKS = HEAD_DIM / 32;
    if constexpr (FMT == L0XRE_KV_FMT_BF16) {
        const __nv_bfloat16 * p = reinterpret_cast<const __nv_bfloat16 *>(row_ptr);
#pragma unroll
        for (int b = 0; b < NBLKS; ++b) {
            out[b] = __bfloat162float(__ldg(&p[b * 32 + lane]));
        }
    } else if constexpr (FMT == L0XRE_KV_FMT_FP8_E4M3) {
        // Coalesced 32-bit warp load of FP8 row (64/128/256 bytes -> 16/32/64 uint32 words) + scale
        constexpr int NWORDS = HEAD_DIM / 4;
        const uint32_t * wptr = reinterpret_cast<const uint32_t *>(row_ptr);
        const float sc = __ldg(reinterpret_cast<const float *>(row_ptr + HEAD_DIM));
        const uint32_t w0 = (lane < NWORDS) ? __ldg(&wptr[lane]) : 0u;
        const uint32_t w1 = (NWORDS > 32 && (lane + 32) < NWORDS) ? __ldg(&wptr[lane + 32]) : 0u;
#pragma unroll
        for (int b = 0; b < NBLKS; ++b) {
            const int elem = b * 32 + lane;
            const int wi = elem >> 2;
            const int sh = (elem & 3) << 3;
            const uint32_t word = (wi < 32)
                ? __shfl_sync(0xffffffffu, w0, wi)
                : __shfl_sync(0xffffffffu, w1, wi - 32);
            __nv_fp8_e4m3 fp8;
            fp8.__x = uint8_t((word >> sh) & 0xFFu);
            out[b] = float(fp8) * sc;
        }
    } else if constexpr (FMT == L0XRE_KV_FMT_Q4_0) {
        // Coalesced 32-bit warp load of the entire Q4_0 row (36B / 72B / 144B -> 9 / 18 / 36 uint32 words;
        // row_ptr is guaranteed >=4-byte aligned), then register-only warp shuffles to unpack.
        // Cuts host-mapped PCIe transaction count by 4-8x vs strided per-block byte/half loads!
        constexpr int ROW_BYTES = NBLKS * 18;
        constexpr int NWORDS = ROW_BYTES / 4;
        const uint32_t * wptr = reinterpret_cast<const uint32_t *>(row_ptr);
        const uint32_t w0 = (lane < NWORDS) ? __ldg(&wptr[lane]) : 0u;
        const uint32_t w1 = (NWORDS > 32 && (lane + 32) < NWORDS) ? __ldg(&wptr[lane + 32]) : 0u;
        const int byte_idx = lane & 15;
        const bool is_hi = lane >= 16;
#pragma unroll
        for (int b = 0; b < NBLKS; ++b) {
            const int off_b = b * 18;
            const int wi_d = off_b >> 2;
            const int shift_d = (off_b & 3) << 3;
            const uint32_t wd = (wi_d < 32)
                ? __shfl_sync(0xffffffffu, w0, wi_d)
                : __shfl_sync(0xffffffffu, w1, wi_d - 32);
            const float d = __half2float(__ushort_as_half(uint16_t((wd >> shift_d) & 0xFFFFu)));

            const int qpos = off_b + 2 + byte_idx;
            const int wi_q = qpos >> 2;
            const int shift_q = (qpos & 3) << 3;
            const uint32_t wq = (wi_q < 32)
                ? __shfl_sync(0xffffffffu, w0, wi_q)
                : __shfl_sync(0xffffffffu, w1, wi_q - 32);
            const uint8_t packed = uint8_t((wq >> shift_q) & 0xFFu);
            const int nib = is_hi ? int(packed >> 4) : int(packed & 0x0Fu);
            out[b] = d * float(nib - 8);
        }
    } else if constexpr (FMT == L0XRE_KV_FMT_NVFP4 || FMT == L0XRE_KV_FMT_NVFP4_SCALED) {
        // SoA row layout:
        //   qs[HEAD_DIM / 2] (packed E2M1 pairs, 2 elems/byte)
        //   sc[HEAD_DIM / 16] (unsigned E4M3 microblock scales, 16 elems/scale)
        //   optional float g at offset (HEAD_DIM/2 + HEAD_DIM/16) for NVFP4_SCALED.
        // Coalesced 32-bit warp load of the entire row (36..148B -> 9..37 uint32 words).
        constexpr int QS_BYTES = HEAD_DIM / 2;
        constexpr int SC_BYTES = HEAD_DIM / 16;
        static_assert(QS_BYTES <= 128, "NVFP4 qs must fit in w0 (<=32 uint32 words)");
        constexpr int ROW_BYTES = QS_BYTES + SC_BYTES + (FMT == L0XRE_KV_FMT_NVFP4_SCALED ? 4 : 0);
        constexpr int NWORDS = ROW_BYTES / 4;
        const uint32_t * wptr = reinterpret_cast<const uint32_t *>(row_ptr);
        const uint32_t w0 = (lane < NWORDS) ? __ldg(&wptr[lane]) : 0u;
        const uint32_t w1 = (NWORDS > 32 && (lane + 32) < NWORDS) ? __ldg(&wptr[lane + 32]) : 0u;
        float g_scale = 1.0f;
        if constexpr (FMT == L0XRE_KV_FMT_NVFP4_SCALED) {
            constexpr int WI_G = (QS_BYTES + SC_BYTES) / 4;
            const uint32_t wg = (WI_G < 32)
                ? __shfl_sync(0xffffffffu, w0, WI_G)
                : __shfl_sync(0xffffffffu, w1, WI_G - 32);
            g_scale = __uint_as_float(wg);
        }
        // Pre-convert all SC_BYTES (4/8/16) unsigned E4M3 microblock scales ONCE across
        // lanes 0..SC_BYTES-1 using hardware FP8 conversion * g_scale, then shuffle ready floats.
        const int sc_lane_wi = (QS_BYTES + (lane < SC_BYTES ? lane : 0)) >> 2;
        const int sc_lane_sh = (lane & 3) << 3;
        const uint32_t sc_word = (QS_BYTES < 128)
            ? __shfl_sync(0xffffffffu, w0, sc_lane_wi)
            : __shfl_sync(0xffffffffu, w1, sc_lane_wi - 32);
        __nv_fp8_e4m3 sc_fp8;
        sc_fp8.__x = uint8_t((sc_word >> sc_lane_sh) & 0xFFu);
        const float pre_sc = float(sc_fp8) * g_scale;

        const int half_lane = lane >> 1;   // 0..15 (byte within 32-elem chunk)
        const bool is_hi = (lane & 1) != 0;
        const int mb_in_chunk = lane >> 4; // 0 or 1 (which 16-elem microblock in 32-elem chunk)
#pragma unroll
        for (int b = 0; b < NBLKS; ++b) {
            const int q_byte_off = b * 16 + half_lane;
            const int wi_q = q_byte_off >> 2;
            const int sh_q = (q_byte_off & 3) << 3;
            const uint32_t wq = __shfl_sync(0xffffffffu, w0, wi_q);
            const uint8_t packed = uint8_t((wq >> sh_q) & 0xFFu);

            const float sc = __shfl_sync(0xffffffffu, pre_sc, b * 2 + mb_in_chunk);
            const float2 f2 = l0xre_unpack_e2m1x2(packed);
            out[b] = (is_hi ? f2.y : f2.x) * sc;
        }
    }
}

// Shared 4-way set-associative VRAM hot-cache probe + non-blocking compact enqueue on miss.
__device__ __forceinline__ int32_t l0xre_probe_hot_page(
        int32_t phys_block,
        int32_t * __restrict__ hot_tags,
        int32_t pin_blocks,
        int32_t num_sets,
        int32_t hot_ways,
        bool can_update_meta,
        bool enable_promotion,
        uint32_t * __restrict__ promote_bm,
        int32_t * __restrict__ promote_count,
        int32_t * __restrict__ promote_slots,
        int32_t * __restrict__ promote_blocks,
        int32_t max_q,
        bool & out_hit) {
    out_hit = false;
    if (phys_block < 0 || phys_block > L0XRE_MAX_BLOCK_ID) {
        return -1;
    }

    int32_t slot = -1;
    int32_t victim = -1;

    if (phys_block < pin_blocks) {
        const int32_t t = __ldg(&hot_tags[phys_block]);
        if (t >= 0 && l0xre_tag_blk(t) == phys_block) {
            out_hit = true;
            slot = phys_block;
        } else {
            victim = phys_block;
        }
    } else if (num_sets > 0) {
        const int32_t base = l0xre_set_base(phys_block, pin_blocks, num_sets, hot_ways);
        int32_t tags[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            tags[w] = (w < hot_ways) ? __ldg(&hot_tags[base + w]) : L0XRE_TAG_EMPTY;
        }
        int32_t hit_tag = L0XRE_TAG_EMPTY;
        for (int w = 0; w < hot_ways; ++w) {
            if (tags[w] >= 0 && l0xre_tag_blk(tags[w]) == phys_block) {
                out_hit = true;
                slot = base + w;
                hit_tag = tags[w];
                break;
            }
        }
        if (can_update_meta) {
            if (out_hit) {
                const int32_t h = l0xre_tag_hot(hit_tag);
                if (h < L0XRE_MAX_HOT) {
                    hot_tags[slot] = l0xre_tag_pack(h + 1, phys_block);
                }
            } else if (enable_promotion) {
                const int start_w = int(uint32_t(phys_block) & uint32_t(hot_ways - 1));
                int best_w = start_w;
                int best_hot = 32;
                for (int k = 0; k < hot_ways; ++k) {
                    const int w = (start_w + k) % hot_ways;
                    if (tags[w] < 0) {
                        best_w = w;
                        break;
                    }
                    const int h = l0xre_tag_hot(tags[w]);
                    if (h < best_hot) {
                        best_hot = h;
                        best_w = w;
                    }
                }
                victim = base + best_w;
            }
        }
    }

    if (!out_hit && can_update_meta && enable_promotion && victim >= 0) {
        l0xre_hot_enqueue_compact(
            victim, phys_block,
            promote_bm, promote_count, promote_slots, promote_blocks, max_q);
    }
    return out_hit ? slot : -1;
}

// Launch the shared compact deferred-promotion pass on stream.
l0xre_status_t l0xre_launch_hot_promote_compact(l0xre_layer_pool_t * pool, cudaStream_t stream);
