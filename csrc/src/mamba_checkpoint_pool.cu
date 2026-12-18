// Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
// Clean-room host-pinned cold Mamba prefix checkpoint pool + batched GPU DMA kernels.
// Keeps active Mamba/GDN states in a compact VRAM slot cache while storing cold
// prefix checkpoints in THP-backed pinned host RAM (UVA mapped).

#include "l0xre_internal.cuh"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdint.h>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

struct l0xre_mamba_pool {
    int32_t device_id = 0;
    int32_t num_logical_blocks = 0;
    int32_t num_vram_slots = 0;
    size_t  block_bytes = 0;

    // Non-owning pointer to vLLM's compact VRAM Mamba slab ([num_vram_slots, block_bytes]).
    char * vram_slab = nullptr;

    // Owning pinned host backing slab ([num_logical_blocks, block_bytes]).
    l0xre_host_region host_slab;
};

namespace {

constexpr size_t kChunk2GiB = size_t(2) << 30;

bool mamba_read_mem_available_bytes(size_t & out_bytes) {
#if defined(__linux__)
    FILE * f = std::fopen("/proc/meminfo", "r");
    if (!f) {
        return false;
    }
    char line[256];
    bool found = false;
    while (std::fgets(line, sizeof(line), f)) {
        unsigned long long kb = 0;
        if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
            out_bytes = size_t(kb) * 1024u;
            found = true;
            break;
        }
    }
    std::fclose(f);
    return found;
#else
    (void) out_bytes;
    return false;
#endif
}

l0xre_status_t mamba_alloc_host_region(
        size_t bytes,
        size_t headroom_bytes,
        bool enable_thp,
        l0xre_host_region & out) {
    out = l0xre_host_region{};
    if (bytes == 0) {
        return L0XRE_ERR_INVALID_ARG;
    }
    size_t mem_avail = 0;
    if (mamba_read_mem_available_bytes(mem_avail)) {
        if (bytes + headroom_bytes > mem_avail) {
            std::fprintf(stderr,
                "[l0xre_kv.mamba] host RAM guard: requested %.2f GiB + %.2f GiB headroom > %.2f GiB MemAvailable\n",
                double(bytes) / double(size_t(1) << 30),
                double(headroom_bytes) / double(size_t(1) << 30),
                double(mem_avail) / double(size_t(1) << 30));
            return L0XRE_ERR_OOM_HOST;
        }
    }

#if defined(__linux__)
    if (enable_thp) {
        const size_t align2m = size_t(2) << 20;
        const size_t map_bytes = (bytes + align2m - 1u) & ~(align2m - 1u);
        void * p = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
#if defined(MADV_HUGEPAGE)
            (void) madvise(p, map_bytes, MADV_HUGEPAGE);
#endif
            // Touch one byte per 2 MiB hugepage so kernel commits physical pages before register.
            char * cp = static_cast<char *>(p);
            for (size_t off = 0; off < map_bytes; off += align2m) {
                cp[off] = 0;
            }
            if (cudaHostRegister(p, map_bytes, cudaHostRegisterMapped) == cudaSuccess) {
                void * dev_p = nullptr;
                if (cudaHostGetDevicePointer(&dev_p, p, 0) == cudaSuccess) {
                    out.host_ptr = cp;
                    out.dev_ptr = static_cast<char *>(dev_p);
                    out.bytes = map_bytes;
                    out.mode = L0XRE_ALLOC_THP_SINGLE;
                    out.chunk_bytes = 0;
                    return L0XRE_OK;
                }
                (void) cudaHostUnregister(p);
            }
            (void) cudaGetLastError();

            // Fallback: chunked 2 GiB registrations over the single contiguous VA.
            bool ok = true;
            size_t registered = 0;
            while (registered < map_bytes) {
                const size_t len = std::min(kChunk2GiB, map_bytes - registered);
                if (cudaHostRegister(cp + registered, len, cudaHostRegisterMapped) != cudaSuccess) {
                    (void) cudaGetLastError();
                    ok = false;
                    break;
                }
                registered += len;
            }
            if (ok) {
                void * dev_p = nullptr;
                if (cudaHostGetDevicePointer(&dev_p, p, 0) == cudaSuccess) {
                    out.host_ptr = cp;
                    out.dev_ptr = static_cast<char *>(dev_p);
                    out.bytes = map_bytes;
                    out.mode = L0XRE_ALLOC_THP_CHUNKED;
                    out.chunk_bytes = kChunk2GiB;
                    return L0XRE_OK;
                }
            }
            for (size_t off = 0; off < registered; off += kChunk2GiB) {
                (void) cudaHostUnregister(cp + off);
            }
            (void) cudaGetLastError();
            (void) munmap(p, map_bytes);
        }
    }
#endif

    void * p = nullptr;
    if (cudaHostAlloc(&p, bytes, cudaHostAllocMapped) != cudaSuccess) {
        (void) cudaGetLastError();
        return L0XRE_ERR_OOM_HOST;
    }
    void * dev_p = nullptr;
    if (cudaHostGetDevicePointer(&dev_p, p, 0) != cudaSuccess) {
        (void) cudaFreeHost(p);
        (void) cudaGetLastError();
        return L0XRE_ERR_CUDA;
    }
    out.host_ptr = static_cast<char *>(p);
    out.dev_ptr = static_cast<char *>(dev_p);
    out.bytes = bytes;
    out.mode = L0XRE_ALLOC_CUDA_HOST;
    out.chunk_bytes = 0;
    return L0XRE_OK;
}

void mamba_free_host_region(l0xre_host_region & r) {
    if (!r.host_ptr) {
        return;
    }
    if (r.mode == L0XRE_ALLOC_CUDA_HOST) {
        (void) cudaFreeHost(r.host_ptr);
    } else {
        if (r.chunk_bytes > 0) {
            for (size_t off = 0; off < r.bytes; off += r.chunk_bytes) {
                (void) cudaHostUnregister(r.host_ptr + off);
            }
        } else {
            (void) cudaHostUnregister(r.host_ptr);
        }
        (void) cudaGetLastError();
#if defined(__linux__)
        (void) munmap(r.host_ptr, r.bytes);
#endif
    }
    r = l0xre_host_region{};
}

__device__ __forceinline__ void copy_block_slice_vec(
        const char * __restrict__ src_base,
        char * __restrict__ dst_base,
        size_t block_bytes,
        int32_t tile_idx,
        int32_t tiles_per_block) {
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(src_base) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst_base) & 15u) == 0u);
    if (aligned16) {
        const size_t total_vec = block_bytes >> 4;
        const size_t stride = size_t(tiles_per_block) * size_t(blockDim.x);
        const size_t start = size_t(tile_idx) * size_t(blockDim.x) + size_t(threadIdx.x);
        const int4 * s4 = reinterpret_cast<const int4 *>(src_base);
        int4 * d4 = reinterpret_cast<int4 *>(dst_base);
        for (size_t i = start; i < total_vec; i += stride) {
            d4[i] = s4[i];
        }
        if (tile_idx == 0) {
            const size_t tail_off = total_vec << 4;
            for (size_t b = tail_off + threadIdx.x; b < block_bytes; b += blockDim.x) {
                dst_base[b] = src_base[b];
            }
        }
    } else {
        const size_t stride = size_t(tiles_per_block) * size_t(blockDim.x);
        const size_t start = size_t(tile_idx) * size_t(blockDim.x) + size_t(threadIdx.x);
        for (size_t b = start; b < block_bytes; b += stride) {
            dst_base[b] = src_base[b];
        }
    }
}

// Batched block copy between VRAM slab and UVA host slab (direction selected by template).
// Grid: (tiles_per_block, num_pairs)
template <bool SRC_IS_VRAM, bool DST_IS_VRAM>
__global__ void __launch_bounds__(256, 4)
l0xre_mamba_transfer_batch_kernel(
        char * __restrict__ vram_slab,
        char * __restrict__ host_slab_dev,
        size_t block_bytes,
        int32_t num_vram_slots,
        int32_t num_logical_blocks,
        const int32_t * __restrict__ src_ids,
        const int32_t * __restrict__ dst_ids,
        int32_t num_pairs,
        int32_t tiles_per_block) {
    const int32_t pair = int32_t(blockIdx.y);
    if (pair >= num_pairs) {
        return;
    }
    const int32_t s_id = src_ids[pair];
    const int32_t d_id = dst_ids[pair];
    const int32_t s_lim = SRC_IS_VRAM ? num_vram_slots : num_logical_blocks;
    const int32_t d_lim = DST_IS_VRAM ? num_vram_slots : num_logical_blocks;
    if (s_id < 0 || s_id >= s_lim || d_id < 0 || d_id >= d_lim) {
        return;
    }
    const char * src_base = (SRC_IS_VRAM ? vram_slab : host_slab_dev) + size_t(s_id) * block_bytes;
    char * dst_base = (DST_IS_VRAM ? vram_slab : host_slab_dev) + size_t(d_id) * block_bytes;
    copy_block_slice_vec(src_base, dst_base, block_bytes, int32_t(blockIdx.x), tiles_per_block);
}

// General CoW block copy supporting arbitrary mix of VRAM/Host endpoints in one launch.
// Grid: (tiles_per_block, num_pairs)
__global__ void __launch_bounds__(256, 4)
l0xre_mamba_copy_mixed_kernel(
        char * __restrict__ vram_slab,
        char * __restrict__ host_slab_dev,
        size_t block_bytes,
        int32_t num_vram_slots,
        int32_t num_logical_blocks,
        const uint8_t * __restrict__ src_is_vram,
        const int32_t * __restrict__ src_ids,
        const uint8_t * __restrict__ dst_is_vram,
        const int32_t * __restrict__ dst_ids,
        int32_t num_pairs,
        int32_t tiles_per_block) {
    const int32_t pair = int32_t(blockIdx.y);
    if (pair >= num_pairs) {
        return;
    }
    const bool s_v = (src_is_vram[pair] != 0);
    const bool d_v = (dst_is_vram[pair] != 0);
    const int32_t s_id = src_ids[pair];
    const int32_t d_id = dst_ids[pair];
    if (s_id < 0 || s_id >= (s_v ? num_vram_slots : num_logical_blocks) ||
        d_id < 0 || d_id >= (d_v ? num_vram_slots : num_logical_blocks)) {
        return;
    }
    const char * src_base = (s_v ? vram_slab : host_slab_dev) + size_t(s_id) * block_bytes;
    char * dst_base = (d_v ? vram_slab : host_slab_dev) + size_t(d_id) * block_bytes;
    if (src_base == dst_base) {
        return;
    }
    copy_block_slice_vec(src_base, dst_base, block_bytes, int32_t(blockIdx.x), tiles_per_block);
}

int32_t compute_tiles_per_block(size_t block_bytes) {
    const size_t vecs = (block_bytes + 15u) >> 4;
    int32_t tiles = int32_t((vecs + 255u) / 256u);
    if (tiles < 1) tiles = 1;
    if (tiles > 16) tiles = 16;
    return tiles;
}

} // namespace

extern "C" {

l0xre_status_t l0xre_mamba_pool_create(
        int32_t device_id,
        int32_t num_logical_blocks,
        int32_t num_vram_slots,
        size_t block_bytes,
        void * d_vram_slab,
        size_t host_headroom_bytes,
        int32_t enable_thp,
        l0xre_mamba_pool_t ** out_pool) {
    if (!out_pool || !d_vram_slab || num_logical_blocks <= 0 || num_vram_slots <= 0 || block_bytes == 0) {
        return L0XRE_ERR_INVALID_ARG;
    }
    *out_pool = nullptr;
    if (cudaSetDevice(device_id) != cudaSuccess) {
        return L0XRE_ERR_CUDA;
    }

    auto * pool = new l0xre_mamba_pool();
    pool->device_id = device_id;
    pool->num_logical_blocks = num_logical_blocks;
    pool->num_vram_slots = num_vram_slots;
    pool->block_bytes = block_bytes;
    pool->vram_slab = static_cast<char *>(d_vram_slab);

    const size_t total_host = size_t(num_logical_blocks) * block_bytes;
    const size_t headroom = (host_headroom_bytes > 0) ? host_headroom_bytes : (size_t(2) << 30);
    const l0xre_status_t st = mamba_alloc_host_region(
        total_host, headroom, enable_thp != 0, pool->host_slab);
    if (st != L0XRE_OK) {
        delete pool;
        return st;
    }
    *out_pool = pool;
    return L0XRE_OK;
}

void l0xre_mamba_pool_destroy(l0xre_mamba_pool_t * pool) {
    if (!pool) {
        return;
    }
    (void) cudaSetDevice(pool->device_id);
    mamba_free_host_region(pool->host_slab);
    delete pool;
}

size_t l0xre_mamba_pool_host_bytes(const l0xre_mamba_pool_t * pool) {
    return pool ? pool->host_slab.bytes : 0;
}

l0xre_alloc_mode_t l0xre_mamba_pool_alloc_mode(const l0xre_mamba_pool_t * pool) {
    return pool ? pool->host_slab.mode : L0XRE_ALLOC_CUDA_HOST;
}

l0xre_status_t l0xre_mamba_pool_evict_d2h(
        l0xre_mamba_pool_t * pool,
        const int32_t * d_vram_slots,
        const int32_t * d_host_blocks,
        int32_t num_pairs,
        cudaStream_t stream) {
    if (!pool) return L0XRE_ERR_INVALID_ARG;
    if (num_pairs <= 0) return L0XRE_OK;
    if (!d_vram_slots || !d_host_blocks) return L0XRE_ERR_INVALID_ARG;
    const int32_t tiles = compute_tiles_per_block(pool->block_bytes);
    const dim3 grid(tiles, num_pairs, 1);
    l0xre_mamba_transfer_batch_kernel<true, false><<<grid, 256, 0, stream>>>(
        pool->vram_slab, pool->host_slab.dev_ptr, pool->block_bytes,
        pool->num_vram_slots, pool->num_logical_blocks,
        d_vram_slots, d_host_blocks, num_pairs, tiles);
    return (cudaGetLastError() == cudaSuccess) ? L0XRE_OK : L0XRE_ERR_CUDA;
}

l0xre_status_t l0xre_mamba_pool_load_h2d(
        l0xre_mamba_pool_t * pool,
        const int32_t * d_host_blocks,
        const int32_t * d_vram_slots,
        int32_t num_pairs,
        cudaStream_t stream) {
    if (!pool) return L0XRE_ERR_INVALID_ARG;
    if (num_pairs <= 0) return L0XRE_OK;
    if (!d_host_blocks || !d_vram_slots) return L0XRE_ERR_INVALID_ARG;
    const int32_t tiles = compute_tiles_per_block(pool->block_bytes);
    const dim3 grid(tiles, num_pairs, 1);
    l0xre_mamba_transfer_batch_kernel<false, true><<<grid, 256, 0, stream>>>(
        pool->vram_slab, pool->host_slab.dev_ptr, pool->block_bytes,
        pool->num_vram_slots, pool->num_logical_blocks,
        d_host_blocks, d_vram_slots, num_pairs, tiles);
    return (cudaGetLastError() == cudaSuccess) ? L0XRE_OK : L0XRE_ERR_CUDA;
}

l0xre_status_t l0xre_mamba_pool_copy_blocks(
        l0xre_mamba_pool_t * pool,
        const uint8_t * d_src_is_vram,
        const int32_t * d_src_ids,
        const uint8_t * d_dst_is_vram,
        const int32_t * d_dst_ids,
        int32_t num_pairs,
        cudaStream_t stream) {
    if (!pool) return L0XRE_ERR_INVALID_ARG;
    if (num_pairs <= 0) return L0XRE_OK;
    if (!d_src_is_vram || !d_src_ids || !d_dst_is_vram || !d_dst_ids) return L0XRE_ERR_INVALID_ARG;
    const int32_t tiles = compute_tiles_per_block(pool->block_bytes);
    const dim3 grid(tiles, num_pairs, 1);
    l0xre_mamba_copy_mixed_kernel<<<grid, 256, 0, stream>>>(
        pool->vram_slab, pool->host_slab.dev_ptr, pool->block_bytes,
        pool->num_vram_slots, pool->num_logical_blocks,
        d_src_is_vram, d_src_ids, d_dst_is_vram, d_dst_ids, num_pairs, tiles);
    return (cudaGetLastError() == cudaSuccess) ? L0XRE_OK : L0XRE_ERR_CUDA;
}

} // extern "C"
