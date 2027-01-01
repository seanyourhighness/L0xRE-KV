// Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
// Clean-room host-mapped KV pool allocator (THP + cudaHostRegister + chunked fallback)
// and 4-way set-associative VRAM hot cache lifecycle.

#include "l0xre_internal.cuh"
#include "wavefit_splitk.cuh"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

std::atomic<size_t> g_total_pinned_host_bytes{0};

// Reference-counted per-device shared Split-K scratch arena:
// All attention layers on a device execute sequentially on the model's forward stream,
// so sharing 1 pre-allocated Split-K scratch buffer across all layers saves ~(L-1)*24 MiB
// of precious GPU VRAM while keeping pointers stable for CUDA graph capture!
struct DeviceSplitKArena {
    float *  o = nullptr;
    float2 * ml = nullptr;
    size_t   o_cap = 0;
    size_t   ml_cap = 0;
    int      ref_count = 0;
    std::vector<l0xre_layer_pool_t *> attached_pools;
    // Prior allocations retired on growth and freed only when ref_count reaches 0, so
    // previously captured CUDA graphs referencing earlier arena pointers remain valid.
    std::vector<void *> retired_allocs;
};

std::mutex g_splitk_mutex;
std::unordered_map<int, DeviceSplitKArena> g_splitk_arenas;

void sync_attached_splitk_pools_locked(const DeviceSplitKArena & a) {
    for (l0xre_layer_pool_t * p : a.attached_pools) {
        if (p) {
            p->splitk_o = a.o;
            p->splitk_o_cap_floats = a.o_cap;
            p->splitk_ml = a.ml;
            p->splitk_ml_cap_elems = a.ml_cap;
        }
    }
}

l0xre_status_t acquire_shared_splitk(
        int device_id, l0xre_layer_pool_t * pool, size_t need_o, size_t need_ml,
        float *& out_o, size_t & out_o_cap,
        float2 *& out_ml, size_t & out_ml_cap,
        size_t & out_new_vram_bytes) {
    out_new_vram_bytes = 0;
    std::lock_guard<std::mutex> lk(g_splitk_mutex);
    const bool existed = (g_splitk_arenas.find(device_id) != g_splitk_arenas.end());
    DeviceSplitKArena & a = g_splitk_arenas[device_id];
    const size_t prev_bytes = a.o_cap * sizeof(float) + a.ml_cap * sizeof(float2);

    // Stage both replacement allocations before publishing either so partial OOM never
    // strands device memory or leaves a zero-reference arena entry holding live buffers.
    float * new_o = nullptr;
    size_t alloc_o = a.o_cap;
    if (need_o > a.o_cap) {
        alloc_o = std::max(need_o, a.o_cap * 2u);
        if (cudaMalloc(&new_o, alloc_o * sizeof(float)) != cudaSuccess) {
            (void) cudaGetLastError();
            if (!existed && a.ref_count == 0) {
                g_splitk_arenas.erase(device_id);
            }
            return L0XRE_ERR_OOM_DEVICE;
        }
    }
    float2 * new_ml = nullptr;
    size_t alloc_ml = a.ml_cap;
    if (need_ml > a.ml_cap) {
        alloc_ml = std::max(need_ml, a.ml_cap * 2u);
        if (cudaMalloc(&new_ml, alloc_ml * sizeof(float2)) != cudaSuccess) {
            (void) cudaGetLastError();
            if (new_o) {
                (void) cudaFree(new_o);
            }
            if (!existed && a.ref_count == 0) {
                g_splitk_arenas.erase(device_id);
            }
            return L0XRE_ERR_OOM_DEVICE;
        }
    }

    bool grew = false;
    if (new_o) {
        if (a.o) {
            a.retired_allocs.push_back(a.o);
        }
        a.o = new_o;
        a.o_cap = alloc_o;
        grew = true;
    }
    if (new_ml) {
        if (a.ml) {
            a.retired_allocs.push_back(a.ml);
        }
        a.ml = new_ml;
        a.ml_cap = alloc_ml;
        grew = true;
    }
    a.ref_count += 1;
    if (pool) {
        a.attached_pools.push_back(pool);
        pool->splitk_attached = true;
    }
    if (grew) {
        sync_attached_splitk_pools_locked(a);
    }
    const size_t cur_bytes = a.o_cap * sizeof(float) + a.ml_cap * sizeof(float2);
    if (cur_bytes > prev_bytes) {
        out_new_vram_bytes = cur_bytes - prev_bytes;
    }
    out_o = a.o;
    out_o_cap = a.o_cap;
    out_ml = a.ml;
    out_ml_cap = a.ml_cap;
    return L0XRE_OK;
}

void release_shared_splitk(int device_id, l0xre_layer_pool_t * pool) {
    std::lock_guard<std::mutex> lk(g_splitk_mutex);
    auto it = g_splitk_arenas.find(device_id);
    if (it == g_splitk_arenas.end()) {
        return;
    }
    DeviceSplitKArena & a = it->second;
    if (pool) {
        auto & v = a.attached_pools;
        v.erase(std::remove(v.begin(), v.end(), pool), v.end());
        pool->splitk_attached = false;
    }
    if (a.ref_count > 0) {
        a.ref_count -= 1;
    }
    if (a.ref_count == 0) {
        if (a.o)  (void) cudaFree(a.o);
        if (a.ml) (void) cudaFree(a.ml);
        for (void * old_ptr : a.retired_allocs) {
            if (old_ptr) {
                (void) cudaFree(old_ptr);
            }
        }
        a.retired_allocs.clear();
        g_splitk_arenas.erase(it);
    }
}

bool read_mem_available_bytes(size_t & out_bytes) {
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

l0xre_status_t alloc_host_mapped_region(
        size_t bytes,
        size_t headroom_bytes,
        bool enable_thp,
        l0xre_host_region & out) {
    out = l0xre_host_region{};
    if (bytes == 0) {
        return L0XRE_ERR_INVALID_ARG;
    }

    size_t mem_avail = 0;
    if (read_mem_available_bytes(mem_avail)) {
        const size_t need = bytes + headroom_bytes;
        if (need > mem_avail) {
            std::fprintf(stderr,
                "[l0xre_kv] host RAM guard: requested %.2f GiB + %.2f GiB headroom > %.2f GiB MemAvailable\n",
                double(bytes) / double(size_t(1) << 30),
                double(headroom_bytes) / double(size_t(1) << 30),
                double(mem_avail) / double(size_t(1) << 30));
            return L0XRE_ERR_OOM_HOST;
        }
    }

    bool registered = false;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (enable_thp && bytes >= (2u << 20)) {
        void * ptr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ptr != MAP_FAILED) {
            (void) madvise(ptr, bytes, MADV_HUGEPAGE);
            if (cudaHostRegister(ptr, bytes, cudaHostRegisterMapped) == cudaSuccess) {
                out.host_ptr = static_cast<char *>(ptr);
                out.mode = L0XRE_ALLOC_THP_SINGLE;
                out.chunk_bytes = 0;
                registered = true;
            } else {
                (void) cudaGetLastError();
                constexpr size_t chunk_sz = size_t(2) << 30;
                if (bytes > chunk_sz) {
                    size_t done = 0;
                    bool ok = true;
                    char * base_dev = nullptr;
                    while (done < bytes) {
                        const size_t n = std::min(chunk_sz, bytes - done);
                        char * chunk_host = static_cast<char *>(ptr) + done;
                        if (cudaHostRegister(chunk_host, n, cudaHostRegisterMapped) != cudaSuccess) {
                            (void) cudaGetLastError();
                            ok = false;
                            break;
                        }
                        void * chunk_dev = nullptr;
                        if (cudaHostGetDevicePointer(&chunk_dev, chunk_host, 0) != cudaSuccess || !chunk_dev) {
                            (void) cudaGetLastError();
                            (void) cudaHostUnregister(chunk_host);
                            (void) cudaGetLastError();
                            ok = false;
                            break;
                        }
                        if (done == 0) {
                            base_dev = static_cast<char *>(chunk_dev);
                        } else if (static_cast<char *>(chunk_dev) != base_dev + done) {
                            (void) cudaHostUnregister(chunk_host);
                            (void) cudaGetLastError();
                            ok = false;
                            break;
                        }
                        done += n;
                    }
                    if (ok) {
                        out.host_ptr = static_cast<char *>(ptr);
                        out.mode = L0XRE_ALLOC_THP_CHUNKED;
                        out.chunk_bytes = chunk_sz;
                        registered = true;
                    } else {
                        for (size_t off = 0; off < done; off += chunk_sz) {
                            (void) cudaHostUnregister(static_cast<char *>(ptr) + off);
                        }
                        (void) cudaGetLastError();
                    }
                }
            }
            if (!registered) {
                munmap(ptr, bytes);
            }
        }
    }
#else
    (void) enable_thp;
#endif

    if (!registered) {
        if (cudaHostAlloc(reinterpret_cast<void **>(&out.host_ptr), bytes, cudaHostAllocMapped) != cudaSuccess) {
            (void) cudaGetLastError();
            return L0XRE_ERR_OOM_HOST;
        }
        out.mode = L0XRE_ALLOC_CUDA_HOST;
        out.chunk_bytes = 0;
        std::memset(out.host_ptr, 0, bytes);
    }

    void * dev = nullptr;
    if (cudaHostGetDevicePointer(&dev, out.host_ptr, 0) != cudaSuccess || !dev) {
        (void) cudaGetLastError();
        if (out.mode == L0XRE_ALLOC_CUDA_HOST) {
            (void) cudaFreeHost(out.host_ptr);
        } else {
#if defined(__linux__)
            if (out.chunk_bytes > 0) {
                for (size_t off = 0; off < bytes; off += out.chunk_bytes) {
                    (void) cudaHostUnregister(out.host_ptr + off);
                }
            } else {
                (void) cudaHostUnregister(out.host_ptr);
            }
            munmap(out.host_ptr, bytes);
#endif
        }
        out = l0xre_host_region{};
        return L0XRE_ERR_CUDA;
    }

    out.dev_ptr = static_cast<char *>(dev);
    out.bytes = bytes;
    g_total_pinned_host_bytes.fetch_add(bytes, std::memory_order_relaxed);
    return L0XRE_OK;
}

void free_host_mapped_region(l0xre_host_region & reg) {
    if (!reg.host_ptr) {
        return;
    }
    if (reg.mode == L0XRE_ALLOC_CUDA_HOST) {
        (void) cudaFreeHost(reg.host_ptr);
    } else {
#if defined(__linux__)
        if (reg.chunk_bytes > 0) {
            for (size_t off = 0; off < reg.bytes; off += reg.chunk_bytes) {
                (void) cudaHostUnregister(reg.host_ptr + off);
            }
        } else {
            (void) cudaHostUnregister(reg.host_ptr);
        }
        munmap(reg.host_ptr, reg.bytes);
#endif
    }
    (void) cudaGetLastError();
    g_total_pinned_host_bytes.fetch_sub(reg.bytes, std::memory_order_relaxed);
    reg = l0xre_host_region{};
}

__global__ void l0xre_init_landmarks_kernel(__half * k_min, __half * k_max, size_t n_elems) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_elems) {
        k_min[i] = __float2half(65504.0f);
        k_max[i] = __float2half(-65504.0f);
    }
}

__global__ void l0xre_invalidate_blocks_kernel(
        int32_t * __restrict__ hot_tags,
        const int32_t * __restrict__ block_ids,
        int32_t num_ids,
        int32_t pin_blocks,
        int32_t num_sets,
        int32_t hot_ways) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_ids) {
        return;
    }
    const int32_t blk = block_ids[i];
    if (blk < 0 || blk > L0XRE_MAX_BLOCK_ID) {
        return;
    }
    if (blk < pin_blocks) {
        hot_tags[blk] = L0XRE_TAG_EMPTY;
        return;
    }
    if (num_sets <= 0) {
        return;
    }
    const int32_t base = l0xre_set_base(blk, pin_blocks, num_sets, hot_ways);
    for (int w = 0; w < hot_ways; ++w) {
        const int32_t t = hot_tags[base + w];
        if (t >= 0 && l0xre_tag_blk(t) == blk) {
            hot_tags[base + w] = L0XRE_TAG_EMPTY;
        }
    }
}

__device__ __forceinline__ int32_t l0xre_find_hot_slot_ro(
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

__global__ void l0xre_copy_blocks_kernel(
        const int32_t * __restrict__ src_blocks,
        const int32_t * __restrict__ dst_blocks,
        int32_t num_pairs,
        int32_t num_blocks,
        size_t page_bytes,
        int32_t lm_elems_per_block,
        char * __restrict__ host_k_dev,
        char * __restrict__ host_v_dev,
        char * __restrict__ hot_k,
        char * __restrict__ hot_v,
        const int32_t * __restrict__ hot_tags,
        int32_t pin_blocks,
        int32_t num_sets,
        int32_t hot_ways,
        __half * __restrict__ k_min,
        __half * __restrict__ k_max) {
    const int32_t pair_idx = blockIdx.x;
    if (pair_idx >= num_pairs) {
        return;
    }
    const int32_t src_blk = src_blocks[pair_idx];
    const int32_t dst_blk = dst_blocks[pair_idx];
    if (src_blk < 0 || src_blk >= num_blocks ||
        dst_blk < 0 || dst_blk >= num_blocks ||
        src_blk == dst_blk) {
        return;
    }

    __shared__ int32_t s_src_hot;
    __shared__ int32_t s_dst_hot;
    if (threadIdx.x == 0) {
        s_src_hot = l0xre_find_hot_slot_ro(hot_tags, src_blk, pin_blocks, num_sets, hot_ways);
        s_dst_hot = l0xre_find_hot_slot_ro(hot_tags, dst_blk, pin_blocks, num_sets, hot_ways);
    }
    __syncthreads();

    const int32_t src_hot = s_src_hot;
    const int32_t dst_hot = s_dst_hot;

    const char * src_k_ptr = (src_hot >= 0)
            ? (hot_k + size_t(src_hot) * page_bytes)
            : (host_k_dev + size_t(src_blk) * page_bytes);
    const char * src_v_ptr = (src_hot >= 0)
            ? (hot_v + size_t(src_hot) * page_bytes)
            : (host_v_dev + size_t(src_blk) * page_bytes);

    char * dst_k_host = host_k_dev + size_t(dst_blk) * page_bytes;
    char * dst_v_host = host_v_dev + size_t(dst_blk) * page_bytes;
    char * dst_k_hot  = (dst_hot >= 0) ? (hot_k + size_t(dst_hot) * page_bytes) : nullptr;
    char * dst_v_hot  = (dst_hot >= 0) ? (hot_v + size_t(dst_hot) * page_bytes) : nullptr;

    // page_bytes is guaranteed 16-byte aligned by l0xre_kv_page_bytes().
    const size_t n_vec = page_bytes / sizeof(uint4);
    const uint4 * sk = reinterpret_cast<const uint4 *>(src_k_ptr);
    const uint4 * sv = reinterpret_cast<const uint4 *>(src_v_ptr);
    uint4 * dkh = reinterpret_cast<uint4 *>(dst_k_host);
    uint4 * dvh = reinterpret_cast<uint4 *>(dst_v_host);
    uint4 * dkv = reinterpret_cast<uint4 *>(dst_k_hot);
    uint4 * dvv = reinterpret_cast<uint4 *>(dst_v_hot);

    for (size_t i = threadIdx.x; i < n_vec; i += blockDim.x) {
        const uint4 vk = sk[i];
        const uint4 vv = sv[i];
        dkh[i] = vk;
        dvh[i] = vv;
        if (dkv) {
            dkv[i] = vk;
            dvv[i] = vv;
        }
    }

    if (k_min && k_max && lm_elems_per_block > 0) {
        const size_t sb = size_t(src_blk) * size_t(lm_elems_per_block);
        const size_t db = size_t(dst_blk) * size_t(lm_elems_per_block);
        for (int32_t i = threadIdx.x; i < lm_elems_per_block; i += blockDim.x) {
            k_min[db + i] = k_min[sb + i];
            k_max[db + i] = k_max[sb + i];
        }
    }
}

__global__ void l0xre_probe_native_fp4_ptx_kernel(int32_t * out_flag) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
        *out_flag = 1;
#else
        *out_flag = 0;
#endif
    }
}

} // namespace

extern "C" {

int32_t l0xre_has_native_fp4_ptx(int32_t device_id) {
    if (cudaSetDevice(device_id) != cudaSuccess) {
        return 0;
    }
    int32_t * d_flag = nullptr;
    if (cudaMalloc(&d_flag, sizeof(int32_t)) != cudaSuccess) {
        return 0;
    }
    l0xre_probe_native_fp4_ptx_kernel<<<1, 1>>>(d_flag);
    int32_t h_flag = 0;
    if (cudaMemcpy(&h_flag, d_flag, sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        h_flag = 0;
    }
    cudaFree(d_flag);
    return h_flag;
}

int32_t l0xre_wavefit_select_splits(
        int32_t base_ctas,
        int32_t work_units,
        int32_t min_work_per_split,
        int32_t max_splits,
        int32_t wave_capacity_ctas,
        int32_t require_pow2,
        int32_t min_splits) {
    return l0xre_wavefit_select_splits_impl(
        base_ctas,
        work_units,
        min_work_per_split,
        max_splits,
        wave_capacity_ctas,
        require_pow2,
        min_splits);
}

size_t l0xre_kv_head_row_bytes(l0xre_kv_format_t fmt, int32_t head_dim) {
    switch (fmt) {
        case L0XRE_KV_FMT_BF16:
            return size_t(head_dim) * 2u;
        case L0XRE_KV_FMT_FP8_E4M3:
            return l0xre_align16(size_t(head_dim) + sizeof(float));
        case L0XRE_KV_FMT_Q4_0:
            return size_t(head_dim / 32) * sizeof(l0xre_q4_0_block);
        case L0XRE_KV_FMT_NVFP4:
            return size_t(head_dim / 2) + size_t(head_dim / 16);
        case L0XRE_KV_FMT_NVFP4_SCALED:
            return size_t(head_dim / 2) + size_t(head_dim / 16) + sizeof(float);
        default:
            return 0;
    }
}

size_t l0xre_kv_page_bytes(l0xre_kv_format_t fmt, int32_t block_size, int32_t num_kv_heads, int32_t head_dim) {
    const size_t row_b = l0xre_kv_head_row_bytes(fmt, head_dim);
    return l0xre_align16(size_t(block_size) * size_t(num_kv_heads) * row_b);
}

l0xre_status_t l0xre_layer_pool_create(const l0xre_layer_config_t * cfg, l0xre_layer_pool_t ** out_pool) {
    if (!cfg || !out_pool) {
        return L0XRE_ERR_INVALID_ARG;
    }
    *out_pool = nullptr;

    if (cfg->num_blocks <= 0 || cfg->num_blocks > L0XRE_MAX_BLOCK_ID ||
        cfg->block_size <= 0 || cfg->block_size > 4096 ||
        cfg->num_kv_heads <= 0 ||
        (cfg->head_dim != 64 && cfg->head_dim != 128 && cfg->head_dim != 256)) {
        return L0XRE_ERR_INVALID_ARG;
    }
    const size_t row_b = l0xre_kv_head_row_bytes(cfg->kv_format, cfg->head_dim);
    if (row_b == 0) {
        return L0XRE_ERR_UNSUPPORTED;
    }

    if (cudaSetDevice(cfg->device_id) != cudaSuccess) {
        return L0XRE_ERR_CUDA;
    }

    auto * pool = new l0xre_layer_pool();
    pool->cfg = *cfg;
    pool->head_row_bytes = row_b;
    pool->page_bytes = l0xre_kv_page_bytes(cfg->kv_format, cfg->block_size, cfg->num_kv_heads, cfg->head_dim);

    const int32_t ways = (cfg->hot_ways == 1 || cfg->hot_ways == 2 || cfg->hot_ways == 4) ? cfg->hot_ways : 4;
    pool->hot_ways = ways;
    int32_t req_hot = std::min(std::max(cfg->hot_blocks, 0), cfg->num_blocks);
    int32_t req_pin = std::min(std::max(cfg->pin_blocks, 0), req_hot);
    int32_t dyn = req_hot - req_pin;
    pool->num_sets = dyn / ways;
    pool->pin_blocks = req_pin;
    pool->hot_blocks = req_pin + pool->num_sets * ways;
    pool->promote_max_queue = cfg->promote_max_queue > 0 ? cfg->promote_max_queue : 4096;

    const size_t host_slab_bytes = size_t(cfg->num_blocks) * pool->page_bytes;
    const size_t headroom = cfg->host_headroom_bytes > 0 ? cfg->host_headroom_bytes : (size_t(2) << 30);

    // Check total headroom for BOTH K and V before allocating K
    l0xre_status_t st = alloc_host_mapped_region(
            host_slab_bytes, headroom + host_slab_bytes, cfg->enable_thp != 0, pool->host_k);
    if (st != L0XRE_OK) {
        l0xre_layer_pool_destroy(pool);
        return st;
    }
    st = alloc_host_mapped_region(
            host_slab_bytes, headroom, cfg->enable_thp != 0, pool->host_v);
    if (st != L0XRE_OK) {
        l0xre_layer_pool_destroy(pool);
        return st;
    }

    // Allocate 4-way VRAM hot cache + compact promotion queue
    if (pool->hot_blocks > 0) {
        const size_t hot_slab_bytes = size_t(pool->hot_blocks) * pool->page_bytes;
        const size_t tag_bytes = size_t(pool->hot_blocks) * sizeof(int32_t);
        pool->promote_bm_words = (pool->hot_blocks + 31) / 32;
        const size_t bm_bytes = size_t(pool->promote_bm_words) * sizeof(uint32_t);
        const size_t q_bytes = size_t(pool->promote_max_queue) * sizeof(int32_t);

        if (cudaMalloc(&pool->hot_k, hot_slab_bytes) != cudaSuccess ||
            cudaMalloc(&pool->hot_v, hot_slab_bytes) != cudaSuccess ||
            cudaMalloc(&pool->hot_tags, tag_bytes) != cudaSuccess ||
            cudaMalloc(&pool->promote_bm, bm_bytes) != cudaSuccess ||
            cudaMalloc(&pool->promote_count, sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&pool->promote_slots, q_bytes) != cudaSuccess ||
            cudaMalloc(&pool->promote_blocks, q_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            l0xre_layer_pool_destroy(pool);
            return L0XRE_ERR_OOM_DEVICE;
        }
        (void) cudaMemset(pool->hot_tags, 0xFF, tag_bytes); // -1 = empty
        (void) cudaMemset(pool->promote_bm, 0, bm_bytes);
        (void) cudaMemset(pool->promote_count, 0, sizeof(int32_t));
        pool->total_vram_bytes += 2 * hot_slab_bytes + tag_bytes + bm_bytes + 2 * q_bytes + sizeof(int32_t);
    }

    // Allocate universal per-page key landmarks in VRAM
    if (cfg->enable_landmarks) {
        const size_t lm_elems = size_t(cfg->num_blocks) * size_t(cfg->num_kv_heads) * size_t(cfg->head_dim);
        const size_t lm_bytes = lm_elems * sizeof(__half);
        if (cudaMalloc(&pool->k_min, lm_bytes) != cudaSuccess ||
            cudaMalloc(&pool->k_max, lm_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            l0xre_layer_pool_destroy(pool);
            return L0XRE_ERR_OOM_DEVICE;
        }
        const int threads = 256;
        const int blocks = int((lm_elems + threads - 1) / threads);
        l0xre_init_landmarks_kernel<<<blocks, threads>>>(pool->k_min, pool->k_max, lm_elems);
        (void) cudaDeviceSynchronize();
        pool->total_vram_bytes += 2 * lm_bytes;
    }

    // Acquire per-device shared Split-K scratch arena ONCE at pool creation so CUDA graph
    // capture never reallocates AND multi-layer models share 1 scratch buffer (~200+ MiB VRAM saved).
    {
        const size_t est_q_heads = std::max<size_t>(size_t(cfg->num_kv_heads) * 16u, 32u);
        const size_t init_ml = size_t(1024u) * est_q_heads;
        const size_t init_o = init_ml * size_t(cfg->head_dim);
        size_t added_vram = 0;
        l0xre_status_t sk_st = acquire_shared_splitk(
            cfg->device_id, pool, init_o, init_ml,
            pool->splitk_o, pool->splitk_o_cap_floats,
            pool->splitk_ml, pool->splitk_ml_cap_elems,
            added_vram);
        if (sk_st != L0XRE_OK) {
            l0xre_layer_pool_destroy(pool);
            return sk_st;
        }
        pool->total_vram_bytes += added_vram;
    }

    // Allocate hot-cache stats in device VRAM (avoids PCIe atomic stalls during kv_write / attention)
    if (cfg->enable_stats) {
        if (cudaMalloc(&pool->stats_dev, sizeof(l0xre_hot_stats_t)) != cudaSuccess) {
            (void) cudaGetLastError();
            l0xre_layer_pool_destroy(pool);
            return L0XRE_ERR_OOM_DEVICE;
        }
        (void) cudaMemset(pool->stats_dev, 0, sizeof(l0xre_hot_stats_t));
        pool->stats_host = nullptr;
        pool->total_vram_bytes += sizeof(l0xre_hot_stats_t);
    }

    // Cache GPU SM count & compiled attention kernel wave capacities once for WaveFit auto Split-K
    int sm_cnt = 0;
    if (cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, cfg->device_id) != cudaSuccess || sm_cnt <= 0) {
        (void) cudaGetLastError();
        sm_cnt = 64;
    }
    pool->sm_count = sm_cnt;
    pool->wave_cap_sparse = l0xre_query_sparse_attn_wave_capacity(pool);
    pool->wave_cap_tok = l0xre_query_token_attn_wave_capacity(pool, false);
    pool->wave_cap_spec = l0xre_query_token_attn_wave_capacity(pool, true);

    *out_pool = pool;
    return L0XRE_OK;
}

void l0xre_layer_pool_destroy(l0xre_layer_pool_t * pool) {
    if (!pool) {
        return;
    }
    (void) cudaSetDevice(pool->cfg.device_id);
    if (pool->hot_k)          (void) cudaFree(pool->hot_k);
    if (pool->hot_v)          (void) cudaFree(pool->hot_v);
    if (pool->hot_tags)       (void) cudaFree(pool->hot_tags);
    if (pool->promote_bm)     (void) cudaFree(pool->promote_bm);
    if (pool->promote_count)  (void) cudaFree(pool->promote_count);
    if (pool->promote_slots)  (void) cudaFree(pool->promote_slots);
    if (pool->promote_blocks) (void) cudaFree(pool->promote_blocks);
    if (pool->k_min)          (void) cudaFree(pool->k_min);
    if (pool->k_max)          (void) cudaFree(pool->k_max);
    if (pool->splitk_attached || pool->splitk_o || pool->splitk_ml) {
        release_shared_splitk(pool->cfg.device_id, pool);
        pool->splitk_o = nullptr;
        pool->splitk_ml = nullptr;
        pool->splitk_o_cap_floats = 0;
        pool->splitk_ml_cap_elems = 0;
    }
    if (pool->selector_scores)(void) cudaFree(pool->selector_scores);
    if (pool->stats_dev)      (void) cudaFree(pool->stats_dev);
    if (pool->stats_host)     (void) cudaFreeHost(pool->stats_host);
    free_host_mapped_region(pool->host_k);
    free_host_mapped_region(pool->host_v);
    delete pool;
}

void * l0xre_layer_pool_k_host_ptr(const l0xre_layer_pool_t * pool) { return pool ? pool->host_k.host_ptr : nullptr; }
void * l0xre_layer_pool_v_host_ptr(const l0xre_layer_pool_t * pool) { return pool ? pool->host_v.host_ptr : nullptr; }
void * l0xre_layer_pool_k_dev_ptr(const l0xre_layer_pool_t * pool)  { return pool ? pool->host_k.dev_ptr : nullptr; }
void * l0xre_layer_pool_v_dev_ptr(const l0xre_layer_pool_t * pool)  { return pool ? pool->host_v.dev_ptr : nullptr; }
size_t l0xre_layer_pool_host_bytes(const l0xre_layer_pool_t * pool) { return pool ? (pool->host_k.bytes + pool->host_v.bytes) : 0; }
size_t l0xre_layer_pool_vram_bytes(const l0xre_layer_pool_t * pool) { return pool ? pool->total_vram_bytes : 0; }
l0xre_alloc_mode_t l0xre_layer_pool_alloc_mode(const l0xre_layer_pool_t * pool) {
    return pool ? pool->host_k.mode : L0XRE_ALLOC_CUDA_HOST;
}

l0xre_status_t l0xre_layer_pool_get_stats(const l0xre_layer_pool_t * pool, l0xre_hot_stats_t * out) {
    if (!pool || !out) {
        return L0XRE_ERR_INVALID_ARG;
    }
    if (!pool->stats_dev) {
        std::memset(out, 0, sizeof(*out));
        return L0XRE_OK;
    }
    if (cudaMemcpy(out, pool->stats_dev, sizeof(l0xre_hot_stats_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return L0XRE_ERR_CUDA;
    }
    return L0XRE_OK;
}

l0xre_status_t l0xre_layer_pool_reset_stats(l0xre_layer_pool_t * pool) {
    if (!pool) {
        return L0XRE_ERR_INVALID_ARG;
    }
    if (pool->stats_dev) {
        if (cudaMemset(pool->stats_dev, 0, sizeof(l0xre_hot_stats_t)) != cudaSuccess) {
            (void) cudaGetLastError();
            return L0XRE_ERR_CUDA;
        }
    }
    return L0XRE_OK;
}

l0xre_status_t l0xre_layer_pool_invalidate_blocks(
        l0xre_layer_pool_t * pool,
        const int32_t * d_block_ids,
        int32_t num_ids,
        cudaStream_t stream) {
    if (!pool || (num_ids > 0 && !d_block_ids)) {
        return L0XRE_ERR_INVALID_ARG;
    }
    if (num_ids <= 0 || pool->hot_blocks <= 0) {
        return L0XRE_OK;
    }
    const int threads = 256;
    const int blocks = (num_ids + threads - 1) / threads;
    l0xre_invalidate_blocks_kernel<<<blocks, threads, 0, stream>>>(
            pool->hot_tags, d_block_ids, num_ids,
            pool->pin_blocks, pool->num_sets, pool->hot_ways);
    return cudaGetLastError() == cudaSuccess ? L0XRE_OK : L0XRE_ERR_CUDA;
}

l0xre_status_t l0xre_layer_pool_copy_blocks(
        l0xre_layer_pool_t * pool,
        const int32_t * d_src_blocks,
        const int32_t * d_dst_blocks,
        int32_t num_pairs,
        cudaStream_t stream) {
    if (!pool || (num_pairs > 0 && (!d_src_blocks || !d_dst_blocks))) {
        return L0XRE_ERR_INVALID_ARG;
    }
    if (num_pairs <= 0) {
        return L0XRE_OK;
    }
    const int32_t lm_elems = (pool->k_min && pool->k_max)
            ? (pool->cfg.num_kv_heads * pool->cfg.head_dim)
            : 0;
    constexpr int threads = 256;
    l0xre_copy_blocks_kernel<<<num_pairs, threads, 0, stream>>>(
            d_src_blocks, d_dst_blocks, num_pairs,
            pool->cfg.num_blocks, pool->page_bytes, lm_elems,
            pool->host_k.dev_ptr, pool->host_v.dev_ptr,
            pool->hot_k, pool->hot_v, pool->hot_tags,
            pool->pin_blocks, pool->num_sets, pool->hot_ways,
            pool->k_min, pool->k_max);
    return cudaGetLastError() == cudaSuccess ? L0XRE_OK : L0XRE_ERR_CUDA;
}

} // extern "C"

l0xre_status_t l0xre_ensure_splitk_scratch(
        l0xre_layer_pool_t * pool, size_t need_o_floats, size_t need_ml_elems) {
    if (need_o_floats <= pool->splitk_o_cap_floats &&
        need_ml_elems <= pool->splitk_ml_cap_elems) {
        return L0XRE_OK;
    }
    std::lock_guard<std::mutex> lk(g_splitk_mutex);
    DeviceSplitKArena & a = g_splitk_arenas[pool->cfg.device_id];
    // Stage both replacement allocations before mutating the shared arena
    float * new_o = nullptr;
    size_t alloc_floats = a.o_cap;
    if (need_o_floats > a.o_cap) {
        alloc_floats = std::max(need_o_floats, std::max(a.o_cap * 2u, need_o_floats + (need_o_floats >> 2)));
        if (cudaMalloc(&new_o, alloc_floats * sizeof(float)) != cudaSuccess) {
            (void) cudaGetLastError();
            return L0XRE_ERR_OOM_DEVICE;
        }
    }
    float2 * new_ml = nullptr;
    size_t alloc_elems = a.ml_cap;
    if (need_ml_elems > a.ml_cap) {
        alloc_elems = std::max(need_ml_elems, std::max(a.ml_cap * 2u, need_ml_elems + (need_ml_elems >> 2)));
        if (cudaMalloc(&new_ml, alloc_elems * sizeof(float2)) != cudaSuccess) {
            (void) cudaGetLastError();
            if (new_o) {
                (void) cudaFree(new_o);
            }
            return L0XRE_ERR_OOM_DEVICE;
        }
    }
    if (new_o) {
        if (a.o) {
            a.retired_allocs.push_back(a.o);
        }
        a.o = new_o;
        a.o_cap = alloc_floats;
    }
    if (new_ml) {
        if (a.ml) {
            a.retired_allocs.push_back(a.ml);
        }
        a.ml = new_ml;
        a.ml_cap = alloc_elems;
    }
    sync_attached_splitk_pools_locked(a);
    return L0XRE_OK;
}

l0xre_status_t l0xre_ensure_selector_scratch(
        l0xre_layer_pool_t * pool, size_t need_floats) {
    if (need_floats > pool->selector_scores_cap_floats) {
        if (pool->selector_scores) {
            (void) cudaFree(pool->selector_scores);
            pool->selector_scores = nullptr;
            pool->selector_scores_cap_floats = 0;
        }
        const size_t alloc_floats = std::max(need_floats, need_floats + (need_floats >> 2));
        if (cudaMalloc(&pool->selector_scores, alloc_floats * sizeof(float)) != cudaSuccess) {
            (void) cudaGetLastError();
            return L0XRE_ERR_OOM_DEVICE;
        }
        pool->selector_scores_cap_floats = alloc_floats;
    }
    return L0XRE_OK;
}
