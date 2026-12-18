// Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
// Clean-room 4-way set-associative host-RAM cache + persistent parallel pread pool
// for disk-offloaded embedding rows.

#include "ple_fast_gather.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

constexpr size_t PLE_WAYS = 4;
constexpr size_t PLE_PAGE_SIZE = 4096;

inline uint64_t make_tag(int32_t fd, int64_t offset) {
    // Bit 63 = valid, bits 48..62 = fd (15 bits), bits 0..47 = byte offset (up to 256 TB)
    return (1ULL << 63)
        | (uint64_t(uint32_t(fd) & 0x7FFFU) << 48)
        | (uint64_t(offset) & 0x0000FFFFFFFFFFFFULL);
}

inline size_t hash_set(int32_t fd, int64_t offset, size_t set_mask) {
    uint64_t x = (uint64_t(offset) >> 4) ^ (uint64_t(uint32_t(fd)) * 0x9E3779B97F4A7C15ULL);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return size_t(x) & set_mask;
}

inline bool pread_full(int fd, uint8_t * dst, size_t len, off_t off) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = ::pread(fd, dst + done, len - done, off + off_t(done));
        if (n <= 0) {
            return false;
        }
        done += size_t(n);
    }
    return true;
}

struct MissJob {
    int64_t row_idx;
    int32_t fd;
    int64_t offset;
    size_t  set_idx;
    uint64_t tag;
};

struct MmapRegion {
    const uint8_t * base = nullptr;
    size_t length = 0;
};

} // namespace

struct l0xre_ple_cache_t {
    size_t row_bytes = 0;
    size_t num_sets = 0;
    size_t set_mask = 0;
    size_t capacity_rows = 0;

    std::vector<uint64_t> tags;
    std::vector<uint8_t>  clock_hand;
    uint8_t * data = nullptr;
    size_t    data_bytes = 0;

    std::atomic<uint64_t> hits{0};
    std::atomic<uint64_t> misses{0};

    // Zero-syscall mmap cache for checkpoint shard files (shares OS page cache)
    std::unordered_map<int32_t, MmapRegion> mmap_regions;
    std::vector<const uint8_t *> shard_ptrs;
    std::vector<size_t> shard_avail_bytes;
    int64_t cached_num_fds = 0;
    uint64_t mmap_calls = 0;
    int64_t last_mmap_us = 1000;

    // Persistent worker pool for parallel pread / cold mmap page faults
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    bool stop = false;
    uint64_t gen = 0;
    int active_workers = 0;

    int job_mode = 0; // 0 = pread MissJob, 1 = mmap direct gather
    const MissJob * cur_jobs = nullptr;
    size_t cur_num_jobs = 0;
    uint8_t * cur_out = nullptr;
    const int64_t * cur_ids = nullptr;
    int64_t cur_num_ids = 0;
    int64_t cur_shard_size = 0;
    int64_t cur_vocab_size = 0;
    std::atomic<size_t> next_job{0};
    std::atomic<int> io_error{0};

    // Scratch buffer reused across calls (caller is serialized under vLLM engine step)
    std::vector<MissJob> miss_buf;

    ~l0xre_ple_cache_t() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            ++gen;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            if (t.joinable()) {
                t.join();
            }
        }
        for (auto & kv : mmap_regions) {
            if (kv.second.base != nullptr && kv.second.length > 0) {
                ::munmap(const_cast<uint8_t *>(kv.second.base), kv.second.length);
            }
        }
        mmap_regions.clear();
        if (data != nullptr) {
            std::free(data);
            data = nullptr;
        }
    }

    bool ensure_shard_mmaps(const int64_t * fds, int64_t num_fds, const int64_t * bases) {
        if (cached_num_fds == num_fds && int64_t(shard_ptrs.size()) == num_fds) {
            return true;
        }
        shard_ptrs.resize(size_t(num_fds));
        shard_avail_bytes.resize(size_t(num_fds));
        for (int64_t s = 0; s < num_fds; ++s) {
            const int32_t fd = int32_t(fds[s]);
            auto it = mmap_regions.find(fd);
            if (it == mmap_regions.end()) {
                struct stat st{};
                if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
                    return false;
                }
                const size_t flen = size_t(st.st_size);
                void * p = ::mmap(nullptr, flen, PROT_READ, MAP_SHARED, fd, 0);
                if (p == MAP_FAILED) {
                    return false;
                }
#ifdef MADV_RANDOM
                ::madvise(p, flen, MADV_RANDOM);
#endif
                it = mmap_regions.emplace(fd, MmapRegion{static_cast<const uint8_t *>(p), flen}).first;
            }
            const int64_t base_off = bases[s];
            if (base_off < 0 || size_t(base_off) >= it->second.length) {
                return false;
            }
            shard_ptrs[size_t(s)] = it->second.base + size_t(base_off);
            shard_avail_bytes[size_t(s)] = it->second.length - size_t(base_off);
        }
        cached_num_fds = num_fds;
        return true;
    }

    inline void run_mmap_chunk(size_t begin, size_t end) {
        const size_t rb = row_bytes;
        const int64_t ss = cur_shard_size;
        const int64_t vs = cur_vocab_size;
        const int64_t n_shards = cached_num_fds;
        const int64_t * __restrict__ ids = cur_ids;
        const uint8_t * const * __restrict__ sptrs = shard_ptrs.data();
        const size_t * __restrict__ savail = shard_avail_bytes.data();
        uint8_t * __restrict__ out = cur_out;
        for (size_t i = begin; i < end; ++i) {
            const int64_t id = ids[i];
            if (id < 0 || id >= vs) {
                io_error.store(-2, std::memory_order_relaxed);
                return;
            }
            const int64_t s = id / ss;
            if (s < 0 || s >= n_shards) {
                io_error.store(-2, std::memory_order_relaxed);
                return;
            }
            const size_t byte_off = size_t(id - s * ss) * rb;
            if (byte_off + rb > savail[size_t(s)]) {
                io_error.store(-3, std::memory_order_relaxed);
                return;
            }
            std::memcpy(out + i * rb, sptrs[size_t(s)] + byte_off, rb);
        }
    }

    void worker_loop() {
        uint64_t my_gen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_work.wait(lk, [&] { return stop || gen != my_gen; });
                if (stop) {
                    return;
                }
                my_gen = gen;
            }
            if (job_mode == 0) {
                const size_t total = cur_num_jobs;
                const size_t rb = row_bytes;
                while (true) {
                    const size_t idx = next_job.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= total) {
                        break;
                    }
                    const MissJob & j = cur_jobs[idx];
                    uint8_t * dst = cur_out + size_t(j.row_idx) * rb;
                    if (!pread_full(j.fd, dst, rb, off_t(j.offset))) {
                        io_error.store(1, std::memory_order_relaxed);
                    }
                }
            } else {
                const size_t total = size_t(cur_num_ids);
                constexpr size_t CHUNK = 16;
                while (true) {
                    const size_t b = next_job.fetch_add(CHUNK, std::memory_order_relaxed);
                    if (b >= total) {
                        break;
                    }
                    run_mmap_chunk(b, std::min(b + CHUNK, total));
                }
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                --active_workers;
                if (active_workers == 0) {
                    cv_done.notify_one();
                }
            }
        }
    }
};

l0xre_ple_cache_t * l0xre_ple_cache_create(size_t row_bytes, size_t cache_mib, int num_threads) {
    if (row_bytes == 0) {
        return nullptr;
    }
    auto * c = new l0xre_ple_cache_t();
    c->row_bytes = row_bytes;

    if (cache_mib > 0) {
        const size_t budget_bytes = cache_mib * (1024ULL * 1024ULL);
        const size_t max_sets = std::max<size_t>(1024, budget_bytes / (row_bytes * PLE_WAYS));
        size_t pow2_sets = 1;
        while ((pow2_sets << 1) <= max_sets) {
            pow2_sets <<= 1;
        }
        c->num_sets = pow2_sets;
        c->set_mask = pow2_sets - 1;
        c->capacity_rows = pow2_sets * PLE_WAYS;
        c->tags.assign(c->capacity_rows, 0ULL);
        c->clock_hand.assign(c->num_sets, 0U);
        c->data_bytes = c->capacity_rows * row_bytes;
        void * ptr = nullptr;
        if (::posix_memalign(&ptr, 2 * 1024 * 1024, c->data_bytes) != 0 || ptr == nullptr) {
            if (::posix_memalign(&ptr, 64, c->data_bytes) != 0 || ptr == nullptr) {
                delete c;
                return nullptr;
            }
        } else {
#ifdef MADV_HUGEPAGE
            ::madvise(ptr, c->data_bytes, MADV_HUGEPAGE);
#endif
        }
        c->data = static_cast<uint8_t *>(ptr);
    }

    int nt = num_threads;
    if (nt <= 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        nt = int(std::min<unsigned>(16U, std::max<unsigned>(4U, hw ? hw : 8U)));
    }
    c->workers.reserve(size_t(nt));
    for (int i = 0; i < nt; ++i) {
        c->workers.emplace_back([c] { c->worker_loop(); });
    }
    c->miss_buf.reserve(4096);
    return c;
}

void l0xre_ple_cache_destroy(l0xre_ple_cache_t * cache) {
    delete cache;
}

int l0xre_ple_cache_read_rows(
        l0xre_ple_cache_t * cache,
        const int64_t * fds,
        int64_t num_fds,
        const int64_t * bases,
        const int64_t * shard,
        const int64_t * local,
        int64_t num_rows,
        uint8_t * out_rows) {
    if (!cache || num_rows < 0) {
        return -1;
    }
    if (num_rows == 0) {
        return 0;
    }

    const size_t rb = cache->row_bytes;
    const bool has_cache = (cache->capacity_rows > 0 && cache->data != nullptr);
    const size_t set_mask = cache->set_mask;
    uint64_t * __restrict__ tags = cache->tags.data();
    uint8_t * __restrict__ data = cache->data;

    cache->miss_buf.clear();
    uint64_t local_hits = 0;

    // Pass 1: Fast cache lookup (pure L1/L2/RAM memcpy on hits, zero syscalls!)
    for (int64_t i = 0; i < num_rows; ++i) {
        const int64_t s = shard[i];
        if (s < 0 || s >= num_fds) {
            return -2;
        }
        const int32_t fd = int32_t(fds[s]);
        const int64_t offset = bases[s] + local[i] * int64_t(rb);
        if (has_cache) {
            const size_t set_idx = hash_set(fd, offset, set_mask);
            const uint64_t tag = make_tag(fd, offset);
            const size_t base_slot = set_idx * PLE_WAYS;
            bool hit = false;
            for (size_t w = 0; w < PLE_WAYS; ++w) {
                if (tags[base_slot + w] == tag) {
                    std::memcpy(out_rows + size_t(i) * rb, data + (base_slot + w) * rb, rb);
                    ++local_hits;
                    hit = true;
                    break;
                }
            }
            if (!hit) {
                cache->miss_buf.push_back(MissJob{i, fd, offset, set_idx, tag});
            }
        } else {
            cache->miss_buf.push_back(MissJob{i, fd, offset, 0, 0});
        }
    }

    const size_t n_miss = cache->miss_buf.size();
    cache->hits.fetch_add(local_hits, std::memory_order_relaxed);
    cache->misses.fetch_add(uint64_t(n_miss), std::memory_order_relaxed);

    if (n_miss == 0) {
        return 0;
    }

    // Coalesce readahead hints in C++ so the kernel submits all random NVMe page reads
    // into the block device queue in parallel before worker threads execute pread.
    if (n_miss >= 8) {
        int32_t run_fd = cache->miss_buf[0].fd;
        int64_t run_lo = cache->miss_buf[0].offset / int64_t(PLE_PAGE_SIZE);
        int64_t run_hi = (cache->miss_buf[0].offset + int64_t(rb) - 1) / int64_t(PLE_PAGE_SIZE);
        for (size_t m = 1; m < n_miss; ++m) {
            const int32_t fd = cache->miss_buf[m].fd;
            const int64_t lo = cache->miss_buf[m].offset / int64_t(PLE_PAGE_SIZE);
            const int64_t hi = (cache->miss_buf[m].offset + int64_t(rb) - 1) / int64_t(PLE_PAGE_SIZE);
            if (fd == run_fd && lo <= run_hi + 1 && lo >= run_lo) {
                if (hi > run_hi) run_hi = hi;
            } else {
                ::posix_fadvise(run_fd, off_t(run_lo * int64_t(PLE_PAGE_SIZE)),
                                off_t((run_hi - run_lo + 1) * int64_t(PLE_PAGE_SIZE)),
                                POSIX_FADV_WILLNEED);
                run_fd = fd;
                run_lo = lo;
                run_hi = hi;
            }
        }
        ::posix_fadvise(run_fd, off_t(run_lo * int64_t(PLE_PAGE_SIZE)),
                        off_t((run_hi - run_lo + 1) * int64_t(PLE_PAGE_SIZE)),
                        POSIX_FADV_WILLNEED);
    }

    // Pass 2: Parallel pread across persistent worker pool for misses
    if (n_miss < 24 || cache->workers.empty()) {
        for (size_t m = 0; m < n_miss; ++m) {
            const MissJob & j = cache->miss_buf[m];
            if (!pread_full(j.fd, out_rows + size_t(j.row_idx) * rb, rb, off_t(j.offset))) {
                return -3;
            }
        }
    } else {
        cache->job_mode = 0;
        cache->cur_jobs = cache->miss_buf.data();
        cache->cur_num_jobs = n_miss;
        cache->cur_out = out_rows;
        cache->next_job.store(0, std::memory_order_relaxed);
        cache->io_error.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(cache->mu);
            cache->active_workers = int(cache->workers.size());
            ++cache->gen;
        }
        cache->cv_work.notify_all();

        // Main thread also participates to eliminate wakeup tail latency
        while (true) {
            const size_t idx = cache->next_job.fetch_add(1, std::memory_order_relaxed);
            if (idx >= n_miss) {
                break;
            }
            const MissJob & j = cache->miss_buf[idx];
            if (!pread_full(j.fd, out_rows + size_t(j.row_idx) * rb, rb, off_t(j.offset))) {
                cache->io_error.store(1, std::memory_order_relaxed);
            }
        }

        {
            std::unique_lock<std::mutex> lk(cache->mu);
            cache->cv_done.wait(lk, [&] { return cache->active_workers == 0; });
        }
        if (cache->io_error.load(std::memory_order_relaxed) != 0) {
            return -3;
        }
    }

    // Pass 3: Populate 4-way cache with newly fetched rows (round-robin/empty victim)
    if (has_cache) {
        uint8_t * __restrict__ hands = cache->clock_hand.data();
        for (size_t m = 0; m < n_miss; ++m) {
            const MissJob & j = cache->miss_buf[m];
            const size_t base_slot = j.set_idx * PLE_WAYS;
            size_t victim = PLE_WAYS;
            for (size_t w = 0; w < PLE_WAYS; ++w) {
                if (tags[base_slot + w] == j.tag) {
                    victim = PLE_WAYS + 1; // already inserted earlier in this batch
                    break;
                }
                if (tags[base_slot + w] == 0ULL && victim == PLE_WAYS) {
                    victim = w;
                }
            }
            if (victim == PLE_WAYS + 1) {
                continue;
            }
            if (victim == PLE_WAYS) {
                victim = hands[j.set_idx] & (PLE_WAYS - 1);
                hands[j.set_idx] = uint8_t((victim + 1) & (PLE_WAYS - 1));
            }
            std::memcpy(data + (base_slot + victim) * rb, out_rows + size_t(j.row_idx) * rb, rb);
            tags[base_slot + victim] = j.tag;
        }
    }

    return 0;
}

int l0xre_ple_cache_gather_ids(
        l0xre_ple_cache_t * cache,
        const int64_t * fds,
        int64_t num_fds,
        const int64_t * bases,
        int64_t shard_size,
        int64_t org_vocab_size,
        const int64_t * ids,
        int64_t num_ids,
        uint8_t * out_rows) {
    if (!cache || num_ids < 0 || shard_size <= 0 || num_fds <= 0) {
        return -1;
    }
    if (num_ids == 0) {
        return 0;
    }
    if (!cache->ensure_shard_mmaps(fds, num_fds, bases)) {
        return -4;
    }

    const auto t0 = std::chrono::steady_clock::now();
    cache->cur_ids = ids;
    cache->cur_num_ids = num_ids;
    cache->cur_shard_size = shard_size;
    cache->cur_vocab_size = org_vocab_size;
    cache->cur_out = out_rows;
    cache->io_error.store(0, std::memory_order_relaxed);

    const bool use_parallel =
        !cache->workers.empty()
        && num_ids >= 64
        && (num_ids >= 1024 || cache->mmap_calls < 8 || cache->last_mmap_us > 200);

    if (!use_parallel) {
        cache->run_mmap_chunk(0, size_t(num_ids));
    } else {
        cache->job_mode = 1;
        cache->next_job.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(cache->mu);
            cache->active_workers = int(cache->workers.size());
            ++cache->gen;
        }
        cache->cv_work.notify_all();

        const size_t total = size_t(num_ids);
        constexpr size_t CHUNK = 16;
        while (true) {
            const size_t b = cache->next_job.fetch_add(CHUNK, std::memory_order_relaxed);
            if (b >= total) {
                break;
            }
            cache->run_mmap_chunk(b, std::min(b + CHUNK, total));
        }

        {
            std::unique_lock<std::mutex> lk(cache->mu);
            cache->cv_done.wait(lk, [&] { return cache->active_workers == 0; });
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    cache->last_mmap_us =
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    ++cache->mmap_calls;
    cache->hits.fetch_add(uint64_t(num_ids), std::memory_order_relaxed);
    return cache->io_error.load(std::memory_order_relaxed);
}

l0xre_ple_stats_t l0xre_ple_cache_get_stats(const l0xre_ple_cache_t * cache) {
    l0xre_ple_stats_t s{0, 0, 0, 0};
    if (!cache) return s;
    s.hits = cache->hits.load(std::memory_order_relaxed);
    s.misses = cache->misses.load(std::memory_order_relaxed);
    s.capacity_rows = cache->capacity_rows;
    s.row_bytes = cache->row_bytes;
    return s;
}

void l0xre_ple_cache_reset_stats(l0xre_ple_cache_t * cache) {
    if (!cache) return;
    cache->hits.store(0, std::memory_order_relaxed);
    cache->misses.store(0, std::memory_order_relaxed);
}
