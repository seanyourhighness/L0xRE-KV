// Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
// Clean-room multi-threaded host-RAM LRU cache and parallel pread engine
// for disk-offloaded embedding tables (e.g., Qwen4 PLE n-gram rows).

#pragma once

#include <cstddef>
#include <cstdint>

struct l0xre_ple_cache_t;

struct l0xre_ple_stats_t {
    uint64_t hits;
    uint64_t misses;
    uint64_t capacity_rows;
    uint64_t row_bytes;
};

l0xre_ple_cache_t * l0xre_ple_cache_create(size_t row_bytes, size_t cache_mib, int num_threads);
void l0xre_ple_cache_destroy(l0xre_ple_cache_t * cache);

// Returns 0 on success, non-zero on I/O or argument error.
int l0xre_ple_cache_read_rows(
        l0xre_ple_cache_t * cache,
        const int64_t * fds,
        int64_t num_fds,
        const int64_t * bases,
        const int64_t * shard,
        const int64_t * local,
        int64_t num_rows,
        uint8_t * out_rows);

// Zero-syscall mmap direct gather from flat PLE row IDs straight into the
// staged host buffer (bypassing Python unique/index_select and pread syscalls).
// Returns 0 on success, non-zero on argument/mmap error.
int l0xre_ple_cache_gather_ids(
        l0xre_ple_cache_t * cache,
        const int64_t * fds,
        int64_t num_fds,
        const int64_t * bases,
        int64_t shard_size,
        int64_t org_vocab_size,
        const int64_t * ids,
        int64_t num_ids,
        uint8_t * out_rows);

l0xre_ple_stats_t l0xre_ple_cache_get_stats(const l0xre_ple_cache_t * cache);
void l0xre_ple_cache_reset_stats(l0xre_ple_cache_t * cache);
