// Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
// Clean-room, runtime-agnostic C ABI for L0xRE Host-Backed Sparse KV Attention.
// Zero dependency on PyTorch, vLLM, GGML, or llama.cpp.

#pragma once

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum l0xre_status_t {
    L0XRE_OK = 0,
    L0XRE_ERR_INVALID_ARG = 1,
    L0XRE_ERR_OOM_HOST = 2,
    L0XRE_ERR_OOM_DEVICE = 3,
    L0XRE_ERR_CUDA = 4,
    L0XRE_ERR_UNSUPPORTED = 5,
} l0xre_status_t;

typedef enum l0xre_kv_format_t {
    L0XRE_KV_FMT_BF16 = 0,         // 2 bytes/elem (exact parity baseline)
    L0XRE_KV_FMT_FP8_E4M3 = 1,     // 1 byte/elem + 1 FP32 (float) scale per (tok, kv_head), align16(D + 4)
    L0XRE_KV_FMT_Q4_0 = 2,         // 32-elem blocks: FP16 scale + 16 packed bytes (18B / 32 elems)
    L0XRE_KV_FMT_NVFP4 = 3,        // 16-elem OCP E2M1 blocks: qs[D/2] + E4M3 sc[D/16] (36/72/144B)
    L0XRE_KV_FMT_NVFP4_SCALED = 4, // 2-level OCP NVFP4: qs[D/2] + E4M3 sc[D/16] + float g (40/76/148B)
} l0xre_kv_format_t;

typedef enum l0xre_alloc_mode_t {
    L0XRE_ALLOC_THP_SINGLE = 0,   // mmap + MADV_HUGEPAGE + single cudaHostRegister(Mapped)
    L0XRE_ALLOC_THP_CHUNKED = 1,  // mmap + MADV_HUGEPAGE + 2 GiB chunked contiguous-VA register
    L0XRE_ALLOC_CUDA_HOST = 2,    // cudaHostAlloc(cudaHostAllocMapped) fallback
} l0xre_alloc_mode_t;

// Configuration for one layer's host-backed KV pool + VRAM hot cache + page landmarks.
typedef struct l0xre_layer_config_t {
    int32_t device_id;
    int32_t num_blocks;          // Total physical pages in host RAM (up to 16,777,215)
    int32_t block_size;          // Tokens per page (e.g. 16)
    int32_t num_kv_heads;        // KV heads on this TP rank
    int32_t head_dim;            // 64, 128, or 256
    l0xre_kv_format_t kv_format; // BF16, FP8_E4M3, or Q4_0

    // VRAM 4-way set-associative hot cache
    int32_t hot_blocks;          // Total VRAM hot page slots (0 disables hot cache -> direct host only)
    int32_t pin_blocks;          // Leading physical block IDs [0, pin_blocks) direct-mapped/pinned
    int32_t hot_ways;            // 1, 2, or 4 (default 4)
    int32_t promote_max_queue;   // Max deferred promotions per attention call (e.g. 4096)

    // Host memory safety
    size_t  host_headroom_bytes; // Minimum MemAvailable to preserve (0 = default 2 GiB)
    int32_t enable_thp;          // 1 = prefer mmap+MADV_HUGEPAGE+cudaHostRegister
    int32_t enable_landmarks;    // 1 = allocate VRAM per-page (k_min, k_max) landmark buffers
    int32_t enable_stats;        // 1 = allocate GPU-mapped hit/miss counters
} l0xre_layer_config_t;

// Runtime statistics snapshot (zero-copy readable from host).
typedef struct l0xre_hot_stats_t {
    uint64_t hits;
    uint64_t misses;
    uint64_t promotions;
    uint64_t write_throughs;
} l0xre_hot_stats_t;

// Opaque handle owning host-mapped KV pages, VRAM hot cache, promotion queue, and landmarks.
typedef struct l0xre_layer_pool l0xre_layer_pool_t;

// Helper: byte size of a single token-head vector for a given format & head_dim.
size_t l0xre_kv_head_row_bytes(l0xre_kv_format_t fmt, int32_t head_dim);

// Helper: byte size of a single physical page (block_size * num_kv_heads * row_bytes),
// padded to 16-byte alignment for vectorized int4 transfers.
size_t l0xre_kv_page_bytes(l0xre_kv_format_t fmt, int32_t block_size, int32_t num_kv_heads, int32_t head_dim);

// Runtime diagnostic: returns 1 if the compiled device code running on `device_id`
// executes Blackwell native FP4 PTX (`cvt.rn.*.e2m1x2`), else 0 (portable path).
int32_t l0xre_has_native_fp4_ptx(int32_t device_id);

// Lifecycle
l0xre_status_t l0xre_layer_pool_create(const l0xre_layer_config_t * cfg, l0xre_layer_pool_t ** out_pool);
void           l0xre_layer_pool_destroy(l0xre_layer_pool_t * pool);

// Introspection
void *             l0xre_layer_pool_k_host_ptr(const l0xre_layer_pool_t * pool);
void *             l0xre_layer_pool_v_host_ptr(const l0xre_layer_pool_t * pool);
void *             l0xre_layer_pool_k_dev_ptr(const l0xre_layer_pool_t * pool);
void *             l0xre_layer_pool_v_dev_ptr(const l0xre_layer_pool_t * pool);
size_t             l0xre_layer_pool_host_bytes(const l0xre_layer_pool_t * pool);
size_t             l0xre_layer_pool_vram_bytes(const l0xre_layer_pool_t * pool);
l0xre_alloc_mode_t l0xre_layer_pool_alloc_mode(const l0xre_layer_pool_t * pool);
l0xre_status_t     l0xre_layer_pool_get_stats(const l0xre_layer_pool_t * pool, l0xre_hot_stats_t * out);
l0xre_status_t     l0xre_layer_pool_reset_stats(l0xre_layer_pool_t * pool);
l0xre_status_t     l0xre_layer_pool_invalidate_blocks(
        l0xre_layer_pool_t * pool,
        const int32_t * d_block_ids,
        int32_t num_ids,
        cudaStream_t stream);

// Copy physical KV pages (src_blocks[i] -> dst_blocks[i]) in host-mapped storage,
// hot VRAM cache (if dst is resident), and per-page landmarks (if enabled).
// Used for vLLM prefix-caching partial-hit copy-on-write (CoW) and branch rewinds.
l0xre_status_t     l0xre_layer_pool_copy_blocks(
        l0xre_layer_pool_t * pool,
        const int32_t * d_src_blocks,
        const int32_t * d_dst_blocks,
        int32_t num_pairs,
        cudaStream_t stream);

typedef enum l0xre_admit_mode_t {
    L0XRE_ADMIT_ALWAYS = 0,          // Write-allocate fresh pages at hotness=2 (decode / default)
    L0XRE_ADMIT_PROTECT_DECODE = 1,  // Bulk prefill: write-allocate at hotness=1, never evict hotness >= 4
    L0XRE_ADMIT_BYPASS = 2,          // Bulk prefill: bypass hot-cache write-alloc for non-pinned pages
    L0XRE_WRITE_FLAG_WRITEBACK_DMA = 0x100, // Eager bulk prefill: stage in VRAM hot cache then coalesced burst flush
} l0xre_admit_mode_t;

// Step 1: Write new K/V tokens (BF16 [num_tokens, num_kv_heads, head_dim]) into host-mapped pages
// at slot_mapping[t] = physical_block_id * block_size + offset_in_block.
// Simultaneously:
//   - Quantizes/packs into the pool's kv_format (BF16 / FP8_E4M3 / Q4_0 / NVFP4 / NVFP4_SCALED)
//   - Updates VRAM per-page (k_min, k_max) landmarks for the universal sparse selector
//   - Writes-through or invalidates/promotes touched pages in the 4-way VRAM hot cache
//     so recently written pages are immediately resident and never stale.
l0xre_status_t l0xre_kv_write_and_index_bf16(
        l0xre_layer_pool_t * pool,
        const void * d_key_bf16,       // [num_tokens, num_kv_heads, head_dim]
        const void * d_val_bf16,       // [num_tokens, num_kv_heads, head_dim]
        const int64_t * d_slot_mapping,// [num_tokens], negative slots skipped (padding)
        int32_t num_tokens,
        int32_t key_stride_tok,        // element stride between tokens (>= num_kv_heads * head_dim)
        int32_t val_stride_tok,
        cudaStream_t stream);

l0xre_status_t l0xre_kv_write_and_index_ex_bf16(
        l0xre_layer_pool_t * pool,
        const void * d_key_bf16,
        const void * d_val_bf16,
        const int64_t * d_slot_mapping,
        int32_t num_tokens,
        int32_t key_stride_tok,
        int32_t val_stride_tok,
        uint32_t admit_mode,           // l0xre_admit_mode_t (0=always, 1=protect_decode, 2=bypass)
        cudaStream_t stream);

// Step 2: Universal training-free sparse page selector (per-KV-head Quest-style upper-bound scoring).
// For each query row q in [0, num_queries) belonging to sequence seq = query_seq_idx[q] at causal
// position q_pos = query_positions[q]:
//   - Always selects sink pages [0, sink_pages)
//   - Always selects local window pages covering [q_pos - window_tokens, q_pos]
//   - If total logical pages <= sink_pages + window_pages + top_k_pages (or <= dense_threshold_pages),
//     selects ALL logical pages densely (no approximation).
//   - Otherwise scores middle pages via VRAM (k_min, k_max) upper-bound dot product and picks top-K
//     pages per KV head.
// Outputs:
//   - d_selected_logical_pages: int32 [num_queries, num_kv_heads, max_selected_pages]
//     (logical page indices in the sequence's block_table; -1 for unused slots)
//   - d_selected_counts: int32 [num_queries, num_kv_heads] (actual number of selected logical pages)
typedef struct l0xre_select_params_t {
    int32_t num_queries;
    int32_t num_q_heads;
    int32_t max_blocks_per_seq;
    int32_t sink_pages;
    int32_t window_pages;
    int32_t top_k_pages;
    int32_t dense_threshold_pages;
    int32_t max_selected_pages;  // stride of output buffer (>= sink + window + top_k)
} l0xre_select_params_t;

l0xre_status_t l0xre_select_pages_universal_bf16(
        const l0xre_layer_pool_t * pool,
        const void * d_query_bf16,             // [num_queries, num_q_heads, head_dim]
        int32_t query_stride_tok,              // element stride between query rows
        const int32_t * d_block_tables,        // [num_seqs, max_blocks_per_seq]
        const int32_t * d_query_seq_idx,       // [num_queries] -> seq index in block_tables
        const int32_t * d_query_positions,     // [num_queries] -> 0-based token position of query
        const l0xre_select_params_t * params,
        int32_t * d_selected_logical_pages,    // [num_queries, num_kv_heads, max_selected_pages]
        int32_t * d_selected_counts,           // [num_queries, num_kv_heads]
        cudaStream_t stream);

// Step 3: Direct-Host + 4-Way Hot-Cache Indirect Paged FlashAttention + Compact Deferred Promotion.
// Works identically whether d_selected_logical_pages came from l0xre_select_pages_universal_bf16()
// OR from a model-native indexer (Qwen4 QSA, DeepSeek DSA, Inkling-2, etc.) OR NULL (full dense!).
typedef struct l0xre_attn_params_t {
    int32_t num_queries;
    int32_t num_q_heads;
    int32_t max_blocks_per_seq;
    int32_t max_selected_pages;  // ignored if d_selected_logical_pages == NULL (dense mode)
    float   softmax_scale;
    int32_t split_k;             // 0 = auto, 1..64 = explicit Split-K partitions
    int32_t enable_promotion;    // 1 = enqueue misses & run compact hot-cache promotion after attn
    int32_t max_query_len;       // 0 = unknown/legacy; < 8 skips prefill Q-tiled kernel
} l0xre_attn_params_t;

l0xre_status_t l0xre_paged_sparse_attention_bf16(
        l0xre_layer_pool_t * pool,
        const void * d_query_bf16,             // [num_queries, num_q_heads, head_dim]
        int32_t query_stride_tok,
        const int32_t * d_block_tables,        // [num_seqs, max_blocks_per_seq]
        const int32_t * d_query_seq_idx,       // [num_queries]
        const int32_t * d_query_positions,     // [num_queries] (causal bound: attend pos <= q_pos)
        const int32_t * d_selected_logical_pages, // NULL for dense, else [num_queries, num_kv_heads, max_selected_pages]
        const int32_t * d_selected_counts,     // NULL for dense, else [num_queries, num_kv_heads]
        const l0xre_attn_params_t * params,
        void * d_out_bf16,                     // [num_queries, num_q_heads, head_dim]
        int32_t out_stride_tok,
        cudaStream_t stream);

// Step 3b: Token-indexed Direct-Host + 4-Way Hot-Cache Indirect Paged Sparse Attention
// + optional fused output gating (`bf16_round(attn_out) * sigmoid(output_gate)`).
// Designed for native-indexer sparse architectures: Qwen4 QSA, DeepSeek DSA, Inkling-2, etc.
typedef struct l0xre_token_attn_params_t {
    int32_t num_queries;
    int32_t num_q_heads;
    int32_t max_blocks_per_seq;
    int32_t topk_width;          // max selected entries per query row (tokens if compress_ratio<=1, compressed blocks if >1)
    int32_t selected_stride;     // row stride of d_selected_tokens (>= topk_width)
    int32_t output_gate_stride_tok; // element stride between rows of d_output_gate_bf16 (0 if NULL)
    float   softmax_scale;
    int32_t split_k;             // 0 = auto, 1..64 explicit
    int32_t enable_promotion;    // 1 = enqueue misses & run compact hot-cache promotion after attn
    int32_t compress_ratio;      // <=1: direct logical token IDs (+ optional valid_counts); >1: compressed block IDs (+ query_positions + causal tail)
    int32_t spec_tile_q;         // 0 = auto (8); 1 = non-spec fattn; 2..8 = request-aligned spec query tile height
} l0xre_token_attn_params_t;

l0xre_status_t l0xre_paged_token_sparse_attention_bf16(
        l0xre_layer_pool_t * pool,
        const void * d_query_bf16,             // [num_queries, num_q_heads, head_dim]
        int32_t query_stride_tok,
        const int32_t * d_selected_tokens,     // [num_queries, selected_stride] (0-based logical tok idx, <0 skip)
        const int32_t * d_valid_counts,        // [num_queries] optional (NULL -> topk_width)
        const int32_t * d_block_tables,        // [num_seqs, max_blocks_per_seq]
        const int32_t * d_token_to_req,        // [num_queries] -> request index in block_tables
        const void * d_output_gate_bf16,       // optional [num_queries, num_q_heads, head_dim] (NULL -> ungated)
        const l0xre_token_attn_params_t * params,
        void * d_out_bf16,                     // [num_queries, num_q_heads, head_dim]
        int32_t out_stride_tok,
        cudaStream_t stream);

// Helper: expand vLLM's (query_start_loc[num_reqs+1], seq_lens[num_reqs]) on GPU into
// per-query-token (query_seq_idx[num_queries], query_positions[num_queries]) with zero CPU sync.
l0xre_status_t l0xre_expand_query_metadata(
        const int32_t * d_query_start_loc,     // [num_reqs + 1]
        const int32_t * d_seq_lens,            // [num_reqs]
        int32_t num_reqs,
        int32_t num_queries,
        int32_t * d_query_seq_idx,             // [num_queries]
        int32_t * d_query_positions,           // [num_queries]
        cudaStream_t stream);

// Step 4: Clean-room NVFP4 compressed key indexer (D=128, H=8, 72 B/row = 64B E2M1 + 8B E4M3).
l0xre_status_t l0xre_qsa_idx_nvfp4_write_bf16(
        const void * d_keys_bf16,              // [num_tokens, 1, 128]
        int64_t keys_stride_tok,               // element stride between tokens
        const int64_t * d_slot_mapping,        // [num_tokens], negative slots skipped
        int32_t num_tokens,
        void * d_k_cache_u8,                   // [num_blocks, page_size, 1, 72] uint8
        int32_t num_blocks,
        int32_t page_size,
        int64_t cache_block_stride,            // byte stride between blocks
        int64_t cache_slot_stride,             // byte stride between slots within a block
        cudaStream_t stream);

l0xre_status_t l0xre_qsa_idx_nvfp4_score_decode_bf16(
        const void * d_q_bf16,                 // [num_reqs * decode_query_len, num_heads, 128]
        int64_t q_stride_tok,
        int64_t q_stride_h,
        int32_t num_heads,                     // 4 or 8
        const void * d_k_cache_u8,             // [num_blocks, page_size, 1, 72] uint8
        int64_t cache_block_stride,
        int64_t cache_slot_stride,
        const int32_t * d_page_table,          // [num_reqs, page_table_width]
        int64_t pt_stride_req,
        const int32_t * d_visible_blocks,      // [num_reqs * decode_query_len]
        float * d_logits,                      // [num_reqs * decode_query_len, page_table_width * page_size]
        int64_t logits_stride_row,
        int32_t num_reqs,
        int32_t decode_query_len,
        int32_t page_size,
        int32_t page_table_width,
        cudaStream_t stream);

l0xre_status_t l0xre_qsa_idx_nvfp4_score_prefill_bf16(
        const void * d_q_bf16,                 // [total_prefill_tokens, num_heads, 128]
        int64_t q_stride_tok,
        int64_t q_stride_h,
        int32_t num_heads,                     // 4 or 8
        const void * d_k_cache_u8,             // [num_blocks, page_size, 1, 72] uint8
        int64_t cache_block_stride,
        int64_t cache_slot_stride,
        const int32_t * d_page_table,          // [num_reqs, page_table_width]
        int64_t pt_stride_req,
        const int32_t * d_query_start_loc,     // [num_reqs + 1]
        const int32_t * d_visible_blocks,      // [total_prefill_tokens]
        float * d_logits,                      // [num_queries_chunk, logits_width]
        int64_t logits_stride_row,
        int32_t num_reqs,
        int32_t query_offset,
        int32_t num_queries_chunk,
        int32_t max_query_len,
        int32_t page_size,
        int32_t page_table_width,
        int32_t logits_width,
        cudaStream_t stream);

// Step 4b: MappedAttention (arXiv:2612.30315) causal virtual-page builder & two-stage
// coarse-to-fine NVFP4 QSA decode scorer.
// Groups similar compressed keys within causal local span windows (without moving KV cache)
// into virtual pages of `vp_size` keys with 72B NVFP4 centroid keys, then runs coarse Tensor
// Core scoring over virtual pages followed by fine Tensor Core scoring over only the top-M
// virtual pages' member columns plus the ungrouped causal tail.
// `d_vp_meta` is an input/output tensor of shape [num_reqs, 2] int32 storing
// {built_vpages, built_window_vpages}. On `first_window > 0` incremental calls, each request
// trusts prior `d_vp_meta[req]` when `prev_window_vpages == window_vpages` and rewinds only to
// `min(first_window, prev_built_vpages / window_vpages)`. Callers MUST zero `d_vp_meta[req]`
// (or pass `first_window = 0`) whenever a request slot is reused or its page table is remapped.
// Supported launch bounds: `num_reqs <= 65535`, `window_vpages in [1, 64 / vp_size]`, and
// `max_out_cols > 0`.
// Note: Stage 1b prioritizes the most recent causal tail columns within `max_out_cols` and
// truncates virtual-page selection if `max_out_cols < top_m_vpages * vp_size + tail_cols`.
// Invalid or unused padded slots in `d_out_cols` / `d_out_logits` are filled with `-1` / `-INFINITY`.
l0xre_status_t l0xre_qsa_idx_nvfp4_build_vpages(
        const void * d_k_cache_u8,             // [num_blocks, page_size, 1, 72] uint8
        int32_t num_blocks,
        int64_t cache_block_stride,
        int64_t cache_slot_stride,
        const int32_t * d_page_table,          // [num_reqs, page_table_width]
        int64_t pt_stride_req,
        const int32_t * d_num_cols_per_req,    // [num_reqs] finalized logical columns per req
        void * d_vp_k_cache_u8,                // [num_reqs, max_vpages, 1, 72] uint8 contiguous
        int32_t * d_vp_members,                // [num_reqs, max_vpages, vp_size] int32 contiguous
        int32_t * d_vp_meta,                   // [num_reqs, 2] int32 output {built_vp_count, window_vpages}
        int32_t num_reqs,
        int32_t page_size,
        int32_t page_table_width,
        int32_t max_vpages,
        int32_t vp_size,                       // 8, 16, or 32
        int32_t window_vpages,                 // virtual pages grouped per causal span window (vp_size * window_vpages <= 64)
        int32_t first_window,                  // first window index to build (0 = full build; >0 = incremental)
        float   adj_bonus,                     // finite local adjacency similarity bonus (e.g. 0.15)
        cudaStream_t stream);

l0xre_status_t l0xre_qsa_idx_nvfp4_score_mapped_decode_bf16(
        const void * d_q_bf16,                 // [num_reqs * decode_query_len, num_heads, 128] (16B aligned)
        int64_t q_stride_tok,                  // multiple of 8 BF16 elems (16B aligned)
        int64_t q_stride_h,                    // multiple of 8 BF16 elems (16B aligned)
        int32_t num_heads,                     // 4 or 8
        const void * d_k_cache_u8,             // [num_blocks, page_size, 1, 72] uint8
        int32_t num_blocks,
        int64_t cache_block_stride,
        int64_t cache_slot_stride,
        const int32_t * d_page_table,          // [num_reqs, page_table_width]
        int64_t pt_stride_req,
        const void * d_vp_k_cache_u8,          // [num_reqs, max_vpages, 1, 72] uint8 contiguous
        const int32_t * d_vp_members,          // [num_reqs, max_vpages, vp_size] int32 contiguous
        const int32_t * d_vp_meta,             // [num_reqs, 2] int32 {built_vp_count, window_vpages}
        const int32_t * d_visible_blocks,      // [num_reqs * decode_query_len]
        float * d_coarse_scores,               // [num_reqs * decode_query_len, max_vpages] scratch
        int32_t * d_selected_vpages,           // [num_reqs * decode_query_len, top_m_vpages] scratch
        int32_t * d_out_cols,                  // [num_reqs * decode_query_len, max_out_cols] int32 compact candidate cols
        float * d_out_logits,                  // [num_reqs * decode_query_len, max_out_cols] float32 exact NVFP4 logits
        int32_t * d_out_counts,                // [num_reqs * decode_query_len] int32 valid output count per row
        int32_t num_reqs,
        int32_t decode_query_len,
        int32_t page_size,
        int32_t page_table_width,
        int32_t max_vpages,
        int32_t vp_size,
        int32_t top_m_vpages,
        int32_t max_out_cols,
        cudaStream_t stream);

// Step 5: Host-offloaded cold Mamba/GDN prefix checkpoint backing pool + batched DMA.
typedef struct l0xre_mamba_pool l0xre_mamba_pool_t;

l0xre_status_t l0xre_mamba_pool_create(
        int32_t device_id,
        int32_t num_logical_blocks,
        int32_t num_vram_slots,
        size_t block_bytes,
        void * d_vram_slab,
        size_t host_headroom_bytes,
        int32_t enable_thp,
        l0xre_mamba_pool_t ** out_pool);

void l0xre_mamba_pool_destroy(l0xre_mamba_pool_t * pool);

size_t l0xre_mamba_pool_host_bytes(const l0xre_mamba_pool_t * pool);
l0xre_alloc_mode_t l0xre_mamba_pool_alloc_mode(const l0xre_mamba_pool_t * pool);

l0xre_status_t l0xre_mamba_pool_evict_d2h(
        l0xre_mamba_pool_t * pool,
        const int32_t * d_vram_slots,
        const int32_t * d_host_blocks,
        int32_t num_pairs,
        cudaStream_t stream);

l0xre_status_t l0xre_mamba_pool_load_h2d(
        l0xre_mamba_pool_t * pool,
        const int32_t * d_host_blocks,
        const int32_t * d_vram_slots,
        int32_t num_pairs,
        cudaStream_t stream);

l0xre_status_t l0xre_mamba_pool_copy_blocks(
        l0xre_mamba_pool_t * pool,
        const uint8_t * d_src_is_vram,
        const int32_t * d_src_ids,
        const uint8_t * d_dst_is_vram,
        const int32_t * d_dst_ids,
        int32_t num_pairs,
        cudaStream_t stream);

#ifdef __cplusplus
}
#endif
