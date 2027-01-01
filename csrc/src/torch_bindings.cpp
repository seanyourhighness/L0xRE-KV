// Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
// Thin PyTorch C++ extension bridge over the runtime-agnostic C ABI (l0xre_kv.h).

#include "l0xre_kv.h"
#include "ple_fast_gather.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

void check_status(l0xre_status_t st, const char * op) {
    if (st != L0XRE_OK) {
        throw std::runtime_error(std::string("[l0xre_kv] ") + op + " failed with status " + std::to_string(int(st)));
    }
}

l0xre_kv_format_t parse_format(const std::string & fmt) {
    if (fmt == "bf16" || fmt == "bfloat16")           return L0XRE_KV_FMT_BF16;
    if (fmt == "fp8" || fmt == "fp8_e4m3")            return L0XRE_KV_FMT_FP8_E4M3;
    if (fmt == "q4_0" || fmt == "int4")               return L0XRE_KV_FMT_Q4_0;
    if (fmt == "nvfp4" || fmt == "fp4")               return L0XRE_KV_FMT_NVFP4;
    if (fmt == "nvfp4_scaled" || fmt == "fp4_scaled") return L0XRE_KV_FMT_NVFP4_SCALED;
    throw std::invalid_argument("Unsupported l0xre_kv format: " + fmt);
}

bool py_has_native_fp4_ptx(int64_t device_id) {
    return l0xre_has_native_fp4_ptx(int32_t(device_id)) != 0;
}

int64_t py_create_layer_pool(
        int64_t device_id,
        int64_t num_blocks,
        int64_t block_size,
        int64_t num_kv_heads,
        int64_t head_dim,
        const std::string & kv_format,
        int64_t hot_blocks,
        int64_t pin_blocks,
        int64_t hot_ways,
        int64_t promote_max_queue,
        int64_t host_headroom_bytes,
        bool enable_thp,
        bool enable_landmarks,
        bool enable_stats) {
    l0xre_layer_config_t cfg{};
    cfg.device_id = int32_t(device_id);
    cfg.num_blocks = int32_t(num_blocks);
    cfg.block_size = int32_t(block_size);
    cfg.num_kv_heads = int32_t(num_kv_heads);
    cfg.head_dim = int32_t(head_dim);
    cfg.kv_format = parse_format(kv_format);
    cfg.hot_blocks = int32_t(hot_blocks);
    cfg.pin_blocks = int32_t(pin_blocks);
    cfg.hot_ways = int32_t(hot_ways);
    cfg.promote_max_queue = int32_t(promote_max_queue);
    cfg.host_headroom_bytes = size_t(host_headroom_bytes);
    cfg.enable_thp = enable_thp ? 1 : 0;
    cfg.enable_landmarks = enable_landmarks ? 1 : 0;
    cfg.enable_stats = enable_stats ? 1 : 0;

    l0xre_layer_pool_t * pool = nullptr;
    check_status(l0xre_layer_pool_create(&cfg, &pool), "l0xre_layer_pool_create");
    return reinterpret_cast<int64_t>(pool);
}

void py_destroy_layer_pool(int64_t handle) {
    if (handle != 0) {
        l0xre_layer_pool_destroy(reinterpret_cast<l0xre_layer_pool_t *>(handle));
    }
}

py::dict py_pool_info(int64_t handle) {
    auto * pool = reinterpret_cast<l0xre_layer_pool_t *>(handle);
    if (!pool) throw std::invalid_argument("null pool handle");
    py::dict d;
    d["host_bytes"] = int64_t(l0xre_layer_pool_host_bytes(pool));
    d["vram_bytes"] = int64_t(l0xre_layer_pool_vram_bytes(pool));
    d["alloc_mode"] = int(l0xre_layer_pool_alloc_mode(pool));
    d["k_host_ptr"] = reinterpret_cast<uintptr_t>(l0xre_layer_pool_k_host_ptr(pool));
    d["k_dev_ptr"]  = reinterpret_cast<uintptr_t>(l0xre_layer_pool_k_dev_ptr(pool));
    return d;
}

py::dict py_get_stats(int64_t handle) {
    auto * pool = reinterpret_cast<l0xre_layer_pool_t *>(handle);
    l0xre_hot_stats_t s{};
    check_status(l0xre_layer_pool_get_stats(pool, &s), "l0xre_layer_pool_get_stats");
    py::dict d;
    d["hits"] = s.hits;
    d["misses"] = s.misses;
    d["promotions"] = s.promotions;
    d["write_throughs"] = s.write_throughs;
    return d;
}

void py_reset_stats(int64_t handle) {
    auto * pool = reinterpret_cast<l0xre_layer_pool_t *>(handle);
    check_status(l0xre_layer_pool_reset_stats(pool), "l0xre_layer_pool_reset_stats");
}

void py_invalidate_blocks(int64_t handle, const torch::Tensor & block_ids) {
    auto * pool = reinterpret_cast<l0xre_layer_pool_t *>(handle);
    TORCH_CHECK(block_ids.is_cuda() && block_ids.dtype() == torch::kInt32 && block_ids.is_contiguous(),
                "block_ids must be contiguous int32 CUDA tensor");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    check_status(
        l0xre_layer_pool_invalidate_blocks(pool, block_ids.data_ptr<int32_t>(), int32_t(block_ids.numel()), stream),
        "l0xre_layer_pool_invalidate_blocks");
}

void py_copy_blocks(int64_t handle, const torch::Tensor & src_blocks, const torch::Tensor & dst_blocks) {
    auto * pool = reinterpret_cast<l0xre_layer_pool_t *>(handle);
    TORCH_CHECK(src_blocks.is_cuda() && src_blocks.dtype() == torch::kInt32 && src_blocks.is_contiguous(),
                "src_blocks must be contiguous int32 CUDA tensor");
    TORCH_CHECK(dst_blocks.is_cuda() && dst_blocks.dtype() == torch::kInt32 && dst_blocks.is_contiguous(),
                "dst_blocks must be contiguous int32 CUDA tensor");
    TORCH_CHECK(src_blocks.numel() == dst_blocks.numel(), "src_blocks and dst_blocks length mismatch");
    if (src_blocks.numel() == 0) {
        return;
    }
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    check_status(
        l0xre_layer_pool_copy_blocks(
            pool,
            src_blocks.data_ptr<int32_t>(),
            dst_blocks.data_ptr<int32_t>(),
            int32_t(src_blocks.numel()),
            stream),
        "l0xre_layer_pool_copy_blocks");
}

void py_kv_write_and_index(
        int64_t handle,
        const torch::Tensor & key,
        const torch::Tensor & value,
        const torch::Tensor & slot_mapping,
        int64_t admit_mode = 0) {
    auto * pool = reinterpret_cast<l0xre_layer_pool_t *>(handle);
    TORCH_CHECK(key.is_cuda() && value.is_cuda() && slot_mapping.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(key.dtype() == torch::kBFloat16 && value.dtype() == torch::kBFloat16, "key/value must be bfloat16");
    TORCH_CHECK(slot_mapping.dtype() == torch::kInt64 && slot_mapping.is_contiguous(), "slot_mapping must be contiguous int64");
    TORCH_CHECK(key.dim() == 3 && value.dim() == 3, "key/value must be [num_tokens, num_kv_heads, head_dim]");
    TORCH_CHECK(key.stride(1) == key.size(2) && key.stride(2) == 1, "key last two dims must be contiguous");
    TORCH_CHECK(value.stride(1) == value.size(2) && value.stride(2) == 1, "value last two dims must be contiguous");

    const int32_t num_tokens = int32_t(std::min<int64_t>(key.size(0), slot_mapping.numel()));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    check_status(
        l0xre_kv_write_and_index_ex_bf16(
            pool,
            key.data_ptr(),
            value.data_ptr(),
            slot_mapping.data_ptr<int64_t>(),
            num_tokens,
            int32_t(key.stride(0)),
            int32_t(value.stride(0)),
            uint32_t(admit_mode),
            stream),
        "l0xre_kv_write_and_index_ex_bf16");
}

void py_select_pages_universal(
        int64_t handle,
        const torch::Tensor & query,
        const torch::Tensor & block_tables,
        const torch::Tensor & query_seq_idx,
        const torch::Tensor & query_positions,
        int64_t sink_pages,
        int64_t window_pages,
        int64_t top_k_pages,
        int64_t dense_threshold_pages,
        torch::Tensor & selected_logical_pages,
        torch::Tensor & selected_counts) {
    auto * pool = reinterpret_cast<l0xre_layer_pool_t *>(handle);
    TORCH_CHECK(query.is_cuda() && query.dtype() == torch::kBFloat16 && query.dim() == 3, "query must be 3D bf16 CUDA");
    TORCH_CHECK(query.stride(1) == query.size(2) && query.stride(2) == 1, "query last two dims must be contiguous");
    TORCH_CHECK(block_tables.is_cuda() && block_tables.dtype() == torch::kInt32 && block_tables.is_contiguous());
    TORCH_CHECK(query_seq_idx.is_cuda() && query_seq_idx.dtype() == torch::kInt32 && query_seq_idx.is_contiguous());
    TORCH_CHECK(query_positions.is_cuda() && query_positions.dtype() == torch::kInt32 && query_positions.is_contiguous());
    TORCH_CHECK(selected_logical_pages.is_cuda() && selected_logical_pages.dtype() == torch::kInt32 && selected_logical_pages.is_contiguous());
    TORCH_CHECK(selected_counts.is_cuda() && selected_counts.dtype() == torch::kInt32 && selected_counts.is_contiguous());

    l0xre_select_params_t params{};
    params.num_queries = int32_t(query.size(0));
    params.num_q_heads = int32_t(query.size(1));
    params.max_blocks_per_seq = int32_t(block_tables.size(1));
    params.sink_pages = int32_t(sink_pages);
    params.window_pages = int32_t(window_pages);
    params.top_k_pages = int32_t(top_k_pages);
    params.dense_threshold_pages = int32_t(dense_threshold_pages);
    params.max_selected_pages = int32_t(selected_logical_pages.size(2));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    check_status(
        l0xre_select_pages_universal_bf16(
            pool,
            query.data_ptr(),
            int32_t(query.stride(0)),
            block_tables.data_ptr<int32_t>(),
            query_seq_idx.data_ptr<int32_t>(),
            query_positions.data_ptr<int32_t>(),
            &params,
            selected_logical_pages.data_ptr<int32_t>(),
            selected_counts.data_ptr<int32_t>(),
            stream),
        "l0xre_select_pages_universal_bf16");
}

void py_paged_sparse_attention(
        int64_t handle,
        const torch::Tensor & query,
        const torch::Tensor & block_tables,
        const torch::Tensor & query_seq_idx,
        const torch::Tensor & query_positions,
        const c10::optional<torch::Tensor> & selected_logical_pages,
        const c10::optional<torch::Tensor> & selected_counts,
        double softmax_scale,
        int64_t split_k,
        bool enable_promotion,
        torch::Tensor & output,
        int64_t max_query_len = 0) {
    auto * pool = reinterpret_cast<l0xre_layer_pool_t *>(handle);
    TORCH_CHECK(query.is_cuda() && query.dtype() == torch::kBFloat16 && query.dim() == 3);
    TORCH_CHECK(output.is_cuda() && output.dtype() == torch::kBFloat16 && output.dim() == 3);
    TORCH_CHECK(query.stride(1) == query.size(2) && query.stride(2) == 1);
    TORCH_CHECK(output.stride(1) == output.size(2) && output.stride(2) == 1);
    TORCH_CHECK(block_tables.is_cuda() && block_tables.dtype() == torch::kInt32 && block_tables.is_contiguous());
    TORCH_CHECK(query_seq_idx.is_cuda() && query_seq_idx.dtype() == torch::kInt32 && query_seq_idx.is_contiguous());
    TORCH_CHECK(query_positions.is_cuda() && query_positions.dtype() == torch::kInt32 && query_positions.is_contiguous());

    const int32_t * sel_ptr = nullptr;
    const int32_t * cnt_ptr = nullptr;
    int32_t max_sel = 0;
    if (selected_logical_pages.has_value() && selected_counts.has_value()) {
        TORCH_CHECK(selected_logical_pages->is_cuda() && selected_logical_pages->dtype() == torch::kInt32 && selected_logical_pages->is_contiguous());
        TORCH_CHECK(selected_counts->is_cuda() && selected_counts->dtype() == torch::kInt32 && selected_counts->is_contiguous());
        sel_ptr = selected_logical_pages->data_ptr<int32_t>();
        cnt_ptr = selected_counts->data_ptr<int32_t>();
        max_sel = int32_t(selected_logical_pages->size(2));
    }

    l0xre_attn_params_t params{};
    params.num_queries = int32_t(query.size(0));
    params.num_q_heads = int32_t(query.size(1));
    params.max_blocks_per_seq = int32_t(block_tables.size(1));
    params.max_selected_pages = max_sel;
    params.softmax_scale = float(softmax_scale);
    params.split_k = int32_t(split_k);
    params.enable_promotion = enable_promotion ? 1 : 0;
    params.max_query_len = int32_t(max_query_len);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    check_status(
        l0xre_paged_sparse_attention_bf16(
            pool,
            query.data_ptr(),
            int32_t(query.stride(0)),
            block_tables.data_ptr<int32_t>(),
            query_seq_idx.data_ptr<int32_t>(),
            query_positions.data_ptr<int32_t>(),
            sel_ptr,
            cnt_ptr,
            &params,
            output.data_ptr(),
            int32_t(output.stride(0)),
            stream),
        "l0xre_paged_sparse_attention_bf16");
}

void py_paged_token_sparse_attention(
        int64_t handle,
        const torch::Tensor & query,
        const torch::Tensor & selected_tokens,
        const c10::optional<torch::Tensor> & valid_counts,
        const torch::Tensor & block_tables,
        const torch::Tensor & token_to_req,
        const c10::optional<torch::Tensor> & output_gate,
        double softmax_scale,
        int64_t split_k,
        bool enable_promotion,
        int64_t compress_ratio,
        torch::Tensor & output,
        int64_t spec_tile_q) {
    auto * pool = reinterpret_cast<l0xre_layer_pool_t *>(handle);
    TORCH_CHECK(query.is_cuda() && query.dtype() == torch::kBFloat16 && query.dim() == 3);
    TORCH_CHECK(output.is_cuda() && output.dtype() == torch::kBFloat16 && output.dim() == 3);
    TORCH_CHECK(query.stride(1) == query.size(2) && query.stride(2) == 1);
    TORCH_CHECK(output.stride(1) == output.size(2) && output.stride(2) == 1);
    TORCH_CHECK(selected_tokens.is_cuda() && selected_tokens.dtype() == torch::kInt32 &&
                selected_tokens.dim() == 2 && selected_tokens.stride(1) == 1);
    TORCH_CHECK(block_tables.is_cuda() && block_tables.dtype() == torch::kInt32 && block_tables.is_contiguous());
    TORCH_CHECK(token_to_req.is_cuda() && token_to_req.dtype() == torch::kInt32 && token_to_req.is_contiguous());

    const int32_t * vc_ptr = nullptr;
    if (valid_counts.has_value()) {
        TORCH_CHECK(valid_counts->is_cuda() && valid_counts->dtype() == torch::kInt32 && valid_counts->is_contiguous());
        vc_ptr = valid_counts->data_ptr<int32_t>();
    }
    const void * gate_ptr = nullptr;
    int32_t gate_stride = 0;
    if (output_gate.has_value()) {
        TORCH_CHECK(output_gate->is_cuda() && output_gate->dtype() == torch::kBFloat16 && output_gate->dim() == 3);
        TORCH_CHECK(output_gate->stride(1) == output_gate->size(2) && output_gate->stride(2) == 1);
        gate_ptr = output_gate->data_ptr();
        gate_stride = int32_t(output_gate->stride(0));
    }

    l0xre_token_attn_params_t params{};
    params.num_queries = int32_t(query.size(0));
    params.num_q_heads = int32_t(query.size(1));
    params.max_blocks_per_seq = int32_t(block_tables.size(1));
    params.topk_width = int32_t(selected_tokens.size(1));
    params.selected_stride = int32_t(selected_tokens.stride(0));
    params.output_gate_stride_tok = gate_stride;
    params.softmax_scale = float(softmax_scale);
    params.split_k = int32_t(split_k);
    params.enable_promotion = enable_promotion ? 1 : 0;
    params.compress_ratio = int32_t(compress_ratio > 1 ? compress_ratio : 1);
    params.spec_tile_q = int32_t(spec_tile_q);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    check_status(
        l0xre_paged_token_sparse_attention_bf16(
            pool,
            query.data_ptr(),
            int32_t(query.stride(0)),
            selected_tokens.data_ptr<int32_t>(),
            vc_ptr,
            block_tables.data_ptr<int32_t>(),
            token_to_req.data_ptr<int32_t>(),
            gate_ptr,
            &params,
            output.data_ptr(),
            int32_t(output.stride(0)),
            stream),
        "l0xre_paged_token_sparse_attention_bf16");
}

void py_expand_query_metadata(
        const torch::Tensor & query_start_loc,
        const torch::Tensor & seq_lens,
        int64_t num_reqs,
        int64_t num_queries,
        torch::Tensor & query_seq_idx,
        torch::Tensor & query_positions) {
    TORCH_CHECK(query_start_loc.is_cuda() && query_start_loc.dtype() == torch::kInt32 && query_start_loc.is_contiguous());
    TORCH_CHECK(seq_lens.is_cuda() && seq_lens.dtype() == torch::kInt32 && seq_lens.is_contiguous());
    TORCH_CHECK(query_seq_idx.is_cuda() && query_seq_idx.dtype() == torch::kInt32 && query_seq_idx.is_contiguous());
    TORCH_CHECK(query_positions.is_cuda() && query_positions.dtype() == torch::kInt32 && query_positions.is_contiguous());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    check_status(
        l0xre_expand_query_metadata(
            query_start_loc.data_ptr<int32_t>(),
            seq_lens.data_ptr<int32_t>(),
            int32_t(num_reqs),
            int32_t(num_queries),
            query_seq_idx.data_ptr<int32_t>(),
            query_positions.data_ptr<int32_t>(),
            stream),
        "l0xre_expand_query_metadata");
}

int64_t py_kv_page_bytes(const std::string & kv_format, int64_t block_size, int64_t num_kv_heads, int64_t head_dim) {
    return int64_t(l0xre_kv_page_bytes(parse_format(kv_format), int32_t(block_size), int32_t(num_kv_heads), int32_t(head_dim)));
}

int64_t py_ple_cache_create(int64_t row_bytes, int64_t cache_mib, int64_t num_threads) {
    l0xre_ple_cache_t * c = l0xre_ple_cache_create(size_t(row_bytes), size_t(cache_mib), int(num_threads));
    if (!c) {
        throw std::runtime_error("[l0xre_kv] l0xre_ple_cache_create failed");
    }
    return reinterpret_cast<int64_t>(c);
}

void py_ple_cache_destroy(int64_t handle) {
    if (handle != 0) {
        l0xre_ple_cache_destroy(reinterpret_cast<l0xre_ple_cache_t *>(handle));
    }
}

void py_ple_cache_read_rows(
        int64_t handle,
        const torch::Tensor & fds,
        const torch::Tensor & bases,
        const torch::Tensor & shard,
        const torch::Tensor & local,
        torch::Tensor & rows) {
    auto * c = reinterpret_cast<l0xre_ple_cache_t *>(handle);
    TORCH_CHECK(c != nullptr, "null ple_cache handle");
    TORCH_CHECK(!fds.is_cuda() && fds.dtype() == torch::kInt64 && fds.is_contiguous(), "fds must be contiguous CPU int64");
    TORCH_CHECK(!bases.is_cuda() && bases.dtype() == torch::kInt64 && bases.is_contiguous(), "bases must be contiguous CPU int64");
    TORCH_CHECK(!shard.is_cuda() && shard.dtype() == torch::kInt64 && shard.is_contiguous(), "shard must be contiguous CPU int64");
    TORCH_CHECK(!local.is_cuda() && local.dtype() == torch::kInt64 && local.is_contiguous(), "local must be contiguous CPU int64");
    TORCH_CHECK(!rows.is_cuda() && rows.dtype() == torch::kUInt8 && rows.is_contiguous() && rows.dim() == 2,
                "rows must be contiguous 2D CPU uint8");
    const int64_t n = shard.numel();
    TORCH_CHECK(local.numel() == n && rows.size(0) >= n, "shard/local/rows size mismatch");

    const int64_t * fds_ptr = fds.data_ptr<int64_t>();
    const int64_t num_fds = fds.numel();
    const int64_t * bases_ptr = bases.data_ptr<int64_t>();
    const int64_t * shard_ptr = shard.data_ptr<int64_t>();
    const int64_t * local_ptr = local.data_ptr<int64_t>();
    uint8_t * out_ptr = rows.data_ptr<uint8_t>();

    int rc = 0;
    {
        py::gil_scoped_release nogil;
        rc = l0xre_ple_cache_read_rows(c, fds_ptr, num_fds, bases_ptr, shard_ptr, local_ptr, n, out_ptr);
    }
    if (rc != 0) {
        throw std::runtime_error("[l0xre_kv] l0xre_ple_cache_read_rows failed with rc=" + std::to_string(rc));
    }
}

void py_ple_cache_gather_ids(
        int64_t handle,
        const torch::Tensor & fds,
        const torch::Tensor & bases,
        int64_t shard_size,
        int64_t org_vocab_size,
        const torch::Tensor & ids,
        torch::Tensor & out_rows) {
    auto * c = reinterpret_cast<l0xre_ple_cache_t *>(handle);
    TORCH_CHECK(c != nullptr, "null ple_cache handle");
    TORCH_CHECK(!fds.is_cuda() && fds.dtype() == torch::kInt64 && fds.is_contiguous(), "fds must be contiguous CPU int64");
    TORCH_CHECK(!bases.is_cuda() && bases.dtype() == torch::kInt64 && bases.is_contiguous(), "bases must be contiguous CPU int64");
    TORCH_CHECK(!ids.is_cuda() && ids.dtype() == torch::kInt64 && ids.is_contiguous(), "ids must be contiguous CPU int64");
    TORCH_CHECK(!out_rows.is_cuda() && out_rows.dtype() == torch::kUInt8 && out_rows.is_contiguous() && out_rows.dim() == 2,
                "out_rows must be contiguous 2D CPU uint8");
    const int64_t n = ids.numel();
    TORCH_CHECK(out_rows.size(0) >= n, "ids/out_rows size mismatch");

    const int64_t * fds_ptr = fds.data_ptr<int64_t>();
    const int64_t num_fds = fds.numel();
    const int64_t * bases_ptr = bases.data_ptr<int64_t>();
    const int64_t * ids_ptr = ids.data_ptr<int64_t>();
    uint8_t * out_ptr = out_rows.data_ptr<uint8_t>();

    int rc = 0;
    {
        py::gil_scoped_release nogil;
        rc = l0xre_ple_cache_gather_ids(
            c, fds_ptr, num_fds, bases_ptr, shard_size, org_vocab_size, ids_ptr, n, out_ptr);
    }
    if (rc != 0) {
        throw std::runtime_error("[l0xre_kv] l0xre_ple_cache_gather_ids failed with rc=" + std::to_string(rc));
    }
}

py::dict py_ple_cache_stats(int64_t handle) {
    auto * c = reinterpret_cast<const l0xre_ple_cache_t *>(handle);
    l0xre_ple_stats_t s = l0xre_ple_cache_get_stats(c);
    py::dict d;
    d["hits"] = s.hits;
    d["misses"] = s.misses;
    d["capacity_rows"] = s.capacity_rows;
    d["row_bytes"] = s.row_bytes;
    const uint64_t tot = s.hits + s.misses;
    d["hit_rate"] = tot > 0 ? double(s.hits) / double(tot) : 0.0;
    return d;
}

void py_ple_cache_reset_stats(int64_t handle) {
    l0xre_ple_cache_reset_stats(reinterpret_cast<l0xre_ple_cache_t *>(handle));
}

void py_qsa_idx_nvfp4_write(
        const torch::Tensor & keys,
        const torch::Tensor & slot_mapping,
        torch::Tensor & k_cache_u8) {
    TORCH_CHECK(keys.is_cuda() && keys.dtype() == torch::kBFloat16, "keys must be CUDA bfloat16");
    TORCH_CHECK(keys.dim() == 3 && keys.size(1) == 1 && keys.size(2) == 128 && keys.stride(2) == 1,
                "keys must have shape [T, 1, 128] contiguous in last dim");
    TORCH_CHECK(slot_mapping.is_cuda() && slot_mapping.dtype() == torch::kInt64 && slot_mapping.is_contiguous(),
                "slot_mapping must be contiguous CUDA int64");
    TORCH_CHECK(k_cache_u8.is_cuda() && k_cache_u8.dtype() == torch::kUInt8 && k_cache_u8.dim() == 4,
                "k_cache_u8 must be 4D CUDA uint8 [B, P, 1, 72]");
    TORCH_CHECK(k_cache_u8.size(2) == 1 && k_cache_u8.size(3) == 72 && k_cache_u8.stride(3) == 1,
                "k_cache_u8 last two dims must be [1, 72]");
    const int32_t num_tokens = int32_t(std::min<int64_t>(keys.size(0), slot_mapping.numel()));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    check_status(
        l0xre_qsa_idx_nvfp4_write_bf16(
            keys.data_ptr(),
            int64_t(keys.stride(0)),
            slot_mapping.data_ptr<int64_t>(),
            num_tokens,
            k_cache_u8.data_ptr(),
            int32_t(k_cache_u8.size(0)),
            int32_t(k_cache_u8.size(1)),
            int64_t(k_cache_u8.stride(0)),
            int64_t(k_cache_u8.stride(1)),
            stream),
        "l0xre_qsa_idx_nvfp4_write_bf16");
}

void py_qsa_idx_nvfp4_score_decode(
        const torch::Tensor & q,
        const torch::Tensor & k_cache_u8,
        const torch::Tensor & page_table,
        const torch::Tensor & visible_blocks,
        torch::Tensor & logits,
        int64_t decode_query_len) {
    TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kBFloat16 && q.dim() == 3, "q must be 3D CUDA bfloat16");
    TORCH_CHECK((q.size(1) == 4 || q.size(1) == 8) && q.size(2) == 128 && q.stride(2) == 1,
                "q must be [R, 4|8, 128] contiguous in D");
    TORCH_CHECK(k_cache_u8.is_cuda() && k_cache_u8.dtype() == torch::kUInt8 && k_cache_u8.dim() == 4,
                "k_cache_u8 must be 4D CUDA uint8 [B, P, 1, 72]");
    TORCH_CHECK(k_cache_u8.size(2) == 1 && k_cache_u8.size(3) == 72 && k_cache_u8.stride(3) == 1);
    TORCH_CHECK(page_table.is_cuda() && page_table.dtype() == torch::kInt32 && page_table.dim() == 2 &&
                page_table.stride(1) == 1);
    TORCH_CHECK(visible_blocks.is_cuda() && visible_blocks.dtype() == torch::kInt32 && visible_blocks.is_contiguous());
    TORCH_CHECK(logits.is_cuda() && logits.dtype() == torch::kFloat32 && logits.dim() == 2 && logits.stride(1) == 1);
    TORCH_CHECK(decode_query_len > 0 && q.size(0) == page_table.size(0) * decode_query_len);
    TORCH_CHECK(visible_blocks.numel() >= q.size(0) && logits.size(0) == q.size(0));
    TORCH_CHECK(logits.size(1) >= page_table.size(1) * k_cache_u8.size(1));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    check_status(
        l0xre_qsa_idx_nvfp4_score_decode_bf16(
            q.data_ptr(),
            int64_t(q.stride(0)),
            int64_t(q.stride(1)),
            int32_t(q.size(1)),
            k_cache_u8.data_ptr(),
            int64_t(k_cache_u8.stride(0)),
            int64_t(k_cache_u8.stride(1)),
            page_table.data_ptr<int32_t>(),
            int64_t(page_table.stride(0)),
            visible_blocks.data_ptr<int32_t>(),
            logits.data_ptr<float>(),
            int64_t(logits.stride(0)),
            int32_t(page_table.size(0)),
            int32_t(decode_query_len),
            int32_t(k_cache_u8.size(1)),
            int32_t(page_table.size(1)),
            stream),
        "l0xre_qsa_idx_nvfp4_score_decode_bf16");
}

void py_qsa_idx_nvfp4_score_prefill(
        const torch::Tensor & q,
        const torch::Tensor & k_cache_u8,
        const torch::Tensor & page_table,
        const torch::Tensor & query_start_loc,
        const torch::Tensor & visible_blocks,
        torch::Tensor & logits,
        int64_t query_offset,
        int64_t num_queries_chunk,
        int64_t max_query_len) {
    TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kBFloat16 && q.dim() == 3);
    TORCH_CHECK((q.size(1) == 4 || q.size(1) == 8) && q.size(2) == 128 && q.stride(2) == 1);
    TORCH_CHECK(k_cache_u8.is_cuda() && k_cache_u8.dtype() == torch::kUInt8 && k_cache_u8.dim() == 4);
    TORCH_CHECK(k_cache_u8.size(2) == 1 && k_cache_u8.size(3) == 72 && k_cache_u8.stride(3) == 1);
    TORCH_CHECK(page_table.is_cuda() && page_table.dtype() == torch::kInt32 && page_table.dim() == 2 &&
                page_table.stride(1) == 1);
    TORCH_CHECK(query_start_loc.is_cuda() && query_start_loc.dtype() == torch::kInt32 && query_start_loc.is_contiguous());
    TORCH_CHECK(visible_blocks.is_cuda() && visible_blocks.dtype() == torch::kInt32 && visible_blocks.is_contiguous());
    TORCH_CHECK(logits.is_cuda() && logits.dtype() == torch::kFloat32 && logits.dim() == 2 && logits.stride(1) == 1);
    TORCH_CHECK(logits.size(0) >= num_queries_chunk);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    check_status(
        l0xre_qsa_idx_nvfp4_score_prefill_bf16(
            q.data_ptr(),
            int64_t(q.stride(0)),
            int64_t(q.stride(1)),
            int32_t(q.size(1)),
            k_cache_u8.data_ptr(),
            int64_t(k_cache_u8.stride(0)),
            int64_t(k_cache_u8.stride(1)),
            page_table.data_ptr<int32_t>(),
            int64_t(page_table.stride(0)),
            query_start_loc.data_ptr<int32_t>(),
            visible_blocks.data_ptr<int32_t>(),
            logits.data_ptr<float>(),
            int64_t(logits.stride(0)),
            int32_t(page_table.size(0)),
            int32_t(query_offset),
            int32_t(num_queries_chunk),
            int32_t(max_query_len),
            int32_t(k_cache_u8.size(1)),
            int32_t(page_table.size(1)),
            int32_t(logits.size(1)),
            stream),
        "l0xre_qsa_idx_nvfp4_score_prefill_bf16");
}

int32_t checked_i32_qsa(int64_t v, const char * name) {
    TORCH_CHECK(
        v >= int64_t(std::numeric_limits<int32_t>::min()) &&
        v <= int64_t(std::numeric_limits<int32_t>::max()),
        name, " out of int32 range: ", v);
    return int32_t(v);
}

void py_qsa_idx_nvfp4_build_vpages(
        const torch::Tensor & k_cache_u8,
        const torch::Tensor & page_table,
        const torch::Tensor & num_cols_per_req,
        torch::Tensor & vp_k_cache_u8,
        torch::Tensor & vp_members,
        torch::Tensor & vp_meta,
        int64_t vp_size,
        int64_t window_vpages,
        int64_t first_window,
        double adj_bonus) {
    TORCH_CHECK(k_cache_u8.is_cuda() && k_cache_u8.dtype() == torch::kUInt8 && k_cache_u8.dim() == 4);
    TORCH_CHECK(k_cache_u8.size(2) == 1 && k_cache_u8.size(3) == 72 && k_cache_u8.stride(3) == 1);
    TORCH_CHECK(page_table.is_cuda() && page_table.dtype() == torch::kInt32 && page_table.dim() == 2 &&
                page_table.stride(1) == 1);
    TORCH_CHECK(num_cols_per_req.is_cuda() && num_cols_per_req.dtype() == torch::kInt32 &&
                num_cols_per_req.is_contiguous() && num_cols_per_req.dim() == 1);
    TORCH_CHECK(vp_k_cache_u8.is_cuda() && vp_k_cache_u8.dtype() == torch::kUInt8 && vp_k_cache_u8.is_contiguous() &&
                vp_k_cache_u8.dim() == 4 && vp_k_cache_u8.size(2) == 1 && vp_k_cache_u8.size(3) == 72);
    TORCH_CHECK(vp_members.is_cuda() && vp_members.dtype() == torch::kInt32 && vp_members.is_contiguous() &&
                vp_members.dim() == 3 && vp_members.size(2) == vp_size);
    TORCH_CHECK(vp_meta.is_cuda() && vp_meta.dtype() == torch::kInt32 && vp_meta.is_contiguous() &&
                vp_meta.dim() == 2 && vp_meta.size(1) == 2,
                "vp_meta must be contiguous [num_reqs, 2] int32 CUDA tensor");
    TORCH_CHECK(std::isfinite(adj_bonus), "adj_bonus must be finite");
    TORCH_CHECK(first_window >= 0, "first_window must be non-negative");

    const auto dev = k_cache_u8.device();
    TORCH_CHECK(page_table.device() == dev && num_cols_per_req.device() == dev &&
                vp_k_cache_u8.device() == dev && vp_members.device() == dev && vp_meta.device() == dev,
                "all tensors must reside on the same CUDA device");

    const int64_t num_reqs = page_table.size(0);
    TORCH_CHECK(num_cols_per_req.size(0) >= num_reqs && vp_meta.size(0) >= num_reqs);
    TORCH_CHECK(vp_k_cache_u8.size(0) == num_reqs && vp_members.size(0) == num_reqs);
    TORCH_CHECK(vp_k_cache_u8.size(1) == vp_members.size(1));

    const at::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    check_status(
        l0xre_qsa_idx_nvfp4_build_vpages(
            k_cache_u8.data_ptr(),
            checked_i32_qsa(k_cache_u8.size(0), "num_blocks"),
            int64_t(k_cache_u8.stride(0)),
            int64_t(k_cache_u8.stride(1)),
            page_table.data_ptr<int32_t>(),
            int64_t(page_table.stride(0)),
            num_cols_per_req.data_ptr<int32_t>(),
            vp_k_cache_u8.data_ptr(),
            vp_members.data_ptr<int32_t>(),
            vp_meta.data_ptr<int32_t>(),
            checked_i32_qsa(num_reqs, "num_reqs"),
            checked_i32_qsa(k_cache_u8.size(1), "page_size"),
            checked_i32_qsa(page_table.size(1), "page_table_width"),
            checked_i32_qsa(vp_k_cache_u8.size(1), "max_vpages"),
            checked_i32_qsa(vp_size, "vp_size"),
            checked_i32_qsa(window_vpages, "window_vpages"),
            checked_i32_qsa(first_window, "first_window"),
            float(adj_bonus),
            stream),
        "l0xre_qsa_idx_nvfp4_build_vpages");
}

void py_qsa_idx_nvfp4_score_mapped_decode(
        const torch::Tensor & q,
        const torch::Tensor & k_cache_u8,
        const torch::Tensor & page_table,
        const torch::Tensor & vp_k_cache_u8,
        const torch::Tensor & vp_members,
        const torch::Tensor & vp_meta,
        const torch::Tensor & visible_blocks,
        torch::Tensor & coarse_scores,
        torch::Tensor & selected_vpages,
        torch::Tensor & out_cols,
        torch::Tensor & out_logits,
        torch::Tensor & out_counts,
        int64_t decode_query_len) {
    TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kBFloat16 && q.dim() == 3);
    TORCH_CHECK((q.size(1) == 4 || q.size(1) == 8) && q.size(2) == 128 && q.stride(2) == 1);
    TORCH_CHECK((reinterpret_cast<uintptr_t>(q.data_ptr()) & 15u) == 0u &&
                (q.stride(0) & 7) == 0 && (q.stride(1) & 7) == 0,
                "q base pointer and outer strides must be 16-byte aligned (stride(0), stride(1) multiples of 8)");
    TORCH_CHECK(k_cache_u8.is_cuda() && k_cache_u8.dtype() == torch::kUInt8 && k_cache_u8.dim() == 4);
    TORCH_CHECK(k_cache_u8.size(2) == 1 && k_cache_u8.size(3) == 72 && k_cache_u8.stride(3) == 1);
    TORCH_CHECK(page_table.is_cuda() && page_table.dtype() == torch::kInt32 && page_table.dim() == 2 &&
                page_table.stride(1) == 1);
    TORCH_CHECK(vp_k_cache_u8.is_cuda() && vp_k_cache_u8.dtype() == torch::kUInt8 && vp_k_cache_u8.is_contiguous() &&
                vp_k_cache_u8.dim() == 4 && vp_k_cache_u8.size(2) == 1 && vp_k_cache_u8.size(3) == 72);
    TORCH_CHECK(vp_members.is_cuda() && vp_members.dtype() == torch::kInt32 && vp_members.is_contiguous() &&
                vp_members.dim() == 3);
    TORCH_CHECK(vp_meta.is_cuda() && vp_meta.dtype() == torch::kInt32 && vp_meta.is_contiguous() &&
                vp_meta.dim() == 2 && vp_meta.size(1) == 2,
                "vp_meta must be contiguous [num_reqs, 2] int32 CUDA tensor");
    TORCH_CHECK(visible_blocks.is_cuda() && visible_blocks.dtype() == torch::kInt32 &&
                visible_blocks.is_contiguous() && visible_blocks.dim() == 1);
    TORCH_CHECK(coarse_scores.is_cuda() && coarse_scores.dtype() == torch::kFloat32 && coarse_scores.is_contiguous() &&
                coarse_scores.dim() == 2);
    TORCH_CHECK(selected_vpages.is_cuda() && selected_vpages.dtype() == torch::kInt32 && selected_vpages.is_contiguous() &&
                selected_vpages.dim() == 2);
    TORCH_CHECK(out_cols.is_cuda() && out_cols.dtype() == torch::kInt32 && out_cols.is_contiguous() &&
                out_cols.dim() == 2);
    TORCH_CHECK(out_logits.is_cuda() && out_logits.dtype() == torch::kFloat32 && out_logits.is_contiguous() &&
                out_logits.dim() == 2);
    TORCH_CHECK(out_counts.is_cuda() && out_counts.dtype() == torch::kInt32 &&
                out_counts.is_contiguous() && out_counts.dim() == 1);

    const auto dev = q.device();
    TORCH_CHECK(k_cache_u8.device() == dev && page_table.device() == dev &&
                vp_k_cache_u8.device() == dev && vp_members.device() == dev && vp_meta.device() == dev &&
                visible_blocks.device() == dev && coarse_scores.device() == dev &&
                selected_vpages.device() == dev && out_cols.device() == dev &&
                out_logits.device() == dev && out_counts.device() == dev,
                "all tensors must reside on the same CUDA device");

    const int64_t num_reqs = page_table.size(0);
    const int64_t total_rows = num_reqs * decode_query_len;
    TORCH_CHECK(decode_query_len > 0 && q.size(0) == total_rows);
    TORCH_CHECK(vp_k_cache_u8.size(0) == num_reqs && vp_members.size(0) == num_reqs && vp_meta.size(0) >= num_reqs);
    TORCH_CHECK(vp_k_cache_u8.size(1) == vp_members.size(1));
    TORCH_CHECK(visible_blocks.size(0) >= total_rows && out_counts.size(0) >= total_rows);
    TORCH_CHECK(coarse_scores.size(0) == total_rows && coarse_scores.size(1) == vp_k_cache_u8.size(1));
    TORCH_CHECK(selected_vpages.size(0) == total_rows && selected_vpages.size(1) > 0);
    TORCH_CHECK(out_cols.size(0) == total_rows && out_logits.size(0) == total_rows &&
                out_cols.size(1) == out_logits.size(1));

    const at::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    check_status(
        l0xre_qsa_idx_nvfp4_score_mapped_decode_bf16(
            q.data_ptr(),
            int64_t(q.stride(0)),
            int64_t(q.stride(1)),
            int32_t(q.size(1)),
            k_cache_u8.data_ptr(),
            checked_i32_qsa(k_cache_u8.size(0), "num_blocks"),
            int64_t(k_cache_u8.stride(0)),
            int64_t(k_cache_u8.stride(1)),
            page_table.data_ptr<int32_t>(),
            int64_t(page_table.stride(0)),
            vp_k_cache_u8.data_ptr(),
            vp_members.data_ptr<int32_t>(),
            vp_meta.data_ptr<int32_t>(),
            visible_blocks.data_ptr<int32_t>(),
            coarse_scores.data_ptr<float>(),
            selected_vpages.data_ptr<int32_t>(),
            out_cols.data_ptr<int32_t>(),
            out_logits.data_ptr<float>(),
            out_counts.data_ptr<int32_t>(),
            checked_i32_qsa(num_reqs, "num_reqs"),
            checked_i32_qsa(decode_query_len, "decode_query_len"),
            checked_i32_qsa(k_cache_u8.size(1), "page_size"),
            checked_i32_qsa(page_table.size(1), "page_table_width"),
            checked_i32_qsa(vp_k_cache_u8.size(1), "max_vpages"),
            checked_i32_qsa(vp_members.size(2), "vp_size"),
            checked_i32_qsa(selected_vpages.size(1), "top_m_vpages"),
            checked_i32_qsa(out_cols.size(1), "max_out_cols"),
            stream),
        "l0xre_qsa_idx_nvfp4_score_mapped_decode_bf16");
}

int64_t py_mamba_pool_create(
        int64_t device_id,
        int64_t num_logical_blocks,
        int64_t num_vram_slots,
        int64_t block_bytes,
        int64_t vram_slab_ptr,
        int64_t host_headroom_bytes,
        bool enable_thp) {
    l0xre_mamba_pool_t * pool = nullptr;
    check_status(
        l0xre_mamba_pool_create(
            int32_t(device_id),
            int32_t(num_logical_blocks),
            int32_t(num_vram_slots),
            size_t(block_bytes),
            reinterpret_cast<void *>(uintptr_t(vram_slab_ptr)),
            size_t(host_headroom_bytes),
            enable_thp ? 1 : 0,
            &pool),
        "l0xre_mamba_pool_create");
    return reinterpret_cast<int64_t>(pool);
}

void py_mamba_pool_destroy(int64_t handle) {
    if (handle != 0) {
        l0xre_mamba_pool_destroy(reinterpret_cast<l0xre_mamba_pool_t *>(handle));
    }
}

py::dict py_mamba_pool_info(int64_t handle) {
    auto * pool = reinterpret_cast<const l0xre_mamba_pool_t *>(handle);
    if (!pool) throw std::invalid_argument("null mamba pool handle");
    py::dict d;
    d["host_bytes"] = int64_t(l0xre_mamba_pool_host_bytes(pool));
    d["alloc_mode"] = int(l0xre_mamba_pool_alloc_mode(pool));
    return d;
}

void py_mamba_pool_evict_d2h(
        int64_t handle,
        const torch::Tensor & vram_slots,
        const torch::Tensor & host_blocks) {
    auto * pool = reinterpret_cast<l0xre_mamba_pool_t *>(handle);
    TORCH_CHECK(vram_slots.is_cuda() && vram_slots.dtype() == torch::kInt32 && vram_slots.is_contiguous());
    TORCH_CHECK(host_blocks.is_cuda() && host_blocks.dtype() == torch::kInt32 && host_blocks.is_contiguous());
    TORCH_CHECK(vram_slots.numel() == host_blocks.numel());
    if (vram_slots.numel() == 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    check_status(
        l0xre_mamba_pool_evict_d2h(
            pool, vram_slots.data_ptr<int32_t>(), host_blocks.data_ptr<int32_t>(),
            int32_t(vram_slots.numel()), stream),
        "l0xre_mamba_pool_evict_d2h");
}

void py_mamba_pool_load_h2d(
        int64_t handle,
        const torch::Tensor & host_blocks,
        const torch::Tensor & vram_slots) {
    auto * pool = reinterpret_cast<l0xre_mamba_pool_t *>(handle);
    TORCH_CHECK(host_blocks.is_cuda() && host_blocks.dtype() == torch::kInt32 && host_blocks.is_contiguous());
    TORCH_CHECK(vram_slots.is_cuda() && vram_slots.dtype() == torch::kInt32 && vram_slots.is_contiguous());
    TORCH_CHECK(host_blocks.numel() == vram_slots.numel());
    if (host_blocks.numel() == 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    check_status(
        l0xre_mamba_pool_load_h2d(
            pool, host_blocks.data_ptr<int32_t>(), vram_slots.data_ptr<int32_t>(),
            int32_t(host_blocks.numel()), stream),
        "l0xre_mamba_pool_load_h2d");
}

void py_mamba_pool_copy_blocks(
        int64_t handle,
        const torch::Tensor & src_is_vram,
        const torch::Tensor & src_ids,
        const torch::Tensor & dst_is_vram,
        const torch::Tensor & dst_ids) {
    auto * pool = reinterpret_cast<l0xre_mamba_pool_t *>(handle);
    TORCH_CHECK(src_is_vram.is_cuda() && src_is_vram.dtype() == torch::kUInt8 && src_is_vram.is_contiguous());
    TORCH_CHECK(dst_is_vram.is_cuda() && dst_is_vram.dtype() == torch::kUInt8 && dst_is_vram.is_contiguous());
    TORCH_CHECK(src_ids.is_cuda() && src_ids.dtype() == torch::kInt32 && src_ids.is_contiguous());
    TORCH_CHECK(dst_ids.is_cuda() && dst_ids.dtype() == torch::kInt32 && dst_ids.is_contiguous());
    const int64_t n = src_ids.numel();
    TORCH_CHECK(src_is_vram.numel() == n && dst_is_vram.numel() == n && dst_ids.numel() == n);
    if (n == 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    check_status(
        l0xre_mamba_pool_copy_blocks(
            pool,
            src_is_vram.data_ptr<uint8_t>(),
            src_ids.data_ptr<int32_t>(),
            dst_is_vram.data_ptr<uint8_t>(),
            dst_ids.data_ptr<int32_t>(),
            int32_t(n),
            stream),
        "l0xre_mamba_pool_copy_blocks");
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "L0xRE Host-Backed Sparse KV Attention Core";
    m.def("create_layer_pool", &py_create_layer_pool, "Create a host-mapped KV pool with 4-way VRAM hot cache");
    m.def("destroy_layer_pool", &py_destroy_layer_pool, "Destroy a host-mapped KV pool");
    m.def("pool_info", &py_pool_info, "Get host/VRAM byte counts and allocation mode");
    m.def("get_stats", &py_get_stats, "Get hot-cache hit/miss/promotion stats");
    m.def("reset_stats", &py_reset_stats, "Reset hot-cache hit/miss/promotion stats");
    m.def("invalidate_blocks", &py_invalidate_blocks, "Invalidate physical block IDs in VRAM hot cache");
    m.def("copy_blocks", &py_copy_blocks, "Copy physical KV blocks (CoW / prefix caching) in host pool + hot cache + landmarks");
    m.def(
        "kv_write_and_index",
        &py_kv_write_and_index,
        py::arg("handle"),
        py::arg("key"),
        py::arg("value"),
        py::arg("slot_mapping"),
        py::arg("admit_mode") = 0,
        "Write BF16 K/V into host pool + hot cache + VRAM landmarks");
    m.def("select_pages_universal", &py_select_pages_universal, "Universal Quest-style per-KV-head sparse page selection");
    m.def(
        "paged_sparse_attention",
        &py_paged_sparse_attention,
        py::arg("handle"),
        py::arg("query"),
        py::arg("block_tables"),
        py::arg("query_seq_idx"),
        py::arg("query_positions"),
        py::arg("selected_logical_pages"),
        py::arg("selected_counts"),
        py::arg("softmax_scale"),
        py::arg("split_k"),
        py::arg("enable_promotion"),
        py::arg("output"),
        py::arg("max_query_len") = 0,
        "Direct-host + 4-way hot-cache indirect paged FlashAttention");
    m.def(
        "paged_token_sparse_attention",
        &py_paged_token_sparse_attention,
        py::arg("handle"),
        py::arg("query"),
        py::arg("selected_tokens"),
        py::arg("valid_counts"),
        py::arg("block_tables"),
        py::arg("token_to_req"),
        py::arg("output_gate"),
        py::arg("softmax_scale"),
        py::arg("split_k"),
        py::arg("enable_promotion"),
        py::arg("compress_ratio"),
        py::arg("output"),
        py::arg("spec_tile_q") = 0,
        "Token-indexed direct-host + 4-way hot-cache sparse attention (Qwen4 QSA / DeepSeek DSA)");
    m.def("expand_query_metadata", &py_expand_query_metadata, "Expand vLLM query_start_loc + seq_lens on GPU");
    m.def("kv_page_bytes", &py_kv_page_bytes, "Byte size of one physical KV page for a given format");
    m.def("has_native_fp4_ptx", &py_has_native_fp4_ptx, py::arg("device_id") = 0, "Return True if Blackwell native FP4 PTX is compiled and active on device");
    m.def("ple_cache_create", &py_ple_cache_create, "Create 4-way host-RAM cache + parallel pread engine for PLE rows");
    m.def("ple_cache_destroy", &py_ple_cache_destroy, "Destroy PLE host-RAM cache");
    m.def("ple_cache_read_rows", &py_ple_cache_read_rows, "Read PLE rows via C++ 4-way host-RAM cache + parallel pread");
    m.def("ple_cache_gather_ids", &py_ple_cache_gather_ids, "Zero-syscall mmap direct gather of PLE rows by flat IDs");
    m.def("ple_cache_stats", &py_ple_cache_stats, "Get PLE cache hit/miss stats");
    m.def("ple_cache_reset_stats", &py_ple_cache_reset_stats, "Reset PLE cache hit/miss stats");
    m.def("qsa_idx_nvfp4_write", &py_qsa_idx_nvfp4_write, "Quantize BF16 compressed keys into 72B/row NVFP4 indexer cache");
    m.def("qsa_idx_nvfp4_score_decode", &py_qsa_idx_nvfp4_score_decode, "Tensor Core m16n8k16 NVFP4 paged QSA indexer decode scoring");
    m.def("qsa_idx_nvfp4_score_prefill", &py_qsa_idx_nvfp4_score_prefill, "Tensor Core m16n8k16 NVFP4 paged QSA indexer prefill scoring");
    m.def(
        "qsa_idx_nvfp4_build_vpages",
        &py_qsa_idx_nvfp4_build_vpages,
        py::arg("k_cache_u8"),
        py::arg("page_table"),
        py::arg("num_cols_per_req"),
        py::arg("vp_k_cache_u8"),
        py::arg("vp_members"),
        py::arg("vp_meta"),
        py::arg("vp_size") = 16,
        py::arg("window_vpages") = 4,
        py::arg("first_window") = 0,
        py::arg("adj_bonus") = 0.15,
        "MappedAttention (arXiv:2612.30315) causal virtual-page builder over NVFP4 QSA keys");
    m.def(
        "qsa_idx_nvfp4_score_mapped_decode",
        &py_qsa_idx_nvfp4_score_mapped_decode,
        py::arg("q"),
        py::arg("k_cache_u8"),
        py::arg("page_table"),
        py::arg("vp_k_cache_u8"),
        py::arg("vp_members"),
        py::arg("vp_meta"),
        py::arg("visible_blocks"),
        py::arg("coarse_scores"),
        py::arg("selected_vpages"),
        py::arg("out_cols"),
        py::arg("out_logits"),
        py::arg("out_counts"),
        py::arg("decode_query_len"),
        "MappedAttention two-stage coarse-to-fine NVFP4 QSA decode scorer");
    m.def("mamba_pool_create", &py_mamba_pool_create, "Create pinned host-RAM backing pool for cold Mamba prefix checkpoints");
    m.def("mamba_pool_destroy", &py_mamba_pool_destroy, "Destroy Mamba checkpoint host backing pool");
    m.def("mamba_pool_info", &py_mamba_pool_info, "Get Mamba checkpoint host backing pool info");
    m.def("mamba_pool_evict_d2h", &py_mamba_pool_evict_d2h, "Batched GPU D2H eviction of cold Mamba slots to host RAM");
    m.def("mamba_pool_load_h2d", &py_mamba_pool_load_h2d, "Batched GPU H2D promotion of cold Mamba checkpoints to VRAM slots");
    m.def("mamba_pool_copy_blocks", &py_mamba_pool_copy_blocks, "Batched CoW block copy across VRAM and host Mamba slabs");
}
