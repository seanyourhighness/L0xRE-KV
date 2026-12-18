# Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
"""CPU-only unit tests for vLLM V1 plugin discovery, backend registration, and config math."""

from __future__ import annotations

import os
import pytest
import torch

from l0xre_kv import kv_page_bytes
from l0xre_vllm.config import L0xREvLLMConfig


def test_kv_page_bytes_alignment_and_density():
    bf16_b = kv_page_bytes("bf16", 16, 4, 128)
    fp8_b = kv_page_bytes("fp8", 16, 4, 128)
    q4_b = kv_page_bytes("q4_0", 16, 4, 128)
    assert bf16_b % 16 == 0 and fp8_b % 16 == 0 and q4_b % 16 == 0
    assert bf16_b == 16 * 4 * 256
    assert fp8_b == 16 * 4 * 144  # 128 + 2B scale -> 144B aligned
    assert q4_b == 16 * 4 * 72    # 4 * 18B = 72B
    assert bf16_b / q4_b == pytest.approx(3.5556, rel=1e-3)


def test_config_from_env_defaults_and_overrides(monkeypatch: pytest.MonkeyPatch):
    for key in list(os.environ):
        if key.startswith("L0XRE_KV_"):
            monkeypatch.delenv(key, raising=False)

    cfg = L0xREvLLMConfig.from_env()
    assert cfg.kv_format == "fp8"
    assert cfg.hot_ways == 4
    assert cfg.sink_pages == 4
    assert cfg.window_pages == 32
    assert cfg.top_k_pages == 128
    assert cfg.max_selected_pages == 164
    assert cfg.resolve_host_budget_bytes() > 0

    monkeypatch.setenv("L0XRE_KV_FORMAT", "int4")
    monkeypatch.setenv("L0XRE_KV_TOPK_PAGES", "256")
    monkeypatch.setenv("L0XRE_KV_FORCE_DENSE", "1")
    cfg2 = L0xREvLLMConfig.from_env()
    assert cfg2.kv_format == "q4_0"
    assert cfg2.top_k_pages == 256
    assert cfg2.force_dense is True


def test_vllm_general_plugin_discovery_and_registration():
    from vllm.platforms.interface import DeviceCapability
    from vllm.plugins import load_general_plugins
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    load_general_plugins()
    assert "L0XRE_HOST_SPARSE" in AttentionBackendEnum._member_map_
    backend_enum = AttentionBackendEnum["L0XRE_HOST_SPARSE"]
    backend_cls = backend_enum.get_class()
    assert backend_cls.get_name() == "L0XRE_HOST_SPARSE"
    assert backend_cls.get_supported_head_sizes() == [64, 128, 256]

    for head_dim in (64, 128, 256):
        reasons = backend_cls.validate_configuration(
            head_size=head_dim,
            dtype=torch.bfloat16,
            kv_cache_dtype="auto",
            block_size=16,
            use_mla=False,
            has_sink=False,
            use_sparse=False,
            use_mm_prefix=False,
            use_per_head_quant_scales=False,
            device_capability=DeviceCapability(12, 0),
            attn_type=AttentionType.DECODER,
        )
        assert reasons == [], f"Unexpected invalid reasons for head_dim={head_dim}: {reasons}"


def test_qwen4_qsa_adapter_hooks_install_cleanly():
    import vllm.models.qwen4_exp.nvidia.model  # noqa: F401
    from vllm.models.qwen4_exp.nvidia import qsa as qwen4_qsa_mod
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    assert qwen4_qsa_mod.Qwen4ExpQSAAttention.__init__.__name__ == "l0xre_qwen4_attn_init"
    assert qwen4_qsa_mod.Qwen4ExpQSAImpl.do_kv_cache_update.__name__ == "l0xre_qwen4_do_kv_cache_update"
    assert qwen4_qsa_mod.Qwen4ExpQSAImpl.forward.__name__ == "l0xre_qwen4_impl_forward"


def test_ple_cpp_cache_exact_parity_and_hit_rate(tmp_path):
    from l0xre_kv import _C

    row_bytes = 128
    rows_per_shard = 512
    num_shards = 3
    gen = torch.Generator().manual_seed(42)
    shard_tensors = [
        torch.randint(0, 256, (rows_per_shard, row_bytes), dtype=torch.uint8, generator=gen)
        for _ in range(num_shards)
    ]
    fds_list = []
    bases_list = []
    for s_idx, t in enumerate(shard_tensors):
        p = tmp_path / f"shard_{s_idx}.bin"
        prefix = bytes([0xAA]) * (64 * (s_idx + 1))
        p.write_bytes(prefix + t.numpy().tobytes())
        fds_list.append(os.open(str(p), os.O_RDONLY))
        bases_list.append(len(prefix))

    handle = _C.ple_cache_create(row_bytes, 4, 4)
    try:
        fds = torch.tensor(fds_list, dtype=torch.int64)
        bases = torch.tensor(bases_list, dtype=torch.int64)
        # First pass: 128 distinct rows (parallel pread path, all misses)
        shard_idx = torch.tensor([i % num_shards for i in range(128)], dtype=torch.int64)
        local_idx = torch.tensor([(i * 7) % rows_per_shard for i in range(128)], dtype=torch.int64)
        out1 = torch.empty((128, row_bytes), dtype=torch.uint8)
        _C.ple_cache_read_rows(handle, fds, bases, shard_idx, local_idx, out1)

        expected = torch.stack([shard_tensors[int(s)][int(l)] for s, l in zip(shard_idx, local_idx)])
        assert torch.equal(out1, expected), "First-pass parallel pread mismatch!"

        st1 = _C.ple_cache_stats(handle)
        assert st1["hits"] == 0 and st1["misses"] == 128

        # Second pass: same 128 rows -> 100% cache hit, zero syscalls!
        out2 = torch.zeros((128, row_bytes), dtype=torch.uint8)
        _C.ple_cache_read_rows(handle, fds, bases, shard_idx, local_idx, out2)
        assert torch.equal(out2, expected), "Second-pass cache hit mismatch!"

        st2 = _C.ple_cache_stats(handle)
        assert st2["hits"] == 128 and st2["misses"] == 128
        assert st2["hit_rate"] == pytest.approx(0.5)
    finally:
        _C.ple_cache_destroy(handle)
        for fd in fds_list:
            os.close(fd)


def test_ple_cpp_mmap_gather_ids_exact_parity(tmp_path):
    from l0xre_kv import _C

    row_bytes = 128
    shard_size = 512
    num_shards = 4
    vocab_size = shard_size * num_shards
    gen = torch.Generator().manual_seed(123)
    full_table = torch.randint(0, 256, (vocab_size, row_bytes), dtype=torch.uint8, generator=gen)

    p = tmp_path / "ple_combined.safetensors"
    header = bytes([0x55]) * 4096
    p.write_bytes(header + full_table.numpy().tobytes())
    fd = os.open(str(p), os.O_RDONLY)

    handle = _C.ple_cache_create(row_bytes, 0, 4)
    try:
        fds = torch.tensor([fd] * num_shards, dtype=torch.int64)
        bases = torch.tensor(
            [len(header) + s * shard_size * row_bytes for s in range(num_shards)],
            dtype=torch.int64,
        )
        # Exercise both initial parallel fault-in (first 8 calls) and subsequent inline path
        for step in range(12):
            n = 384 if step % 2 == 0 else 64
            ids = torch.randint(0, vocab_size, (n,), dtype=torch.int64, generator=gen)
            out = torch.empty((n, row_bytes), dtype=torch.uint8)
            _C.ple_cache_gather_ids(handle, fds, bases, shard_size, vocab_size, ids, out)
            assert torch.equal(out, full_table[ids]), f"mmap gather mismatch on step {step}"

        # Out-of-range ID must raise cleanly
        bad_ids = torch.tensor([vocab_size], dtype=torch.int64)
        bad_out = torch.empty((1, row_bytes), dtype=torch.uint8)
        with pytest.raises(RuntimeError):
            _C.ple_cache_gather_ids(handle, fds, bases, shard_size, vocab_size, bad_ids, bad_out)
    finally:
        _C.ple_cache_destroy(handle)
        os.close(fd)


def test_block_copy_runs_c_contiguous_regression():
    import numpy as np
    from vllm.plugins import load_general_plugins
    from vllm.v1.worker import utils as worker_utils_mod

    load_general_plugins()
    # Reproduce upstream vLLM 0.36 Fortran-order bug when 1 unified storage view is copied
    blocks = torch.zeros((16, 4096), dtype=torch.uint8)
    pairs = np.array([[i, i + 8] for i in range(8)], dtype=np.int64)
    runs = worker_utils_mod._block_copy_runs(blocks, pairs)
    assert runs.flags.c_contiguous, (
        f"_block_copy_runs must return C-contiguous array, got strides={runs.strides}"
    )
    assert runs.shape == (3, 8)


def test_qwen4_dflash2_and_post_load_hooks_installed():
    import vllm.models.qwen4_exp.nvidia.model as q4_model
    from vllm.plugins import load_general_plugins
    from vllm.v1.worker import utils as worker_utils_mod
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator as df_spec
    from vllm.v1.worker.gpu.spec_decode.dflash2 import (
        config as df2_cfg,
        speculator as df2_spec,
    )

    load_general_plugins()
    assert getattr(q4_model.Qwen4ExpForConditionalGeneration, "supports_eagle3", False) is True
    assert hasattr(q4_model.Qwen4ExpForConditionalGeneration, "set_aux_hidden_state_layers")
    assert "draft_lm_head_quantization" in df2_cfg.DFlash2SpeculatorConfig.supported_options
    assert df_spec.DFlashSpeculator.init_cudagraph_manager.__name__ == "l0xre_dflash_init_cg"
    assert df2_spec.DFlash2Speculator._generate_draft.__name__ == "l0xre_dflash2_generate_draft"
    assert worker_utils_mod.copy_kv_cache_blocks_inplace.__name__ == "l0xre_copy_kv_cache_blocks_inplace"
    assert worker_utils_mod.KVBlockZeroer.zero_block_ids.__name__ == "l0xre_zero_block_ids"


def test_pool_registry_scheduler_block_ratio_copy_and_invalidate():
    from l0xre_vllm.pool_registry import L0xREPoolRegistry

    class _FakePool:
        def __init__(self):
            self.copies: list[tuple[list[int], list[int]]] = []
            self.invalidated: list[list[int]] = []

        def copy_blocks(self, src: torch.Tensor, dst: torch.Tensor) -> None:
            self.copies.append((src.tolist(), dst.tolist()))

        def invalidate_blocks(self, block_ids: torch.Tensor) -> None:
            self.invalidated.append(block_ids.tolist())

        def close(self) -> None:
            pass

    fake = _FakePool()
    layer_name = "_unit_test_ratio_layer"
    try:
        L0xREPoolRegistry.register(layer_name, fake, block_ratio=2)
        L0xREPoolRegistry.copy_scheduler_blocks([(1, 5), (3, 7)], device=torch.device("cpu"))
        assert fake.copies == [([2, 3, 6, 7], [10, 11, 14, 15])]

        L0xREPoolRegistry.invalidate_scheduler_blocks([2, 4], device=torch.device("cpu"))
        assert fake.invalidated == [[4, 5, 8, 9]]
    finally:
        L0xREPoolRegistry.clear_layers([layer_name])


def test_vllm_compatibility_guardrail():
    from l0xre_vllm.plugin import check_vllm_compatibility

    info = check_vllm_compatibility(strict=True)
    assert info["required_ok"] is True
    assert info["missing_required"] == []
    assert all(info["optional_hooks"].values())


def test_decoupled_pool_copy_and_zero_routing():
    from l0xre_vllm.plugin import (
        HOST_BLOCK_ID_TAG,
        _is_host_tagged_block_id,
        _tag_host_block_id,
        _untag_host_block_id,
    )
    from l0xre_vllm.pool_registry import L0xREPoolRegistry
    from vllm.plugins import load_general_plugins
    from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
    from vllm.v1.worker import utils as worker_utils_mod

    load_general_plugins()
    assert _is_host_tagged_block_id(_tag_host_block_id(7))
    assert _untag_host_block_id(_tag_host_block_id(7)) == 7
    assert not _is_host_tagged_block_id(7)
    assert HOST_BLOCK_ID_TAG == (1 << 29)

    if not torch.cuda.is_available():
        return

    # Allocate two distinct CUDA slabs with DIFFERENT num_blocks (host=6, dev=10)
    host_slab = torch.arange(6 * 128, dtype=torch.int32, device="cuda").view(6, 128)
    dev_slab = (10000 + torch.arange(10 * 128, dtype=torch.int32, device="cuda")).view(10, 128)

    class _FakePool:
        def __init__(self):
            self.copies: list[tuple[list[int], list[int]]] = []

        def copy_blocks(self, src: torch.Tensor, dst: torch.Tensor) -> None:
            self.copies.append((src.tolist(), dst.tolist()))

        def close(self) -> None:
            pass

    fake = _FakePool()
    try:
        L0xREPoolRegistry.register("_unit_decoupled_layer", fake, block_ratio=1)
        L0xREPoolRegistry.set_decoupled_plan(
            host_num_blocks=6,
            dev_num_blocks=10,
            host_layer_names=frozenset({"_unit_decoupled_layer"}),
            host_group_ids=frozenset({0}),
        )
        L0xREPoolRegistry.set_host_vram_storage_ptrs({int(host_slab.untyped_storage().data_ptr())})

        # Copy block 1 -> 4 in dev_slab, and block 2 -> 5 in host_slab (tagged!)
        copies = [
            KVCacheBlockCopy(src_block_id=1, dst_block_id=4),
            KVCacheBlockCopy(
                src_block_id=_tag_host_block_id(2),
                dst_block_id=_tag_host_block_id(5),
            ),
        ]
        worker_utils_mod.copy_kv_cache_blocks_inplace([host_slab, dev_slab], 10, copies)
        torch.cuda.synchronize()

        # Verify strict isolation: dev block 4 got dev block 1; host block 4 untouched!
        assert torch.equal(dev_slab[4], dev_slab[1])
        assert not torch.equal(host_slab[4], host_slab[1])
        # Verify host block 5 got host block 2; dev block 5 untouched!
        assert torch.equal(host_slab[5], host_slab[2])
        assert not torch.equal(dev_slab[5], dev_slab[2])
        # Verify L0xREPoolRegistry only received the untagged host copy (2 -> 5)
        assert fake.copies == [([2], [5])]
    finally:
        L0xREPoolRegistry.clear_layers(["_unit_decoupled_layer"])
        L0xREPoolRegistry.clear_decoupled_plan()


def test_decoupled_coordinator_and_manager_lifecycle():
    from l0xre_vllm.plugin import _is_host_tagged_block_id, _untag_host_block_id
    from vllm.plugins import load_general_plugins
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import get_max_concurrency_for_kv_cache_config
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        MambaManager,
    )
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheConfig,
        KVCacheGroup,
        MambaSpec,
    )
    from vllm.v1.request import RequestStatus

    load_general_plugins()

    attn_spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    mamba_spec = MambaSpec(
        shapes=((16, 4), (4, 16, 16)),
        dtypes=(torch.bfloat16, torch.bfloat16),
        block_size=16,
    )
    grp_host = KVCacheGroup(
        kv_cache_specs={"qsa.0": attn_spec},
        manager_config=FullAttentionManager.layer_config(attn_spec).manager_config,
        block_size=16,
    )
    grp_dev = KVCacheGroup(
        kv_cache_specs={"mamba.0": mamba_spec},
        manager_config=MambaManager.layer_config(
            mamba_spec, enable_prefix_caching=True
        ).manager_config,
        block_size=16,
    )
    kv_cfg = KVCacheConfig(
        num_blocks=20,
        kv_cache_tensors=[],
        kv_cache_groups=[grp_host, grp_dev],
        needs_kv_cache_zeroing=True,
    )
    kv_cfg._l0xre_host_group_ids = frozenset({0})
    kv_cfg._l0xre_host_num_blocks = 8

    # Verify decoupled concurrency math: host=8/(64/16)=2.0x vs dev=20/2=10.0x -> 2.0x
    class _FakeVllmCfg:
        max_in_flight_tokens = 64

        class model_config:
            max_model_len = 64

        class parallel_config:
            decode_context_parallel_size = 1

        class cache_config:
            block_size = 16
            prefix_cache_retention_interval = 0

    conc = get_max_concurrency_for_kv_cache_config(_FakeVllmCfg(), kv_cfg)
    assert abs(conc - 2.0) < 1e-6, f"Expected 2.0x host-limited concurrency, got {conc}"

    mgr = KVCacheManager(
        kv_cache_config=kv_cfg,
        max_model_len=64,
        enable_caching=True,
        hash_block_size=16,
        scheduler_block_size=16,
    )
    assert mgr.coordinator._l0xre_host_pool is not None
    assert mgr.coordinator.single_type_managers[0].block_pool is mgr.coordinator._l0xre_host_pool
    assert mgr.coordinator.single_type_managers[1].block_pool is mgr.block_pool

    class _FakeReq:
        def __init__(self, rid: str, n_toks: int):
            self.request_id = rid
            self.num_tokens = n_toks
            self.num_prompt_tokens = n_toks
            self.num_computed_tokens = 0
            self.num_in_flight_tokens = 0
            self.status = RequestStatus.WAITING
            self.block_hashes = []
            self.shared_prefix_boundary = 0
            self.prefix_cache_hit_limit = None
            self.num_preemptions = 0

    req1 = _FakeReq("r1", 48)  # needs 3 host blocks (bs=16) and 1-2 dev blocks
    blks1 = mgr.allocate_slots(req1, num_new_tokens=48, has_scheduled_reqs=False)
    assert blks1 is not None
    assert mgr.usage > 0.0

    # Newly allocated host block IDs must be HOST_TAGGED
    new_ids = mgr.take_new_block_ids()
    assert len(new_ids) == 3
    assert all(_is_host_tagged_block_id(b) for b in new_ids)
    assert all(1 <= _untag_host_block_id(b) < 8 for b in new_ids)

    # A second request requiring 6 host blocks (> remaining 4 host blocks) must be denied cleanly
    req2 = _FakeReq("r2", 64)
    # Allocate 3 more blocks first so only 1 host block remains (8 total - 1 null - 6 used = 1 free)
    req1b = _FakeReq("r1b", 48)
    assert mgr.allocate_slots(req1b, num_new_tokens=48, has_scheduled_reqs=True) is not None
    assert mgr.allocate_slots(req2, num_new_tokens=64, has_scheduled_reqs=True) is None

    # Pop and free both requests -> BOTH pools must return to 0.0 usage (zero leak!)
    popped = mgr.pop_blocks_for_free(req1) + mgr.pop_blocks_for_free(req1b)
    mgr.free_blocks(reversed(popped))
    assert mgr.usage == 0.0
    assert mgr.block_pool.get_num_free_blocks() == 19
    assert mgr.coordinator._l0xre_host_pool.get_num_free_blocks() == 7


def test_ws1_ws2_ws4_config_policies_and_nvfp4_aliases(monkeypatch):
    from l0xre_vllm.config import L0xREvLLMConfig

    monkeypatch.setenv("L0XRE_KV_FORMAT", "fp4")
    monkeypatch.setenv("L0XRE_KV_PREFILL_ADMIT_POLICY", "protect_decode")
    monkeypatch.setenv("L0XRE_KV_PREFILL_THRESH_TOKENS", "128")
    monkeypatch.setenv("L0XRE_KV_PREFILL_WRITEBACK_DMA", "1")
    cfg = L0xREvLLMConfig.from_env()
    assert cfg.kv_format == "nvfp4"
    # Decode (< 128) always uses admit=0 and enable_promotion=True
    assert cfg.resolve_prefill_admit_mode(16, in_cudagraph=False) == 0
    assert cfg.should_enable_promotion(16, 300_000, 65_536) is True
    # Bulk prefill (>= 128) uses protect_decode (1) | writeback flag (0x100) only outside CUDA graph
    assert cfg.resolve_prefill_admit_mode(512, in_cudagraph=False) == (1 | 0x100)
    assert cfg.resolve_prefill_admit_mode(512, in_cudagraph=True) == 1
    # Promotion throttled when max_seq_len > hot_token_capacity, enabled when <=
    assert cfg.should_enable_promotion(512, 300_000, 65_536) is False
    assert cfg.should_enable_promotion(512, 32_768, 65_536) is True

    monkeypatch.setenv("L0XRE_KV_FORMAT", "fp4_scaled")
    cfg2 = L0xREvLLMConfig.from_env()
    assert cfg2.kv_format == "nvfp4_scaled"

    # Invalid prefill admit policy must fail fast with ValueError
    monkeypatch.setenv("L0XRE_KV_PREFILL_ADMIT_POLICY", "protect_decodes")
    with pytest.raises(ValueError, match="Unsupported L0XRE_KV_PREFILL_ADMIT_POLICY"):
        L0xREvLLMConfig.from_env()


def test_decoupled_kv_cache_config_block_pool_ids_and_warmup_bounds():
    """Regression test: when host_num_blocks < dev_num_blocks (e.g. 542 < 3148),
    KVCacheConfig.block_pool_ids / pool_num_blocks / num_blocks_per_group must
    expose the decoupled host pool so vLLM's _WarmupBlockIds and set_dummy_context
    never assign OOB block IDs (>= host_num_blocks) to host-backed groups."""
    from types import SimpleNamespace

    from l0xre_vllm.plugin import register
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
    from vllm.v1.worker.gpu.warmup import _WarmupBlockIds

    register()

    spec = AttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.bfloat16,
    )
    mgr_cfg = FullAttentionManager.layer_config(spec).manager_config
    groups = [
        KVCacheGroup(
            kv_cache_specs={f"dev_{i}": spec},
            manager_config=mgr_cfg,
            block_size=16,
        )
        for i in range(33)
    ]
    groups.insert(
        32,
        KVCacheGroup(
            kv_cache_specs={"qsa_0": spec},
            manager_config=mgr_cfg,
            block_size=16,
        ),
    )

    # Control: plain KVCacheConfig (no decoupled attrs) must remain 100% untouched
    plain_cfg = KVCacheConfig(num_blocks=3148, kv_cache_tensors=[], kv_cache_groups=groups)
    assert plain_cfg.block_pool_ids == (0,) * 34
    assert plain_cfg.pool_num_blocks(0) == 3148
    assert plain_cfg.num_blocks_per_group(3148) == (3148,) * 34

    # Decoupled: group 32 has only 542 host blocks while dev groups have 3148
    dec_cfg = KVCacheConfig(num_blocks=3148, kv_cache_tensors=[], kv_cache_groups=groups)
    dec_cfg._l0xre_host_group_ids = frozenset({32})
    dec_cfg._l0xre_host_num_blocks = 542

    expected_pool_ids = tuple(1 if i == 32 else 0 for i in range(34))
    assert dec_cfg.block_pool_ids == expected_pool_ids
    assert dec_cfg.pool_num_blocks(0) == 3148
    assert dec_cfg.pool_num_blocks(1) == 542
    per_group = dec_cfg.num_blocks_per_group(3148)
    assert per_group[32] == 542
    assert all(per_group[i] == 3148 for i in range(34) if i != 32)

    # Simulate _WarmupBlockIds allocating 32 concurrent requests (2 blocks per dev group, 1 per host)
    fake_runner = SimpleNamespace(kv_cache_config=dec_cfg, extensible_kv_cache=None)
    wb = _WarmupBlockIds(fake_runner)  # type: ignore[arg-type]
    assert wb._capacities == [3148, 542]
    counts = [2 if i != 32 else 1 for i in range(34)]
    assert wb.num_reqs_fitting(counts) == 3147 // (33 * 2)
    host_ids_seen = []
    dev_ids_seen = []
    for _ in range(32):
        alloc = wb.alloc(counts)
        for gid, ids in enumerate(alloc):
            if gid == 32:
                host_ids_seen.extend(ids)
            else:
                dev_ids_seen.extend(ids)
    assert host_ids_seen == list(range(1, 33))
    assert all(1 <= b < 542 for b in host_ids_seen)
    assert all(1 <= b < 3148 for b in dev_ids_seen)


def test_host_group_vram_frac_and_qwen4_adapter_helpers(monkeypatch: pytest.MonkeyPatch):
    """Verify L0XRE_KV_HOST_GROUP_VRAM_FRAC clamping, unset host_gib in prefix block sizing, and QSA layer count."""
    from types import SimpleNamespace
    from l0xre_vllm.qwen4_adapter import (
        _resolve_qwen4_compress_ratio,
        _resolve_qwen4_qsa_layer_count,
        resolve_auto_prefix_block_size,
    )

    for key in ("L0XRE_KV_HOST_GROUP_VRAM_FRAC", "L0XRE_KV_HOST_GIB", "L0XRE_KV_QWEN4_PREFIX_BLOCK_SIZE"):
        monkeypatch.delenv(key, raising=False)

    assert L0xREvLLMConfig.from_env().host_group_vram_frac == pytest.approx(0.50)

    monkeypatch.setenv("L0XRE_KV_HOST_GROUP_VRAM_FRAC", "0.75")
    assert L0xREvLLMConfig.from_env().host_group_vram_frac == pytest.approx(0.75)

    monkeypatch.setenv("L0XRE_KV_HOST_GROUP_VRAM_FRAC", "0.01")
    assert L0xREvLLMConfig.from_env().host_group_vram_frac == pytest.approx(0.05)

    monkeypatch.setenv("L0XRE_KV_HOST_GROUP_VRAM_FRAC", "1.5")
    assert L0xREvLLMConfig.from_env().host_group_vram_frac == pytest.approx(0.95)

    # Must not raise TypeError when L0XRE_KV_HOST_GIB is unset
    bs = resolve_auto_prefix_block_size()
    assert bs in (1024, 2048, 4096)
    assert (bs & (bs - 1)) == 0

    # Qwen3.8-Flash-Next: 48 layers = 12x (3 GDN + 1 indexed_attention or full_attention)
    flash_next_layers = ["linear_attention", "linear_attention", "linear_attention", "indexed_attention"] * 12
    mc_flash = SimpleNamespace(
        hf_text_config=SimpleNamespace(layer_types=flash_next_layers, indexer_compress_ratio=4),
        hf_config=None,
    )
    assert _resolve_qwen4_qsa_layer_count(mc_flash) == 12
    assert _resolve_qwen4_compress_ratio(mc_flash) == 4

    flash_next_full = ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 12
    mc_flash_full = SimpleNamespace(
        hf_text_config=SimpleNamespace(layer_types=flash_next_full, indexer_compress_ratio=4),
        hf_config=None,
    )
    assert _resolve_qwen4_qsa_layer_count(mc_flash_full) == 12

    # Fallback when layer_types missing
    mc_fallback = SimpleNamespace(hf_text_config=SimpleNamespace(), hf_config=None)
    assert _resolve_qwen4_qsa_layer_count(mc_fallback) == 10
    assert _resolve_qwen4_compress_ratio(mc_fallback) == 4


def test_dev_blocks_and_cold_prefill_fa_metadata(monkeypatch: pytest.MonkeyPatch):
    """Verify L0XRE_KV_DEV_BLOCKS, L0XRE_KV_COLD_PREFILL_FA, and pure-cold-prefill builder detection."""
    from types import SimpleNamespace
    from l0xre_vllm.backend import L0xREHostSparseMetadataBuilder
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.kv_cache_interface import AttentionSpec

    for k in ("L0XRE_KV_DEV_BLOCKS", "L0XRE_KV_COLD_PREFILL_FA"):
        monkeypatch.delenv(k, raising=False)

    cfg = L0xREvLLMConfig.from_env()
    assert cfg.dev_blocks == 0
    assert cfg.cold_prefill_fa is True

    monkeypatch.setenv("L0XRE_KV_DEV_BLOCKS", "8192")
    monkeypatch.setenv("L0XRE_KV_COLD_PREFILL_FA", "0")
    cfg2 = L0xREvLLMConfig.from_env()
    assert cfg2.dev_blocks == 8192
    assert cfg2.cold_prefill_fa is False

    # Verify builder marks pure-cold prefill (seq_lens == q_lens) vs decode / continuation
    monkeypatch.setenv("L0XRE_KV_COLD_PREFILL_FA", "1")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = AttentionSpec(block_size=128, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)
    vllm_cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=512, max_num_seqs=16)
    )
    builder = L0xREHostSparseMetadataBuilder(spec, ["l0"], vllm_cfg, dev)  # type: ignore[arg-type]

    # Case 1: 2-req pure cold prefill (q_lens = [128, 192] == seq_lens)
    bt = torch.zeros((2, 4), dtype=torch.int32, device=dev)
    sm = torch.arange(320, dtype=torch.int64, device=dev)
    common_cold = CommonAttentionMetadata(
        query_start_loc=torch.tensor([0, 128, 320], dtype=torch.int32, device=dev),
        query_start_loc_cpu=torch.tensor([0, 128, 320], dtype=torch.int32),
        seq_lens=torch.tensor([128, 192], dtype=torch.int32, device=dev),
        num_reqs=2,
        num_actual_tokens=320,
        max_query_len=192,
        max_seq_len=192,
        block_table_tensor=bt,
        slot_mapping=sm,
        causal=True,
    )
    meta_cold = builder.build(0, common_cold)
    assert meta_cold.is_pure_cold_prefill is True
    assert meta_cold.query_start_loc.tolist() == [0, 128, 320]

    # Case 2: 2-req continuation prefill (seq_len > q_len on req 1)
    common_cont = CommonAttentionMetadata(
        query_start_loc=torch.tensor([0, 128, 256], dtype=torch.int32, device=dev),
        query_start_loc_cpu=torch.tensor([0, 128, 256], dtype=torch.int32),
        seq_lens=torch.tensor([128, 256], dtype=torch.int32, device=dev),
        num_reqs=2,
        num_actual_tokens=256,
        max_query_len=128,
        max_seq_len=256,
        block_table_tensor=bt,
        slot_mapping=sm[:256],
        causal=True,
    )
    meta_cont = builder.build(0, common_cont)
    assert meta_cont.is_pure_cold_prefill is False

    # Case 3: 16-req decode (max_query_len == 1, num_actual_tokens == 16)
    bt16 = torch.zeros((16, 4), dtype=torch.int32, device=dev)
    common_dec = CommonAttentionMetadata(
        query_start_loc=torch.arange(17, dtype=torch.int32, device=dev),
        query_start_loc_cpu=torch.arange(17, dtype=torch.int32),
        seq_lens=torch.full((16,), 256, dtype=torch.int32, device=dev),
        num_reqs=16,
        num_actual_tokens=16,
        max_query_len=1,
        max_seq_len=256,
        block_table_tensor=bt16,
        slot_mapping=sm[:16],
        causal=True,
    )
    meta_dec = builder.build(0, common_dec)
    assert meta_dec.is_pure_cold_prefill is False
    assert meta_dec.max_query_len == 1
