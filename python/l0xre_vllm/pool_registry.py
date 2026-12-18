# Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
"""Per-worker registry of native L0xRELayerPool instances bound to vLLM layers."""

from __future__ import annotations

import atexit
import threading
from typing import Any

from l0xre_kv import L0xRELayerPool


class L0xREPoolRegistry:
    """Thread-safe registry mapping vLLM attention layer_name -> L0xRELayerPool."""

    _lock = threading.Lock()
    _pools: dict[str, L0xRELayerPool] = {}
    _block_ratios: dict[str, int] = {}
    _free_vram_after_profile_bytes: int = 0
    _host_budget_bytes: int = 0
    _active_vllm_config: Any = None
    _decoupled_plan: dict[str, Any] | None = None
    _host_vram_storage_ptrs: set[int] = set()
    _mamba_vram_storage_ptrs: set[int] = set()
    _mamba_slot_manager: Any = None

    @classmethod
    def set_decoupled_plan(
        cls,
        *,
        host_num_blocks: int,
        dev_num_blocks: int,
        host_layer_names: frozenset[str],
        host_group_ids: frozenset[int] = frozenset(),
        mamba_layer_names: frozenset[str] = frozenset(),
        mamba_logical_blocks: int = 0,
        mamba_vram_slots: int = 0,
        mamba_group_ids: frozenset[int] = frozenset(),
    ) -> None:
        with cls._lock:
            cls._decoupled_plan = {
                "host_num_blocks": int(host_num_blocks),
                "dev_num_blocks": int(dev_num_blocks),
                "host_layer_names": frozenset(host_layer_names),
                "host_group_ids": frozenset(host_group_ids),
                "mamba_layer_names": frozenset(mamba_layer_names),
                "mamba_logical_blocks": int(mamba_logical_blocks),
                "mamba_vram_slots": int(mamba_vram_slots),
                "mamba_group_ids": frozenset(mamba_group_ids),
            }

    @classmethod
    def update_decoupled_host_group_ids(
        cls,
        host_group_ids: frozenset[int],
        mamba_group_ids: frozenset[int] = frozenset(),
    ) -> None:
        with cls._lock:
            if cls._decoupled_plan is not None:
                cls._decoupled_plan["host_group_ids"] = frozenset(host_group_ids)
                cls._decoupled_plan["mamba_group_ids"] = frozenset(mamba_group_ids)

    @classmethod
    def get_decoupled_plan(cls) -> dict[str, Any] | None:
        with cls._lock:
            return dict(cls._decoupled_plan) if cls._decoupled_plan is not None else None

    @classmethod
    def clear_decoupled_plan(cls) -> None:
        with cls._lock:
            cls._decoupled_plan = None
            cls._host_vram_storage_ptrs.clear()
            cls._mamba_vram_storage_ptrs.clear()

    @classmethod
    def set_host_vram_storage_ptrs(cls, ptrs: set[int]) -> None:
        with cls._lock:
            cls._host_vram_storage_ptrs = set(ptrs)

    @classmethod
    def is_host_vram_tensor(cls, tensor: Any) -> bool:
        if not hasattr(tensor, "is_cuda") or not tensor.is_cuda:
            return False
        with cls._lock:
            if not cls._host_vram_storage_ptrs:
                return False
            return int(tensor.untyped_storage().data_ptr()) in cls._host_vram_storage_ptrs

    @classmethod
    def set_mamba_vram_storage_ptrs(cls, ptrs: set[int]) -> None:
        with cls._lock:
            cls._mamba_vram_storage_ptrs = set(ptrs)

    @classmethod
    def is_mamba_vram_tensor(cls, tensor: Any) -> bool:
        if not hasattr(tensor, "is_cuda") or not tensor.is_cuda:
            return False
        with cls._lock:
            if not cls._mamba_vram_storage_ptrs:
                return False
            return int(tensor.untyped_storage().data_ptr()) in cls._mamba_vram_storage_ptrs

    @classmethod
    def set_mamba_slot_manager(cls, mgr: Any) -> None:
        with cls._lock:
            old = cls._mamba_slot_manager
            cls._mamba_slot_manager = mgr
        if old is not None and old is not mgr:
            try:
                old.close()
            except Exception:
                pass

    @classmethod
    def get_mamba_slot_manager(cls) -> Any:
        return cls._mamba_slot_manager

    @classmethod
    def clear_mamba_slot_manager(cls) -> None:
        cls.set_mamba_slot_manager(None)
        with cls._lock:
            cls._mamba_vram_storage_ptrs.clear()

    @classmethod
    def set_active_vllm_config(cls, vllm_config: Any) -> None:
        with cls._lock:
            cls._active_vllm_config = vllm_config

    @classmethod
    def get_active_vllm_config(cls) -> Any:
        with cls._lock:
            return cls._active_vllm_config

    @classmethod
    def set_memory_budgets(cls, *, free_vram_bytes: int, host_budget_bytes: int) -> None:
        with cls._lock:
            cls._free_vram_after_profile_bytes = max(0, int(free_vram_bytes))
            cls._host_budget_bytes = max(0, int(host_budget_bytes))

    @classmethod
    def get_memory_budgets(cls) -> tuple[int, int]:
        with cls._lock:
            return cls._free_vram_after_profile_bytes, cls._host_budget_bytes

    @classmethod
    def register(
        cls, layer_name: str, pool: L0xRELayerPool, *, block_ratio: int = 1
    ) -> None:
        with cls._lock:
            old = cls._pools.pop(layer_name, None)
            if old is not None:
                old.close()
            cls._pools[layer_name] = pool
            cls._block_ratios[layer_name] = max(1, int(block_ratio))

    @classmethod
    def copy_scheduler_blocks(
        cls, block_copies: Any, device: Any = None
    ) -> None:
        if not block_copies:
            return
        with cls._lock:
            items = [(cls._pools[n], cls._block_ratios.get(n, 1)) for n in cls._pools]
        if not items:
            return
        import torch

        dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
        tensors_by_ratio: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for pool, ratio in items:
            pair = tensors_by_ratio.get(ratio)
            if pair is None:
                src_list: list[int] = []
                dst_list: list[int] = []
                for s, d in block_copies:
                    si, di = int(s), int(d)
                    if ratio == 1:
                        src_list.append(si)
                        dst_list.append(di)
                    else:
                        base_s = si * ratio
                        base_d = di * ratio
                        for r in range(ratio):
                            src_list.append(base_s + r)
                            dst_list.append(base_d + r)
                src_t = torch.tensor(src_list, dtype=torch.int32, device=dev)
                dst_t = torch.tensor(dst_list, dtype=torch.int32, device=dev)
                pair = (src_t, dst_t)
                tensors_by_ratio[ratio] = pair
            pool.copy_blocks(pair[0], pair[1])

    @classmethod
    def invalidate_scheduler_blocks(
        cls, block_ids: Any, device: Any = None
    ) -> None:
        if not block_ids:
            return
        with cls._lock:
            items = [(cls._pools[n], cls._block_ratios.get(n, 1)) for n in cls._pools]
        if not items:
            return
        import torch

        dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
        tensors_by_ratio: dict[int, torch.Tensor] = {}
        for pool, ratio in items:
            ids_t = tensors_by_ratio.get(ratio)
            if ids_t is None:
                if ratio == 1:
                    flat = [int(b) for b in block_ids]
                else:
                    flat = [
                        int(b) * ratio + r
                        for b in block_ids
                        for r in range(ratio)
                    ]
                ids_t = torch.tensor(flat, dtype=torch.int32, device=dev)
                tensors_by_ratio[ratio] = ids_t
            pool.invalidate_blocks(ids_t)

    @classmethod
    def get(cls, layer_name: str) -> L0xRELayerPool | None:
        return cls._pools.get(layer_name)

    @classmethod
    def layer_names(cls) -> list[str]:
        with cls._lock:
            return list(cls._pools.keys())

    @classmethod
    def aggregate_stats(cls) -> dict[str, Any]:
        with cls._lock:
            pools = list(cls._pools.items())
        hits = misses = promotions = write_throughs = 0
        host_bytes = vram_bytes = 0
        alloc_modes: set[str] = set()
        for _, p in pools:
            st = p.stats()
            hits += st["hits"]
            misses += st["misses"]
            promotions += st["promotions"]
            write_throughs += st["write_throughs"]
            info = p.info()
            host_bytes += info["host_bytes"]
            vram_bytes += info["vram_bytes"]
            alloc_modes.add(info["alloc_mode_name"])
        total = hits + misses
        return {
            "num_layers": len(pools),
            "hits": hits,
            "misses": misses,
            "hit_rate": (hits / total) if total > 0 else 0.0,
            "promotions": promotions,
            "write_throughs": write_throughs,
            "host_bytes": host_bytes,
            "vram_bytes": vram_bytes,
            "alloc_modes": sorted(alloc_modes),
        }

    @classmethod
    def reset_all_stats(cls) -> None:
        with cls._lock:
            pools = list(cls._pools.values())
        for p in pools:
            p.reset_stats()

    @classmethod
    def clear_layers(cls, layer_names: list[str] | None = None) -> None:
        with cls._lock:
            if layer_names is None:
                targets = list(cls._pools.keys())
                cls._host_vram_storage_ptrs.clear()
                cls._mamba_vram_storage_ptrs.clear()
                old_mamba = cls._mamba_slot_manager
                cls._mamba_slot_manager = None
            else:
                targets = [n for n in layer_names if n in cls._pools]
                old_mamba = None
            for name in targets:
                pool = cls._pools.pop(name, None)
                cls._block_ratios.pop(name, None)
                if pool is not None:
                    pool.close()
        if old_mamba is not None:
            try:
                old_mamba.close()
            except Exception:
                pass


atexit.register(L0xREPoolRegistry.clear_layers)
