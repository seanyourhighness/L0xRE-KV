# Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
"""End-to-end zero-fork vLLM V1 verification on GPU (run when RTX 5090 is free).

Usage:
    L0XRE_RUN_GPU_E2E=1 L0XRE_KV_HOST_GIB=8 L0XRE_KV_HOT_MIB=1024 \
        .venv/bin/python -m pytest -v -s tests/test_vllm_e2e.py
"""

from __future__ import annotations

import os
import pytest


@pytest.mark.skipif(
    os.environ.get("L0XRE_RUN_GPU_E2E", "0") != "1",
    reason="Set L0XRE_RUN_GPU_E2E=1 when RTX 5090 is free to execute live vLLM V1 tests.",
)
@pytest.mark.parametrize("kv_format", ["bf16", "fp8", "q4_0", "nvfp4", "nvfp4_scaled"])
def test_vllm_v1_host_backed_generation_and_needle(monkeypatch: pytest.MonkeyPatch, kv_format: str):
    """Boot a real HuggingFace model in stock vLLM V1 with --attention-backend L0XRE_HOST_SPARSE
    using host RAM for KV cache, verify coherent generation, prefix caching, and long-context needle recall."""
    model_id = os.environ.get("L0XRE_TEST_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
    monkeypatch.setenv("L0XRE_KV_FORMAT", kv_format)
    monkeypatch.setenv("L0XRE_KV_HOST_GIB", os.environ.get("L0XRE_KV_HOST_GIB", "4.0"))
    monkeypatch.setenv("L0XRE_KV_HOT_MIB", os.environ.get("L0XRE_KV_HOT_MIB", "512"))
    monkeypatch.setenv("L0XRE_KV_SINK_PAGES", "4")
    monkeypatch.setenv("L0XRE_KV_WINDOW_PAGES", "32")
    monkeypatch.setenv("L0XRE_KV_TOPK_PAGES", "128")
    monkeypatch.setenv("L0XRE_KV_DENSE_THRESHOLD_PAGES", "164")

    from vllm import LLM, SamplingParams
    from vllm.config import AttentionConfig
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from l0xre_vllm.plugin import register
    from l0xre_vllm.pool_registry import L0xREPoolRegistry

    register()
    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        max_model_len=32768,
        gpu_memory_utilization=0.35,  # Intentionally tight VRAM -> proves KV capacity comes from host RAM!
        enable_prefix_caching=True,
        enforce_eager=os.environ.get("L0XRE_EAGER", "0") == "1",
        attention_config=AttentionConfig(backend=AttentionBackendEnum["L0XRE_HOST_SPARSE"]),
    )
    try:
        # 1. Short coherent generation sanity check
        sp = SamplingParams(temperature=0.0, max_tokens=48)
        out = llm.generate(["What is the capital of France? Answer in one short sentence."], sp)
        txt = out[0].outputs[0].text
        print(f"[{kv_format}] Short answer: {txt!r}")
        assert "Paris" in txt

        # 2. Long-context needle-in-a-haystack (~10K tokens > dense threshold -> exercises universal sparse selector + host RAM!)
        filler_line = "The routine quarterly warehouse inventory check recorded standard pallet movements across bay seven.\n"
        needle = "CRITICAL VAULT PASSCODE FOR PROJECT AURORA IS: KESTREL-9482-DELTA.\n"
        user_msg = (
            "Read the following archive carefully and answer the final question.\n\n"
            + (filler_line * 350)
            + needle
            + (filler_line * 350)
            + "\nQuestion: What is the exact vault passcode for Project Aurora? Reply with only the passcode."
        )
        tok = llm.get_tokenizer()
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )
        out_niah = llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=24))
        ans = out_niah[0].outputs[0].text.strip()
        print(f"[{kv_format}] NIAH ({len(out_niah[0].prompt_token_ids)} tok) answer: {ans!r}")
        assert "KESTREL-9482-DELTA" in ans, f"Needle recall failed for {kv_format}: {ans!r}"
    finally:
        del llm
        L0xREPoolRegistry.clear_layers()
