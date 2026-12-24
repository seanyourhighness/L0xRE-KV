# L0xRE-KV

Keep more active context in vLLM by storing attention keys and values in pinned system RAM. A bounded GPU cache holds frequently used pages. The plugin registers through [vLLM’s general plugin interface](https://docs.vllm.ai/en/latest/design/plugin_system/) and runs with an unmodified vLLM installation.

[Download v0.1.0](https://github.com/seanyourhighness/L0xRE-KV/releases/tag/v0.1.0) · [CUDA core](csrc/) · [vLLM adapter](python/l0xre_vllm/) · [Tests](tests/) · [MIT license](LICENSE)

## When to use it

Try L0xRE-KV if active sessions or reusable prefixes exceed the KV memory available on your GPU. The benefit depends on how much context stays live between requests. Reads from RAM travel over PCIe, so workloads that already fit in VRAM can run faster on the default backend.

The plugin provides a general attention backend, model-specific QSA hooks and optional host storage for recurrent prefix checkpoints. It does not move model weights into RAM. Quantization and sparse selection can change answers. Compare quality and latency on your own prompts.

## Verified benchmarks

All numbers below are from live OpenAI-compatible `vllm serve` runs (unmodified vLLM V1 + `L0xRE-KV` plugin).

### 1. Multi-turn prefix retention under VRAM pressure (1× H100 NVL & 1× H200 NVL)

Using the universal `--attention-backend L0XRE_HOST_SPARSE` backend on `nvidia/Llama-3.3-70B-Instruct-FP8` (~20K-token sessions per user, `0` preemptions). When active context fits in VRAM (16 users on H200), stock vLLM is faster; once active KV exceeds VRAM, stock vLLM evicts prefixes (`0%` hit rate) while L0xRE-KV keeps them warm in host RAM:

| Hardware & Workload | Stock vLLM Turn-2 Median TTFT (Prefix Hit) | L0xRE-KV Turn-2 Median TTFT (Prefix Hit) | Turn-2 Speedup | Recall (T1 / T2) |
| --- | --- | --- | --- | --- |
| **1× H100 NVL (94 GB)** · Llama-3.3-70B-FP8 · 8 users (~172K tok) | `4.92 s` (`0.0%`) | **`0.31 s`** (`99.8%`, `q4_0`) | **16.0×** | 8/8 · 4/4 |
| **1× H100 NVL (94 GB)** · Llama-3.3-70B-FP8 · 16 users (~341K tok) | `5.16 s` (`0.0%`) | **`0.36 s`** (`99.8%`, `q4_0`) | **14.3×** | 16/16 · 4/4 |
| **1× H100 NVL (94 GB)** · Llama-3.3-70B-FP8 · 16 users (~338K tok) | `5.16 s` (`0.0%`) | **`0.39 s`** (`99.8%`, `fp8`) | **13.4×** | 16/16 · 4/4 |
| **1× H200 NVL (141 GB)** · Llama-3.3-70B-FP8 · 16 users (~347K tok) | **`0.08 s`** (`99.8%`, fits VRAM) | `0.24 s` (`99.6%`, `q4_0`) | `0.33×` (VRAM fits) | 16/16 · 4/4 |
| **1× H200 NVL (141 GB)** · Llama-3.3-70B-FP8 · 32 users (~694K tok) | `3.78 s` (`0.0%`) | **`0.39 s`** (`99.6%`, `q4_0`) | **9.7×** | 32/32 · 3/4 |

*Tradeoff:* cold Turn-1 prefill over PCIe is slower than all-VRAM prefill (`~1.4K–2.0K` vs. `~3.7K–5.2K tok/s` on Llama-3.3-70B-FP8). L0xRE-KV wins on multi-turn agent loops, reusable prefixes, and high-concurrency sessions that exceed GPU KV capacity.

### 2. 5M+ live KV tokens on 1× RTX 5090 (32 GB) + system RAM

Using native QSA mode (`L0XRE_KV_QWEN4_QSA=1`) on `nvidia/Qwen4-35B-NVFP4` (`30.9 GiB` pinned host RAM + `3.1 GiB` VRAM KV, CUDA graphs enabled):

| Workload (1× RTX 5090 32 GB, `vllm serve`) | Measured Result | Accuracy / Isolation |
| --- | --- | --- |
| **Decoupled Prefix-Caching Pool** (`5,758,976` live cached KV tokens) | **`299.2 ms` TTFT** on a `312,320`-tok prefix hit (**145.5×** vs. `43.5 s` cold); `116–122 tok/s` decode @ 312.5K depth | Exact early/mid/late recall, `0` bleed, `0.0%` KV leak |
| **5M-Token 16-User Even Split** (`16 × 312.5K` unique sessions, `0` shared blocks) | `4,330–6,040 tok/s` sustained prefill; `140.4 tok/s` uncontested decode @ 312.5K depth; `0` preemptions | **48/48** exact needles, **0/16** cross-user bleed |
| **16-User Mixed HTTP/SSE Fanout** (`nvfp4_scaled` + FP8 DFlash2 speculative decoding) | **`1,765.7 agg tok/s`** (`110.4 tok/s/user` E2E, `182 ms` TTFT); up to `535 tok/s` 1-stream math / `482 tok/s` code | 16/16 HTTP 200, 16/16 PASS |
| **32-Stream Concurrent Decode** (`5.06M` KV pool, MTP-0) | **`2,017.1 agg tok/s`** (`63.0 tok/s/user`) | Clean greedy output |
| **Sparse Attention Kernel Share** (`torch.profiler` decode attribution) | **`1.04%` of GPU decode time** (`0.097 ms/step` across all 10 QSA layers) | `99.93%` GPU hot-cache hit rate (8 × 10K users) |

## Architecture highlights

- **Zero-fork vLLM V1 integration:** registers via `vllm.general_plugins` (`L0XRE_HOST_SPARSE` universal backend + native QSA hooks) with CUDA graph support (`FULL` + `PIECEWISE`).
- **Two-tier host + GPU memory hierarchy:** pinned host-RAM KV pool paired with a bounded 4-way set-associative GPU hot cache and prefill-aware admission (`protect_decode`) so bulk prefills do not evict active decode pages.
- **Multi-precision KV formats:** `bf16`, `fp8` (E4M3 per-token/head scaled), `q4_0` (3.56× density vs. BF16), and clean-room `nvfp4` / 2-level `nvfp4_scaled` (Blackwell `sm_120a` native FP4 PTX with portable SM 80–90 fallback; 2-level scaling preserves quiet unnormalized V heads).
- **Standalone C/CUDA core (`csrc/`):** compiled kernels for SM 80, 86, 89, 90, 100a, and 120a with Q-tiled BF16 Tensor Core prefill (`mma.sync.aligned.m16n8k16`) and host-backed recurrent prefix checkpoints for hybrid architectures.

## Install the Linux wheel

Use a fresh Python 3.12 environment on Linux x86-64 with an NVIDIA driver that supports CUDA 13. The example pins the vLLM build used for this release. The plugin uses internal worker APIs that can change between releases.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install 'https://wheels.vllm.ai/702659c9617aef2118d64fee485463db32361b70/vllm-0.36.0rc1.dev84%2Bg702659c96-cp311-abi3-manylinux_2_28_x86_64.whl' 'transformers==5.27.1'

release=https://github.com/seanyourhighness/L0xRE-KV/releases/download/v0.1.0
wheel=l0xre_kv-0.1.0-cp312-cp312-linux_x86_64.whl
curl -fLO "$release/$wheel"
curl -fLO "$release/SHA256SUMS"
sha256sum --check --ignore-missing SHA256SUMS
uv pip install --no-deps "./$wheel"
```

The wheel targets CPython 3.12 and PyTorch 2.14.0 with CUDA 13.0. It requires glibc 2.38 or newer and libstdc++ with GLIBCXX_3.4.30. Build from source on older distributions. The wheel contains kernels for SM 80, 86, 89, 90, 100a and 120a. Verified on RTX 5090 (SM 120a), H100 NVL (SM 90), and H200 NVL (SM 90); other targets are compiled but not all have been run.

Check the installation before loading weights.

```bash
python - <<'PY'
import torch, vllm
from vllm.plugins import load_general_plugins
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from l0xre_vllm.plugin import check_vllm_compatibility

load_general_plugins()
print(torch.__version__, vllm.__version__)
print(AttentionBackendEnum["L0XRE_HOST_SPARSE"])
print(check_vllm_compatibility())
PY
```

## Run a small model

The first run downloads the model from Hugging Face. The example binds to loopback and budgets 4 GiB of system RAM for KV and 512 MiB of VRAM for hot pages. Reserve additional RAM and VRAM for the model, metadata, CUDA graphs, and the OS.

```bash
L0XRE_KV_HOST_GIB=4 L0XRE_KV_HOT_MIB=512 L0XRE_KV_FORMAT=fp8 \
  vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --attention-backend L0XRE_HOST_SPARSE \
  --max-model-len 32768 --gpu-memory-utilization 0.35
```

In another terminal, send a chat request.

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-1.5B-Instruct","messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0,"max_tokens":32}'
```

Stop the server with Ctrl+C. To remove the plugin, run `uv pip uninstall l0xre-kv` in the same environment and restart vLLM.

## Choose a cache policy

| Variable | Purpose |
| --- | --- |
| `L0XRE_KV_HOST_GIB` | Set the total host KV budget in GiB. Start small and check available system RAM. |
| `L0XRE_KV_HOT_MIB` | Set the total GPU cache budget in MiB. |
| `L0XRE_KV_FORMAT` | Choose `bf16`, `fp8`, `q4_0`, `nvfp4`, or `nvfp4_scaled`. The default is `fp8`. |
| `L0XRE_KV_FORCE_DENSE=1` | Use dense selection in the general backend. Combine with `bf16` to compare against a higher-precision baseline. |
| `L0XRE_KV_PREFILL_ADMIT_POLICY` | Choose `protect_decode`, `always`, or `bypass` for bulk prefill. |
| `L0XRE_KV_QWEN4_QSA=1` | Enable the model-specific native QSA adapter for compatible Qwen models. Use this separately from the general attention backend. |
| `L0XRE_MAMBA_HOST_OFFLOAD=1` | Enable optional host-backed recurrent checkpoints on the supported hybrid path. |

For advanced use, see the [configuration parser](python/l0xre_vllm/config.py), [QSA adapter](python/l0xre_vllm/qwen4_adapter.py) and [C API](csrc/include/l0xre_kv.h). The general backend can skip low-scoring middle pages on long prompts. The native QSA adapter uses model-selected positions. These modes have different accuracy and memory tradeoffs.

## Build from source

Start with the vLLM and PyTorch environment above. Install the CUDA 13 toolkit, a compatible C++20 compiler, and Python development headers. Build in the repository root. PyTorch detects visible GPU targets by default. You can override them with `TORCH_CUDA_ARCH_LIST`.

```bash
uv pip install 'setuptools>=77' wheel ninja
CUDA_HOME=/usr/local/cuda MAX_JOBS=4 uv pip install --no-build-isolation --no-deps .
```

## Verify

Run the tests from the repository root. The CUDA tests need an NVIDIA GPU. Model tests are opt-in and use Qwen2.5-1.5B-Instruct by default.

```bash
uv pip install pytest
python -m pytest -q tests
L0XRE_RUN_GPU_E2E=1 python -m pytest -q tests/test_vllm_e2e.py -k fp8
python benchmarks/bench_l0xre_kv.py --batch 1 --ctx 65536
```

The microbenchmark measures one layer with synthetic inputs. For deployment decisions, compare end-to-end prefill, decode, second-turn latency, preemptions and answer quality at the same model, prompt lengths, concurrency, and memory limits.

## License

[MIT](LICENSE). Model weights and third-party dependencies are distributed separately.
