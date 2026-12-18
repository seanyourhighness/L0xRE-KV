# L0xRE-KV

Keep more active context in vLLM by storing attention keys and values in pinned system RAM. A bounded GPU cache holds frequently used pages. The plugin registers through [vLLM’s general plugin interface](https://docs.vllm.ai/en/latest/design/plugin_system/) and runs with an unmodified vLLM installation.

[Download v0.1.0](https://github.com/seanyourhighness/L0xRE-KV/releases/tag/v0.1.0) · [CUDA core](csrc/) · [vLLM adapter](python/l0xre_vllm/) · [Tests](tests/) · [MIT license](LICENSE)

## When to use it

Try L0xRE-KV if active sessions or reusable prefixes exceed the KV memory available on your GPU. The benefit depends on how much context stays live between requests. Reads from RAM travel over PCIe, so workloads that already fit in VRAM can run faster on the default backend.

The plugin provides a general attention backend, model-specific QSA hooks and optional host storage for recurrent prefix checkpoints. It does not move model weights into RAM. Quantization and sparse selection can change answers. Compare quality and latency on your own prompts.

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

The wheel targets CPython 3.12 and PyTorch 2.14.0 with CUDA 13.0. It requires glibc 2.38 or newer and libstdc++ with GLIBCXX_3.4.30. Build from source on older distributions. The wheel contains kernels for SM 80, 86, 89, 90, 100a and 120a. Release validation used an RTX 5090. Other targets are compiled but have not all been run.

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
