# Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
import os
from pathlib import Path
from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = Path(__file__).parent.resolve()

# Prefer an explicit target. Otherwise let PyTorch detect visible devices.
if os.environ.get("L0XRE_CUDA_ARCHS"):
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", os.environ["L0XRE_CUDA_ARCHS"])

ext_modules = [
    CUDAExtension(
        name="l0xre_kv._C",
        sources=[
            "csrc/src/host_pool.cu",
            "csrc/src/kv_write_and_index.cu",
            "csrc/src/mamba_checkpoint_pool.cu",
            "csrc/src/page_selector.cu",
            "csrc/src/ple_fast_gather.cpp",
            "csrc/src/qsa_indexer_nvfp4.cu",
            "csrc/src/sparse_attention.cu",
            "csrc/src/token_sparse_attention.cu",
            "csrc/src/torch_bindings.cpp",
        ],
        extra_link_args=["-Wl,--strip-debug"],
        include_dirs=[
            str(ROOT / "csrc" / "include"),
            str(ROOT / "csrc" / "src"),
        ],
        extra_compile_args={
            "cxx": ["-O3", "-std=c++20", "-fvisibility=hidden"],
            "nvcc": [
                "-O3",
                "-std=c++20",
                "--use_fast_math",
                "--expt-relaxed-constexpr",
                "-Xcompiler=-fPIC",
                "--threads", os.environ.get("L0XRE_NVCC_THREADS", "1"),
            ],
        },
    )
]

setup(
    name="l0xre-kv",
    version="0.1.0",
    package_dir={"": "python"},
    packages=find_packages(where="python"),
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)},
)
