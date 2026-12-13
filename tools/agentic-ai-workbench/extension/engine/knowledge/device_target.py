# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.

##
# @file device_target.py
# @brief The compute device a run uses (CPU, GPU, phone NPU) and what each needs.
# @author prachi-t17 <prachi.t@samsung.com>

"""
The compute device a workbench run uses, and what each one needs from the
build and from `docker run`. The model's C++ is the same for every device:
CausalLM picks the device at run time (causallm_engine() in
Applications/CausalLM/llm_util.hpp reads NNTR_ENGINE, withHexagonEngine reads
NNTR_USE_HEXAGON_CDSP), so a device is a build option, an environment and,
for a GPU, the GPU handed to the container.

    cpu          this PC's CPU, in Docker (the build every step has used)
    gpu-cuda     an NVIDIA GPU through CUDA, in Docker (`docker run --gpus all`;
                 Docker Desktop with WSL 2, or Linux with the NVIDIA Container
                 Toolkit). nntrainer -Denable-cuda=true; NNTR_ENGINE=cuda.
                 FP32 weights: the FC layers and lm_head run as cuBLAS SGEMM on
                 the GPU, layers without a CUDA kernel run on the CPU over the
                 same (unified) memory, so NNTR_CUDA_DEV_ACT=0 keeps the
                 activations where both can read them.
    gpu-opencl   an Intel (Xe / Arc) GPU through OpenCL, in Docker on a Linux
                 PC (`--device /dev/dri`). nntrainer -Denable-opencl=true.
                 Its kernels need 4-bit weights with FP16 activations
                 (QINT4-FP16): with FP32 weights the OpenCL ops are not
                 implemented, so this device is set up but not run yet.
    android-cpu  a phone's CPU (Android, arm64-v8a), built with the NDK and run
                 with adb (knowledge/android_host.py)
    npu-hexagon  a Snapdragon phone's Hexagon NPU (8 Elite, 8 Elite Gen 5):
                 -Denable-hexagon-cdsp=true and NNTR_USE_HEXAGON_CDSP=1; the
                 big frozen matmuls and attention go to the NPU, the rest runs
                 on the phone's CPU. Needs Qualcomm's libraries on the phone.

    normalize("cuda")            -> "gpu-cuda"
    meson_options("gpu-cuda")    -> ["-Denable-cuda=true"]
    run_env("gpu-cuda")          -> {"NNTR_ENGINE": "cuda", ...}
    docker_args("gpu-cuda")      -> ["--gpus", "all"]

Standard library only; nothing here calls Docker (preflight and docker_host do).
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List, Optional

DEVICES = ("cpu", "gpu-cuda", "gpu-opencl", "android-cpu", "npu-hexagon")
PC_DEVICES = ("cpu", "gpu-cuda", "gpu-opencl")          # run in Docker on this PC
PHONE_DEVICES = ("android-cpu", "npu-hexagon")          # built for Android, run with adb
DEFAULT = "cpu"
ENV = "WORKBENCH_DEVICE"                                # the extension's "Compute" setting
LABELS = {
    "cpu": "CPU",
    "gpu-cuda": "NVIDIA GPU (CUDA)",
    "gpu-opencl": "GPU (OpenCL: Intel Xe / Arc)",
    "android-cpu": "Android phone CPU",
    "npu-hexagon": "Snapdragon NPU (Hexagon)",
}
ALIASES = {
    "": "cpu", "pc": "cpu", "x86": "cpu",
    "cuda": "gpu-cuda", "nvidia": "gpu-cuda", "gpu": "gpu-cuda",
    "opencl": "gpu-opencl", "cl": "gpu-opencl", "intel": "gpu-opencl",
    "android": "android-cpu", "phone": "android-cpu",
    "npu": "npu-hexagon", "hexagon": "npu-hexagon", "htp": "npu-hexagon",
}
# Names of a device's own build folders, build container and images. The
# phone's CPU and its NPU share one Android build: -Denable-hexagon-cdsp=true
# only adds code that opens Qualcomm's library at run time.
SUFFIX = {"cpu": "", "gpu-cuda": "-cuda", "gpu-opencl": "-cl", "android-cpu": "-android",
          "npu-hexagon": "-android"}
DOCKERFILES = {"gpu-cuda": "Dockerfile.cuda",          # on top of the CPU image
               "android-cpu": "Dockerfile.android", "npu-hexagon": "Dockerfile.android"}
# OpenBLAS threads of the Android build. 4 is what
# Applications/CausalLM/LORA_TRAINING.md advises for NPU training (a step went
# from 3.28 s to 2.81 s). With FP32 weights generation runs its products in
# OpenBLAS too, and on the PC more OpenBLAS threads made generation drop from
# 12 to 1 tok/s (docs/workbench/WORKBENCH_PLANS.md, Part 3): no phone has been
# checked yet, so WORKBENCH_ANDROID_OPENBLAS_THREADS=1 builds with upstream's
# default instead (android_host rebuilds when the options change).
ANDROID_BLAS_ENV = "WORKBENCH_ANDROID_OPENBLAS_THREADS"
ANDROID_BLAS_THREADS = 4


def android_blas_threads(env: Optional[Dict[str, str]] = None) -> int:
    """The Android build's OpenBLAS threads: ANDROID_BLAS_ENV when it is a
    positive number, else ANDROID_BLAS_THREADS."""
    value = (os.environ if env is None else env).get(ANDROID_BLAS_ENV, "").strip()
    return int(value) if value.isdigit() and int(value) > 0 else ANDROID_BLAS_THREADS


ANDROID_OPTIONS = ["-Denable-hexagon-cdsp=true",
                   f"-Dopenblas-num-threads={android_blas_threads()}", "-Denable-test=false"]
MESON = {
    "gpu-cuda": ["-Denable-cuda=true"],
    # FP16 is what the OpenCL kernels compute in; nntrainer's OpenCL sources
    # still warn, so the build does not stop on warnings (as upstream's
    # README_GPU.md configures build_cl).
    "gpu-opencl": ["-Denable-opencl=true", "-Denable-fp16=true", "-Dwerror=false"],
    # Upstream's build_android.sh options for the engine (tools/package_android.sh):
    # the NPU bridge; four OpenBLAS threads for the CPU side, as
    # Applications/CausalLM/LORA_TRAINING.md advises for the NPU (the script's
    # default is one); and no test build: the Android build never builds the
    # tests, but would still fetch googletest and define ENABLE_TEST, which
    # gives LayerNode a member the runners, built without it, do not have.
    "android-cpu": ANDROID_OPTIONS,
    "npu-hexagon": ANDROID_OPTIONS,
}
# The GPU kernels nntrainer compiles at run time (NVRTC PTX, OpenCL binaries)
# are cached here: a Docker volume of its own, so the first run compiles them
# and the next ones (fresh containers) do not.
KERNEL_CACHE = "/kernel-cache"
RUN_ENV = {
    # NNTR_ENGINE=cuda brings the CUDA context up (engine.cpp) and puts every
    # layer built with engine=causallm_engine() on it. NNTR_CUDA_DEV_ACT=0:
    # on a discrete GPU nntrainer would otherwise put the activations in
    # device-only memory, where a layer without a CUDA kernel (the host
    # fallback the FP32 path relies on) crashes reading them.
    "gpu-cuda": {"NNTR_ENGINE": "cuda", "NNTR_CUDA_DEV_ACT": "0",
                 "NNTR_CUDA_CACHE": KERNEL_CACHE},
    "gpu-opencl": {"NNTR_ENGINE": "gpu", "NNTR_MHA_GPU": "1",
                   "NNTR_KERNEL_CACHE_DIR": KERNEL_CACHE},
    "android-cpu": {"NNTR_ENGINE": "cpu"},
    "npu-hexagon": {"NNTR_ENGINE": "cpu", "NNTR_USE_HEXAGON_CDSP": "1"},
}
DOCKER_ARGS = {
    "gpu-cuda": ["--gpus", "all"],
    "gpu-opencl": ["--device", "/dev/dri"],
}
# Libraries a GPU program loads without ldd seeing them: they go into the run
# image too (NVRTC opens its builtins at run time).
EXTRA_LIBS = {"gpu-cuda": ["/usr/local/cuda/lib64/libnvrtc-builtins.so*"]}
# Never bundled: the GPU driver must be the host's (Docker's NVIDIA runtime
# or /dev/dri brings it in), a copy from the build container would not match.
DRIVER_LIBS = re.compile(r"^(libcuda\.so|libnvidia-|libdxcore\.so|libd3d12|libOpenCL\.so)")
# Packages the run image installs for a device (the OpenCL loader and Intel's
# OpenCL driver; nntrainer opens libOpenCL.so itself, so ldd does not list it).
RUN_PACKAGES = {"gpu-opencl": ["ocl-icd-libopencl1", "intel-opencl-icd", "clinfo"]}
# Where each device has run and been checked, for the UI and the docs.
STATUS = {
    "cpu": "tested",
    "gpu-cuda": "tested on an RTX 4060 Laptop GPU (Docker Desktop, WSL 2)",
    "gpu-opencl": "set up only: needs 4-bit weights (not made by the workbench yet)",
    "android-cpu": "built in Docker; run with adb on the phone",
    "npu-hexagon": "built in Docker; run with adb on a Snapdragon phone",
}
NVIDIA_SMI = re.compile(r"^GPU\s+(\d+):\s*(.+?)\s*(?:\(UUID:.*\))?\s*$")


class DeviceError(ValueError):
    """An unknown device, or one this step cannot use."""


def normalize(device: Optional[str]) -> str:
    """A device name or alias ('cuda', 'nvidia', 'npu', '') as one of DEVICES."""
    name = (device or "").strip().lower()
    name = ALIASES.get(name, name)
    if name not in DEVICES:
        raise DeviceError(f"unknown compute device {device!r}: one of {', '.join(DEVICES)}")
    return name


def current(env: Optional[Dict[str, str]] = None) -> str:
    """The device the extension's "Compute" setting chose (WORKBENCH_DEVICE), else cpu."""
    env = os.environ if env is None else env
    try:
        return normalize(env.get(ENV, ""))
    except DeviceError:
        return DEFAULT


def label(device: str) -> str:
    """A device in words, e.g. 'NVIDIA GPU (CUDA)'."""
    return LABELS.get(device, device)


def on_pc(device: str) -> bool:
    """True for a device that runs in Docker on this PC (not on a phone)."""
    return device in PC_DEVICES


def on_phone(device: str) -> bool:
    """True for a phone's device (built for Android, run with adb)."""
    return device in PHONE_DEVICES


def suffix(device: str) -> str:
    """'-cuda' etc. for the names of a device's build folders, container and images; '' for cpu."""
    return SUFFIX.get(device, "")


def dockerfile(device: str, docker_dir: Path) -> Optional[Path]:
    """The Dockerfile a device adds on top of the CPU build image, or None."""
    name = DOCKERFILES.get(device)
    return Path(docker_dir) / name if name else None


def meson_options(device: str) -> List[str]:
    """The meson options a device's nntrainer build needs (none for cpu)."""
    return list(MESON.get(device, []))


def run_env(device: str) -> Dict[str, str]:
    """The environment a program needs to use the device (none for cpu)."""
    return dict(RUN_ENV.get(device, {}))


def docker_args(device: str, volume: str = "") -> List[str]:
    """What `docker run` needs to hand the device to a container, and (given the
    workbench's volume name) the GPU's kernel cache volume, `<volume>-kernels`."""
    args = list(DOCKER_ARGS.get(device, []))
    if volume and device in DOCKER_ARGS:
        args += ["--mount", f"type=volume,source={volume}-kernels,target={KERNEL_CACHE}"]
    return args


def extra_libs(device: str) -> List[str]:
    """Container paths (globs) of libraries the device's programs open at run time."""
    return list(EXTRA_LIBS.get(device, []))


def bundled(lib_path: str) -> bool:
    """False for a GPU driver library: those come from the host, never from a bundle."""
    return not DRIVER_LIBS.match(os.path.basename(lib_path))


def run_packages(device: str) -> List[str]:
    """Ubuntu packages the device's run image installs."""
    return list(RUN_PACKAGES.get(device, []))


def runnable(device: str) -> Optional[str]:
    """None when the workbench can run models on the device; else why not."""
    if device == "gpu-opencl":
        return ("OpenCL runs nntrainer's GPU kernels only with 4-bit weights and FP16"
                " activations (QINT4-FP16), which the workbench does not make yet; use the"
                " NVIDIA GPU (CUDA) or the CPU")
    return None


def parse_nvidia_smi(text: str) -> List[str]:
    """The GPU names `nvidia-smi -L` lists, e.g. ['NVIDIA GeForce RTX 4060 Laptop GPU']."""
    gpus = []
    for line in (text or "").splitlines():
        match = NVIDIA_SMI.match(line.strip())
        if match:
            gpus.append(match.group(2))
    return gpus


def has_nvidia_runtime(info: dict) -> bool:
    """True when Docker can hand NVIDIA GPUs to containers (`docker info` lists the runtime)."""
    return "nvidia" in (info.get("Runtimes") or {})


__all__ = [
    "ANDROID_BLAS_ENV", "ANDROID_BLAS_THREADS", "ANDROID_OPTIONS", "DEFAULT", "DEVICES",
    "DeviceError", "ENV", "KERNEL_CACHE", "LABELS", "PC_DEVICES", "PHONE_DEVICES", "STATUS",
    "android_blas_threads", "bundled", "current", "docker_args", "dockerfile", "extra_libs",
    "has_nvidia_runtime", "label", "meson_options", "normalize", "on_pc", "on_phone",
    "parse_nvidia_smi", "run_env", "run_packages", "runnable", "suffix",
]
