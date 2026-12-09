# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.

##
# @file cpu_target.py
# @brief The CPU the Docker builds run on, and the nntrainer build it needs.
# @author prachi-t17 <prachi.t@samsung.com>

"""
The CPU the workbench's Docker builds run on, read from /proc/cpuinfo inside
Docker (the CPU the binaries really run on), and the nntrainer build it needs:

    x86-avx2     x86-64 with AVX2, FMA and F16C: nntrainer's default x86 build
                 (it compiles everything with -mavx2 -mfma -mf16c)
    x86-generic  x86-64 without one of them (Celeron / Pentium Silver N4020,
                 N4500, N5100, N6000, older Pentium Gold, CPUs before 2013):
                 nntrainer built with -Dx86-simd=none, when the checkout has
                 that option
    arm64        64-bit ARM with NEON and dotprod (nntrainer's aarch64 build
                 uses -march=armv8.2-a+dotprod+i8mm); `i8mm` says whether the
                 CPU has the int8 matrix instructions its int4 kernels use
                 (Apple M1 and Snapdragon 7c / 8cx do not)
    unsupported  anything else

    info = parse_cpuinfo(text)            # text: `uname -m` then /proc/cpuinfo
    info = docker_host.detect_cpu(root, docker)   # the CPU Docker runs on, or None
    meson_options(info["target"], root)   # e.g. ["-Dx86-simd=none"]

Standard library only; nothing here calls Docker (docker_host.detect_cpu does).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional

X86_NEEDS = ("avx2", "fma", "f16c")
ARM_NEEDS = ("asimd", "asimddp")
X86_MACHINES = ("x86_64", "amd64")
ARM_MACHINES = ("aarch64", "arm64")
X86_OPTION = "x86-simd"
TARGETS = ("x86-avx2", "x86-generic", "arm64", "unsupported")
FLAG_NAMES = {"asimd": "NEON", "asimddp": "dotprod"}  # /proc/cpuinfo name -> usual name
TARGET_LABELS = {"x86-avx2": "x86-64 with AVX2", "x86-generic": "x86-64 without AVX2",
                 "arm64": "ARM64", "unsupported": "an unsupported CPU"}
# /proc/cpuinfo on ARM names the designer, not the product.
ARM_IMPLEMENTERS = {"0x41": "Arm", "0x51": "Qualcomm", "0x61": "Apple", "0x48": "HiSilicon",
                    "0x4e": "NVIDIA", "0x6d": "Microsoft", "0xc0": "Ampere"}
CPUINFO_SCRIPT = "uname -m; cat /proc/cpuinfo"
ILLEGAL_INSTRUCTION_WHY = (
    "the program used a CPU instruction this computer does not have (SIGILL): the nntrainer"
    " build was made for another CPU. Run 'AI Compiler Workbench: Set Up Docker Build' again so"
    " it is rebuilt for this CPU, and see the CPU line of 'Check Docker Setup'."
)
_ILLEGAL = re.compile(r"Illegal instruction|SIGILL", re.I)


def _fields(text: str) -> Dict[str, str]:
    """The first value of every `key : value` line (the first CPU's)."""
    fields: Dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        key = key.strip().lower()
        if sep and key and key not in fields:
            fields[key] = value.strip()
    return fields


def _arm_model(fields: Dict[str, str]) -> str:
    impl = fields.get("cpu implementer", "").lower()
    if not impl:
        return ""
    who = ARM_IMPLEMENTERS.get(impl, f"implementer {impl}")
    part = fields.get("cpu part", "")
    return f"{who} ARM CPU" + (f" (part {part})" if part else "")


def parse_cpuinfo(text: str, machine: str = "") -> dict:
    """{arch, target, model, missing, i8mm} from /proc/cpuinfo. The machine
    (`uname -m`) is `machine`, or the first line of `text` when that line has
    no colon (CPUINFO_SCRIPT prints it first)."""
    lines = (text or "").splitlines()
    if not machine and lines and ":" not in lines[0]:
        machine, lines = lines[0], lines[1:]
    fields = _fields("\n".join(lines))
    flags = set((fields.get("flags") or fields.get("features") or "").split())
    machine = machine.strip().lower()
    if not machine:
        machine = "x86_64" if "flags" in fields else "aarch64" if "asimd" in flags else ""
    model = fields.get("model name") or fields.get("hardware") or _arm_model(fields)
    info = {"arch": machine, "target": "unsupported", "model": model, "missing": [],
            "i8mm": "i8mm" in flags}
    if machine in X86_MACHINES:
        info["missing"] = [f for f in X86_NEEDS if f not in flags]
        info["target"] = "x86-generic" if info["missing"] else "x86-avx2"
    elif machine in ARM_MACHINES:
        info["missing"] = [f for f in ARM_NEEDS if f not in flags]
        info["target"] = "unsupported" if info["missing"] else "arm64"
    return info


def has_x86_option(root: Path) -> bool:
    """True when the checkout's nntrainer can build x86 without AVX2 (its
    meson_options.txt has x86-simd)."""
    try:
        text = (Path(root) / "meson_options.txt").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return re.search(r"option\(\s*'" + re.escape(X86_OPTION) + "'", text) is not None


def meson_options(target: str, root: Path) -> List[str]:
    """The meson options the build needs for `target` (none for checkouts
    without the option: their x86 build is always the AVX2 one)."""
    if target.startswith("x86-") and has_x86_option(root):
        return [f"-D{X86_OPTION}={'avx2' if target == 'x86-avx2' else 'none'}"]
    if target == "arm64":
        # nntrainer turns warnings into errors, and on 64-bit ARM its KleidiAI C files
        # stop on -Wmissing-include-dirs (iniparser's CMake build adds a folder that
        # does not exist). Android and Tizen build without that combination.
        # CausalLM's ARM attention (mha_core.cpp) calls nntrainer's FP16 GEMMs, which
        # only an FP16 build has; every 64-bit ARM laptop CPU has FP16 (ARMv8.2).
        return ["-Dwerror=false", "-Denable-fp16=true"]
    return []


def missing_names(info: dict) -> str:
    """The missing features by their usual names, e.g. 'AVX2, FMA' or 'dotprod'."""
    return ", ".join(FLAG_NAMES.get(m, m.upper()) for m in info.get("missing") or [])


def describe(info: dict) -> str:
    """One line about the CPU, e.g. 'Intel(R) Celeron(R) N4020 (x86_64, no AVX2, FMA, F16C)'."""
    what = info.get("model") or "this CPU"
    extra = [info.get("arch") or "unknown CPU type"]
    if info.get("missing"):
        extra.append("no " + missing_names(info))
    return f"{what} ({'; '.join(extra)})"


def target_label(target: str) -> str:
    """A build target in words, e.g. 'x86-64 without AVX2'."""
    return TARGET_LABELS.get(target, target)


def illegal_instruction(text: str, code: Optional[int] = None) -> bool:
    """True when a program died on an instruction the CPU does not have
    (SIGILL: exit 132 through a shell or docker, -4 from Python)."""
    return code in (132, -4) or bool(_ILLEGAL.search(text or ""))


__all__ = [
    "ARM_NEEDS", "ILLEGAL_INSTRUCTION_WHY", "TARGETS", "X86_NEEDS", "X86_OPTION", "describe",
    "has_x86_option", "illegal_instruction", "meson_options", "missing_names", "parse_cpuinfo",
    "target_label",
]
