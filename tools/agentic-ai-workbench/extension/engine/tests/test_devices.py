# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.

##
# @file test_devices.py
# @brief Tests for the compute devices (CPU, NVIDIA GPU, phone CPU / NPU).
# @author prachi-t17 <prachi.t@samsung.com>

# Tests call private helpers and import the engine from the folder that run_all.py
# puts on sys.path at run time, which pylint cannot follow on this file alone.
# pylint: disable=protected-access,import-error,wrong-import-position

"""
The compute devices (knowledge/device_target.py) and what each changes:
the Docker build host's names and folders (docker_host), the runner bundle's
names (run_model), the GPU system check (preflight), the executor choice
(verify) and the phone bundle (android_host: its scripts, README with the
adb commands, the library list and a training run brought back from the
phone). Docker and adb are never called. Standard library only.
"""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

_HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.dirname(_HERE), _HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from knowledge import android_host as ah  # noqa: E402
from knowledge import device_target as dt  # noqa: E402
from knowledge import docker_host as dh  # noqa: E402
from knowledge import preflight  # noqa: E402
from knowledge import run_model as rm  # noqa: E402
from knowledge import verify  # noqa: E402

_TMP = tempfile.mkdtemp(prefix="wb-devices-")


def _checkout() -> Path:
    root = Path(tempfile.mkdtemp(dir=_TMP))
    (root / "tools" / "agentic-ai-workbench").mkdir(parents=True)
    return root


def _raises(exc, func):
    try:
        func()
    except exc as err:
        return err
    raise AssertionError(f"expected {exc.__name__}")


# ------------------------------------------------------------ device_target
def test_device_names_and_aliases():
    """Aliases name one device; an unknown one is an error; PC and phone devices apart."""
    for alias, device in (("", "cpu"), ("CUDA", "gpu-cuda"), ("nvidia", "gpu-cuda"),
                          ("opencl", "gpu-opencl"), ("phone", "android-cpu"),
                          ("NPU", "npu-hexagon"), ("htp", "npu-hexagon"), (None, "cpu")):
        assert dt.normalize(alias) == device, alias
    _raises(dt.DeviceError, lambda: dt.normalize("tpu"))
    assert all(dt.on_pc(d) and not dt.on_phone(d) for d in dt.PC_DEVICES)
    assert all(dt.on_phone(d) and not dt.on_pc(d) for d in dt.PHONE_DEVICES)
    assert set(dt.PC_DEVICES) | set(dt.PHONE_DEVICES) == set(dt.DEVICES)
    assert dt.current({}) == "cpu" and dt.current({dt.ENV: "cuda"}) == "gpu-cuda"
    assert all(dt.label(d) for d in dt.DEVICES)


def test_each_device_has_its_build_options_environment_and_docker_args():
    """Build options, run-time environment and docker args per device."""
    assert dt.suffix("cpu") == "" and dt.suffix("gpu-cuda") == "-cuda"
    # One Android build serves the phone's CPU and its NPU.
    assert dt.suffix("android-cpu") == dt.suffix("npu-hexagon") == "-android"
    assert not dt.meson_options("cpu") and "-Denable-cuda=true" in dt.meson_options("gpu-cuda")
    assert dt.meson_options("android-cpu") == dt.meson_options("npu-hexagon") \
        == ["-Denable-hexagon-cdsp=true", "-Dopenblas-num-threads=4", "-Denable-test=false"]
    assert dt.meson_options("android-cpu") is not dt.ANDROID_OPTIONS      # a copy
    # The OpenBLAS threads: 4 unless the variable names another positive number.
    assert dt.android_blas_threads({}) == dt.ANDROID_BLAS_THREADS == 4
    assert dt.android_blas_threads({dt.ANDROID_BLAS_ENV: " 1 "}) == 1
    assert dt.android_blas_threads({dt.ANDROID_BLAS_ENV: "0"}) == 4
    assert dt.android_blas_threads({dt.ANDROID_BLAS_ENV: "many"}) == 4
    assert not dt.run_env("cpu") and dt.run_env("gpu-cuda")["NNTR_ENGINE"] == "cuda"
    assert dt.run_env("npu-hexagon")["NNTR_USE_HEXAGON_CDSP"] == "1"
    assert "NNTR_USE_HEXAGON_CDSP" not in dt.run_env("android-cpu")
    assert dt.docker_args("cpu", "vol") == [] and dt.docker_args("android-cpu", "vol") == []
    args = dt.docker_args("gpu-cuda", "nntr-wb-1")
    assert args[:2] == ["--gpus", "all"]
    assert f"type=volume,source=nntr-wb-1-kernels,target={dt.KERNEL_CACHE}" in args
    assert dt.docker_args("gpu-cuda") == ["--gpus", "all"]      # no volume: no cache mount
    docker_dir = Path(dh.DOCKERFILE).parent
    assert dt.dockerfile("cpu", docker_dir) is None
    for device in ("gpu-cuda", "android-cpu", "npu-hexagon"):
        assert dt.dockerfile(device, docker_dir).is_file(), device


def test_the_gpu_driver_is_never_bundled_and_opencl_says_why_it_does_not_run():
    """The host's GPU driver libraries stay out of a bundle; OpenCL is set up only."""
    for lib in ("/usr/lib/wsl/lib/libcuda.so.1", "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
                "/usr/lib/wsl/lib/libdxcore.so"):
        assert not dt.bundled(lib), lib
    for lib in ("/usr/local/cuda/lib64/libcublas.so.12", "/work/src/build-wb/libnntrainer.so"):
        assert dt.bundled(lib), lib
    assert dt.runnable("cpu") is None and dt.runnable("gpu-cuda") is None
    assert "4-bit" in dt.runnable("gpu-opencl")


def test_nvidia_smi_and_docker_info_are_read():
    """`nvidia-smi -L` lists the GPU names; `docker info` says whether the runtime is there."""
    text = ("GPU 0: NVIDIA GeForce RTX 4060 Laptop GPU (UUID: GPU-1234)\n"
            "GPU 1: NVIDIA A100\nsomething else\n")
    assert dt.parse_nvidia_smi(text) == ["NVIDIA GeForce RTX 4060 Laptop GPU", "NVIDIA A100"]
    assert not dt.parse_nvidia_smi("") and not dt.parse_nvidia_smi(None)
    assert dt.has_nvidia_runtime({"Runtimes": {"runc": {}, "nvidia": {}}})
    assert not dt.has_nvidia_runtime({"Runtimes": {"runc": {}}}) and not dt.has_nvidia_runtime({})


# -------------------------------------------------------------- docker_host
def test_each_device_has_its_own_container_and_build_folders_on_the_same_volume():
    """A GPU's / phone's container, build folders and mirror are its own; the volume is shared."""
    root = _checkout()
    cpu, cuda = dh.DockerHost(root), dh.DockerHost(root, device="cuda")
    prof = dh.DockerHost(root, "prof", "gpu-cuda")
    phone, npu = dh.DockerHost(root, device="android-cpu"), dh.DockerHost(root, device="npu")
    assert cuda.device == "gpu-cuda" and cuda.name == cpu.name + "-cuda"
    assert cuda.volume == cpu.volume == phone.volume
    assert str(cpu.cbuild) == "/work/src/build-wb" and str(cuda.cbuild) == "/work/src/build-wb-cuda"
    assert str(prof.cbuild) == "/work/src/build-wb-prof-cuda"
    assert cpu.build_dir.name == "build" and cuda.build_dir.name == "build-cuda"
    assert prof.build_dir.name == "build-prof-cuda"
    assert cpu.layout == dh.LAYOUT and cuda.layout != cpu.layout
    # The phone's CPU and NPU share upstream's Android build.
    assert phone.name == npu.name == cpu.name + "-android"
    assert phone.cbuild == npu.cbuild == dh.CSRC / dh.ANDROID_APP_BUILD
    assert phone.build_dir.name == "build-android"
    _raises(dh.DockerError, lambda: dh.DockerHost(root, "prof", "android-cpu"))
    assert dh.meson_setup_command(device="gpu-cuda")[-1] == "/work/src/build-wb-cuda"
    assert "-Denable-profile=true" in dh.meson_setup_command("prof", device="gpu-cuda")


def test_a_device_image_is_built_on_the_cpu_image_and_named_apart():
    """The device's image tag differs from the CPU's and ends with its suffix."""
    cpu, cuda, phone = dh.image_tag(), dh.image_tag("gpu-cuda"), dh.image_tag("android-cpu")
    assert len({cpu, cuda, phone}) == 3
    assert cuda.endswith("-cuda" + dh.platform_suffix())
    assert phone.endswith("-android" + dh.platform_suffix())
    assert dh.image_tag("npu-hexagon") == phone


def test_exec_passes_the_device_environment_to_pc_programs_only():
    """A GPU container's programs get NNTR_ENGINE=cuda ...; the caller's env wins."""
    root = _checkout()
    seen = []

    def fake_stream(args, timeout, log=None, env=None):  # pylint: disable=unused-argument
        seen.append(args)
        return 0, ""

    old = dh.stream
    dh.stream = fake_stream
    try:
        for device, env in (("gpu-cuda", {"NNTR_ENGINE": "cpu"}), ("gpu-cuda", None),
                            ("android-cpu", None)):
            host = dh.DockerHost(root, device=device)
            host._ready = True
            host.exec("true", env=env)
    finally:
        dh.stream = old
    first, second, phone = seen[0], seen[1], seen[2]
    assert "NNTR_ENGINE=cpu" in first and "NNTR_ENGINE=cuda" not in first
    assert "NNTR_ENGINE=cuda" in second and "NNTR_CUDA_DEV_ACT=0" in second
    assert not any(str(a).startswith("NNTR_") for a in phone)


# ---------------------------------------------------------------- run_model
def test_bundle_names_carry_the_device_and_the_runner_kind():
    """linux-x86_64-cuda-lora is the CUDA lora runner; android-arm64-v8a-train the phone's."""
    out = Path(_TMP) / "generated" / "m"
    cases = (
        ("linux-x86_64", "run", "", "run/build"),
        ("linux-x86_64-prof", "run", "", "run/build-prof"),
        ("linux-x86_64-train-prof", "train", "", "train/build-prof"),
        ("linux-x86_64-cuda", "run", "-cuda", "run/build-cuda"),
        ("linux-x86_64-cuda-lora", "lora", "-cuda", "lora/build-cuda"),
        ("linux-aarch64-train", "train", "", "train/build"),
        ("android-arm64-v8a", "run", "-android", "run/build-android"),
        ("android-arm64-v8a-train", "train", "-android", "train/build-android"),
    )
    for name, kind, suffix, work in cases:
        deploy = out / "deploy" / name
        assert rm.runner_kind(deploy) == kind, name
        assert rm.device_suffix(deploy) == suffix, name
        assert rm.work_dir_for(deploy) == out / Path(work), name
    review = {"out_dir": str(out)}
    ex = SimpleNamespace(variant="", device="gpu-cuda", host=None)
    assert rm.deploy_dir(review, ex).name == "linux-x86_64-cuda"
    assert rm.deploy_dir(review, ex, "lora").name == "linux-x86_64-cuda-lora"
    assert rm.deploy_dir(review, SimpleNamespace(variant="prof", device="cpu", host=None),
                         "train").name == "linux-x86_64-train-prof"


def test_only_the_opencl_run_image_installs_packages():
    """The OpenCL run image installs the loader and the Intel driver; CUDA's needs none."""
    assert rm.run_packages_step("cpu") == "" and rm.run_packages_step("gpu-cuda") == ""
    step = rm.run_packages_step("gpu-opencl")
    assert step.startswith("RUN apt-get update") and "intel-opencl-icd" in step
    assert "libOpenCL.so.1 /usr/lib/x86_64-linux-gnu/libOpenCL.so" in step


def test_a_phone_device_is_not_run_on_this_pc():
    """Run points a phone device at the Android bundle instead of running it."""
    assert "android_bundle" in Path(rm.__file__).read_text(encoding="utf-8")


# ---------------------------------------------------------------- preflight
def _fake_docker(image=True, smi=(0, "GPU 0: NVIDIA GeForce RTX 4060 Laptop GPU (UUID: x)\n")):
    calls = []

    def docker(args, _timeout=0):
        calls.append(list(args))
        if args[:2] == ["image", "inspect"]:
            return (0, "sha256:1") if image else (1, "no such image")
        if args[:2] == ["run", "--rm"]:
            return smi
        return 1, "unexpected"
    docker.calls = calls
    return docker


def test_the_gpu_check_finds_the_nvidia_gpu_through_docker():
    """No runtime: skip (CPU chosen) or fail (GPU chosen); the GPU found: pass."""
    nvidia = {"Runtimes": {"nvidia": {}}}
    check = preflight.check_gpu({}, _fake_docker(), "cpu")
    assert check.status == "skip" and not check.blocks("run")
    check = preflight.check_gpu({}, _fake_docker(), "gpu-cuda")
    assert check.status == "fail" and check.blocks("run") and check.blocks("verify")
    assert preflight.check_gpu(nvidia, _fake_docker(image=False), "gpu-cuda").status == "skip"
    docker = _fake_docker()
    check = preflight.check_gpu(nvidia, docker, "gpu-cuda")
    assert check.status == "pass" and "RTX 4060" in check.detail and "chosen now" in check.detail
    assert ["--gpus", "all"] == docker.calls[-1][2:4] and docker.calls[-1][-2:] == ["nvidia-smi",
                                                                                     "-L"]
    no_gpu = _fake_docker(smi=(1, "could not select device driver"))
    assert preflight.check_gpu(nvidia, no_gpu, "cpu").status == "warn"
    assert preflight.check_gpu(nvidia, no_gpu, "gpu-cuda").status == "fail"
    assert preflight.check_gpu({}, _fake_docker(), "gpu-opencl").status == "warn"


# ------------------------------------------------------------------- verify
def test_a_gpu_always_builds_in_its_own_docker_build():
    """select_executor gives a GPU its Docker executor whatever the build host setting."""
    root = _checkout()
    ex = verify.select_executor(root, host="native", device="cuda")
    assert isinstance(ex, verify.DockerExecutor) and ex.device == "gpu-cuda"
    assert "NVIDIA GPU (CUDA)" in ex.describe()
    assert ex.build_dir.name == "build-cuda"
    assert verify.select_executor(root, host="native").kind == "native"


# -------------------------------------------------------------- android_host
def test_the_phone_scripts_choose_the_cpu_or_the_npu():
    """run_on_phone.sh / train_on_phone.sh: libraries next to them, the NPU only with `npu`,
    the phone's log saved, a long prompt by default."""
    run, train = ah.run_script("qwen3"), ah.train_script("qwen3")
    for text in (run, train):
        assert text.startswith("#!/system/bin/sh\n") and "\r" not in text and "@" not in text
        assert "MODE=${1:-cpu}" in text and "{" not in text.replace("${1:-cpu}", "")
        assert 'export LD_LIBRARY_PATH="$HERE/lib:$HERE/htp:$LD_LIBRARY_PATH"' in text
        assert "export NNTR_USE_HEXAGON_CDSP=1" in text and "unset NNTR_USE_HEXAGON_CDSP" in text
        assert 'ADSP_LIBRARY_PATH="$HERE/htp;' in text
        assert all(line in text for line in ah.NPU_LOG_LINES) and "NPU: NOT used" in text
        assert 'logcat -d -T "$START" -s nntrainer:V adsprpc:V > "$NLOG"' in text
    assert '"$HERE/bin/run_qwen3" "$HERE/model" --prompt "$PROMPT"' in run
    assert f'PROMPT="{ah.LONG_PROMPT}"' in run and 'NLOG="$HERE/last_run.logcat.txt"' in run
    assert r's/.*"prefill_tokens":\([0-9][0-9]*\).*/\1/p' in run and '-lt 64 ]' in run
    assert '"$HERE/bin/train_qwen3" "$HERE/model" "$HERE/train" "$OUT"' in train
    assert 'tee "$LOG"' in train and "getprop ro.soc.model" in train
    assert 'NLOG="$OUT/logcat.txt"' in train and "grep '^NNTR_HEXAGON'" in train
    # The built-in prompt is long enough for the NPU and safe in a shell string.
    assert len(ah.LONG_PROMPT.split()) >= 100
    assert not any(c in ah.LONG_PROMPT for c in "\"'$`\\")


def _stub(path: Path, text: str):
    path.write_text("#!/bin/sh\n" + text, encoding="utf-8", newline="\n")
    path.chmod(0o755)


def test_the_phone_scripts_run_and_report_under_sh():
    """The scripts run under a POSIX sh with stand-ins for logcat, getprop and the
    runners: the default prompt, the NPU lines, the short-prompt note, the saved
    phone log and the switches recorded for a training run."""
    shell = shutil.which("sh")
    if not shell:
        return                                              # no POSIX shell here
    here = Path(tempfile.mkdtemp(dir=_TMP))
    tools = here / "tools"
    for sub in ("bin", "htp", "model", "train", "tools"):
        (here / sub).mkdir()
    (here / "htp" / "libggml-hexagon.so").write_bytes(b"")
    (here / "run_on_phone.sh").write_text(ah.run_script("m"), encoding="utf-8", newline="\n")
    (here / "train_on_phone.sh").write_text(ah.train_script("m"), encoding="utf-8", newline="\n")
    _stub(here / "bin" / "run_m",
          'echo "PROMPT=$3"\n[ -n "$NNTR_USE_HEXAGON_CDSP" ] && echo "ggml-hex: HTP0 new session"\n'
          'echo \'WORKBENCH_RUN {"prefill_tokens":15,"generation_tokens":4}\'\n')
    _stub(here / "bin" / "train_m", 'echo "train $*"\n')
    _stub(tools / "logcat", 'echo "$*" > "$(dirname "$0")/logcat.args"\n'
          'echo "W nntrainer: HexagonComputeOps: dlopen(libggml-hexagon.so) failed:'
          ' libggml-base.so not found - all ops will fall back to CPU"\n')
    _stub(tools / "getprop", 'echo "SM8750"\n')
    env = dict(os.environ, PATH=str(tools) + os.pathsep + os.environ.get("PATH", ""))

    def run_sh(*args, **extra):
        res = subprocess.run([shell, *args], capture_output=True, text=True, env=dict(env, **extra),
                             cwd=here, check=False, timeout=60)
        return res.stdout + res.stderr

    out = run_sh("run_on_phone.sh", "npu", "hi", "there")
    assert "PROMPT=hi there" in out and "NPU: used" in out
    assert "The prompt had 15 tokens" in out and "will fall back to CPU" in out
    assert "nntrainer:V adsprpc:V" in (tools / "logcat.args").read_text(encoding="utf-8")
    assert "fall back" in (here / "last_run.logcat.txt").read_text(encoding="utf-8")
    out = run_sh("run_on_phone.sh", "cpu")
    assert "PROMPT=" + ah.LONG_PROMPT in out
    assert "NPU:" not in out and "fall back" not in out and "prompt had" not in out
    assert "usage:" in run_sh("run_on_phone.sh", "gpu")
    out = run_sh("train_on_phone.sh", "npu", NNTR_HEXAGON_NT="0")
    assert "train " in out and "NPU: NOT used" in out and "adapter and log:" in out
    runs = list((here / "out").iterdir())
    assert len(runs) == 1 and (runs[0] / "logcat.txt").is_file()
    phone = (runs[0] / "phone.txt").read_text(encoding="utf-8")
    assert "mode=npu" in phone and "SM8750" in phone and "NNTR_HEXAGON_NT=0" in phone


def test_the_android_build_is_upstreams_script_on_a_few_cpus():
    """build_android.sh with the NPU bridge, the NDK and the CPU cap."""
    old = dh.build_jobs
    dh.build_jobs = lambda: 4
    try:
        cmd, eng = ah.build_command(), ah.engine_build_command()
    finally:
        dh.build_jobs = old
    assert cmd.startswith("taskset -c 0-3 ") and "CARGO_BUILD_JOBS=4" in cmd
    assert ("build_android.sh -Denable-hexagon-cdsp=true -Dopenblas-num-threads=4"
            " -Denable-test=false") in cmd
    assert f"ANDROID_NDK={ah.NDK}" in cmd and f"CARGO_HOME={dh.CARGO_HOME}" in cmd
    assert eng.startswith("taskset -c 0-3 ") and "ninja" in eng
    assert "meson install --no-rebuild --skip-subprojects" in eng
    assert str(ah.ENGINE_BUILD) in eng


def test_the_android_executor_links_against_nntrainers_android_libraries():
    """It describes the NDK build and searches nntrainer's installed Android libraries."""
    ex = ah.AndroidExecutor(_checkout())
    assert ex.device == "android-cpu" and ex.kind == "docker"
    assert "Android NDK r26d" in ex.describe() and "arm64-v8a" in ex.describe()
    ex.host.lib_dirs = lambda: ["/work/src/builddir_app/cpu"]
    assert ex.lib_paths() == ["/work/src/builddir_app/cpu", str(ah.ENGINE_LIBS)]
    calls = []
    ex.host.exec = lambda cmd, env=None, timeout=0, **_kw: calls.append((cmd, env)) or (
        0, 'noise\nWB_LIBS {"libs": ["/x/libnntrainer.so"], "system": ["libc.so"],'
           ' "missing": []}\n')
    work = ex.root / "tools" / "agentic-ai-workbench" / "generated" / "m" / "run" / "build-android"
    res = ah.collect_libraries(ex, [work / "run_m"], ex.lib_paths())
    assert res["libs"] == ["/x/libnntrainer.so"] and res["system"] == ["libc.so"]
    cmd, env = calls[0]
    assert cmd[:2] == ["python3", "-c"] and cmd[3] == str(ah.READELF)
    assert cmd[-1] == "/work/src/tools/agentic-ai-workbench/generated/m/run/build-android/run_m"
    assert str(ah.ENGINE_LIBS) in env["WB_LIB_DIRS"] and str(ah.NDK_LIBS) in env["WB_LIB_DIRS"]
    _raises(ah.AndroidError, lambda: ah.parse_collect("no result line"))


def test_an_android_build_with_other_options_is_built_again():
    """prepare(): no build or one made with other options -> upstream's script and a
    mirror of the build; the same options -> only nntrainer's incremental build."""
    assert ah.parse_mode_file("schema=2\nengine_arg=-Da=1\nvariant=cpu\nengine_arg=-Db=2\n") \
        == ["-Da=1", "-Db=2"]
    mode_all = "schema=2\n" + "".join(f"engine_arg={o}\n" for o in ah.BUILD_OPTIONS)
    old_jobs = dh.build_jobs
    dh.build_jobs = lambda: 4
    try:
        for check, expect, said in (
                ((1, ""), "build_android.sh", "first time only"),
                ((0, "schema=2\nengine_arg=-Denable-hexagon-cdsp=true\n"), "build_android.sh",
                 "it was built with -Denable-hexagon-cdsp=true: building it again"),
                ((0, mode_all), "meson install", None)):
            ex = ah.AndroidExecutor(_checkout())
            ran, logged = [], []
            ex.host.sync_checkout = lambda log=None: (True, "")
            ex.host.push = lambda paths: (True, "")
            ex.host.mirror_build = lambda ran=ran: ran.append("mirror")
            ex.host.exec = lambda cmd, timeout=0, log=None, check=check, ran=ran, **_kw: (
                check if ah.MODE_FILE.name in cmd else (ran.append(cmd) or (0, "")))
            assert ex.prepare(log=logged.append) == (True, "")
            assert len(ran) >= 1 and expect in ran[0], (check, ran)
            assert ("mirror" in ran) == (expect == "build_android.sh")
            assert (said is None and not logged) or (said and said in logged[0]), logged
    finally:
        dh.build_jobs = old_jobs
    # Other options give other libraries: the bundle is built again, not reused.
    old_key, old_opts = rm._bundle_key, ah.BUILD_OPTIONS
    rm._bundle_key = lambda review, ex, source=None: "same sources"
    try:
        first = ah._key({}, None, False)
        ah.BUILD_OPTIONS = ["-Denable-hexagon-cdsp=true", "-Dopenblas-num-threads=1"]
        assert ah._key({}, None, False) != first
    finally:
        rm._bundle_key, ah.BUILD_OPTIONS = old_key, old_opts


def test_the_phone_reads_a_long_prompt_in_one_pass():
    """phone_run_config: init_seq_len at least PHONE_PROMPT_TOKENS, the KV cache big enough."""
    cfg = ah.phone_run_config({"init_seq_len": 64, "max_seq_len": 512, "num_to_generate": 64,
                               "model_file_name": "w.bin"})
    assert cfg["init_seq_len"] == ah.PHONE_PROMPT_TOKENS == 256 and cfg["max_seq_len"] == 512
    assert cfg["model_file_name"] == "w.bin"
    assert ah.phone_run_config({"init_seq_len": 64, "max_seq_len": 128,
                                "num_to_generate": 64})["max_seq_len"] == 320
    assert ah.phone_run_config({"init_seq_len": 1024, "max_seq_len": 2048})["init_seq_len"] == 1024


def test_the_library_list_follows_needed_entries_and_leaves_the_phones_own_out():
    """COLLECT_SCRIPT walks NEEDED recursively, bundles what the build has, skips system libs."""
    libdir = Path(tempfile.mkdtemp(dir=_TMP))
    needed = {"run_m": ["libcausallm.so", "libc.so", "liblog.so"],
              "libcausallm.so": ["libnntrainer.so", "libc++_shared.so", "libc.so"],
              "libnntrainer.so": ["libc++_shared.so", "libmystery.so"],
              "libc++_shared.so": ["libc.so"]}
    for name in needed:
        if name != "run_m":
            (libdir / name).write_bytes(b"\x7fELF")

    def fake_run(args, **_kw):
        names = needed[os.path.basename(args[2])]
        return SimpleNamespace(stdout="".join(
            f" 0x01 (NEEDED)             Shared library: [{n}]\n" for n in names))

    out = io.StringIO()
    old_run, old_argv, old_env = subprocess.run, sys.argv, os.environ.get("WB_LIB_DIRS")
    subprocess.run = fake_run
    sys.argv = ["-c", "readelf", ",".join(sorted(ah.SYSTEM_LIBS)), str(libdir / "run_m")]
    os.environ["WB_LIB_DIRS"] = f"{libdir}{os.pathsep}{libdir / 'nope'}*"
    try:
        with contextlib.redirect_stdout(out):
            exec(ah.COLLECT_SCRIPT, {"__name__": "__main__"})  # pylint: disable=exec-used
    finally:
        subprocess.run, sys.argv = old_run, old_argv
        if old_env is None:
            os.environ.pop("WB_LIB_DIRS", None)
        else:
            os.environ["WB_LIB_DIRS"] = old_env
    res = ah.parse_collect(out.getvalue())
    assert [os.path.basename(p) for p in res["libs"]] == ["libcausallm.so", "libnntrainer.so",
                                                          "libc++_shared.so"]
    assert res["system"] == ["libc.so", "liblog.so"] and res["missing"] == ["libmystery.so"]


def _deploy(train: bool, model_type: str = "", rows=(1, 64)):
    wb_root = Path(tempfile.mkdtemp(dir=_TMP)) / "agentic-ai-workbench"
    out = wb_root / "generated" / "qwen3"
    deploy = out / "deploy" / ah.DEPLOY_NAME
    (deploy / "model").mkdir(parents=True)
    for name in ("config.json", "nntr_config.json", "tokenizer.json"):
        (deploy / "model" / name).write_text("{}", encoding="utf-8")
    if model_type:
        (deploy / "model" / "config.json").write_text(json.dumps({"model_type": model_type}),
                                                       encoding="utf-8")
    if train:
        (deploy / "train").mkdir()
        (deploy / "train" / "nntr_config.json").write_text(
            json.dumps({"batch_size": rows[0], "init_seq_len": rows[1]}), encoding="utf-8")
        (deploy / "train" / "train.json").write_text(json.dumps({"seq_len": rows[1]}),
                                                      encoding="utf-8")
    (out / "run" / "model").mkdir(parents=True)
    weights = out / "run" / "model" / "nntr_qwen3_fp32.bin"
    weights.write_bytes(b"\0" * 1024)
    review = {"model": "Qwen/Qwen3-0.6B", "out_dir": str(out), "slug": "qwen3"}
    libs = {"libs": ["/work/src/builddir_app/cpu/libcausallm.so", str(ah.ENGINE_LIBS) +
                     "/libnntrainer.so"], "system": ["libc.so", "liblog.so"], "missing": []}
    runners = ["run_qwen3"] + (["train_qwen3"] if train else [])
    no_train = None if train else "Not bundled for training: train once on this PC first"
    return ah.readme(review, "qwen3", weights, runners, libs, deploy, no_train)


def test_the_readme_has_every_adb_command():
    """README.md: push, chmod, run, train, pull, import and the NPU libraries, nothing local."""
    text = _deploy(train=True, model_type="qwen3")
    phone = "/data/local/tmp/nntr-wb/qwen3"
    for line in (f"adb shell mkdir -p {phone}/htp",
                 f"adb push bin lib model run_on_phone.sh train train_on_phone.sh {phone}/",
                 f"adb push ../../run/model/nntr_qwen3_fp32.bin {phone}/model/",
                 f"adb shell chmod 755 {phone}/bin/run_qwen3 {phone}/bin/train_qwen3",
                 f"adb shell \"sh {phone}/run_on_phone.sh cpu 'What is the capital of France?'\"",
                 f"adb shell \"sh {phone}/train_on_phone.sh cpu\"",
                 f"adb pull {phone}/out/<time> phone-run-<time>",
                 f"adb pull {phone}/last_run.logcat.txt",
                 f"adb push libggml-hexagon.so libggml-htp-v79.so {phone}/htp/",
                 f"adb push libggml-base.so {phone}/htp/",
                 "llvm-readelf -d libggml-hexagon.so | grep NEEDED",
                 f"adb shell \"sh {phone}/run_on_phone.sh npu\"",
                 f"adb shell \"sh {phone}/train_on_phone.sh npu\"",
                 "adb shell \"NNTR_HEXAGON_SGEMM_MIN_DIM=100000 sh"
                 f" {phone}/train_on_phone.sh npu\"",
                 f"adb shell \"NNTR_HEXAGON_NT=0 sh {phone}/train_on_phone.sh npu\"",
                 "NNTR_HEXAGON_FLASH_ATTN=0 NNTR_HEXAGON_ATTN_BWD=0",
                 "adb logcat -d -s nntrainer", "prompts of up to 256 tokens",
                 "this build uses 4 OpenBLAS threads",
                 "export WORKBENCH_ANDROID_OPENBLAS_THREADS=1",
                 "$env:WORKBENCH_ANDROID_OPENBLAS_THREADS=1",
                 "build_android.sh -Denable-hexagon-cdsp=true -Dopenblas-num-threads=4"
                 " -Denable-test=false",
                 "batch 1 x sequence 64 = 64 rows per product, which the NPU takes.",
                 "python -m agents.android_bundle ../../generated/qwen3/review.json import",
                 "adb devices", "getprop ro.soc.model", "generated/qwen3/deploy/android-arm64-v8a"):
        assert line in text, line
    assert "libcausallm.so" in text and "libc.so, liblog.so" in text
    assert "Not tested upstream" not in text                # Qwen3 is what upstream ran
    assert _TMP not in text and "\r" not in text            # no path of this computer


def test_the_readme_says_when_the_npu_cannot_help():
    """Training batches outside the NPU's rows, and a model upstream did not run on the NPU."""
    text = _deploy(train=True, model_type="lfm2", rows=(4, 512))
    assert "batch 4 x sequence 512 = 2048 rows per product, outside the NPU's 64 to 1024" in text
    assert "Not tested upstream" in text and "(lfm2)" in text
    assert "Not tested upstream" in _deploy(train=True)       # no model_type: not known as Qwen3


def test_without_training_the_readme_has_no_training_steps():
    """No training runner: no train push, no train commands, the reason said."""
    text = _deploy(train=False, model_type="qwen3")
    assert "train_on_phone.sh" not in text and "## 4. NPU" in text
    assert "adb push bin lib model run_on_phone.sh /data/local/tmp/nntr-wb/qwen3/" in text
    assert "No training runner: Not bundled for training" in text
    assert "NNTR_HEXAGON_SGEMM_MIN_DIM" not in text and "which has that check" not in text
    assert "rows per product" not in text and "- Train:" not in text


def test_a_training_run_from_the_phone_comes_back_with_its_layout():
    """import_phone_run: the adapter checked against the log's layout, lora_adapter.json written."""
    wb_root = Path(tempfile.mkdtemp(dir=_TMP))
    out = wb_root / "generated" / "qwen3"
    (out / "train" / "data").mkdir(parents=True)
    (out / "train" / "data" / "nntr_config.json").write_text(json.dumps(
        {"lora_rank": 8, "lora_alpha": 16, "lora_target": ["wq", "wv"],
         "model_file_name": "nntr_qwen3_fp32.bin"}), encoding="utf-8")
    review = {"model": "Qwen/Qwen3-0.6B", "out_dir": str(out), "slug": "qwen3",
              "classes": {"causallm": "Qwen3CausalLM"}, "files_hash": "abc"}
    pulled = wb_root / "phone-run-20261210-101500"
    pulled.mkdir()
    layout = [{"name": "layer0_wq:loraA", "len": 16}, {"name": "layer0_wq:loraB", "len": 16}]
    (pulled / "output.log").write_text(
        "WORKBENCH_LORA_LAYOUT " + json.dumps(layout) + "\n"
        "#1/1 [ 0 ] ( Training Loss: 2.5 )\n#1/1 [ 1 ] ( Training Loss: 2.25 )\n"
        'WORKBENCH_TRAIN_DONE {"steps": 2}\n', encoding="utf-8")
    (pulled / "lora_adapter.bin").write_bytes(b"\0" * 128)
    (pulled / "phone.txt").write_text("mode=npu\nSM-S938B\nSM8750\n", encoding="utf-8")
    old = ah.load_review
    ah.load_review = lambda _p: review
    try:
        res = ah.import_phone_run(out / "review.json", pulled, log=lambda m: None)
        _raises(ah.AndroidError, lambda: ah.import_phone_run(out / "review.json", pulled))
        (pulled / "lora_adapter.bin").write_bytes(b"\0" * 100)      # not the layout's size
        other = pulled.with_name("phone-run-2")
        pulled.rename(other)
        _raises(ah.AndroidError, lambda: ah.import_phone_run(out / "review.json", other))
    finally:
        ah.load_review = old
    dest = Path(res["run"])
    assert dest == out / "train" / "runs" / "20261210-101500-phone" and res["steps"] == 2
    side = json.loads((dest / "lora_adapter.json").read_text(encoding="utf-8"))
    assert side["rank"] == 8 and side["alpha"] == 16 and side["targets"] == ["wq", "wv"]
    assert side["class"] == "Qwen3CausalLM" and side["bytes"] == 128 and side["complete"]
    assert "npu" in side["trained_on"] and side["tensors"] == layout
    # Run with an adapter accepts it.
    path, sidecar = rm.adapter_for_run(review, dest / "lora_adapter.bin")
    assert path.name == "lora_adapter.bin" and sidecar["sha256"] == side["sha256"]


def test_a_phone_device_setup_goes_to_the_android_build():
    """docker_host.setup with a phone device is android_host.setup."""
    seen = []
    old = ah.setup
    ah.setup = lambda root, log=print: seen.append(root) or {"ok": True, "status": "configured"}
    try:
        assert dh.setup(_checkout(), device="npu-hexagon")["status"] == "configured"
    finally:
        ah.setup = old
    assert len(seen) == 1
    assert PurePosixPath(ah.ENGINE_LIBS).parts[-1] == "arm64-v8a"
