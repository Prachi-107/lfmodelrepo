# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.

##
# @file android_host.py
# @brief Phone (Android arm64-v8a) build of a generated model's runners, run with adb.
# @author prachi-t17 <prachi.t@samsung.com>

"""
The phone build: a generated model's runners built for Android (arm64-v8a)
in Docker, and a folder to copy to the phone with adb. It runs on the phone's
CPU or, on a Snapdragon phone, with the big matrix products on the Hexagon
NPU (knowledge/device_target.py: android-cpu, npu-hexagon). Both use the
same build: the NPU is chosen when the program runs (NNTR_USE_HEXAGON_CDSP=1).

    image      the CPU build image plus the Android NDK r26d and Rust
               (engine/docker/Dockerfile.android)
    container  nntr-wb-build-<key>-android, on the PC builds' volume: the copy
               of the checkout is shared
    build      upstream's Applications/CausalLM/build_android.sh with
               device_target.ANDROID_OPTIONS (built again when they change):
               the tokenizer library (Rust),
               nntrainer (/work/src/builddir, ndk-build) and the CausalLM
               libraries (/work/src/builddir_app/cpu, meson), at most
               docker_host.build_jobs() compiles at a time
    runners    run_<slug> (and train_<slug> once the model may be trained),
               compiled and linked with that build's own rules
               (run_model._build_runner)
    bundle     generated/<slug>/deploy/android-arm64-v8a/: bin/, lib/ (what
               the runners need, found with llvm-readelf: nothing built for a
               phone runs here), model/ (the configs and tokenizer; the FP32
               weights stay in generated/<slug>/run/model, the same file works
               on a phone), train/ (the packed data of the last training run),
               run_on_phone.sh, train_on_phone.sh (they save nntrainer's
               messages from logcat next to the output) and README.md with
               the adb commands

Nothing here talks to a phone: the user runs the adb commands in README.md.
import_phone_run() brings a training run pulled from the phone back to
generated/<slug>/train/runs/, with the lora_adapter.json Run with an
adapter checks.
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Callable, List, Optional

from . import device_target
from . import docker_host
from . import run_model as rm
from . import train_model as tm
from . import verify
from .codegen import CodegenError, load_review

Log = Callable[[str], None]

DEVICE = "android-cpu"                  # the build's device (npu-hexagon shares it)
ABI = "arm64-v8a"
DEPLOY_NAME = f"android-{ABI}"
NDK_VERSION = "r26d"                    # engine/docker/Dockerfile.android
NDK = PurePosixPath("/opt/android-ndk")
NDK_HOST = NDK / "toolchains/llvm/prebuilt/linux-x86_64"
READELF = NDK_HOST / "bin/llvm-readelf"
# libc++_shared.so; the per-API folders below it hold the system libraries' stubs.
NDK_LIBS = NDK_HOST / "sysroot/usr/lib/aarch64-linux-android"
NDK_RUNTIME = NDK_HOST / "lib/clang/*/lib/linux/aarch64"   # libomp.so, if anything needs it
ENGINE_BUILD = docker_host.CSRC / "builddir"
ENGINE_LIBS = ENGINE_BUILD / "android_build_result/lib" / ABI
BUILD_SCRIPT = docker_host.CSRC / "Applications/CausalLM/build_android.sh"
BUILD_OPTIONS = device_target.meson_options(DEVICE)
BLAS_THREADS = next((o.split("=", 1)[1] for o in BUILD_OPTIONS
                     if o.startswith("-Dopenblas-num-threads=")), "1")
# Left out of the copy for the PC builds (docker_host.SKIP_PATHS) but on the
# Android nntrainer build's include path.
EXTRA_SOURCES = ("subprojects/ruy",)
PHONE_ROOT = "/data/local/tmp/nntr-wb"
# Every Android phone has these (the NDK links against stubs): never bundled.
SYSTEM_LIBS = frozenset({
    "libc.so", "libm.so", "libdl.so", "liblog.so", "libandroid.so", "libz.so", "libEGL.so",
    "libGLESv2.so", "libGLESv3.so", "libOpenCL.so", "libvulkan.so", "libcdsprpc.so",
    "libnativewindow.so", "libjnigraphics.so", "libmediandk.so", "libOpenSLES.so",
    "libaaudio.so", "libsync.so", "libbinder_ndk.so", "libcamera2ndk.so",
})
# The NPU libraries the user brings (not in nntrainer or the workbench): the
# ggml-hexagon bridge (exports nntr_htp_bridge_*) and the DSP skeleton per chip.
HTP_SKELETONS = {"v79": "Snapdragon 8 Elite (SM8750)", "v81": "Snapdragon 8 Elite Gen 5 (SM8850)"}
RUNNER_WHAT = {"run": "one run: the answer and its speed",
               "train": "LoRA training (the adapter goes to out/<time>/)"}
NPU_LOG_LINES = ("ggml-hex: HTP0 new session", "nntr-htp-bridge: allocated weight arena")
# The NPU takes a matrix product only when all three sizes are at least 64
# (sgemm_fp32 in nntrainer/hexagon/hexagon_compute_ops.cpp) and it has at most
# 1024 rows, so a prompt needs 64 tokens to reach it.
NPU_MIN_ROWS, NPU_MAX_ROWS = 64, 1024
# Prompt tokens the phone's runner reads in one pass. The PC's Run keeps the
# model's init_seq_len (64), and CausalLM cuts a longer prompt to it.
PHONE_PROMPT_TOKENS = 256
# What run_on_phone.sh asks without a prompt: 133 Qwen3 tokens, so the prompt
# reaches the NPU (no quotes, $ or backslashes: it sits in a shell string).
LONG_PROMPT = (
    "Read the passage and answer the question after it. A Snapdragon phone has three kinds"
    " of processors. The CPU cores run Android and the apps. The Adreno GPU draws the screen"
    " and runs graphics. The Hexagon NPU is built for the large matrix products at the heart"
    " of neural networks, and it does them with far less time and energy than the CPU."
    " Running a language model on the phone therefore means sending those matrix products"
    " to the NPU while the CPU keeps the small and irregular steps, such as normalization,"
    " choosing the next word and the training optimizer. Question: which processor is"
    " designed for the matrix products of neural networks, and what stays on the CPU?"
)
# nntrainer writes its messages to the phone's log (tag nntrainer), not to the
# program's output; FastRPC's are under adsprpc. The scripts save both, and
# show the lines with these words (lowercase in every nntrainer message about
# work that went back to the CPU: hexagon_compute_ops.cpp, mha_core_train.cpp).
LOG_TAGS = ("nntrainer", "adsprpc")
FALLBACK_WORDS = ("fall back", "falling back", "declined", "failed", "overflow")
# build_android.sh records the engine options it built with (engine_arg=...).
MODE_FILE = ENGINE_BUILD / "android_build_result/causallm-build-mode.ini"

# Run in the build container (python3 is in the image): the libraries a
# program needs, recursively, from its ELF NEEDED entries.
COLLECT_SCRIPT = r"""
import glob, json, os, re, subprocess, sys
readelf, system, dirs, todo = sys.argv[1], set(sys.argv[2].split(",")), [], sys.argv[3:]
dirs = [d for pat in os.environ["WB_LIB_DIRS"].split(os.pathsep) if pat
        for d in sorted(glob.glob(pat))]
found, sys_libs, missing, seen = [], [], [], set()
while todo:
    out = subprocess.run([readelf, "-d", todo.pop(0)], capture_output=True, text=True,
                         check=True).stdout
    for name in re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", out):
        if name in seen:
            continue
        seen.add(name)
        if name in system:
            sys_libs.append(name)
            continue
        hit = next((os.path.join(d, name) for d in dirs if os.path.isfile(os.path.join(d, name))),
                   None)
        if hit:
            found.append(hit)
            todo.append(hit)
        else:
            missing.append(name)
print("WB_LIBS " + json.dumps({"libs": found, "system": sys_libs, "missing": missing}))
"""


class AndroidError(RuntimeError):
    """The phone build or bundle failed; the message says why."""


class AndroidExecutor(verify.DockerExecutor):
    """The Android build container as a verify executor: compiles and links
    with builddir_app/cpu's rules (aarch64, NDK clang). Its programs cannot run
    here; nothing calls run() on one but the compiler and the linker."""

    def __init__(self, root: Path):
        super().__init__(root, "", DEVICE)

    def describe(self) -> str:
        """The build host, for the log and the bundle's key."""
        return f"Docker (Android NDK {NDK_VERSION}, {ABI})"

    def prepare(self, log: Optional[Log] = None):
        """The copy of the checkout up to date, then nntrainer's Android build
        (ndk-build follows nntrainer's sources) and its installed libraries.
        A build made with other options is built again with upstream's script."""
        passed, detail = self.host.sync_checkout(log)
        if not passed:
            return passed, detail
        passed, detail = push_extra_sources(self.host)
        if not passed:
            return passed, detail
        built = built_options(self.host)
        if built != BUILD_OPTIONS:
            if log:
                log(rebuild_reason(built))
            code, out = self.host.exec(build_command(), timeout=4 * 3600, log=log)
            if code != 0:
                return False, "the Android build failed:\n" + out[-4000:]
            self.host.mirror_build()
            return True, ""
        code, out = self.host.exec(engine_build_command(), timeout=7200, log=log)
        if code != 0:
            return False, "nntrainer's Android build failed:\n" + out[-4000:]
        return True, ""

    def lib_paths(self) -> List[str]:
        """The folders of the CausalLM build's and nntrainer's Android libraries."""
        return self.host.lib_dirs() + [str(ENGINE_LIBS)]


def taskset(cmd: str) -> str:
    """cmd on at most build_jobs() CPUs: upstream's scripts run nproc jobs and
    nproc follows the CPU affinity."""
    return f"taskset -c 0-{max(1, docker_host.build_jobs()) - 1} sh -c {shlex.quote(cmd)}"


def engine_build_command() -> str:
    """Rebuild nntrainer's Android libraries if their sources changed, and install
    them where build_android.sh put them (as tools/package_android.sh does)."""
    return taskset(f"cd {ENGINE_BUILD} && ninja && meson install --no-rebuild --skip-subprojects"
                   " >/dev/null")


def build_command() -> str:
    """Upstream's Android build with the NPU bridge compiled in (it is opened
    only when NNTR_USE_HEXAGON_CDSP=1)."""
    env = (f"ANDROID_NDK={NDK} CARGO_HOME={docker_host.CARGO_HOME}"
           f" CARGO_BUILD_JOBS={max(1, docker_host.build_jobs())}")
    return taskset(f"cd {BUILD_SCRIPT.parent} && {env} ./{BUILD_SCRIPT.name} "
                   + " ".join(BUILD_OPTIONS))


def push_extra_sources(host: docker_host.DockerHost):
    """Copy the folders the PC copy leaves out but the Android build includes."""
    return host.push([host.root / rel for rel in EXTRA_SOURCES if (host.root / rel).is_dir()])


def parse_mode_file(text: str) -> List[str]:
    """The engine options in build_android.sh's causallm-build-mode.ini."""
    return [line.split("=", 1)[1].strip() for line in text.splitlines()
            if line.startswith("engine_arg=")]


def built_options(host: docker_host.DockerHost) -> Optional[List[str]]:
    """The options the Android build was made with; None when there is none."""
    code, out = host.exec(f"test -f {host.cbuild}/build.ninja"
                          f" && test -f {ENGINE_LIBS}/libnntrainer.so && cat {MODE_FILE}",
                          timeout=60)
    return parse_mode_file(out) if code == 0 else None


def rebuild_reason(built: Optional[List[str]]) -> str:
    """The log line before upstream's build runs."""
    what = ("first time only" if built is None else
            "it was built with " + (" ".join(built) or "no options") + ": building it again")
    return ("Building nntrainer and the CausalLM libraries for Android (upstream's"
            f" build_android.sh {' '.join(BUILD_OPTIONS)}; {what}) ...")


def setup(root: Path, log: Log = print) -> dict:
    """Image, container, the copy of the checkout and upstream's Android build
    (first time: about as long as the first CPU build, plus the NDK download)."""
    passed, detail = docker_host.daemon_status()
    if not passed:
        return {"ok": False, "status": "no_docker", "missing": [detail]}
    if docker_host.platform() not in ("", "linux/amd64"):
        return {"ok": False, "status": "setup_failed",
                "log": "the Android NDK in the build image is the x86-64 Linux one: build the"
                       " phone bundle on an x86-64 PC"}
    host = docker_host.DockerHost(root, device=DEVICE)
    passed, detail = host.ensure_container(log)
    if not passed:
        return {"ok": False, "status": "setup_failed", "log": detail}
    passed, detail = host.sync_checkout(log)
    if passed:
        passed, detail = push_extra_sources(host)
    if not passed:
        return {"ok": False, "status": "setup_failed", "log": detail}
    built = built_options(host)
    if built != BUILD_OPTIONS:
        log(rebuild_reason(built))
        code, out = host.exec(build_command(), timeout=4 * 3600, log=log)
        if code != 0:
            return {"ok": False, "status": "setup_failed", "build_dir": str(host.build_dir),
                    "log": out[-6000:]}
    host.mirror_build()
    return {"ok": True, "status": "configured", "build_dir": str(host.build_dir),
            "container": host.name, "device": DEVICE}


def executor(root: Path, log: Log = print) -> AndroidExecutor:
    """The Android build's executor, set up on first use."""
    ex = AndroidExecutor(root)
    if not ex.ninja_file().is_file():
        status = setup(root, log)
        if not status.get("ok"):
            raise AndroidError("the Android build did not set up: " + str(
                status.get("log") or status.get("missing") or status.get("status"))[-3000:])
    return ex


# ------------------------------------------------------------------ bundle
def deploy_dir(review: dict) -> Path:
    """generated/<slug>/deploy/android-arm64-v8a."""
    return Path(review["out_dir"]) / "deploy" / DEPLOY_NAME


def phone_dir(slug: str) -> str:
    """Where the bundle goes on the phone."""
    return f"{PHONE_ROOT}/{slug}"


def parse_collect(text: str) -> dict:
    """COLLECT_SCRIPT's result line."""
    for line in reversed(text.splitlines()):
        if line.startswith("WB_LIBS "):
            return json.loads(line[len("WB_LIBS "):])
    raise AndroidError("could not list the libraries the runners need:\n" + text[-1500:])


def collect_libraries(ex: AndroidExecutor, exes: List[Path], lib_dirs: List[str]) -> dict:
    """{libs: container paths to bundle, system: the phone's own, missing: names
    found nowhere} for the runners."""
    search = ":".join(lib_dirs + [str(NDK_LIBS), str(NDK_RUNTIME)])
    code, out = ex.host.exec(["python3", "-c", COLLECT_SCRIPT, str(READELF),
                              ",".join(sorted(SYSTEM_LIBS)), *[ex.path(e) for e in exes]],
                             env={"WB_LIB_DIRS": search}, timeout=300)
    if code != 0:
        raise AndroidError("llvm-readelf failed: " + out[-1500:])
    return parse_collect(out)


def _phone_model(review: dict, deploy: Path, log: Log) -> Path:
    """The FP32 weights (converted on the PC once, as Run does) and the
    configs and tokenizer for the phone (deploy/model, without an adapter)."""
    model_dir = rm.find_model_dir(review)
    if model_dir is None:
        raise AndroidError(f"NO_WEIGHTS: the weights of {review.get('model')} are not on this"
                           " computer yet (Review tab -> Run downloads them)")
    run_dir = Path(review["out_dir"]) / "run" / "model"
    bin_path = rm.convert_weights(review, Path(model_dir), run_dir, log=log)
    cfg = rm.prepare_run_dir(review, Path(model_dir), deploy / "model", bin_path, 64)
    nntr = phone_run_config(json.loads(cfg.read_text(encoding="utf-8")))
    cfg.write_text(json.dumps(nntr, indent=2), encoding="utf-8")
    return bin_path


def phone_run_config(nntr: dict) -> dict:
    """The run's nntr_config.json for the phone: prompts of up to
    PHONE_PROMPT_TOKENS tokens in one pass (enough rows for the NPU), and room
    for them and the answer in the KV cache."""
    out = dict(nntr)
    out["init_seq_len"] = max(int(out.get("init_seq_len") or 0), PHONE_PROMPT_TOKENS)
    out["max_seq_len"] = max(int(out.get("max_seq_len") or 0),
                             out["init_seq_len"] + int(out.get("num_to_generate") or 0))
    return out


def train_blocker(review: dict) -> Optional[str]:
    """None when the bundle gets the training runner and the packed data of the
    last training run on the PC; else why not."""
    try:
        tm.gates(review)
    except CodegenError as exc:
        return str(exc)
    if not (Path(review["out_dir"]) / "train" / "data" / "train.json").is_file():
        return ("Not bundled for training: train once on this PC first (Review tab -> Train),"
                " which packs the data the phone uses")
    return None


def _key(review: dict, ex: AndroidExecutor, train: bool) -> str:
    """What the bundle depends on: the runners' sources, the generated code, the
    build and its options (a rebuild with other options changes the libraries)."""
    keys = [rm._bundle_key(review, ex), " ".join(BUILD_OPTIONS)]  # pylint: disable=protected-access
    if train:
        keys.append(rm._bundle_key(review, ex, tm.train_runner_source))  # pylint: disable=protected-access
        data = Path(review["out_dir"]) / "train" / "data"
        keys += [p.name + ":" + hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(data.glob("*")) if p.is_file()]
    return hashlib.sha256("\0".join(keys).encode("utf-8")).hexdigest()[:16]


# pylint: disable-next=too-many-locals
def bundle(review_path: Path, nntrainer_root: Optional[Path] = None, log: Log = print,
           timeout: int = 3600) -> dict:
    """Build the phone bundle (generated/<slug>/deploy/android-arm64-v8a): the
    run runner, the training runner when the model may be trained, their
    libraries, the configs and the scripts and README for adb."""
    review = load_review(review_path)
    if not tm.verified(review):
        raise CodegenError("Not bundled: verify the model against Hugging Face first (Review tab"
                           " -> Verify)")
    root = verify.resolve_root(nntrainer_root)
    out_dir = Path(review["out_dir"])
    slug = review.get("slug") or out_dir.name
    deploy = deploy_dir(review)
    ex = executor(root, log)
    no_train = train_blocker(review)
    if no_train:
        log(no_train)
    key = _key(review, ex, not no_train)
    try:
        old = json.loads((deploy / "bundle.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        old = {}
    if old.get("key") == key and Path(old.get("weights", "")).is_file():
        log(f"Reusing the phone bundle in {deploy} (nothing changed since it was built).")
        return dict(old, ok=True, reused=True, deploy=str(deploy), readme=str(deploy / "README.md"))
    if deploy.exists():
        shutil.rmtree(deploy)
    deploy.mkdir(parents=True)
    bin_path = _phone_model(review, deploy, log)
    if not no_train:
        shutil.copytree(Path(review["out_dir"]) / "train" / "data", deploy / "train")
    exes = [rm._build_runner(review, ex, deploy, log, timeout)[0]]  # pylint: disable=protected-access
    if not no_train:
        exes.append(rm._build_runner(  # pylint: disable=protected-access
            review, ex, deploy.with_name(DEPLOY_NAME + "-train"), log, timeout,
            tm.train_runner_source)[0])
    libs = collect_libraries(ex, exes, ex.lib_paths())
    if libs["missing"]:
        raise AndroidError("the runners need libraries the Android build does not have: "
                           + ", ".join(libs["missing"]))
    (deploy / "bin").mkdir()
    (deploy / "lib").mkdir()
    lib_live, bin_live = shlex.quote(ex.live(deploy / "lib")), shlex.quote(ex.live(deploy / "bin"))
    code, out = ex.host.exec(" && ".join(
        [f"cp -L {shlex.quote(ex.path(e))} {bin_live}/" for e in exes]
        + [f"cp -L {shlex.quote(p)} {lib_live}/" for p in libs["libs"]]), timeout=600)
    if code != 0:
        raise AndroidError("collecting the runners and their libraries failed: " + out[-1000:])
    files = {
        "run_on_phone.sh": run_script(slug),
        "README.md": readme(review, slug, bin_path, [e.name for e in exes], libs, deploy,
                            no_train),
    }
    if not no_train:
        files["train_on_phone.sh"] = train_script(slug)
    for name, text in files.items():
        (deploy / name).write_text(text, encoding="utf-8", newline="\n")
    size = sum(p.stat().st_size for p in deploy.rglob("*") if p.is_file())
    record = {
        "model": review.get("model"), "slug": slug, "abi": ABI, "built_at": _now(),
        "build": ex.describe(), "build_options": BUILD_OPTIONS, "key": key,
        "runners": [e.name for e in exes], "libraries": sorted(Path(p).name for p in libs["libs"]),
        "phone_libraries": libs["system"], "weights": str(bin_path),
        "weights_bytes": bin_path.stat().st_size, "bundle_bytes": size,
        "phone_dir": phone_dir(slug), "train": not no_train, "no_train_reason": no_train or "",
        "devices": {d: device_target.label(d) for d in device_target.PHONE_DEVICES},
    }
    (deploy / "bundle.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    log(f"Phone bundle ready: {deploy} ({size / 1e6:.0f} MB, plus the"
        f" {bin_path.stat().st_size / 1e9:.2f} GB weights). README.md there has the adb commands.")
    return dict(record, ok=True, deploy=str(deploy), readme=str(deploy / "README.md"))


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# -------------------------------------------------------- phone scripts
# Shell text: the @NAME@ markers are filled in by _fill (no str.format, so the
# shell's own braces and backslashes stay as they are).
_SCRIPT_HEAD = r"""#!/system/bin/sh
# Generated by the Agentic AI Workbench (knowledge/android_host.py) -- do not edit.
# @WHAT@
#   cpu  the phone's CPU
#   npu  the big matrix products on the Snapdragon NPU (Hexagon), the rest on
#        the CPU: needs libggml-hexagon.so, libggml-htp-v<NN>.so and the
#        libraries libggml-hexagon.so needs in ./htp (README.md, "NPU")
# nntrainer writes its messages to the phone's log (logcat): the script saves
# them next to the output and, with npu, shows the ones about work that went
# back to the CPU.
HERE=$(cd "$(dirname "$0")" && pwd)
MODE=${1:-cpu}
[ $# -gt 0 ] && shift
export LD_LIBRARY_PATH="$HERE/lib:$HERE/htp:$LD_LIBRARY_PATH"
export NNTR_ENGINE=cpu
case "$MODE" in
  cpu) unset NNTR_USE_HEXAGON_CDSP ;;
  npu)
    if [ ! -f "$HERE/htp/libggml-hexagon.so" ]; then
      echo "no $HERE/htp/libggml-hexagon.so: see README.md, NPU" >&2
      exit 2
    fi
    export NNTR_USE_HEXAGON_CDSP=1
    export ADSP_LIBRARY_PATH="$HERE/htp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/dsp"
    ;;
  *) echo "usage: sh $0 cpu|npu @USAGE@" >&2; exit 2 ;;
esac
START=$(date '+%m-%d %H:%M:%S.000')
"""

# After the program: the phone's log since START into $NLOG, then (npu) whether
# the bridge ran and nntrainer's messages about work that went back to the CPU.
_AFTER_RUN = r"""logcat -d -T "$START" -s @TAGS@ > "$NLOG" 2>/dev/null
if [ "$MODE" = npu ]; then
  if grep -q -e '@LINE0@' -e '@LINE1@' "$LOG"; then
    echo "NPU: used (the bridge's lines are in $LOG)"
  else
    echo "NPU: NOT used -- everything ran on the CPU (README.md, NPU)"
  fi
  if grep -q @WORDS@ "$NLOG" 2>/dev/null; then
    echo "nntrainer sent work back to the CPU or could not load a library (all its messages: $NLOG):"
    grep @WORDS@ "$NLOG" | head -n 5
  fi
fi
"""

_RUN_BODY = r"""LOG="$HERE/last_run.log"
NLOG="$HERE/last_run.logcat.txt"
if [ $# -gt 0 ]; then
  PROMPT="$*"
else
  PROMPT="@PROMPT@"
fi
"$HERE/bin/run_@SLUG@" "$HERE/model" --prompt "$PROMPT" 2>&1 | tee "$LOG"
@AFTER@if [ "$MODE" = npu ]; then
  P=$(sed -n 's/.*"prefill_tokens":\([0-9][0-9]*\).*/\1/p' "$LOG" | head -n 1)
  if [ -n "$P" ] && [ "$P" -lt @MIN@ ]; then
    echo "The prompt had $P tokens: the NPU takes a prompt of @MIN@ tokens or more, so this one ran on the CPU (README.md, NPU)."
  fi
fi
"""

_TRAIN_BODY = r"""OUT="$HERE/out/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
LOG="$OUT/output.log"
NLOG="$OUT/logcat.txt"
echo "mode=$MODE" > "$OUT/phone.txt"
getprop ro.product.model >> "$OUT/phone.txt" 2>/dev/null
getprop ro.soc.model >> "$OUT/phone.txt" 2>/dev/null
env | grep '^NNTR_HEXAGON' >> "$OUT/phone.txt"
"$HERE/bin/train_@SLUG@" "$HERE/model" "$HERE/train" "$OUT" 2>&1 | tee "$LOG"
@AFTER@echo "adapter and log: $OUT"
"""


def _fill(text: str, **values: str) -> str:
    for name, value in values.items():
        text = text.replace(f"@{name.upper()}@", value)
    return text


def _after_run() -> str:
    return _fill(_AFTER_RUN, tags=" ".join(f"{t}:V" for t in LOG_TAGS),
                 line0=NPU_LOG_LINES[0], line1=NPU_LOG_LINES[1],
                 words=" ".join(f"-e '{w}'" for w in FALLBACK_WORDS))


def run_script(slug: str) -> str:
    """run_on_phone.sh: one run of the model, its text and speed (without a
    prompt: LONG_PROMPT, long enough for the NPU)."""
    head = _fill(_SCRIPT_HEAD, what=f"Runs {slug} on this phone: sh run_on_phone.sh cpu|npu"
                                    " [prompt ...]", usage="[prompt ...]")
    return head + _fill(_RUN_BODY, slug=slug, prompt=LONG_PROMPT, after=_after_run(),
                        min=str(NPU_MIN_ROWS))


def train_script(slug: str) -> str:
    """train_on_phone.sh: LoRA training on the packed data in ./train; the
    adapter and the logs go to ./out/<time>/."""
    head = _fill(_SCRIPT_HEAD, what=f"LoRA-trains {slug} on this phone: sh train_on_phone.sh"
                                    " cpu|npu", usage="")
    return head + _fill(_TRAIN_BODY, slug=slug, after=_after_run())


# pylint: disable-next=too-many-arguments
def readme(review: dict, slug: str, bin_path: Path, runners: List[str], libs: dict,
           deploy: Path, no_train: Optional[str]) -> str:
    """README.md of the bundle: what is in it and every adb command."""
    phone = phone_dir(slug)
    wb_root = Path(review["out_dir"]).parent.parent
    rel = deploy.relative_to(wb_root).as_posix() if deploy.is_relative_to(wb_root) else str(deploy)
    weights = Path(os.path.relpath(bin_path, deploy)).as_posix()
    model_files = sorted(p.name for p in (deploy / "model").iterdir() if p.is_file())
    push = ["bin", "lib", "model", "run_on_phone.sh"] + (
        [] if no_train else ["train", "train_on_phone.sh"])
    lines = [
        f"# {review.get('model')} on an Android phone ({ABI})",
        "",
        f"Built by the Agentic AI Workbench with the Android NDK {NDK_VERSION} in Docker"
        f" (upstream's build_android.sh {' '.join(BUILD_OPTIONS)}). Everything below is"
        " run by you: the workbench does not talk to the phone.",
        "",
        "## What is here",
        "",
        "| Path | What |",
        "|---|---|",
        *[f"| `bin/{r}` | {RUNNER_WHAT['run' if r.startswith('run_') else 'train']} |"
          for r in runners],
        f"| `lib/` | {len(libs['libs'])} libraries the runners need"
        f" ({', '.join(sorted(Path(p).name for p in libs['libs']))}) |",
        f"| `model/` | {', '.join(model_files)} (the weights are `{weights}`, pushed"
        " separately: they are big and change rarely) |",
        *([] if no_train else ["| `train/` | the packed data and settings of your last training"
                               " run on the PC |"]),
        "| `run_on_phone.sh` | runs the model (`cpu` or `npu`) |",
        *([] if no_train else ["| `train_on_phone.sh` | trains a LoRA adapter (`cpu` or `npu`) |"]),
        "",
        f"The phone's own libraries are used for {', '.join(libs['system']) or 'nothing'}.",
        *(["", f"No training runner: {no_train}."] if no_train else []),
        "",
        "## 1. The phone (once)",
        "",
        "1. Settings -> About phone -> tap *Build number* seven times; then Settings -> Developer"
        " options -> *USB debugging* on.",
        "2. On the PC, install Android platform-tools (`adb`), connect the phone by USB and"
        " allow the PC on the phone.",
        "3. Check:",
        "",
        "```",
        "adb devices                               # the phone is listed as 'device'",
        "adb shell getprop ro.product.cpu.abi      # arm64-v8a",
        "adb shell getprop ro.soc.model            # SM8750 = 8 Elite (v79),"
        " SM8850 = 8 Elite Gen 5 (v81)",
        "adb shell df -h /data                     # room for the weights",
        "```",
        "",
        f"The weights need {bin_path.stat().st_size / 1e9:.1f} GB on the phone and about as"
        " much free memory to run.",
        "",
        "## 2. Copy to the phone",
        "",
        f"Open a terminal in this folder (`{rel}` in the workbench). The commands work in"
        " PowerShell and in a Linux / macOS shell. More than one phone connected: add"
        " `-s <serial>` after `adb`.",
        "",
        "```",
        f"adb shell mkdir -p {phone}/htp",
        f"adb push {' '.join(push)} {phone}/",
        f"adb push {weights} {phone}/model/",
        "adb shell chmod 755 " + " ".join(f"{phone}/bin/{r}" for r in runners),
        "```",
        "",
        "After a rebuild, run the first `adb push` line again. Push the weights again only when"
        " Run converted them again.",
        "",
        "## 3. Run",
        "",
        "```",
        f"adb shell \"sh {phone}/run_on_phone.sh cpu 'What is the capital of France?'\"",
        f"adb shell \"sh {phone}/run_on_phone.sh cpu\"          # a built-in prompt of about"
        " 130 tokens",
        "```",
        "",
        "The answer is printed between `WORKBENCH_TEXT_BEGIN` and `WORKBENCH_TEXT_END`; the"
        " `WORKBENCH_RUN` line has the speed (prefill / generation tokens and milliseconds) and"
        f" the peak memory. The phone reads prompts of up to {PHONE_PROMPT_TOKENS} tokens (a"
        " longer one is cut at the end). The whole output is also in"
        f" `{phone}/last_run.log`, and nntrainer's messages from the phone's log in"
        " `last_run.logcat.txt`:",
        "",
        "```",
        f"adb pull {phone}/last_run.log",
        f"adb pull {phone}/last_run.logcat.txt",
        "```",
        "",
    ]
    if not no_train:
        lines += [
            "## 4. Train (LoRA)",
            "",
            "Training uses the data and settings in `train/` (your last training run on the PC:"
            " rank, alpha, targets, sequence length, epochs).",
            "",
            "```",
            f"adb shell \"sh {phone}/train_on_phone.sh cpu\"",
            f"adb shell ls {phone}/out                       # one folder per run",
            f"adb pull {phone}/out/<time> phone-run-<time>",
            "```",
            "",
            "`out/<time>/` has `lora_adapter.bin` (the adapter), `output.log` (every step's"
            " loss), `logcat.txt` (nntrainer's messages from the phone's log) and `phone.txt`"
            " (mode, phone and any `NNTR_HEXAGON_*` switch). To run the adapter on the PC, bring it"
            " into the workbench (it checks the adapter and writes the lora_adapter.json Run"
            " with an adapter needs):",
            "",
            "```",
            f"python -m agents.android_bundle ../../generated/{slug}/review.json import"
            " <path to phone-run-<time>>",
            "```",
            "",
            "(from `tools/agentic-ai-workbench/extension/engine`, with the path to the pulled"
            " folder.)",
            "",
        ]
    lines += npu_section(review, phone, deploy, no_train)
    lines += [
        "## Troubleshooting",
        "",
        "- `not found` / `library ... not found`: the `lib/` folder was not pushed, or the"
        " script was not run with `sh` (it sets `LD_LIBRARY_PATH`).",
        "- `Permission denied`: run the `chmod` line again.",
        "- The phone kills the run (no output, `Killed`): not enough free memory; close apps.",
        "- Generation is slow (`generation_tokens` / `generation_ms` in `WORKBENCH_RUN`): this"
        f" build uses {BLAS_THREADS} OpenBLAS threads, upstream's advice for NPU training, and"
        " on the PC more OpenBLAS threads made generation much slower. Build with upstream's"
        " one thread and bundle again, on the PC in `tools/agentic-ai-workbench/extension/engine`,"
        " then push `bin` and `lib` again."
        " Keep the variable set whenever you bundle: without it the next bundle builds with"
        f" {device_target.ANDROID_BLAS_THREADS} threads again.",
        "",
        "  ```",
        f"  export {device_target.ANDROID_BLAS_ENV}=1            # PowerShell:"
        f" $env:{device_target.ANDROID_BLAS_ENV}=1",
        "  python -m agents.android_bundle setup",
        f"  python -m agents.android_bundle ../../generated/{slug}/review.json",
        "  ```",
        "",
        "- `NPU: NOT used`: read the saved phone log (`last_run.logcat.txt`, or"
        " `out/<time>/logcat.txt` for training; `adb logcat -d -s nntrainer` shows it too)."
        " `dlopen(libggml-hexagon.so) failed: ... \"libggml-base.so\" not found`: push that"
        " library into `htp/` (see NPU). `adsprpc` errors: the skeleton is not the chip's"
        " (v79 / v81) or is not in `htp/`.",
        "- Start again: `adb shell rm -rf " + phone + "` and copy again.",
        "",
    ]
    return "\n".join(lines)


def model_type(deploy: Path) -> str:
    """config.json's model_type of the bundled model ('' when it has none)."""
    try:
        return str(json.loads((deploy / "model" / "config.json").read_text(
            encoding="utf-8")).get("model_type") or "")
    except (OSError, ValueError):
        return ""


def train_rows(deploy: Path) -> Optional[tuple]:
    """(batch, sequence length) of the bundled training data, or None."""
    try:
        nntr = json.loads((deploy / "train" / "nntr_config.json").read_text(encoding="utf-8"))
        train = json.loads((deploy / "train" / "train.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    seq = int(train.get("seq_len") or nntr.get("init_seq_len") or 0)
    return int(nntr.get("batch_size") or 1), seq


def npu_section(review: dict, phone: str, deploy: Path, no_train: Optional[str]) -> List[str]:
    """README.md's NPU part: the libraries to bring, the commands, what goes to
    the NPU with these FP32 weights and the switches for a wrong result."""
    skeletons = ", or".join(f" `libggml-htp-{v}.so` for the {chip}"
                            for v, chip in HTP_SKELETONS.items())
    lines = [
        f"## {4 if no_train else 5}. NPU (Snapdragon 8 Elite / 8 Elite Gen 5)",
        "",
        "The same programs use the NPU when they are started with `npu`. They need libraries that"
        " neither nntrainer nor the workbench ship:",
        "",
        "- `libggml-hexagon.so`, the ggml-hexagon bridge that exports `nntr_htp_bridge_*`. It comes"
        " from the ggml-hexagon fork (`nntr-htp-bridge.cpp`) and is built with Qualcomm's Hexagon"
        " SDK.",
        f"- the DSP skeleton for the chip:{skeletons}.",
        "- the libraries `libggml-hexagon.so` itself needs. List them on the PC with"
        " `llvm-readelf -d libggml-hexagon.so | grep NEEDED` (`readelf` works too) and push every"
        " `libggml*.so` in that list into `htp/` as well: a llama.cpp-style build needs"
        " `libggml-base.so` (often `libggml.so` too). The phone has the others (`libc.so`,"
        " `libcdsprpc.so`, ...), and `lib/` has `libc++_shared.so`. A missing one does not stop"
        " the run: everything quietly runs on the CPU.",
        "",
        "The commands below use v79; use v81 on an 8 Elite Gen 5.",
        "",
        "```",
        f"adb push libggml-hexagon.so libggml-htp-v79.so {phone}/htp/",
        f"adb push libggml-base.so {phone}/htp/          # only if the NEEDED list has it",
        f"adb shell \"sh {phone}/run_on_phone.sh npu\"     # the built-in prompt (about 130"
        " tokens)",
        f"adb shell \"sh {phone}/run_on_phone.sh cpu\"     # the same prompt on the CPU",
        *([] if no_train else [f"adb shell \"sh {phone}/train_on_phone.sh npu\"",
                               f"adb shell \"sh {phone}/train_on_phone.sh cpu\""]),
        "```",
        "",
        "What the scripts tell you:",
        "",
        "- `NPU: used` when the output has the bridge's lines"
        f" (`{NPU_LOG_LINES[0]}`, `{NPU_LOG_LINES[1]}`), else `NPU: NOT used`.",
        "- nntrainer's messages about work that went back to the CPU (a library that did not"
        " load, a product the NPU declined, an FP16 overflow). They are in the phone's log, not"
        " in the output: the scripts save that log next to the output and show the first"
        " five lines.",
        f"- With a prompt shorter than {NPU_MIN_ROWS} tokens: that the prompt ran on the CPU.",
        "",
        "What goes to the NPU with these FP32 weights:",
        "",
        f"- Run: the prompt's attention and MLP matrix products (q, k, v, o, gate, up, down),"
        f" when the prompt has {NPU_MIN_ROWS} tokens or more (the products need"
        f" {NPU_MIN_ROWS} rows; up to {NPU_MAX_ROWS}). Generating one token at a time stays"
        " on the CPU, and so does lm_head, so the NPU speeds up the prompt, not generation.",
        *([] if no_train else [
            "- Train: the same products for every batch, plus the attention itself and (with the"
            " full-sequence loss) the tied lm_head, forward and backward. LoRA's own small"
            " products, the norms, the loss and Adam stay on the CPU."]),
        "",
    ]
    rows = None if no_train else train_rows(deploy)
    if rows:
        batch, seq = rows
        fits = NPU_MIN_ROWS <= batch * seq <= NPU_MAX_ROWS
        lines += [f"Training here: batch {batch} x sequence {seq} = {batch * seq} rows per"
                  " product, " + ("which the NPU takes." if fits else
                                  f"outside the NPU's {NPU_MIN_ROWS} to {NPU_MAX_ROWS} rows: the"
                                  " products run on the CPU. Change the batch or the sequence"
                                  " length on the PC and train once there."), ""]
    if not no_train:
        lines += [
            "Check the NPU against the CPU: train with `npu` and with `cpu` and compare the"
            " per-step losses in the two `output.log` files. They agree to about 0.05% (the NPU"
            " computes in FP16).",
            "",
            "If the NPU's losses are wrong or NaN: these weights are FP32, so their products go"
            " through the bridge's general FP32 product. Unlike upstream's 4-bit path it has no"
            " check that the results fit FP16, and some Qwen3 MLP outputs do not. Switch the NPU"
            " parts off one at a time (the switch goes into `out/<time>/phone.txt`):",
            "",
            "```",
            f"adb shell \"NNTR_HEXAGON_SGEMM_MIN_DIM=100000 sh {phone}/train_on_phone.sh npu\""
            "   # the big FP32 products",
            f"adb shell \"NNTR_HEXAGON_NT=0 sh {phone}/train_on_phone.sh npu\""
            "   # the tied lm_head",
            f"adb shell \"NNTR_HEXAGON_FLASH_ATTN=0 NNTR_HEXAGON_ATTN_BWD=0 sh {phone}/"
            "train_on_phone.sh npu\"   # the attention",
            "```",
            "",
        ]
    lines += [
        "The 4-bit (Q4_0) frozen-weight path" + ("" if no_train else ", which has that check,")
        + " needs a checkpoint made with upstream's `nntr_quantize --isa ARM`; the workbench"
        " does not make it yet.",
        "",
    ]
    kind = model_type(deploy)
    if kind != "qwen3":
        lines += [
            f"Not tested upstream: upstream ran the NPU with Qwen3 only. Of {review.get('model')}"
            f"{f' ({kind})' if kind else ''}, the layers it shares with Qwen3 (the MLP, and in"
            " training lm_head) go to the NPU, and its own layers (for example LFM2's"
            " convolutions) stay on the CPU. Compare with `cpu` before you trust an NPU result.",
            "",
        ]
    return lines


# ------------------------------------------------------- phone run back
# pylint: disable-next=too-many-locals
def import_phone_run(review_path: Path, folder: Path, log: Log = print) -> dict:
    """A training run pulled from the phone (out/<time>/: lora_adapter.bin,
    output.log, phone.txt) into generated/<slug>/train/runs/<time>-phone/ with
    its lora_adapter.json, so Run with an adapter can load it."""
    review = load_review(review_path)
    folder = Path(folder)
    adapter, out_log = folder / "lora_adapter.bin", folder / "output.log"
    if not adapter.is_file() or not out_log.is_file():
        raise AndroidError(f"{folder} has no lora_adapter.bin and output.log (pull the whole"
                           " out/<time> folder)")
    text = out_log.read_text(encoding="utf-8", errors="replace")
    parsed = tm.parse_train(text)
    size = adapter.stat().st_size
    mismatch = tm.check_adapter(parsed.get("layout"), size)
    if mismatch:
        raise AndroidError(mismatch)
    out_dir = Path(review["out_dir"])
    slug = review.get("slug") or out_dir.name
    bundle_rec = json.loads((deploy_dir(review) / "bundle.json").read_text(encoding="utf-8")) \
        if (deploy_dir(review) / "bundle.json").is_file() else {}
    nntr = json.loads((out_dir / "train" / "data" / "nntr_config.json").read_text(
        encoding="utf-8"))
    run_id = folder.name.replace("phone-run-", "") + "-phone"
    dest = out_dir / "train" / "runs" / run_id
    if dest.exists():
        raise AndroidError(f"{dest} exists already")
    dest.mkdir(parents=True)
    for src in folder.iterdir():
        if src.is_file():
            shutil.copyfile(src, dest / src.name)
    sidecar = {
        "format": "nntrainer LoRA adapter: raw FP32 loraA / loraB per fully_connected,"
                  " in graph order (Transformer::save_weight_lora)",
        "model": review.get("model"), "slug": slug,
        "class": (review.get("classes") or {}).get("causallm"),
        "files_hash": review.get("files_hash"),
        "rank": int(nntr.get("lora_rank") or 0), "alpha": int(nntr.get("lora_alpha") or 0),
        "targets": nntr.get("lora_target") or [],
        "base_weights": Path(bundle_rec.get("weights") or nntr.get("model_file_name", "")).name,
        "tensors": parsed.get("layout") or [], "bytes": size,
        "sha256": hashlib.sha256((dest / "lora_adapter.bin").read_bytes()).hexdigest(),
        "trained_at": _now(), "trained_on": "android " + (folder / "phone.txt").read_text(
            encoding="utf-8", errors="replace").replace("\n", " ").strip()
        if (folder / "phone.txt").is_file() else "android",
        "complete": bool(parsed.get("done")) and not (parsed.get("done") or {}).get("error"),
    }
    (dest / "lora_adapter.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    steps = [s["loss"] for s in parsed["steps"]]
    log(f"Imported the phone's training run into {dest}: {len(steps)} steps"
        + (f", loss {steps[0]:.4f} -> {steps[-1]:.4f}" if steps else "")
        + ". Run with an adapter can use " + str(dest / "lora_adapter.bin"))
    return {"ok": True, "run": str(dest), "adapter": str(dest / "lora_adapter.bin"),
            "steps": len(steps), "complete": sidecar["complete"]}


__all__ = [
    "ABI", "AndroidError", "AndroidExecutor", "DEPLOY_NAME", "DEVICE", "LONG_PROMPT",
    "PHONE_PROMPT_TOKENS", "PHONE_ROOT", "build_command", "built_options", "bundle",
    "collect_libraries", "deploy_dir", "engine_build_command", "executor", "import_phone_run",
    "model_type", "npu_section", "parse_collect", "parse_mode_file", "phone_dir",
    "phone_run_config", "readme", "rebuild_reason", "run_script", "setup", "train_blocker",
    "train_rows", "train_script",
]
