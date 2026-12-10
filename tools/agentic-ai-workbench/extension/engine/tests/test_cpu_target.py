# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.

##
# @file test_cpu_target.py
# @brief Tests for the CPU check (knowledge/cpu_target.py) and its preflight line.
# @author prachi-t17 <prachi.t@samsung.com>

# Tests import the engine from the folder that run_all.py puts on sys.path at run
# time, which pylint cannot follow when it checks this file on its own.
# pylint: disable=protected-access,import-error,wrong-import-position

"""
What CPU the Docker builds run on and which nntrainer build that needs:
real /proc/cpuinfo samples (an AVX2 Core i7, a Celeron without AVX, an Ivy
Bridge with AVX but no AVX2, Snapdragon X, an M1-like CPU without i8mm, a
Raspberry Pi-class Cortex-A72 without dotprod), the meson option, the SIGILL
message, the CPU line of the system check, and Set Up Docker Build building
for the CPU. Docker is faked. Standard library only.
"""
import contextlib
import json
import os
import shlex
import sys
import tempfile
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.dirname(_HERE), _HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import test_hosts as th  # noqa: E402  # the fake Docker daemon for setup
import test_preflight as tp  # noqa: E402  # its fake Docker and run helper
from knowledge import cpu_target as ct  # noqa: E402
from knowledge import docker_host as dh  # noqa: E402
from knowledge import preflight as pf  # noqa: E402
from knowledge import run_model as rm  # noqa: E402
from knowledge import verify  # noqa: E402

CORE_I7 = tp.CPUINFO_AVX2
CELERON = (
    "x86_64\nprocessor\t: 0\nvendor_id\t: GenuineIntel\n"
    "model name\t: Intel(R) Celeron(R) N4020 CPU @ 1.10GHz\n"
    "flags\t\t: fpu vme sse sse2 ssse3 cx16 sse4_1 sse4_2 movbe popcnt aes rdrand\n"
    "processor\t: 1\nmodel name\t: Intel(R) Celeron(R) N4020 CPU @ 1.10GHz\n"
    "flags\t\t: fpu vme sse sse2 ssse3 cx16 sse4_1 sse4_2 movbe popcnt aes rdrand avx2 fma\n"
)
IVY_BRIDGE = (
    "x86_64\nmodel name\t: Intel(R) Core(TM) i5-3317U CPU @ 1.70GHz\n"
    "flags\t\t: fpu sse sse2 ssse3 sse4_1 sse4_2 popcnt aes avx f16c\n"
)
SNAPDRAGON_X = (
    "aarch64\nprocessor\t: 0\nBogoMIPS\t: 38.40\n"
    "Features\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm"
    " jscvt fcma lrcpc dcpop sha3 asimddp sha512 asimdfhm dit uscat ilrcpc flagm sb i8mm bf16\n"
    "CPU implementer\t: 0x51\nCPU architecture: 8\nCPU variant\t: 0x0\nCPU part\t: 0x001\n"
)
M1_LIKE = (
    "aarch64\nprocessor\t: 0\n"
    "Features\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm"
    " jscvt fcma lrcpc dcpop sha3 asimddp sha512 asimdfhm dit uscat ilrcpc flagm sb\n"
    "CPU implementer\t: 0x61\nCPU part\t: 0x022\n"
)
CORTEX_A72 = (
    "aarch64\nprocessor\t: 0\nFeatures\t: fp asimd evtstrm crc32 cpuid\n"
    "CPU implementer\t: 0x41\nCPU part\t: 0xd08\n"
)


def _checkout(x86_option: bool) -> Path:
    root = tp._checkout()
    text = "option('enable-blas', type: 'boolean', value: true)\n"
    if x86_option:
        text += "option('x86-simd', type: 'combo', choices: ['avx2', 'none'], value: 'avx2')\n"
    (root / "meson_options.txt").write_text(text, encoding="utf-8")
    return root


def test_parse_x86():
    """AVX2 CPUs get the default build; any of AVX2/FMA/F16C missing means generic.
    Only the first CPU's lines count (the Celeron's second CPU lists avx2 but
    the first does not)."""
    info = ct.parse_cpuinfo(CORE_I7)
    assert info["arch"] == "x86_64" and info["target"] == "x86-avx2" and not info["missing"]
    assert info["model"].startswith("Intel(R) Core(TM) i7-4770")
    info = ct.parse_cpuinfo(CELERON)
    assert info["target"] == "x86-generic" and info["missing"] == ["avx2", "fma", "f16c"]
    assert "Celeron(R) N4020" in ct.describe(info) and "no AVX2, FMA, F16C" in ct.describe(info)
    info = ct.parse_cpuinfo(IVY_BRIDGE)
    assert info["target"] == "x86-generic" and info["missing"] == ["avx2", "fma"]


def test_parse_arm():
    """64-bit ARM needs NEON and dotprod; i8mm is reported, not required."""
    info = ct.parse_cpuinfo(SNAPDRAGON_X)
    assert info["arch"] == "aarch64" and info["target"] == "arm64" and info["i8mm"]
    assert info["model"] == "Qualcomm ARM CPU (part 0x001)"
    info = ct.parse_cpuinfo(M1_LIKE)
    assert info["target"] == "arm64" and not info["i8mm"] and info["model"].startswith("Apple")
    info = ct.parse_cpuinfo(CORTEX_A72)
    assert info["target"] == "unsupported" and info["missing"] == ["asimddp"]


def test_parse_without_machine_line():
    """Without the `uname -m` line the type comes from the flags or features."""
    assert ct.parse_cpuinfo(CORE_I7.split("\n", 1)[1])["target"] == "x86-avx2"
    assert ct.parse_cpuinfo(SNAPDRAGON_X.split("\n", 1)[1])["target"] == "arm64"
    assert ct.parse_cpuinfo("riscv64\nprocessor\t: 0\nisa\t: rv64imafdc\n")["target"] == \
        "unsupported"
    assert ct.parse_cpuinfo(CELERON, machine="x86_64")["target"] == "x86-generic"
    assert ct.parse_cpuinfo("")["target"] == "unsupported"


def test_meson_options():
    """-Dx86-simd only for checkouts that have the option; nothing for ARM yet."""
    with_option, without = _checkout(True), _checkout(False)
    assert ct.has_x86_option(with_option) and not ct.has_x86_option(without)
    assert ct.meson_options("x86-generic", with_option) == ["-Dx86-simd=none"]
    assert ct.meson_options("x86-avx2", with_option) == ["-Dx86-simd=avx2"]
    assert not ct.meson_options("x86-generic", without)
    assert ct.meson_options("arm64", with_option) == ct.meson_options("arm64", without)
    assert ct.meson_options("arm64", with_option) == ["-Dwerror=false", "-Denable-fp16=true"]
    assert not ct.has_x86_option(Path(tempfile.mkdtemp()))


def test_read_cpuinfo_where():
    """The running build container first, else the build image; nothing (and no
    download) before the image exists."""
    root = tp._checkout()
    docker = tp.fake_docker(cpuinfo=CELERON)
    assert dh.detect_cpu(root, docker)["target"] == "x86-generic"
    assert any(c[0] == "exec" and c[-1] == ct.CPUINFO_SCRIPT for c in docker.calls)
    docker = tp.fake_docker(container=False, cpuinfo=SNAPDRAGON_X)
    assert dh.detect_cpu(root, docker)["target"] == "arm64"
    run = [c for c in docker.calls if c[0] == "run"][0]
    assert run[2].startswith("nntr-workbench-build:")
    docker = tp.fake_docker(container=False, image=False)
    assert dh.detect_cpu(root, docker) is None and not any(c[0] == "run" for c in docker.calls)
    assert dh.detect_cpu(root, tp.fake_docker(cpuinfo="")) is None


def test_illegal_instruction():
    """SIGILL through docker/sh (132), from Python (-4) or in the text; not other crashes."""
    assert ct.illegal_instruction("", 132) and ct.illegal_instruction("", -4)
    assert ct.illegal_instruction("bash: line 1:  12 Illegal instruction (core dumped)", 1)
    assert not ct.illegal_instruction("Segmentation fault", 139)
    assert not ct.illegal_instruction("Killed", 137) and not ct.illegal_instruction("", 0)
    assert verify.illegal_instruction is ct.illegal_instruction
    assert "Set Up Docker Build" in verify.ILLEGAL_INSTRUCTION_WHY


def _cpu_check(cpuinfo, root=None, **kw):
    res = tp._run(root=root, docker=tp.fake_docker(cpuinfo=cpuinfo, **kw))
    return res, tp._by_id(res)["cpu"]


def test_preflight_cpu_line():
    """Pass for AVX2; generic x86 passes only on a checkout with x86-simd and
    otherwise stops every Docker step; an ARM CPU without i8mm warns; no
    dotprod fails; an unreadable CPU is skipped."""
    res, cpu = _cpu_check(CORE_I7)
    assert res["ok"] and cpu["status"] == "pass" and "AVX2, FMA and F16C" in cpu["detail"]
    res, cpu = _cpu_check(CELERON, root=_checkout(False))
    assert cpu["status"] == "fail" and res["blocking"] == ["cpu"]
    assert "no AVX2, FMA, F16C" in cpu["detail"] and "-Dx86-simd=none" in cpu["fix"]
    # The fix names the workbench's patch that adds the option, and the patch is there.
    assert f"git apply {pf.PATCH}" in cpu["fix"]
    patch = Path(__file__).resolve().parents[5] / pf.PATCH  # the checkout root
    assert "+option('x86-simd'" in patch.read_text(encoding="utf-8")
    assert "Stopped before" not in res["summary"] and "CPU:" in res["summary"]
    res, cpu = _cpu_check(CELERON, root=_checkout(True))
    assert res["ok"] and cpu["status"] == "pass" and "-Dx86-simd=none" in cpu["detail"]
    res, cpu = _cpu_check(M1_LIKE, arch="aarch64")
    assert cpu["status"] == "warn" and "i8mm" in cpu["detail"] and not res["blocking"]
    res, cpu = _cpu_check(SNAPDRAGON_X, arch="aarch64")
    assert cpu["status"] == "pass" and "i8mm" in cpu["detail"]
    res, cpu = _cpu_check(CORTEX_A72, arch="aarch64")
    assert cpu["status"] == "fail" and "has no dotprod" in cpu["detail"]
    res, cpu = _cpu_check("")
    assert cpu["status"] == "skip" and res["ok"]
    by_id = tp._by_id(tp._run(docker=tp.fake_docker(running=False)))
    assert by_id["cpu"]["status"] == "skip"


class _CpuDocker(th._FakeDocker):
    """The fake daemon of test_hosts plus a CPU, the builds' CPU records and
    whether the profiling build exists."""

    def __init__(self, cpuinfo, markers=None, prof=False, tokenizer=False, **kw):
        super().__init__(**kw)
        self.cpuinfo, self.markers, self.prof = cpuinfo, dict(markers or {}), prof
        self.tokenizer = tokenizer

    # pylint: disable-next=too-many-return-statements
    def handle(self, args, data=None):
        script = args[-1] if args and args[0] == "exec" and "-i" not in args else ""
        if script.startswith(f"test -f {dh.TOKENIZER_DIR}/"):
            self.calls.append(list(args))
            return (0, "") if self.tokenizer else (1, "")
        if dh.TOKENIZER_SCRIPT.name in script:
            self.calls.append(list(args))
            if any(bad in script for bad in self.fail):
                return 101, "error: failed to download from `https://index.crates.io`\n"
            self.tokenizer = True
            return 0, "Compiling tokenizers v0.22.1\n"
        if script == ct.CPUINFO_SCRIPT:
            self.calls.append(list(args))
            return 0, self.cpuinfo
        if dh.CPU_MARKER in script and script.startswith(("cat ", "echo ")):
            self.calls.append(list(args))
            words = shlex.split(script)
            if words[0] == "cat":
                return 0, self.markers.get(words[1].rsplit("/", 1)[0], "") + "\n"
            self.markers[words[-1].rsplit("/", 1)[0]] = words[1]
            return 0, ""
        if script.startswith("test -f /work/src/build-wb-prof/"):
            self.calls.append(list(args))
            return (0, "") if self.prof else (1, "")
        return super().handle(args, data)

    def scripts(self, start):
        """The exec'd scripts that start with `start`."""
        return [c[-1] for c in self.calls if c[0] == "exec" and c[-1].startswith(start)]


def _setup_checkout(x86_option: bool) -> Path:
    root = th._checkout()
    text = "option('x86-simd', type: 'combo', choices: ['avx2', 'none'], value: 'avx2')\n"
    (root / "meson_options.txt").write_text(text if x86_option else "\n", encoding="utf-8")
    return root


def test_setup_builds_for_the_cpu():
    """Set Up Docker Build configures for the CPU Docker runs on and records it
    in the build; a build (and the profiling build) made for another CPU is
    reconfigured; an unrecorded build counts as the AVX2 one; a checkout
    without x86-simd keeps its one x86 build."""
    root, lines = _setup_checkout(True), []
    with th._docker(_CpuDocker(CELERON)) as fake:
        status = dh.setup(root, lines.append)
        assert status["ok"] and status["cpu_target"] == "x86-generic"
        setup = fake.scripts("meson setup")
        assert len(setup) == 1 and "-Dx86-simd=none" in setup[0]
        assert fake.markers == {"/work/src/build-wb": "x86-generic -Dx86-simd=none"}
        assert dh.setup(root, lines.append)["ok"] and not fake.scripts("meson configure")
    old = {"/work/src/build-wb-prof": "x86-avx2"}
    with th._docker(_CpuDocker(CELERON, markers=old, prof=True, configured=True)) as fake:
        assert dh.setup(root, lines.append)["ok"] and not fake.scripts("meson setup")
        configure = fake.scripts("meson configure")
        assert [c.split()[-1] for c in configure] == ["/work/src/build-wb",
                                                      "/work/src/build-wb-prof"]
        assert all("-Dx86-simd=none" in c for c in configure)
        assert set(fake.markers.values()) == {"x86-generic -Dx86-simd=none"}
        assert any(line.startswith("Reconfiguring build-wb-prof for this CPU") for line in lines)
    with th._docker(_CpuDocker(CORE_I7, configured=True)) as fake:
        assert dh.setup(root, lines.append)["cpu_target"] == "x86-avx2"
        assert not fake.scripts("meson configure")
        assert fake.markers == {"/work/src/build-wb": "x86-avx2 -Dx86-simd=avx2"}
    with th._docker(_CpuDocker(CELERON)) as fake:
        assert dh.setup(_setup_checkout(False), lines.append)["ok"]
        assert "x86-simd" not in fake.scripts("meson setup")[0]
    with th._docker(_CpuDocker("", fail=("meson configure",), configured=True)) as fake:
        status = dh.setup(root, lines.append)
        assert status["ok"] and status["cpu_target"] is None and not fake.markers
    with th._docker(_CpuDocker(CELERON, fail=("meson configure",), configured=True)):
        assert dh.setup(root, lines.append)["status"] == "setup_failed"


def test_the_build_host_names_a_non_default_cpu_build():
    """The executor's description (in the logs, the run report and the runner
    bundle's key) names a build for another CPU than the default AVX2 one."""
    root = th._checkout()
    with th._docker(th._FakeDocker(image=True)):
        ex = verify.DockerExecutor(root)
        assert ex.describe() == "Docker (Ubuntu 24.04, gcc-13)"
        marker = ex.host.build_dir / dh.CPU_MARKER
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("x86-avx2\n", encoding="utf-8")
        assert ex.describe() == "Docker (Ubuntu 24.04, gcc-13)"
        marker.write_text("x86-generic\n", encoding="utf-8")
        assert ex.describe() == "Docker (Ubuntu 24.04, gcc-13, built for x86-64 without AVX2)"
        assert ex.host.built_for() == "x86-generic"
        assert ct.target_label("arm64") == "ARM64" and ct.target_label("x") == "x"


def test_setup_on_arm_builds_the_tokenizer():
    """On 64-bit ARM, Set Up Docker Build builds the tokenizer library from the
    in-tree crate once (cargo's downloads and jobs in the volume) and links
    it; a failed build stops before meson."""
    root, lines = _setup_checkout(True), []
    with th._docker(_CpuDocker(SNAPDRAGON_X)) as fake:
        status = dh.setup(root, lines.append)
        assert status["ok"] and status["cpu_target"] == "arm64"
        build = [c for c in fake.calls if c[0] == "exec" and dh.TOKENIZER_SCRIPT.name in c[-1]]
        assert len(build) == 1 and f"--out-dir={dh.TOKENIZER_DIR}" in build[0][-1]
        assert f"CARGO_HOME={dh.CARGO_HOME}" in build[0]
        assert any(a.startswith("CARGO_BUILD_JOBS=") for a in build[0])
        setup = fake.scripts("meson setup")
        assert f"-Dcausallm-tokenizer-lib={dh.TOKENIZER_LIB}" in setup[0]
        assert "x86-simd" not in setup[0] and "-Dwerror=false" in setup[0]
        # The FP16 option comes after the workbench's -Denable-fp16=false, so it wins.
        assert setup[0].index("-Denable-fp16=true") > setup[0].index("-Denable-fp16=false")
        assert any("tokenizer library for 64-bit ARM" in line for line in lines)
        assert dh.setup(root, lines.append)["ok"]
        assert len([c for c in fake.calls if dh.TOKENIZER_SCRIPT.name in c[-1]]) == 1
    with th._docker(_CpuDocker(SNAPDRAGON_X, fail=(dh.TOKENIZER_SCRIPT.name,))) as fake:
        status = dh.setup(_setup_checkout(True), lines.append)
        assert status["status"] == "setup_failed"
        assert "tokenizer library did not build" in status["log"] and "crates.io" in status["log"]
        assert not fake.scripts("meson setup")


def test_a_build_with_older_options_is_reconfigured():
    """The build's record holds the options too, so a build made with other
    ones (an older workbench) is reconfigured once, then left alone."""
    root, lines = _setup_checkout(True), []
    old = {"/work/src/build-wb": "arm64"}
    with th._docker(_CpuDocker(SNAPDRAGON_X, markers=old, tokenizer=True, configured=True)) as fake:
        assert dh.setup(root, lines.append)["ok"]
        configure = fake.scripts("meson configure")
        assert len(configure) == 1 and "-Denable-fp16=true" in configure[0]
        want = dh.cpu_record("arm64", dh.build_cpu(dh.DockerHost(root))[1])
        assert fake.markers["/work/src/build-wb"] == want
        assert dh.setup(root, lines.append)["ok"] and len(fake.scripts("meson configure")) == 1
    host = dh.DockerHost(root)
    host.build_dir.mkdir(parents=True, exist_ok=True)
    (host.build_dir / dh.CPU_MARKER).write_text(want + "\n", encoding="utf-8")
    assert host.built_for() == "arm64"


@contextlib.contextmanager
def _platform(value):
    old = os.environ.get(dh.PLATFORM_ENV)
    os.environ[dh.PLATFORM_ENV] = value
    try:
        yield
    finally:
        if old is None:
            del os.environ[dh.PLATFORM_ENV]
        else:
            os.environ[dh.PLATFORM_ENV] = old


def test_a_build_for_another_platform_has_its_own_names():
    """WORKBENCH_DOCKER_PLATFORM (an emulated build, e.g. 64-bit ARM on an x86
    PC) gets its own image, container and volume and passes --platform to
    every docker build / run, so it never touches the PC's own build."""
    root = th._checkout()
    plain, tag = dh.DockerHost(root), dh.image_tag()
    assert not dh.platform() and not dh.platform_args() and not dh.platform_suffix()
    with _platform("linux/arm64"):
        host = dh.DockerHost(root)
        assert host.name == plain.name + "-arm64" and host.volume == plain.volume + "-arm64"
        assert dh.image_tag() == tag + "-arm64"
        assert dh.platform_args() == ["--platform", "linux/arm64"]
        # The host-side copies (build mirror, checkout record, self-test) stay apart too.
        assert host.mirror_rel != plain.mirror_rel and host.mirror_rel.name.endswith("-arm64")
        assert host.manifest_file.name == "src_manifest-arm64.json" != plain.manifest_file.name
        assert dh.selftest_rel().name == "selftest-arm64"
        with th._docker(_CpuDocker(SNAPDRAGON_X)) as fake:
            assert host.ensure_container()[0]
            build = [c for c in fake.calls if c[0] == "build"][0]
            run = [c for c in fake.calls if c[0] == "run"][0]
            assert build[2:4] == ["--platform", "linux/arm64"] and tag + "-arm64" in build
            assert run[2:4] == ["--platform", "linux/arm64"] and host.volume in " ".join(run)
            ex = verify.DockerExecutor(root)
            args = rm.run_args(ex, "img", "/work/models/m", "", None, None)
            assert args[2:4] == ["--platform", "linux/arm64"]
    assert dh.image_tag() == tag


def test_deploy_names_follow_the_build():
    """The runner bundle of a 64-bit ARM build is linux-aarch64[-kind][-prof];
    x86 keeps linux-x86_64; the kind is read from either."""
    root = th._checkout()
    with th._docker(th._FakeDocker(image=True)):
        ex = verify.DockerExecutor(root)
        review = {"out_dir": str(root / "out")}
        assert rm.deploy_dir(review, ex).name == "linux-x86_64" == rm.DEPLOY_BASE
        marker = ex.host.build_dir / dh.CPU_MARKER
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("arm64\n", encoding="utf-8")
        assert ex.host.machine() == "aarch64" and ex.describe().endswith("built for ARM64)")
        assert rm.deploy_dir(review, ex, "train").name == "linux-aarch64-train"
        assert "(linux-aarch64)" in rm.RUNTIME_DOCKERFILE.format(
            model="m", exe="run_m", base="ubuntu", platform=rm.deploy_base(ex), packages="")
    for name, kind in (("linux-aarch64", "run"), ("linux-aarch64-train-prof", "train"),
                       ("linux-x86_64-lora", "lora"), ("linux-x86_64-prof", "run")):
        assert rm.runner_kind(Path(name)) == kind
        assert rm.work_dir_for(Path("deploy") / name).parent.name == kind


def test_clean_up_keeps_each_platforms_build_image():
    """An emulated platform's build image is never the PC's own "old" one
    (and the other way round), and its run images are kept apart."""
    root = th._checkout()
    own = dh.image_tag()
    with _platform("linux/arm64"):
        arm = dh.image_tag()
    tags = [own, "nntr-workbench-build:0badc0de", arm, "nntr-workbench-build:0badc0de-arm64",
            "nntr-workbench-run:qwen3-aaaaaaaaaaaa", "nntr-workbench-run:qwen3-arm64-bbbbbbbbbbbb"]
    data = {"Images": [{"Repository": t.split(":")[0], "Tag": t.split(":")[1], "Size": "1GB",
                        "CreatedAt": f"2026-12-0{i + 1} 10:00:00 +0000 UTC"}
                       for i, t in enumerate(tags)], "Volumes": [], "Containers": []}

    def docker(args, _timeout):
        return (0, json.dumps(data)) if list(args[:2]) == ["system", "df"] else (0, "")
    old = {i["name"] for i in dh.usage(root, docker)["items"] if i["old"]}
    assert old == {"nntr-workbench-build:0badc0de"}
    with _platform("linux/arm64"):
        old = {i["name"] for i in dh.usage(root, docker)["items"] if i["old"]}
    assert old == {"nntr-workbench-build:0badc0de-arm64"}
