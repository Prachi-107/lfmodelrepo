# Agentic AI Workbench: every plan, and how to run on a GPU or a phone

This file holds every plan made for the workbench (`tools/agentic-ai-workbench`), newest first,
with its status. Part 9 is the earlier plan document (`PLAN_DOCKER_ENGINE_AND_LORA.md`, which now
only points here). Its text is unchanged, apart from its heading levels and a note on its
parked GPU section.

**Updated:** 2026-12-13, workbench 0.4.25.

**Scope of every plan:**
- Files are written under `tools/agentic-ai-workbench` and `docs/workbench` only.
- nntrainer itself changes only after an explicit go, as its own commits on a local branch.
  So far there is one: `14f39b5f` on `wb-x86-generic`, the x86 build without AVX2.
- `subprojects/` is never edited.
- File names without a folder (`docker_host.py`, `webview/main.html`, `docs/SETUP.md`, ...) are
  in `tools/agentic-ai-workbench/extension/` (engine modules under `engine/knowledge/` and
  `engine/agents/`).

## Contents

- [Status of every plan](#status-of-every-plan)
- [How to run on a GPU or a phone](#how-to-run-on-a-gpu-or-a-phone)
- [Part 1. GPU and NPU (2026-12-10)](#part-1-gpu-and-npu-2026-12-10)
- [Part 2. C++ generation from the code bank (2026-11-10)](#part-2-c-generation-from-the-code-bank-2026-11-10)
- [Part 3. Docker build, run and profile on this PC (2026-11-19)](#part-3-docker-build-run-and-profile-on-this-pc-2026-11-19)
- [Part 4. Docker set-up for any user (2026-11-22)](#part-4-docker-set-up-for-any-user-2026-11-22)
- [Part 5. Profiling (2026-11-22)](#part-5-profiling-2026-11-22)
- [Part 6. Analysis findings to fix later (2026-11-22)](#part-6-analysis-findings-to-fix-later-2026-11-22)
- [Part 7. PR #4499: a production-ready workbench and its commits (2026-11-24)](#part-7-pr-4499-a-production-ready-workbench-and-its-commits-2026-11-24)
- [Part 8. LFM2 support (2026-11-30)](#part-8-lfm2-support-2026-11-30)
- [Part 9. Docker from the terminal, LoRA fine-tuning, any laptop (2026-11-22 to 2026-12-09)](#part-9-docker-from-the-terminal-lora-fine-tuning-any-laptop-2026-11-22-to-2026-12-09)

---

## Status of every plan

| Part | Plan | Status | Versions |
|---|---|---|---|
| 1 | GPU and NPU | Phases 0 to 2 built. CUDA tested on an RTX 4060 Laptop GPU. The Android bundle is built and unit-tested, but not yet run on a phone; 0.4.25 fixed what a review of the NPU path found (1.6). Phases 3 and 4 need nntrainer changes and a go. | 0.4.24, 0.4.25 |
| 2 | C++ generation from the code bank | Steps 1 to 4 done. | 0.4.0 to 0.4.6 |
| 3 | Docker build, run and profile on this PC | Done. Its phone section became Part 1, phase 2. | 0.4.5, 0.4.6 |
| 4 | Docker set-up for any user (x86) | All 10 steps done. | 0.4.8, 0.4.9 |
| 5 | Profiling | Done: auto-profile and per-layer timing. | 0.4.10, 0.4.11 |
| 6 | Analysis findings | Phase 3 (clean-up) done. Phases 1 and 2 still open. | 0.4.12, 0.4.13 |
| 7 | PR #4499 | Pushed 2026-11-25. The LFM2 commits are local only. | 0.4.14 to 0.4.17 |
| 8 | LFM2 support | Done. | 0.4.16, 0.4.17 |
| 9 | Docker from the terminal, LoRA, any laptop | LoRA done (0.4.18 to 0.4.21). Any laptop done (0.4.22, 0.4.23). Docker installed from the terminal (Part A) is parked. | 0.4.18 to 0.4.23 |

---

## How to run on a GPU or a phone

The model's C++ is the same for every device. The device is chosen by:
- the build options;
- the environment it runs with;
- for a GPU, the GPU that Docker hands to the container.

| Compute | Where it runs | Status |
|---|---|---|
| CPU | this PC, in Docker | tested (every earlier plan) |
| NVIDIA GPU (CUDA) | this PC, in Docker (`--gpus all`) | Verify and Run tested on an RTX 4060 Laptop GPU |
| GPU (OpenCL: Intel Xe / Arc) | a Linux PC, in Docker (`--device /dev/dri`) | set up only: needs 4-bit weights, which the workbench does not make yet |
| Android phone CPU | the phone, through adb | bundle built in Docker; you run it |
| Snapdragon NPU (Hexagon) | the phone, through adb | the same bundle, started with `npu`; needs the ggml-hexagon libraries (built with Qualcomm's Hexagon SDK) |

### NVIDIA GPU (CUDA) on a PC

**Needs:**
- an x86-64 CPU with AVX2;
- an NVIDIA GPU with a current driver;
- Docker that can hand the GPU to containers: Docker Desktop with the WSL 2 backend on Windows,
  or the NVIDIA Container Toolkit on Linux;
- about 4 GB of free disk for the first GPU run: the CUDA build image is 2.8 GB (1.8 GB more than
  the CPU image) and the GPU run image is 1.9 GB.

**In VS Code:**
1. Run **AI Compiler Workbench: Check Docker Setup**. Its **GPU** row names the GPU, for example
   `NVIDIA GeForce RTX 4060 Laptop GPU: Verify and Run can use it`.
2. Review tab, **Verify on GPU**. The first time, this:
   - builds the CUDA image;
   - builds nntrainer for CUDA in `/work/src/build-wb-cuda`, which took 5 minutes at 4 jobs here.

   The CPU's Verify result is kept apart.
3. Review tab, **Build, Run & Profile**: set **Compute: NVIDIA GPU (CUDA)**, then **Run**.

**From a terminal**, in `tools/agentic-ai-workbench/extension/engine`, with the workbench's
Python:

```
python -m agents.codegen_review ../../generated/qwen3/review.json verify --device gpu-cuda
python -m agents.codegen_review ../../generated/qwen3/review.json run --device gpu-cuda --prompt "What is the capital of France?"
```

Setting `WORKBENCH_DEVICE=gpu-cuda` makes the GPU the default for both.

**What to expect from this release (FP32 weights):**
- Verify passes. The GPU's largest logit difference from Hugging Face is 0.0031170249; the CPU's
  is 0.00307738781.
- Run gives a coherent answer.
- On this laptop the GPU is **slower than the CPU**:

  | | prompt tok/s | generation tok/s |
  |---|---|---|
  | CPU | 19.8 | 6.4 |
  | GPU | 13.7 | 2.7 |

  The reason is Docker Desktop on Windows (WDDM under WSL 2). It does not let CUDA share
  managed memory, so nntrainer keeps the FP32 weights in pinned host memory, and every token
  reads them over PCIe. The fast GPU path needs 4-bit weights (QINT4-FP16), which live in GPU
  memory. The workbench does not make them yet: upstream's `nntr_quantize --fc_dtype QINT4`
  stopped with "This dtype is not supported in save with quantization" on this checkout. On a
  Linux PC, and with 4-bit weights, the numbers will differ.
- **Run with an adapter** uses the CPU, because nntrainer's GPU fully connected layer has no
  LoRA properties yet.

### Android phone: CPU or Snapdragon NPU

**1. Build the bundle on the PC.**

You need:
- an x86-64 PC with Docker running;
- about 6 GB of free disk: the Android build image is about 2.2 GB (NDK r26d and Rust), the
  Android build about 1.5 GB, plus the Rust crates;
- internet, for the NDK, rustup, the crates, upstream's OpenBLAS tarball and `json.hpp`.

```
cd tools/agentic-ai-workbench/extension/engine
python -m agents.android_bundle setup
python -m agents.android_bundle ../../generated/qwen3/review.json
```

`setup` runs once. It builds the image, then runs upstream's
`Applications/CausalLM/build_android.sh` in the container `nntr-wb-build-<key>-android`, capped
at the workbench's build jobs, with:
- `-Denable-hexagon-cdsp=true`: the NPU bridge;
- `-Dopenblas-num-threads=4`: upstream's advice for NPU training (`LORA_TRAINING.md`; the
  script's default is 1). `WORKBENCH_ANDROID_OPENBLAS_THREADS=1` builds with 1 instead, if
  generation on the phone turns out slow (more OpenBLAS threads made generation 12 times slower
  on the PC, Part 3);
- `-Denable-test=false`: the Android build never builds the tests, but with them on it fetches
  googletest and defines `ENABLE_TEST`, which gives `LayerNode` a member that the runners, built
  without it, do not have.

You can skip `setup`: the bundle command runs it when it is needed, and builds again when the
options changed (`build_android.sh` records them in `causallm-build-mode.ini`).

The bundle needs:
- Verify passed on the PC;
- the converted FP32 weights (a PC Run makes them).

It gets the training runner only once training is allowed (Verify, Training readiness and
Verify training passed) and the model has been trained on the PC once. That PC training run
packs the data the phone uses.

The bundle goes to `generated/<slug>/deploy/android-arm64-v8a/`:
- `bin/run_<slug>` and `bin/train_<slug>`;
- `lib/`: the libraries they need, found with the NDK's `llvm-readelf`, including
  `libc++_shared.so`;
- `model/`: the configs and the tokenizer;
- `train/`: the packed data;
- `run_on_phone.sh` and `train_on_phone.sh`;
- `README.md`, with the commands below written out for that model.

`model/nntr_config.json` reads prompts of up to 256 tokens in one pass (`init_seq_len` 256; the
PC's Run keeps 64, and CausalLM cuts a longer prompt to it).

**2. Set up the phone, once.**

On the phone:
1. Settings, About phone: tap *Build number* seven times.
2. Settings, Developer options: turn on *USB debugging*.

Install Android platform-tools (`adb`) on the PC, connect the phone by USB and allow the PC on
the phone. Then check:

```
adb devices                              # the phone is listed as "device"
adb shell getprop ro.product.cpu.abi     # arm64-v8a
adb shell getprop ro.soc.model           # SM8750 = 8 Elite (v79), SM8850 = 8 Elite Gen 5 (v81)
adb shell df -h /data                    # room for the weights (2.4 GB for Qwen3-0.6B in FP32)
```

If more than one phone is connected, add `-s <serial>` after `adb` in every command.

**3. Copy to the phone.**

Run these from the bundle folder (`generated/qwen3/deploy/android-arm64-v8a`); they work in
PowerShell and in a Linux / macOS shell:

```
adb shell mkdir -p /data/local/tmp/nntr-wb/qwen3/htp
adb push bin lib model run_on_phone.sh train train_on_phone.sh /data/local/tmp/nntr-wb/qwen3/
adb push ../../run/model/nntr_qwen3_fp32.bin /data/local/tmp/nntr-wb/qwen3/model/
adb shell chmod 755 /data/local/tmp/nntr-wb/qwen3/bin/run_qwen3 /data/local/tmp/nntr-wb/qwen3/bin/train_qwen3
```

- If the bundle has no training runner, leave `train train_on_phone.sh` out of the second line.
- After a rebuild, push the second line again.
- Push the weights again only when Run has converted them again.

**4. Run.**

```
adb shell "sh /data/local/tmp/nntr-wb/qwen3/run_on_phone.sh cpu 'What is the capital of France?'"
adb shell "sh /data/local/tmp/nntr-wb/qwen3/run_on_phone.sh cpu"
adb pull /data/local/tmp/nntr-wb/qwen3/last_run.log
adb pull /data/local/tmp/nntr-wb/qwen3/last_run.logcat.txt
```

- Without a prompt, the run uses a built-in prompt of 133 Qwen3 tokens, long enough for the NPU
  (64 or more).
- `last_run.logcat.txt` holds nntrainer's messages from the phone's log (logcat, tags
  `nntrainer` and `adsprpc`): nntrainer does not print them to the output.
- The answer is printed between `WORKBENCH_TEXT_BEGIN` and `WORKBENCH_TEXT_END`.
- The `WORKBENCH_RUN` line has the prompt and generation token counts and milliseconds, and the
  peak memory.

**5. Train (LoRA).**

The phone uses the data and settings of your last training run on the PC: rank, alpha,
targets, sequence length and epochs.

```
adb shell "sh /data/local/tmp/nntr-wb/qwen3/train_on_phone.sh cpu"
adb shell ls /data/local/tmp/nntr-wb/qwen3/out
adb pull /data/local/tmp/nntr-wb/qwen3/out/<time> phone-run-<time>
```

`out/<time>/` holds:
- `lora_adapter.bin`;
- `output.log`, with every step's loss;
- `logcat.txt`, nntrainer's messages from the phone's log;
- `phone.txt`, with the mode, the phone and any `NNTR_HEXAGON_*` switch.

To run the adapter on the PC, bring it into the workbench. This checks the adapter against the
log's layout and writes the `lora_adapter.json` that **Run with an adapter** needs:

```
cd tools/agentic-ai-workbench/extension/engine
python -m agents.android_bundle ../../generated/qwen3/review.json import <path to phone-run-<time>>
```

It goes to `generated/qwen3/train/runs/<time>-phone/`.

**6. Use the NPU (Snapdragon 8 Elite / 8 Elite Gen 5).**

The same programs use the NPU when they are started with `npu` instead of `cpu`. They need
libraries that neither nntrainer nor the workbench ships:
- `libggml-hexagon.so`, the ggml-hexagon bridge, which exports `nntr_htp_bridge_*`;
- the DSP skeleton for the chip: `libggml-htp-v79.so` for the 8 Elite, or `libggml-htp-v81.so`
  for the 8 Elite Gen 5;
- the libraries `libggml-hexagon.so` itself needs. List them on the PC with
  `llvm-readelf -d libggml-hexagon.so | grep NEEDED` (`readelf` works too), and push every
  `libggml*.so` in that list into `htp/` as well. A llama.cpp-style build needs
  `libggml-base.so`, often `libggml.so` too. A missing one does not stop the run: everything
  quietly runs on the CPU.

They come from the ggml-hexagon fork (`nntr-htp-bridge.cpp`) and are built with Qualcomm's
Hexagon SDK.

```
adb push libggml-hexagon.so libggml-htp-v79.so /data/local/tmp/nntr-wb/qwen3/htp/
adb push libggml-base.so /data/local/tmp/nntr-wb/qwen3/htp/          # only if the NEEDED list has it
adb shell "sh /data/local/tmp/nntr-wb/qwen3/run_on_phone.sh npu"     # the built-in prompt
adb shell "sh /data/local/tmp/nntr-wb/qwen3/run_on_phone.sh cpu"     # the same prompt on the CPU
adb shell "sh /data/local/tmp/nntr-wb/qwen3/train_on_phone.sh npu"
adb shell "sh /data/local/tmp/nntr-wb/qwen3/train_on_phone.sh cpu"
```

The script sets:
- `NNTR_USE_HEXAGON_CDSP=1`;
- `ADSP_LIBRARY_PATH` to the `htp/` folder plus the phone's own DSP folders;
- `LD_LIBRARY_PATH` to `lib/` and `htp/`.

**What the scripts tell you:**
- `NPU: used` when the output has the bridge's lines (`ggml-hex: HTP0 new session`,
  `nntr-htp-bridge: allocated weight arena`), else `NPU: NOT used`. Without the libraries every
  op silently runs on the CPU and the run still finishes, so read that line.
- nntrainer's messages about work that went back to the CPU: a library that did not load, a
  product the NPU declined, an FP16 overflow. They go to the phone's log, not to the output; the
  scripts save that log and show the first five lines.
- For a prompt under 64 tokens: that the prompt ran on the CPU.

**What goes to the NPU with these FP32 weights:**
- Run: the prompt's attention and MLP matrix products (q, k, v, o, gate, up, down), when the
  prompt has 64 tokens or more (every size of a product at least 64, at most 1024 rows).
  Generating one token at a time stays on the CPU, and so does lm_head. So the NPU speeds up the
  prompt, not generation.
- Train: the same products for every batch, plus the attention itself and, with the
  full-sequence loss, the tied lm_head, forward and backward. LoRA's own small products, the
  norms, the loss and Adam stay on the CPU. The README says whether the training batches
  (batch x sequence length; 1 x 64 for qwen3) are within 64 to 1024 rows.

**Check the NPU against the CPU:** train with `npu` and with `cpu` and compare the per-step
losses in the two `output.log` files. They agree to about 0.05%, because the NPU computes in
FP16.

**If the NPU's losses are wrong or NaN:** these weights are FP32, so their products go through
the bridge's general FP32 product. Unlike upstream's 4-bit path (`fc_frozen`), it has no check
that the results fit FP16, and some Qwen3 MLP outputs do not. Switch the NPU parts off one at a
time; the switch is written into `out/<time>/phone.txt`:

```
adb shell "NNTR_HEXAGON_SGEMM_MIN_DIM=100000 sh /data/local/tmp/nntr-wb/qwen3/train_on_phone.sh npu"   # the big FP32 products
adb shell "NNTR_HEXAGON_NT=0 sh /data/local/tmp/nntr-wb/qwen3/train_on_phone.sh npu"                   # the tied lm_head
adb shell "NNTR_HEXAGON_FLASH_ATTN=0 NNTR_HEXAGON_ATTN_BWD=0 sh /data/local/tmp/nntr-wb/qwen3/train_on_phone.sh npu"   # the attention
```

The 4-bit (Q4_0) frozen-weight path, which has that check, needs a checkpoint made with
`nntr_quantize --isa ARM`; the workbench does not make it yet (open item 5 in 1.5).

**Models other than Qwen3:** upstream ran the NPU with Qwen3 only. For another model (LFM2, for
example) the layers it shares with Qwen3 go to the NPU and its own layers stay on the CPU; the
README says so. Compare with `cpu` before you trust an NPU result.

**Troubleshooting:**
- `library ... not found`: `lib/` was not pushed, or the script was not started with `sh`.
- `Permission denied`: run the `chmod` line again.
- `Killed` with no output: not enough free memory; close apps.
- `NPU: NOT used`: read the saved phone log (`last_run.logcat.txt`, `out/<time>/logcat.txt`, or
  `adb logcat -d -s nntrainer`).
  - `dlopen(libggml-hexagon.so) failed: ... "libggml-base.so" not found`: push that library into
    `htp/`.
  - `adsprpc` errors: the skeleton is not the chip's (v79 / v81) or is not in `htp/`.
- Generation slow (`generation_tokens` / `generation_ms` in `WORKBENCH_RUN`): build with one
  OpenBLAS thread and bundle again, then push `bin` and `lib` again. Keep the variable set
  whenever you bundle; without it the next bundle builds with 4 threads again:

  ```
  export WORKBENCH_ANDROID_OPENBLAS_THREADS=1      # PowerShell: $env:WORKBENCH_ANDROID_OPENBLAS_THREADS=1
  python -m agents.android_bundle setup
  python -m agents.android_bundle ../../generated/qwen3/review.json
  ```
- To start again: `adb shell rm -rf /data/local/tmp/nntr-wb/qwen3`, then copy again.

---

## Part 1. GPU and NPU (2026-12-10)

**Asked (2026-12-10):** Run, Verify, Profile and Train ran only on the CPU in Docker. The user
wanted to run, and later train, on a GPU or an NPU, and to test on their own devices. This PC
has an RTX 4060 Laptop GPU and Intel UHD graphics, and no NPU. The user's go: "make the mandatory
changes" (phases 0 and 1, and the phone essentials of phase 2), test on this PC's GPU, and
write down how to run, including the adb commands.

### 1.1 What nntrainer already has

- **A device per layer.** Every layer has an `engine=` property. `nntrainer/engine.cpp`
  registers the contexts `cpu`, `gpu` (OpenCL), `cuda` and `htp` (Hexagon).
- **CausalLM picks the device at run time.**
  - `causallm_engine()` (`Applications/CausalLM/llm_util.hpp`) gives `gpu` in an OpenCL build
    and `cpu` otherwise. `NNTR_ENGINE=cpu|cuda` overrides it.
  - `withHexagonEngine` moves the big matmuls to `htp` when `NNTR_USE_HEXAGON_CDSP=1`.
- **GPU inference:** `Applications/CausalLM/README_GPU.md`.
  - OpenCL covers Adreno and Intel Xe. CUDA covers desktop NVIDIA cards and Jetson
    (`-Denable-cuda=true`).
  - The fast path needs 4-bit weights with FP16 activations (`QINT4-FP16`).
- **No GPU training.** The GPU layers have no backward pass.
- **NPU training on Snapdragon phones** (`LORA_TRAINING.md`, "Running on the Hexagon NPU"):
  - Build with `-Denable-hexagon-cdsp=true`; run with `NNTR_USE_HEXAGON_CDSP=1`.
  - The frozen base matmuls, lm_head, the large GEMMs and attention run on the DSP. The LoRA
    matmuls, norms, loss and Adam stay on the CPU.
  - It writes the same adapter file. Every op falls back to the CPU silently.
- **Laptop NPUs** (Snapdragon X on Windows, Intel Core Ultra, AMD XDNA) have no nntrainer
  backend.

### 1.2 Does the training code change per device?

No. The model graph and `train_<slug>.cpp` are the same C++ everywhere, and so is the adapter
file. What differs per device:
- the build options;
- the run-time environment;
- the libraries shipped with the runner;
- the precision;
- which layers have a kernel for the device.

| Device | Inference | Training |
|---|---|---|
| CPU | works | works |
| Snapdragon NPU | works | works (NPU and CPU together) |
| GPU | works | needs nntrainer GPU backward kernels (phase 3) |

Layers Claude writes for a model, such as LFM2's convolution, run on the CPU until a GPU
version exists (phase 4).

### 1.3 Phases and status

**Phase 0: device choice (workbench only). Done, except the codegen rule.**
- `knowledge/device_target.py`: the devices `cpu`, `gpu-cuda`, `gpu-opencl`, `android-cpu` and
  `npu-hexagon`, with:
  - aliases;
  - build options;
  - run-time environment;
  - `docker run` arguments;
  - driver libraries that are never bundled;
  - why a device cannot run.
- `docker_host.py`:
  - each device has its own build image (the CPU image plus the device's libraries), its own
    container and its own build folders (`build-wb-cuda`, `build-wb-prof-cuda`);
  - the volume is shared, so the copy of the checkout and the staged weights are too;
  - the GPU kernel cache is the volume `<volume>-kernels`;
  - Docker usage and Clean Up cover every device.
- `verify.py` and `run_model.py`:
  - `--device` reaches every step;
  - the GPU's Verify result is stored apart (`review["verify_devices"]`), and the CPU's stays
    the gate;
  - run records store the compute device;
  - bundle and image names carry the device (`linux-x86_64-cuda[-lora|-train][-prof]`,
    `qwen3-cuda-<hash>`).
- `preflight.py`: the **GPU** check runs `nvidia-smi -L` in a throw-away container of the build
  image. A failure blocks Verify and Run only when the GPU is chosen.
- UI and CLI:
  - **Compute** select in Build, Run & Profile;
  - **Verify on GPU** button;
  - `codegen_review --device`;
  - `WORKBENCH_DEVICE`.
- **Open:** the codegen rule that every generated layer gets `engine=causallm_engine()` and
  that custom layers register on every context. `generated/qwen3` already does this.
  `generated/lfm2` registers its layers on the CPU only, so LFM2 is not checked on the GPU.

**Phase 1: GPU inference. Done for CUDA; OpenCL set up only.**
- `engine/docker/Dockerfile.cuda` adds the CUDA 12.8 runtime pieces nntrainer links (cudart,
  NVRTC, cuBLAS, the driver stub; no nvcc) to the CPU image. NVRTC compiles the kernels at run
  time and caches them in `/kernel-cache`.
- Run environment: `NNTR_ENGINE=cuda` and `NNTR_CUDA_DEV_ACT=0`, so that layers without a CUDA
  kernel can read the activations on the host.
- The run image keeps `libnvrtc-builtins` and leaves out the host's driver (`libcuda`,
  `libnvidia-*`, `libdxcore`).
- OpenCL:
  - the device, its build options (`-Denable-opencl=true -Denable-fp16=true`) and its run
    image (the ICD loader and Intel's driver) are set up;
  - it is marked not runnable, because nntrainer's OpenCL ops need QINT4-FP16 weights.
  - NVIDIA cards are CUDA only: nntrainer's OpenCL picks Intel first and needs `cl_khr_fp16`.

**Phase 2: phone (CPU and NPU). Built, not run here.**
- `engine/docker/Dockerfile.android`:
  - NDK r26d, the version upstream's Android CI uses, checked against its sha256, with the
    parts a 64-bit ARM build never uses removed;
  - Rust 1.91 with `aarch64-linux-android`, with rustup-init checked against its published
    sha256.
- `knowledge/android_host.py`:
  - upstream's `build_android.sh` with `-Denable-hexagon-cdsp=true -Dopenblas-num-threads=4
    -Denable-test=false` (0.4.25), capped with `taskset`;
  - `AndroidExecutor` compiles and links the runners with `builddir_app/cpu`'s own rules;
  - the libraries come from `llvm-readelf`, recursively, leaving out the phone's own (`libc`,
    `liblog`, ...);
  - it writes the bundle, the two phone scripts and README.md;
  - `import_phone_run` brings a phone training run back.
- `agents/android_bundle.py`: `setup`, `<review.json>`, `<review.json> import <folder>`.
- One build serves the phone's CPU and its NPU: the NPU is chosen when the program starts.
- Not run on this PC: only 3.1 GB of disk was free, and the image plus the build need about
  6 GB. The user runs it on their side.

**Phase 3: GPU training. Not started; needs nntrainer changes and a go.**
- Follow the NPU design: implement `fc_frozen`, `fc_frozen_dgrad`, `fc_frozen_nt` and
  `fc_frozen_nt_dgrad` in the CUDA ops table (`nntrainer/hexagon/hexagon_compute_ops.cpp` shows
  the interface). LoRA, norms, loss and Adam stay on the CPU.
- In training, GPU-only layers resolve to their CPU twins.
- Add `sgemm_fp32` to the GPU ops tables.
- Add LoRA properties to the GPU fully connected layers.
- Check: Qwen3 LoRA, 30 steps on the RTX 4060, with the loss curve matching the CPU's.

**Phase 4: GPU versions of the layers Claude writes. Not started.**
- A `device_writer`, like `backward_writer.py`, writes the CUDA or OpenCL kernel and its layer
  class.
- A harness compares the CPU and GPU layers on random inputs and includes a control that must
  fail.
- A person approves the result.

**Later:**
- Laptop NPUs need new nntrainer backends:
  - QNN for Windows on Snapdragon X;
  - OpenVINO or Level Zero on Intel;
  - XDNA on AMD.
- A native Windows GPU build stays out of scope: the workbench builds in Docker.

### 1.4 Results on this PC (RTX 4060 Laptop GPU, Docker Desktop, WSL 2)

| Check | Result |
|---|---|
| GPU system check | `NVIDIA GeForce RTX 4060 Laptop GPU: Verify and Run can use it` |
| CUDA build of nntrainer | 302 s at 4 jobs |
| Verify on GPU (qwen3) | passed, max diff 0.0031170249 (CPU 0.00307738781); the difference changes with `NNTR_ENGINE`, so the GPU path really runs |
| Run on GPU (Qwen3-0.6B, FP32) | coherent answer; 13.7 tok/s prompt and 2.7 tok/s generation (CPU: 19.8 and 6.4) |
| 4-bit weights for the GPU | upstream `nntr_quantize --fc_dtype QINT4` fails to save ("This dtype is not supported in save with quantization") |
| Android bundle | unit-tested (`tests/test_devices.py`; the phone scripts run under `sh` with stand-ins for the phone's programs), not built: not enough disk |

### 1.5 Open items

1. **Make the GPU fast.** It needs 4-bit QINT4 weights: find why `nntr_quantize` cannot save
   QINT4 here, or quantize in the workbench's converter. Then add an "int4" GPU precision with
   its own Verify tolerance.
2. **The codegen rule for devices** (phase 0), then LFM2 on the GPU.
3. **Per-layer timing on the GPU.** It needs the second CUDA build (`build-wb-prof-cuda`), which
   has not been run yet.
4. **The first phone run:**
   - the user's Snapdragon phone, with the CPU against the NPU;
   - then add the phone's numbers here.
5. **Q4_0 weights for the phone NPU** (`nntr_quantize --isa ARM`).
6. **Phases 3 and 4**, after a go.
7. **An FP16 check in the NPU's FP32 product** (nntrainer, `sgemm_fp32` in
   `nntrainer/hexagon/hexagon_compute_ops.cpp`), as `fc_frozen` has for 4-bit weights: only if
   the first phone run shows NaN or wrong losses with FP32 weights. An nntrainer change: needs a
   go.
8. **The OpenBLAS threads on the phone:** compare generation with 4 and with 1 thread on the
   first phone run, and keep the faster default.

### 1.6 Review of the NPU path, and the 0.4.25 fixes (2026-12-13)

A review of the NPU path, read in the code without a phone (this PC has none), found no bug
that stops it. Checked:
- `-Denable-hexagon-cdsp=true` reaches the Android build (its sources and
  `-DENABLE_HEXAGON_CDSP=1`), and the engine registers the `htp` context even with
  `NNTR_ENGINE=cpu`;
- `npu` tags q, k, v, o, the MLP and the norms (`withHexagonEngine`), and in training also the
  attention and the full-sequence lm_head;
- `cpu` mode is all CPU, even with the libraries in `htp/`: every DSP path needs a layer tagged
  `engine=htp`;
- a missing library or `libcdsprpc.so` falls back to the CPU instead of crashing;
- FP32 weights need no ARM layout (only Q4_0 does).

Fixed in 0.4.25 (workbench only):

| Found | Fix |
|---|---|
| The README's NPU run used a 15-token prompt; the NPU takes products of 64 rows or more, and the phone's config cut prompts at 64 tokens | `run_on_phone.sh` without a prompt uses a built-in prompt of 133 tokens; the phone's config reads 256 tokens in one pass; the script says when a prompt was too short for the NPU |
| The README said lm_head goes to the NPU in a run | Corrected: only in training with the full-sequence loss |
| nntrainer's fallback messages go to logcat, not to the output | The scripts save logcat (`nntrainer`, `adsprpc`) next to the output and show the lines about work that went back to the CPU |
| `libggml-hexagon.so` may need `libggml-base.so` / `libggml.so` | The README shows how to list them (`llvm-readelf -d ... \| grep NEEDED`) and push them |
| The CPU side used one OpenBLAS thread | `-Dopenblas-num-threads=4`, upstream's advice for NPU training; `WORKBENCH_ANDROID_OPENBLAS_THREADS=1` goes back to 1 |
| The Android build fetched googletest and defined `ENABLE_TEST`, which changes `LayerNode`'s layout against the runners | `-Denable-test=false` |
| A build with other options was reused | `setup` and the bundle build again when `causallm-build-mode.ini` names other options; the bundle key includes them |
| FP32 products on the NPU have no FP16 check | Documented, with the switches that move each NPU part back to the CPU (open item 7) |
| Upstream ran the NPU with Qwen3 only | The README says so for other models |

---

## Part 2. C++ generation from the code bank (2026-11-10)

**The user's main plan; every later plan works inside it.**
1. "Train" means learning from `Applications/CausalLM/models` by filling a **knowledge bank**,
   not fine-tuning.
2. **The knowledge bank** is a local SQLite database,
   `tools/agentic-ai-workbench/code_bank/code_bank.db` (git-ignored). It holds:
   - hook code;
   - custom layers;
   - weight-converter rules;
   - framework and model files.

   Everything stays inside the workbench folder.
3. **A checklist of feature boxes** comes first. Only the parts that no box or bank entry
   explains get new code, written by the Claude CLI.
4. **A person reviews the new parts:** approve, edit, regenerate or reject. Approved parts are
   saved.
5. Then compile, run on a device or on x86, and profile.

**Decisions (2026-11-10, locked):**
- The Claude CLI writes the whole `.h`/`.cpp` and the converter for every model; the bank and
  the checklist are its context.
- Where the bank has **verified** code, Claude copies it verbatim and a validator enforces
  that. Claude writes only the new parts freely. Validator and compiler errors go back to
  Claude.
- Search is exact feature match plus keywords; embeddings are optional.
- Only verified entries are reused. Approved but unverified entries are examples only.
- **Verified** means it builds and its logits match Hugging Face (upstream's fixture rule:
  FP32 atol 0.01 plus the tokens).
- It must work even if `Applications/CausalLM/models` were absent.
- Already-supported architectures are still generated.

**Status:**
- Step 1, the bank and the checklist, done:
  - `code_bank.py`, `capture_causallm.py`, `checklist.py`, `builtin_features.py`,
    `cpp_extract.py`.
- Step 2, generation and the Review tab, done in 0.4.0:
  - `causallm_codegen.py`, `codegen_review.py`, `codegen.py`, `codegen_validator.py`,
    `claude_cli_backend.py`.
  - A real Claude run on an OLMo-2-style model passed the checks first time.
- Step 3, build and Verify against Hugging Face, done in 0.4.5:
  - `verify.py` reuses the build's own `build.ninja` rules, plus upstream's FP32 differential
    checks; `verify_fixture.py` makes the tiny model.
  - Generated Qwen2 and OLMo-2 pass (max diff about 0.002).
  - The control works: a wrong rope theta gives a mismatch of 0.064.
- Step 4, run and profile on a device: the PC part is done in 0.4.6 (Part 3). The phone part is
  now Part 1, phase 2.
- 0.4.7 added graph image export (PNG/SVG of each graph pane). It is not a plan step.

---

## Part 3. Docker build, run and profile on this PC (2026-11-19)

**Asked:** "can we run the model on any device using this?" The flow:
1. Docker builds the model.
2. The build is loaded onto the device: this PC first, a phone later.
3. It runs and is profiled there, and the results show in the workbench.

**Plan, as built:**
1. **Docker build environment** ("Set Up Docker Build"):
   - The image is `engine/docker/Dockerfile.build`: Ubuntu 24.04 and gcc-13, like upstream's
     Ubuntu CI.
   - The build container is long-lived and used through `docker exec`.
   - At first the repository was mounted read-only. Later (Part 4) the checkout is copied into
     a volume instead, because compiling through a Windows bind mount is about 50 times slower.
2. **The build steps run on the chosen host.** `verify.py`'s compile, link and run steps take an
   executor: native (MSVC) or Docker (`docker exec` with translated paths). The bank evidence
   records which one was used.
3. **Run with the real weights** (`run_model.py`):
   - the real weights are converted on the host with the generated `weight_converter.py`;
   - a runner `run_<slug>.cpp`, modelled on upstream's `main.cpp`, constructs the generated
     class;
   - it is built in the container with the build's own rules;
   - the runner and the libraries it needs (from `ldd`) go into
     `generated/<slug>/deploy/linux-x86_64/`;
   - a small run image `nntr-workbench-run:<slug>-<hash>` is built from that folder;
   - the weights are mounted when it runs, never copied into the image;
   - optional `--cpus` and `--memory` imitate a smaller device.
4. **Results:**
   - the Review tab's "Build, Run & Profile" section: the generated text, tokens/s, peak memory
     and earlier runs;
   - the Profiler panel's `llm_run` view.
5. **Gate:** a model runs only when its current files have passed Verify.
6. **Phone (later):** an image with the NDK, upstream's Android build, Q4_0 weights, and
   `adb push` to `/data/local/tmp/...`. Built in Part 1, phase 2.

**Results (0.4.6, Qwen2.5-0.5B):**
- "The capital of France is Paris.", which matches Hugging Face greedy decoding;
- 119 tok/s prompt, 12.6 tok/s generation, 2.48 GB peak;
- with 2 CPUs: 67 and 6.6 tok/s.

Keep `-Dopenblas-num-threads=1` (upstream's setting): without it, generation drops from 12 to
1 tok/s.

---

## Part 4. Docker set-up for any user (2026-11-22)

**Goal:** the x86 Docker build works on any user's machine without help. 64-bit ARM came later
(Part 9, section 9.2).

| Step | What | Status |
|---|---|---|
| 1 | System check (`knowledge/preflight.py`) | done, 0.4.8 |
| 2 | The check runs automatically before Set Up, Verify and Run; "Check Docker Setup" command; the Review tab's Docker section | done, 0.4.8 |
| 3 | Safe builds: `ninja -j` from Docker's memory, and a retry with fewer jobs when the compiler is killed | done, 0.4.9 |
| 4 | Safe runs: a memory check against the weight size, and a plain message for exit code 137 | done |
| 5 | Proxy settings for `docker build` and `exec` (names only), with VS Code's `http.proxy` as the fallback | done |
| 6 | `ubuntu:24.04` pinned by digest | done |
| 7 | "Clean Up Docker" (asks first): the container, the volume, old run images | done |
| 8 | "Run Docker Self-Test": upstream's Qwen3 reference test on the packaged fixture, plus a full `ninja` | done |
| 9 | Unit tests with a fake Docker, plus an opt-in E2E test (`WORKBENCH_DOCKER_E2E=1`) | done |
| 10 | SETUP.md and the VSIX | done, 0.4.9 |

**Checked for real:**
- Verify of qwen3 in Docker: max diff 0.0031, with 5 jobs.
- `--memory 1g` stopped the run before conversion; the model needs about 3.7 GB.
- The proxy reaches the container.
- Clean Up "old" removed only the old image.
- The self-test passed in 2.7 minutes.

---

## Part 5. Profiling (2026-11-22)

**Approved: "all five steps", with auto-profile on by default.**
1. `find_model_dir` also finds the short weights folder, so the Qwen2 weights are found again.
2. The pipeline profiles automatically after Verify passes:
   - order: compiler, weight download, profiler;
   - prompt: "What is the capital of France?";
   - it skips with a one-line reason when Verify did not pass, Docker is down, the weights are
     missing, or the setting is off;
   - a warm-up run is not counted.
3. The Review tab's Docker status refreshes when the tab is opened.
4. **Per-layer timing:**
   - a second build with nntrainer's profiler (`-Denable-profile=true`, `/work/src/build-wb-prof`,
     images `<model>-prof-<hash>`);
   - the runner's `PhaseListener` splits each layer's time into the prompt and generation.
5. Tests.

0.4.11 put per-layer timing in the Profiler:
- a Whole / Prompt / Generating switch;
- a table of every layer with its GB/s;
- a block map with outliers.

**Results (Qwen2.5-0.5B, Docker, all CPUs):**
- about 116 tok/s prompt and 12.2 tok/s generation, 2.5 GB peak;
- every weight layer runs at about 15 GB/s, so the model is memory-bound;
- the output head is about 28% of generation time.

A "slow" rerun was caused by overlapping runs: before blaming code, A/B-test the same image.

---

## Part 6. Analysis findings to fix later (2026-11-22)

A read-only analysis of 0.4.6. The user said "we will do these later". These "phases" are not the
plan's steps.

**Phase 1, policy fixes (open):**
- `codegen.make_spec` copies approved but **unverified** bank code verbatim, which breaks the
  locked rule. Fix: copy unverified matches only when they are upstream code.
- `CodeBank.learned_features()` ignores the source entry's status. Keep only boxes from
  approved or verified entries.
- Hugging Face config fetches go to `~/.cache/huggingface`. Fix: set `HF_HUB_CACHE` and
  `HF_XET_CACHE` under the workbench's `.w/`, not `HF_HOME`, which also holds the login token.
- `claude_cli_backend` passes `ANTHROPIC_API_KEY` to `claude -p`, which would bill the key
  instead of the subscription. Drop it unless the user opts in.

**Phase 2, rebase readiness (open):**
- The bank is captured only when it is empty. It should be re-captured when HEAD changes.
- `causallm_kb.py` is transcribed by hand.
- Stale generated rows are left in the bank.

**Phase 3, clean-up (done 2026-11-23, 0.4.12 and 0.4.13):**
- 94 unused files (about 25k lines) removed, with a backup kept.
- 66 comment fixes.
- 4 code fixes.
- Short docs.

Decided: the optional `aiCompilerWorkbench.anthropicApiKey` setting stays (the user's own key;
empty by default).

---

## Part 7. PR #4499: a production-ready workbench and its commits (2026-11-24)

**Asked:** "make these production ready changes in our workbench, don't push or make any changes
in the PR".

**0.4.14:**
- The Anthropic key is kept in VS Code's SecretStorage.
- Workspaces must be trusted; program and folder settings are machine-scoped.
- No `pip install` at run time.
- LF line endings everywhere.
- Unused npm dependencies removed.
- `tests/test_security.py`.

**0.4.15:**
- 291 tests, function coverage 99.9%.
- pylint 0 messages, with CI's exact setup (pylint 2.12.2, Python 3.10).
- License headers.
- `.github/workflows/workbench_engine_tests.yml`.

**Commit plan:**
- A branch from the latest `origin/main`, built with a temporary git index, so the working folder
  is untouched.
- Commit 1, the workbench: "[tools/workbench] Add AI Compiler Workbench VS Code extension".
- Commit 2, the CI workflow.
- Left out: every `.vsix`, every image, `artifacts/`, the packaging files and this plan doc.
- The README says how to build the VSIX (`npx @vscode/vsce package`); `*.vsix` is git-ignored.

**Status:**
- Pushed by the user on 2026-11-25 (force-push to the fork branch `workbench-agent-extension`).
- The LFM2 commits (`fbb468f4`) and the test-runner commit (`c4820134`) are local only.

**Rule since then:** commits and PR text carry only the user's name, with no tool attribution.

---

## Part 8. LFM2 support (2026-11-30)

**Decided:** only the Claude CLI writes the converter, and LFM2 gets a real nntrainer graph.

**Built (0.4.16, 0.4.17):**
- Converter:
  - for a whole-model copy, Claude writes only `weight_converter.py`;
  - `codegen_validator.validate_converter` checks it;
  - Regenerate and Fix-after-Verify change only the converter.
- Config:
  - `config_for_upstream()` writes the LFM2 keys upstream reads;
  - the KV cache estimate counts attention layers only;
  - the Verify fixture shrinks the convolution sizes.
- Capture rules v2 and v3:
  - the reference-test approval rule;
  - re-capture when the rules change;
  - upstream's newer layout (`model_registry.cpp`, GPU layer variants);
  - a validator that accepts `engine`.
- Graph: the LFM2 adapter (`ShortConvIR`), conv lowering, and views that label conv layers.
- `transformers >= 4.54`.

**Real run:**
- LFM2-350M: a 255-node graph;
- Claude wrote the converter correctly on the first attempt;
- it wrote exactly the fixture's parameter count;
- Verify later passed (2.38e-4, Part 9).

**Out of scope:** LFM2-MoE and LFM2-VL.

---

## Part 9. Docker from the terminal, LoRA fine-tuning, any laptop (2026-11-22 to 2026-12-09)

This is the earlier plan document, as it was on 2026-12-09.

Its section 4 ("Parked: CPU / GPU / NPU choice") is superseded by Part 1. Its findings came from
an older branch: "There is no CUDA code" is no longer true on this checkout, which has
`nntrainer/cuda`.

**Its title:** Plan: Docker from the terminal, then LoRA fine-tuning

**Status (2026-12-08):** part B is built and checked in 0.4.21, on the `npu-lora-htp-training`
checkout:
- stage 1: LoRA fine-tuning, checkpoint 3 passed;
- stage 2: LFM2's `causal_conv1d` and `custom_multiply` backward passes written, checked and approved;
  LFM2's graph edited for training; Verify, Verify training and a real LFM2-350M fine-tune passed;
- the "make trainable" action, where the Claude CLI makes that graph edit on a whole-model copy:
  checked on LFM2;
- the training code in the C++ Code tab, and **Export training code** to build and train without
  the workbench.

Part A is parked.

**Any laptop (2026-12-09):** builds for x86 CPUs without AVX2 and for 64-bit ARM; see
[section 9](#9-any-laptop-x86-without-avx2-and-64-bit-arm).
**Written:** 2026-11-22, after 0.4.11 (per-layer timing in the Profiler). Part B rewritten 2026-12-06.

**Scope:**
- Every file written is under `tools/agentic-ai-workbench`. No edits to
  `Applications/`, `nntrainer/` or `subprojects/`.
- x86 only (section 9 adds x86 without AVX2 and 64-bit ARM, with one nntrainer commit on
  the local branch `wb-x86-generic`).
- File names below (`docker_host.py`, `webview/main.html`, `docs/SETUP.md`, ...)
  are in `tools/agentic-ai-workbench/extension/`.

### Contents

0. [Decisions](#0-decisions)
1. [Findings](#1-findings)
2. [Part A: Docker installed from the terminal](#2-part-a-docker-installed-from-the-terminal)
3. [Part B: LoRA fine-tuning](#3-part-b-lora-fine-tuning)
4. [Parked: CPU / GPU / NPU choice](#4-parked-cpu--gpu--npu-choice)
5. [Risks](#5-risks)
6. [Verification](#6-verification)
7. [Order and checkpoints](#7-order-and-checkpoints)
8. [Other open work](#8-other-open-work)
9. [Any laptop: x86 without AVX2 and 64-bit ARM](#9-any-laptop-x86-without-avx2-and-64-bit-arm)

---

### 0. Decisions

| Topic | Decision |
|---|---|
| CPU / GPU / NPU choice | Parked. The findings are in [section 4](#4-parked-cpu--gpu--npu-choice). |
| Backprop | LoRA fine-tuning on the training support of the `npu-lora-htp-training` branch (2026-12-06: "LoRA, then Claude backward"). |
| Order | Part B first (2026-12-06); part A parked. |
| Optimizations | Later, after this plan. |

---

### 1. Findings

#### 1.1 Docker installed from the terminal

- The workbench only calls the `docker` CLI, so it already works with any
  engine the CLI reaches: Docker Desktop, Linux Docker Engine, or a remote
  `DOCKER_HOST`.
- Several messages assume Docker Desktop: in `docker_host.py`, `preflight.py`,
  `codegen.py` and the Run section of the webview.
- On Linux, a user outside the `docker` group gets "permission denied", and the
  workbench reports it as "Docker is not running".
- The build container runs as root and writes into the bind-mounted workbench
  folder. Docker Desktop maps file ownership; Linux Engine doesn't, so the
  files become root-owned and later deletes or rebuilds fail.
- The proxy rewrite relies on `host.docker.internal`, which only Docker Desktop
  provides automatically. Linux Engine needs
  `--add-host=host.docker.internal:host-gateway`.

#### 1.2 Backprop

**Update 2026-12-06.** The findings below describe `main` on 2026-11-22. b-saianirud's
`npu-lora-htp-training` branch changes them:

- backward passes for `rms_norm`, `reshaped_rms_norm`, `swiglu`, `lm_head`, `tie_word_embeddings` and
  `mha_core` (`mha_core_train.cpp`, a full-sequence causal path; it throws on sliding window, sink,
  soft-capping, non-causal or non-FP32);
- LoRA in the core `fully_connected` (`loraA` LeCun-normal, `loraB` zeros, scale alpha / rank; the base
  weight frozen), the `causal_lm_loss` layer, and on `Transformer`: `initializeForTraining`, `train`,
  `load_weight_lora`, `save_weight_lora`;
- the LoRA wiring exists only in `Transformer::createAttention` / `createMlp` / `constructModel` and
  `Qwen3Transformer::createAttention`. With LoRA on, a model without it gives `mha_core` the KV-cache
  inputs, whose backward pass returns at once (the gradient silently stops): the readiness check
  catches this;
- no backward pass yet: `causal_conv1d`, `qkv_layer` (silent), `rms_reverse_norm` (silent), `geglu`,
  `logit_softcapping`, `scalar_multiply`, `sigmoid_*`, the MoE layers (`embedding_layer` needs none as the
  first layer);
- the adapter file is raw FP32 `loraA`, `loraB` per `fully_connected` in graph order, with no header;
- Adam (`adam.cpp`) is the only optimizer.

On `main` (2026-11-22):

- CausalLM's layers are inference-only:

  | Layer | Backward |
  |---|---|
  | `mha_core` | empty, so the gradient silently stops |
  | `rms_norm` | throws "not supported" |
  | `swiglu` | empty |
  | `tie_word_embeddings`, `embedding_layer`, `lm_head` | throw "not supported" |

- `mha_core` has no full-sequence forward. Inference only uses the incremental
  path with the KV cache.
- nntrainer's core fully connected layer supports LoRA. With a rank and alpha
  set, it adds two small LoRA weights and trains only those; the base weight
  stays frozen.
- The other core layers the models use (activation, multiply, matmul,
  embedding, attention, slice / concat / reshape / permute, cross-entropy loss)
  already train.
- Layer types are registered first-wins. Trainable layers registered under the
  same names before the model is built therefore replace CausalLM's layers,
  and the generated graph code stays unchanged.
- A training subclass of the generated model is possible: model construction
  and initialization can be overridden, and so can the KV-cache binding.
- Weight loading:
  - a `.bin` load reads every weight in order, LoRA included, so the inference
    `.bin` doesn't fit a LoRA model;
  - a safetensors load is by name and skips names the file lacks;
  - nntrainer can also save safetensors.
- nntrainer's profiler already records forward, derivative and gradient time
  per layer, and the 0.4.11 per-layer parser reads these.
- Workbench parts to reuse: Verify's tiny model and converter, the Docker run
  helpers in `run_model.py`, the C++ function extractor, the Review tab and the
  Profiler.

---

### 2. Part A: Docker installed from the terminal

**Size:** small.
**Files:** `docker_host.py`, `preflight.py`, `codegen.py`, `webview/main.html`,
`docs/SETUP.md`, tests.

#### A1. Engine kind

- Detect from `docker info` whether Docker is Docker Desktop, Docker Engine or
  rootless Docker Engine.
- The system check shows it, for example "Docker 29.x (Docker Engine)".

#### A2. Instructions per kind

| Problem | Docker Desktop | Docker Engine |
|---|---|---|
| Not installed | Install Docker Desktop, or open the folder in VS Code's WSL window where Docker Engine is installed | Link to the Docker Engine install docs |
| Not running | "Start Docker Desktop" | `sudo systemctl start docker` |
| Not enough memory | Today's text (raise Docker Desktop's memory limit) | Close other programs or add RAM |

The compile hint and the Run section show the same kind-specific fix.

#### A3. Permission denied

- Detected separately from "not running".
- The message: "Docker is running but this user may not use it".
- The fix shown: `sudo usermod -aG docker $USER`, then log out and back in.

#### A4. No root-owned files on Linux

- On Linux and macOS only, commands in the build container run as the user's
  own uid and gid.
- When the container is first created, the build volume is given to the user
  once. A marker file in the volume stops it from repeating.
- Windows is unchanged.

#### A5. Proxy on Linux Engine

- When a proxy is set and the engine isn't Docker Desktop,
  `--add-host=host.docker.internal:host-gateway` is added to the image build,
  the build container and the run container.
- Command lines on Docker Desktop stay unchanged.

#### A6. Tests, docs, package

- Tests with fake `docker info` output for each kind:
  - the detected kind and the message for each kind;
  - permission-denied detection;
  - the user flag only on Linux and macOS;
  - the one-time ownership change;
  - the proxy flag only off Docker Desktop;
  - unchanged commands on Windows with Docker Desktop.
- A new `SETUP.md` section, "Docker Desktop or Docker Engine".
- The next release.

**Done when:**
- the tests pass;
- on Windows with Docker Desktop, the system check, a Qwen2 run and the
  self-test behave exactly as before;
- `git status` shows changes only in the workbench folder.

**Checkpoint A:** that release is installed and tried before part B starts.

---

### 3. Part B: LoRA fine-tuning

**Rewritten 2026-12-06.** The first version of part B planned a workbench "trainable layer pack" that
would replace CausalLM's inference-only layers. That is no longer needed: b-saianirud's branch
`npu-lora-htp-training` adds the nntrainer side (section 1.2), and the workbench builds on it. Part B is
now two stages:

- **Stage 1: LoRA fine-tuning** of generated models whose layers already train (Qwen3, Llama-style, and
  models that inherit the base attention and MLP). Done in 0.4.18 (T1 to T6 below).
- **Stage 2: the Claude CLI writes missing backward passes** (`calcDerivative` / `calcGradient`) for
  layers that lack them, LFM2's `causal_conv1d` first. Built in 0.4.18; 0.4.19 adds layers whose
  backward pass reads freed inputs, `final` upstream layers and approved files in the build, and LFM2
  trains end to end.

**Scope:** workbench files only (`tools/agentic-ai-workbench`, `docs/workbench`). Nothing in
`Applications/`, `nntrainer/` or `subprojects/` is edited; the checkout only needed its `xgrammar`
submodule fetched (step 0). **Base precision:** FP32. **Optimizer:** Adam, the only one the branch has.

#### Step 0. Make the checkout buildable (done)

`Applications/CausalLM/meson.build` always compiles `xgrammar/cpp/*.cc` into `libcausallm.so`, and the
submodule was empty after the branch switch, so every Docker build failed. Fetched with
`git submodule update --init --depth 1 Applications/CausalLM/xgrammar` (AGENTS.md's first-time step);
tracked files unchanged.

#### T1. Checker and code bank follow the training code (done)

- `codegen_validator.py` reads properties through a one-argument wrapper
  (`createLayer("t", withHexagonEngine(vec))`), counts `appendLoRAProps(vec)` and
  `vec.push_back(withKey(...))`, and warns (`training: ...`) when a hook builds a `fully_connected`
  without LoRA or a frozen flag, or wires `mha_core` with the KV-cache inputs when `FOR_TRAINING`.
- `causallm_kb.py` knows the training config members (`LORA_RANK`, `LORA_ALPHA`, `LORA_TARGET`,
  `TRAIN_NORMS`, `FOR_TRAINING`, `FULL_SEQ_LOSS`), the helpers and the new layer properties.
- `capture_causallm.py`: capture rules 4 and 5. Each layer entry records its `backward`
  (`calcDerivative` / `calcGradient`: `implemented`, `throws`, `empty` or `none`, through the bases);
  entries whose code left the checkout are withdrawn.
- `codegen.py`'s rules get a TRAINING section with the Qwen3 pattern.

#### T2. Training readiness (done)

`training_readiness.py` → `review["training_readiness"]` (action `trainready`, also after Verify passes,
and a Review-tab section): every layer type with its backward pass, the LoRA / `FOR_TRAINING` wiring of
each hook (generated or inherited), `mha_core`'s training limits (sliding window, sink, soft-capping),
the loss mode (every position with tied embeddings, else the last token of packed sequences), the LoRA
targets the graph adapts, and whether the checkout can train at all.

**Checkpoint 1 (passed):** Qwen3 and Qwen2.5 ready; LFM2 blocked (`causal_conv1d` has no backward, no
wiring); Gemma3 blocked (`geglu`, soft-capping, sliding window).

#### T3. Training runner (done)

`train_model.py` (action `train`):

- **Data:** a `.txt` / `.md` / `.jsonl` file or a built-in sample, tokenized on the host with the model's
  own tokenizer, packed into `seq_len` windows without padding, labels for `causal_lm_loss`; every 10th
  window validates once there are enough.
- **Runner** (`train/build/train_<slug>.cpp`): builds the generated class directly, sets the `lora_*`
  keys, `initializeForTraining`, `load_weight_lora`, a generator dataset over the windows, `train` with
  an epoch callback; prints the epochs, the adapter layout and the result as `WORKBENCH_*` lines, saves
  the adapter with `save_weight_lora`. Built and run in Docker with Run's helpers
  (`deploy/linux-x86_64-train`).
- **Memory estimate** before anything slow (the run reports its real peak next to it).
- **Output:** `train/runs/<id>/lora_adapter.bin` + `lora_adapter.json` (class, rank, alpha, targets,
  every tensor's name and size, sha256) + `report.json`; `review["train"]` and `review["trains"]`.

Smoke run (Qwen3-0.6B, built-in sample, 10 epochs): loss 4.69 → 0.145, no NaN.

#### T4. Verify training against PyTorch (done)

`verify_train.py` + `verify_train_ref.py` (action `verifytrain`, Review tab **Verify training**):

- **Run A** (nntrainer, Docker): Verify's tiny fixture, rank 4, alpha 8, random non-zero `loraB`,
  2 Adam steps on 8 fixed tokens with lr 1.0 and epsilon 1.0 (so the update follows each gradient's size,
  not only its sign); the adapter before training and after each step is saved.
- **Run B:** loads the adapter after step 1 and trains step 2 again: the loss must match.
- **Reference:** the Hugging Face tiny model in float64, the same LoRA added by hand on the same Linear
  layers (paired with nntrainer's `fully_connected` layers through the converter's key order, checked
  by shape), Adam written exactly as `adam.cpp`.
- **Pass:** loss within rtol 1e-4; every `loraA` / `loraB` within 1e-3 of the size of its update; the
  initial adapter reloads unchanged; no weight other than LoRA trains.
- **Controls:** a 5% higher learning rate, alpha + 1 and one adapted layer left out must each fail the
  same comparison, else the result is "inconclusive".
- **Gate:** `train` needs this passed for the same files and the same training runner (`runner_hash`).

**Checkpoint 2 (passed), Qwen3 tiny:** losses 5.0974546 / 3.8782902 against torch's 5.0974538 /
3.8782903; worst update difference 8.5e-6 of the update; resume and round trip exact; 14 layers paired,
28 tensors; the three controls fail by 0.048, 0.23 and a missing update.

#### T5. Fine-tune UI, Run with the adapter, training profile (done)

- **Review tab "Fine-tune (LoRA)":** the Verify-training result (steps table, controls); the fine-tune
  form (data + Browse, targets, rank, alpha, lr, epochs, steps, seq len, batch, CPUs, memory, per-layer);
  a live per-step loss chart (hover / arrow keys; NaN steps marked); the result (losses, ms per step,
  tokens/s, peak memory against the estimate, epochs, earlier fine-tunes, the adapter); the buttons
  follow `codegen_review.fine_tune_gate`, the engine's own gates.
- **Run with the adapter:** `run --adapter` checks the adapter against its `lora_adapter.json` (size,
  sha256, class, layout adds up), then a separate runner (`deploy/linux-x86_64-lora`) checks the layout
  against its own graph before `load_weight_lora` (a raw adapter that does not fit would otherwise be
  read silently). The answer goes to `review["run_adapter"]` and is shown next to the base answer.
- **Per-layer timing of training** (`train --per-layer`, the profiling build): every layer's forward,
  `calcDerivative` and `calcGradient` time (`parse_train_profile`), the slowest backward layers, and the
  per-layer view with a Whole step / Forward / Backward / Weight gradients switch.
- **Extension:** the command "Fine-Tune Generated Model (LoRA, Docker, this PC)", `train*` settings.

#### T6. Tests, docs, package (done)

- Tests: `test_train_model.py`, `test_verify_train.py`, `test_fine_tune.py` (adapter checks, run folder,
  LoRA runner, bundles, a run with an adapter, the training profile, the log, the actions, the gates),
  plus the readiness and validator tests from T1 / T2.
- Docs: `docs/SETUP.md` section 8 "Fine-tuning (LoRA)", `docs/code_bank_README.md` "Step 5".
- 0.4.18.

**Checkpoint 3:** a real Qwen3-0.6B run in Docker, 50 steps at seq 64: the loss falls with no NaN and
within the memory estimate, the adapter changes the answer, and the profiler shows backward time per
layer. Results (2026-12-06, Docker, 24 logical CPUs, all seven targets, rank 8, alpha 16, lr 3e-4,
the nntrainer README as data):

| Run | Result |
|---|---|
| 50 steps, 1 epoch | No NaN. Loss: average of the first 10 steps 3.18, last 10 2.63; validation 2.65. 3.73 s per step, 17.2 tokens/s. Peak 4.7 GB (4710 MB) against 6.4 GB estimated. |
| 2 epochs × 25 steps | The same 25 windows twice: mean training loss 3.43 in epoch 1, 1.90 in epoch 2 (24 of the 25 windows lower); validation 2.82 → 2.74. 3.86 s per step, 16.6 tokens/s, peak 4.7 GB. |
| Run with the adapter | "What is NNTrainer?" Base: "Okay, the user is asking about NNTrainer. ... it sounds like a machine learning model or a training tool". With the 50-step adapter: "NNTrainer is a framework designed for training and deploying neural networks efficiently. It's built on top of C++". |
| Per-layer (profiling build, 4 steps) | Forward 10.0 s, backward 9.6 s, weight gradients 0.09 s. By type: fully_connected 64% (its input gradients are most of the backward time), mha_core 19%, tie_word_embeddings 15%, the rest under 1% each. Slowest backward layers: the tied lm_head (718 ms), layer27_ffn_down (129 ms). |

Single steps are noisy because each window is different text; the comparison over the same windows is
the one that shows learning.

#### Stage 2. Claude writes missing backward passes (done for LFM2)

- **Trigger:** Training readiness lists a layer whose `calcDerivative` throws or is empty
  (`stage2`). Its row gets **✎ Write backward (Claude)**: the review action `writebackward <type>`
  (`knowledge/backward_writer.py`).
- **Claude gets:** the layer's bank `.h` / `.cpp`; the branch's `RMSNormLayer::finalize` /
  `calcDerivative` and swiglu's aliasing note as examples; the rules: derive, don't edit; training calls
  `forwarding(training)` on the whole sequence and it must equal `incremental_forwarding(0, T)`;
  `calcGradient` runs first, then `calcDerivative`, whose dx shares x's buffer (so no reading the input
  there: cache it with `ITERATION_LIFESPAN`, and assign, never `+=`); `calcGradient` does nothing for
  frozen weights and never throws; FP32.
- **It writes** `generated/<slug>/layers/<type>_train_layer.{h,cpp}`: a subclass registered as
  `<type>_train`, optionally `<type>_train_check.json` (input shapes, properties). Upstream is untouched.
- **Static checks** first (no Docker): the files, the base include, the base class, the type, the
  overrides, `supportBackwarding()` returning true, no throwing or empty `forwarding` /
  `calcDerivative`, no printing, a bounded check shape.
- **The gradient check:** a gtest generated for any layer, compiled with Verify's flags and linked like
  Verify's harness, run in Docker. It builds the layer from what its `finalize()` requests (weights,
  tensors, outputs), fills inputs and weights with fixed values in [-0.5, 0.5), and checks: forward =
  inference (1e-5); dx against central finite differences of sum(y · dy) (eps 1e-3, 2e-3 + 2%); dW the
  same for weights that train; dx again with dx sharing x's buffer, that buffer and every
  forward-only tensor overwritten after the forward pass and `calcGradient`. It prints
  `WORKBENCH_GRADCHECK` lines; failures go back to Claude with the wrong values and their positions,
  at most 3 attempts.
- **Why no per-layer torch comparison:** the forward check ties the training forward to the inference
  path Verify already compared with Hugging Face, and finite differences make the backward the
  derivative of that forward. A torch comparison would add nothing.
- **Result:** `review["backward"][type]` (checks, files, hash, attempts), `approved: false`. **✔ Approve**
  (`approvebackward`) accepts only a passed check of the files exactly as they are; **✖ Reject**.
  Readiness notes it on the layer's row; the layer still blocks training until the graph creates
  `<type>_train` when `FOR_TRAINING`.
- **The checker's own controls** (2026-12-06, Docker):

  | Layer | Result |
  |---|---|
  | A correct `causal_conv1d` subclass (scratch, not shipped) | passed; dx within 5.7e-6 |
  | The same with w1 / w2 swapped in `calcDerivative` | failed: 19 of 30 dx values off |
  | The same writing dx with `+=` | finite differences pass (dx starts at 0); the buffer-reuse check fails, 30 of 30 |
  | Upstream `RMSNormLayer` (trainable gamma, batch 2) | passed: dx within 3.8e-5, dγ within 1.4e-5 (the weight-gradient path) |

- **LFM2 `causal_conv1d`, the real run (2026-12-06):** Claude (sonnet) wrote
  `CausalConv1DTrainLayer` on the first attempt: it requests an `x_cache` (`ITERATION_LIFESPAN`) after the
  base's tensors, computes all positions in `forwarding`, `dx[t] = w0·dy[t] + w1·dy[t+1] + w2·dy[t+2]`,
  and returns from `calcGradient` when the kernel has no gradient. It chose a batch-2 check
  (2×1×5×4). Forward = inference exactly, dx within 4.0e-6, buffer reuse exact; dW skipped (the kernel
  is frozen). It waits for approval.
  Approved by Prachi Thakur on 2026-12-07.
- **A second blocker found while wiring LFM2 (0.4.19):** upstream `custom_multiply` has a
  `calcDerivative`, but it reads both inputs, which nntrainer does not keep in training
  (`Manager::resolveInputLifespans`: the inputs live for forward + `calcGradient`, the input gradients
  for `calcDerivative`, so the planner may put dx in x's buffer). Its in-place mode also turns
  backwarding off. The checker's buffer-reuse control on upstream's class: 96 of 96 values wrong
  (worst 3.4e3). The bank now records `inputs: freed` (capture rules 6) and readiness lists such a layer
  under `stage2` with its own task: keep a copy of each input read.
- **`final` upstream layers (0.4.19):** `CustomMultiplyLayer` is `final`. Claude's first attempt used
  `#define final`; the writer now asks for a `nntrainer::Layer` holding the upstream layer as `base_`,
  with inference forwarded to it, and rejects the `#define` trick. The second attempt,
  `CustomMultiplyTrainLayer`, caches both inputs (`ITERATION_LIFESPAN`), passed on the first try (forward
  exact, dx within 4.5e-6, buffer reuse exact) and was approved on 2026-12-07.
- **Approved files join the build (0.4.19):** compile, Verify, Run and Train add the approved
  `layers/<type>_train_layer.{h,cpp}`, unchanged since their check, to the model's sources and include
  folders. Readiness treats a layer the graph creates only for inference
  (`FOR_TRAINING ? "x_train" : "x"`) as ok and names its training variant.
- **LFM2's graph edited for training (2026-12-07, by hand in the whole-model copy, before the "make
  trainable" action below):** LoRA props or `trainable=false` on every `fully_connected` (`wq`, `wk`,
  `wv`, `wo`, `conv_in_proj`, `conv_out_proj`, `ffn_*`), norms frozen unless `TRAIN_NORMS`, the embedding
  and the conv kernel frozen, `mha_core` with `{q, k, v}` when `FOR_TRAINING`, `causal_conv1d_train` and
  `custom_multiply_train` (not in place) when `FOR_TRAINING`, both registered, and the shared
  `buildLmHeadOutput`. All 5 review parts approved. Results:

  | Check | Result |
  |---|---|
  | Verify vs Hugging Face | passed: max \|diff\| 2.38e-4 (atol 0.01), tokens match |
  | Training readiness | ready: 9 LoRA targets |
  | Verify training vs PyTorch | passed: losses 4.507165 / 3.013151 (diff 4e-7), 24 tensors within 1.5e-5, 3 controls caught, adapter round-trips |
  | Fine-tune, LFM2-350M, Docker | 30 steps (10 epochs, lr 3e-4, built-in sample, seq 64): loss 4.92 → 0.046 (first / last 6 steps), no NaN, 4.3 s per step, peak 2.8 GB (estimate 3.2 GB), adapter 12 MB (184 tensors) |

- **Make trainable (0.4.20, 2026-12-08):** a Review action for whole-model copies (LFM2, Gemma4) that
  asks the Claude CLI for the graph edit above (`engine/knowledge/make_trainable.py`).
  - **Claude gets:** readiness's graph problems, the approved training variants with their headers,
    what the edit cannot fix, this checkout's `Transformer::createAttention` / `createMlp` /
    `createTransformerDecoderBlock` and `CausalLM::buildLmHeadOutput`, and the copy's files.
  - **Each reply is checked before a person sees it:** readiness on the proposed files (nothing left
    to fix, nothing new), each variant included and registered, and a compile in the Docker build. A
    failure goes back to Claude, at most 3 attempts.
  - **A person decides:** the result is a proposal with a diff in `review["make_trainable"]`. Only
    **Apply** writes the files; it keeps the old ones for **Undo**, marks the copied parts accepted
    and resets compile and Verify. **Discard** drops a proposal.
  - **Readiness gained two checks:** a weight created through a variable type
    (`createLayer(embedding_type, ...)`) must be frozen, and a copy's own LM head
    (`output_of_causallm`) needs `full_sequence` when tied. A comment mentioning `"trainable"` no
    longer counts.
  - **Result on LFM2:** starting from upstream's copy without the wiring (10 problems), the edit passed
    on attempt 2 (attempt 1 hit the copy's stale `#include <swiglu.h>`), +120 −80 lines. After Apply:
    compile passed, Verify passed (max |diff| 2.38e-4) and Verify training matched PyTorch (loss diff
    4e-7, update within 1.5e-5, controls caught), the same as the hand edit.
  - **Where Claude differed from the hand edit:** the conv `in_proj` / `out_proj` take the LoRA names
    `ffn_up` / `ffn_down`, per the TRAINING rule's closest-name advice.
- **The training code, shown and exported (0.4.21, 2026-12-08):**
  - **C++ Code tab:** it shows the training program `train_<model>.cpp` after the model's files and
    its `layers/`. `publish` no longer takes a `layers/` header for the model's own.
  - **Export training code** (`engine/knowledge/export_training.py`, gated on Training readiness)
    writes `generated/<model>/training_export/`:
    - the C++ and a `meson.build` (an executable against `causallm_dep`, like upstream's
      `nntr_lora_train`);
    - `weight_converter.py`;
    - `prepare_data.py`: the data code moved to `engine/knowledge/train_data.py`, which needs
      nothing from the workbench, so the export ships the same file Fine-tune uses;
    - `model/`, and the last fine-tune's `data/`;
    - `README.md` and `export.json`, recording Verify and Verify training.
  - **A new export** replaces only its own files, and stops on an edited file.
  - **Checked on LFM2** (the Make trainable copy), following the README in a throwaway container
    with a copy of the Docker build:
    - the export built `train_lfm2` (40 steps, 65 s at `-j6`);
    - it trained 3 steps on the real weights (loss 7.17 / 4.99 / 6.24, no NaN, peak 2.8 GB, a
      12 MB adapter).
  - **Lesson:** adding `subdir()` makes meson configure again and rebuild `libcausallm`. At one
    job per core (24), the compile jobs used up Docker Desktop's 8 GB VM and the engine hung for
    hours. The README and SETUP now say to limit the jobs (`ninja -j4`).

---

### 4. Parked: CPU / GPU / NPU choice

> **Superseded (2026-12-10) by [Part 1](#part-1-gpu-and-npu-2026-12-10).** These findings came from an older branch.


- nntrainer has three engines: CPU, GPU through OpenCL, and Qualcomm's NPU
  through QNN. There is no CUDA code.
- CausalLM's API marks GPU and NPU as not done yet.
- OpenCL layers exist for fully connected, add, concat, reshape, RMS norm,
  SwiGLU and transpose, but not for attention or the embedding and output
  head.
- The GPU path assumes phone-style shared memory, which a discrete NVIDIA GPU
  may lack.
- The NPU means a Snapdragon Hexagon, with a proprietary SDK each user
  downloads.
- The development PC has no NPU and an RTX 4060 Laptop GPU; its Docker Desktop
  has the NVIDIA runtime.

**Suggested approach when resumed:**
1. A CPU / GPU / NPU choice, detected per computer, showing why a device is
   unavailable.
2. A GPU test: an OpenCL build variant, and a check that the GPU is visible
   inside Docker.
3. Only if that works: the fully connected layers on the GPU, with the output
   checked against the CPU and the Profiler comparing the two.
4. The NPU and phone GPUs, together with the Android target.

---

### 5. Risks

- Training support comes from a branch that is not on `main` yet; a checkout without it is told so
  by the readiness check, and nothing else changes.
- `mha_core`'s backward pass is scalar and single-threaded, so steps are slow at longer sequences; the
  defaults stay small (seq 64, batch 1).
- A raw adapter loaded into a different graph would be read silently: the sidecar and the runner's
  layout check stop that.
- Sliding-window, soft-capping and MoE models stay "not trainable yet". A layer without a backward pass
  gets one from stage 2, but only after a person approves it and the graph uses it.
- Finite differences check the backward pass against this layer's own forward; the forward check ties
  that forward to the verified inference path. A layer whose inference path cannot run alone in the
  check (it throws) gets no forward comparison: the result says "skipped".
- Full fine-tuning isn't planned: training all 0.5B weights needs about 8 GB
  for the gradients and optimizer state.
- Part A's Linux Docker Engine path is tested with fakes only, unless a Linux
  PC, or WSL with Docker Engine, is available.

---

### 6. Verification

Every stage is checked with:
- the full engine test suite: the 205 tests that pass today plus the new ones,
  with the 1 known failure (a test that compares Windows paths with `/`);
- syntax checks on the extension and webview scripts;
- Docker runs: for part A, the system check, a Qwen2 run and the self-test are
  unchanged on Docker Desktop; for part B, as described in each step (T3, T4, checkpoint 3);
- the webview loaded in a headless browser on real data, with no page errors;
- `git status`, which must show changes only under `tools/agentic-ai-workbench`.

---

### 7. Order and checkpoints

Part B: step 0 → T1 → T2 → **Checkpoint 1** → T3 → T4 → **Checkpoint 2** → T5 → T6 →
**Checkpoint 3** (0.4.18, passed) → stage 2 (0.4.18) → LFM2 trains end to end (0.4.19, passed) →
the "make trainable" action (0.4.20, passed on LFM2) → the training code in the C++ Code tab and
its export (0.4.21). Part A (A1–A6 → **Checkpoint A**) is parked.

---

### 8. Other open work

Found in the 2026-11-22 review of the workbench and still open on 2026-11-23.
Not scheduled yet.

**Code bank rules**
- The weight converter can be reused from a matching bank entry that is not
  verified yet (`knowledge/codegen.py`, `make_spec`). Only verified code, or
  upstream's own, should be reused without review.
- Checklist features learned from a generated model are used whatever that
  model's review status is (`CodeBank.learned_features`). Only those from
  approved or verified models should count.

**Claude CLI and downloads**
- The Claude CLI gets the whole environment, including `ANTHROPIC_API_KEY` when
  it is set, so calls may be billed to the API key instead of the Claude
  subscription. Pass the key only when the user asks for it.
- Hugging Face config and header downloads go to `~/.cache/huggingface`,
  outside the workbench folder. Point `HF_HUB_CACHE` and `HF_XET_CACHE` at the
  workbench's `.w/hf` (not `HF_HOME`, which also holds the Hugging Face login).

**Keeping up with upstream**
- The code bank is filled from `Applications/CausalLM` only when it is empty,
  so it does not follow changes in the checkout. Upstream `main` has moved on
  since this branch's base (2026-07-30), with changes to `transformer.h`,
  `causal_lm.h`, Qwen2 and Qwen3 and new hooks such as
  `getLayerSlidingWindow`.
- `knowledge/causallm_kb.py` is written by hand from the headers, so it can
  drift from them.
- The bank still holds old generated rows (BERT and early Qwen3), and
  `generated/bert_for_masked_lm` is unused output.

**Small clean-ups**
- Leftover files: a screenshot at the workbench root and
  `extension/ai-compiler-workbench-0.3.1.vsix`.

**PR #4499 review: still open after 0.4.14** (0.4.14 fixed: the API key in VS Code's
secret storage, machine-only path/program settings and trusted workspaces only, no
package installs at run time, no key on a command line, LF line endings and
`.gitattributes`, unused npm dependencies, the API-key chat on LangChain 1.x, state keys
LangGraph dropped, and the Windows path test)
- License headers: done 2026-11-24 (0.4.15). Every `.py` has the SPDX Apache-2.0 line,
  the Samsung copyright and `@file` / `@brief` / `@author`; `package.json` has
  `"license": "Apache-2.0"`.
- Pylint: done 2026-11-24 (0.4.15). 0 messages on all 107 files with CI's own setup
  (pylint 2.12.2 on Python 3.10, one file at a time, default rcfile). Real fixes first
  (renamed short names, docstrings, import cycles, public cross-module helpers, wrapped
  lines); the remaining disables follow the agreed rules: size limits, optional or
  Windows-only lazy imports, broad-except boundaries with their reason, one line per
  test file, and names fixed by an outside API.
- Without torch the pipeline crashed on import (orchestrator -> compatibility -> the
  module-tree parser imported torch); fixed in 0.4.15, so the engine tests also pass
  on a machine without torch (as on CI).
- Test coverage: done 2026-11-24. 291 engine tests; 85% line + branch coverage and
  99.9% of functions (was 60% / 71%), above the reviewer's 80%.
- CI workflow running `tests/run_all.py` (`.github/workflows/`), then a clean branch
  without the `.vsix` and artifacts commits, force-pushed, with the PR title, body and
  review reply in the template's form.

**Later**
- Optimizations such as quantization, using the per-layer profile.
- The Android phone target: the same build plus the Android NDK, with the files
  pushed to the phone with `adb`.

---

### 9. Any laptop: x86 without AVX2 and 64-bit ARM

**Asked 2026-12-09:** make the workbench usable on any laptop, including ones without AVX
(Samsung, Dell and others). Decided: both kinds, x86 first; the nntrainer change goes in the
checkout as its own commit; ARM is tested by emulation on this PC with capped resources.

**Before:** every build needed AVX2, FMA and F16C (`meson.build` always adds
`-mavx2 -mfma -mf16c`), and preflight stopped any Docker engine that is not x86-64. That left
out Celeron and Pentium Silver N4020/N4500/N5100/N6000, older Pentium Gold, CPUs from before
2013, Snapdragon X laptops (Galaxy Book4 Edge, XPS 13 9345, Surface Laptop 7) and Apple
Silicon Macs.

#### 9.1 x86 without AVX2 (0.4.22)

**nntrainer, commit `14f39b5f` on the local branch `wb-x86-generic`** (not pushed):
`[build] Add an x86 build without AVX2 (-Dx86-simd=none)`.
- `meson_options.txt`: `x86-simd` (`avx2`, the default, or `none`).
- `meson.build`: with `none`, no AVX flags, `-DNNTR_X86_GENERIC=1`; FP16 and AVX-VNNI are
  refused.
- `cpu_backend/x86/avx2_impl_generic.cpp` (new): the `nntrainer::avx2` functions in plain C++.
  The rest of the x86 backend (OpenBLAS, the GGML fallback kernels) is unchanged, so the
  backend API stays the same. This replaces the plan's "fall through to the fallback
  backend", which lacks several functions the x86 backend has.
- `Applications/CausalLM/layers/mha_core.cpp`: the AVX-only paths have a plain C++ branch.
- The default build is unchanged: Qwen3 Verify max difference 0.00308, as before.

**Workbench:**
- Set Up Docker Build reads `/proc/cpuinfo` in the build container
  (`docker_host.detect_cpu`) and builds for it: `x86-avx2`, `x86-generic` or `arm64`
  (`knowledge/cpu_target.py`). The target is kept in `.workbench_cpu` in each build folder;
  when it changes, `meson configure` switches the build.
- Preflight shows the CPU and its build. A checkout without `x86-simd` on a CPU without
  AVX2 fails with a clear message.
- A run that dies with SIGILL (exit 132) says the build uses CPU instructions this computer
  lacks.
- `docs/SETUP.md`: "Which laptops work" table, speed and memory notes, troubleshooting rows.

**Checked** (this PC has AVX2, so CPUs without AVX were emulated with
`qemu-x86_64 -cpu Westmere`):
- The AVX2 build dies with SIGILL under Westmere (control).
- The generic build has no AVX instructions (objdump of the libraries and programs; the
  tokenizer's AVX code is only picked at run time).
- Verify under Westmere: Qwen3 max difference 0.00312, LFM2 0.000239. Verify training of
  LFM2 (2 steps) matches torch.
- Speed, Qwen3-0.6B, 6 CPUs: AVX2 build 391 ms prefill and about 6.5 tokens/s; generic
  build 851 ms and about 3.5 tokens/s. Same text.

#### 9.2 64-bit ARM (0.4.23)

**Workbench:**
- `docker/Dockerfile.build` installs Rust (`rustc-1.91`, `cargo-1.91`) on arm64 only.
- On arm64, Set Up builds the Hugging Face tokenizer library once with upstream's
  `Applications/CausalLM/tools/build_tokenizers_c.sh` into the build volume, and passes it
  with `-Dcausallm-tokenizer-lib`. The prebuilt one in the checkout is x86-64 only.
- ARM builds also use `-Denable-fp16=true` (CausalLM's ARM attention in `mha_core.cpp` calls
  nntrainer's FP16 GEMMs, as in upstream's Android builds) and `-Dwerror=false` (with
  iniparser built from `subprojects/`, KleidiAI's C files stop on `-Wmissing-include-dirs`).
  No nntrainer change was needed for ARM.
- A build's `.workbench_cpu` record holds the target and its options, so a build made with
  other options is reconfigured once by Set Up.
- Preflight accepts 64-bit ARM; on ARM the network check adds crates.io.
- Runner bundles are named after the build: `linux-aarch64[-kind]` on ARM, `linux-x86_64`
  as before on x86.
- `WORKBENCH_DOCKER_PLATFORM=linux/arm64` builds for another platform under emulation. Its
  image, container, volume, run images, host-side build copy, checkout record and self-test
  folder all get an `-arm64` suffix, so it never touches the PC's own build.

**Checked** (emulated on this PC, capped at 6 CPUs and 6 GB):
- Set Up built the tokenizer library and configured for `arm64`; nntrainer and CausalLM built
  (357 steps, 32 minutes under emulation).
- Verify: Qwen3 max difference 0.00308 (x86: 0.00308), LFM2 0.000238 (x86: 0.000239); tokens
  match.
- Verify training of LFM2 (2 steps): losses 4.507165 and 3.013151, as torch; every LoRA tensor
  within 1.5e-05; the adapter reloads exactly. Runner bundle `linux-aarch64-train`.
- Without i8mm (Apple M1, Snapdragon 7c/8cx): the Qwen3 harness passes on an emulated
  Cortex-A76 (dotprod, no i8mm) with the same result. Control: an `smmla` (i8mm) instruction
  stops with SIGILL there. In `libnntrainer.so`, i8mm instructions appear only in the quantized
  kernels (KleidiAI int4/int8 and GGML Q4_0/Q8_0), so the CPU check warns instead of failing.

**Still needed:** a check on a real Snapdragon X or Apple Silicon laptop. Emulation is too
slow for a real model.
