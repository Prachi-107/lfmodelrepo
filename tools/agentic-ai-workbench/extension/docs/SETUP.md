# Setting up the AI Compiler Workbench

## 1. Install the extension

In VS Code, open **Extensions** (`Ctrl+Shift+X`), click **`…` → Install from VSIX…**, and pick
`tools/agentic-ai-workbench/ai-compiler-workbench-<version>.vsix`. Reload the window when VS Code asks.

From a terminal you can run `code --install-extension <path-to-vsix>` instead.

## 2. Open the nntrainer folder

Open the nntrainer checkout with **File → Open Folder…**. The workbench writes its output, the code bank
and generated models under that checkout's `tools/agentic-ai-workbench/`. If you work in a different
folder, set `aiCompilerWorkbench.nntrainerRepoPath` to the checkout instead.

## 3. Python (automatic)

You only need some **Python 3.10 or newer** installed. Python 3.12 from python.org is a safe choice; on
Windows, tick *Add python.exe to PATH* in its installer.

When you first click **▶ Run Pipeline** or **Check Env**, the workbench offers to set up its own
environment:

* **Finding a Python.** It tries, in order:
  * the interpreter selected in VS Code's Python extension;
  * the Windows `py` launcher;
  * the standard install folders;
  * `python` / `python3` on PATH.

  It skips the Microsoft Store `python3` placeholder, and prefers 3.10–3.13, which torch publishes
  builds for on every platform.
* **Creating the environment.** It creates a virtual environment at
  `%LOCALAPPDATA%\ai-compiler-workbench\venv` on Windows, or `~/.local/share/ai-compiler-workbench/venv`
  elsewhere. Your other Python installs are not touched.
* **Installing packages.** It installs a CPU build of torch, then transformers, huggingface_hub and
  safetensors. Optional packages (LangChain, LangGraph) are attempted last; if they fail, the pipeline
  still runs.
* **Fallback.** If torch has no build for the first Python it found, it tries the next one.

It is a one-time download of about 1 GB. To use an environment you already have (for example a conda
env), set `aiCompilerWorkbench.pythonPath` to its interpreter.

## 4. Claude CLI (for C++ generation)

Sign in once by running `claude` in a terminal. If `claude` is not on PATH, the workbench uses the copy
bundled with the Claude Code VS Code extension. To use a specific one, set `aiCompilerWorkbench.claudePath`.
`claudeModel` picks the model (default `sonnet`), and `claudeCliTimeout` the time limit for one call
(default 900 seconds).

The **Chat** panel uses the same Claude CLI. Every question is sent with the latest run as context: the
model, the plan, review status, check and compile results, and the generated `.h`/`.cpp`. The chat also
remembers the last few turns, kept in `chat_history.json` in the output folder. It explains and advises
but never edits files; changes go through the Review tab.

**Optional Anthropic API key.** Without the Claude CLI, the chat can use an Anthropic API key instead, and
the key also enables suggestions for unsupported ops, Auto-Fix and the graph Focus fallback. Run
**AI Compiler Workbench: Set Anthropic API Key** (or **Clear Anthropic API Key**). The key is kept in VS
Code's secret storage and reaches the engine only through an environment variable. A key left in the old
`aiCompilerWorkbench.anthropicApiKey` user setting is moved there once. These extras need the optional
LangChain packages; the workbench never installs them by itself and shows the command that does.

## 5. Compiling generated code (optional)

The **Compile** button (Review tab, and next to the file tabs in the C++ Code tab) runs a compile check.
It compiles the generated `.cpp` files in syntax-only mode against the nntrainer checkout's headers. If an
nntrainer build exists (the workbench's own `tools/agentic-ai-workbench/nb`, or `build*/` in the
checkout), it uses that build's exact flags from `compile_commands.json`.

* **When the pipeline compiles:** only when nothing waits for review. Otherwise it skips compiling, and
  when you approve or accept the last waiting part you are asked whether to compile now.
* **On compile errors:** they are listed in the Review tab. **Fix with Claude** sends them back to Claude
  to correct the code.
* **In Docker:** when Docker is the build host (`buildHost` `docker`, or `auto` with Docker running and
  its build set up), the check runs in the Docker build container with its gcc-13 and the build's own
  flags. Then this computer needs no C++ compiler at all, and the pipeline goes on to Verify in Docker.
* **Otherwise it needs** a C++ compiler on this computer: `clang++` or `g++` on PATH, or on Windows Visual
  Studio Build Tools with the C++ workload. It is found even outside a Developer prompt (vswhere +
  `vcvars64.bat`). Or set `aiCompilerWorkbench.cxxCompiler`, which always compiles on this computer.

This is a compile check, not a build. **Verify** (next section) builds and runs the model.

## 6. Verify against Hugging Face

**Verify** builds the generated model and runs it next to Hugging Face. A pass is what makes approved
code **verified** in the code bank, the only kind the workbench reuses for other models.

1. **Set up the build once.** `aiCompilerWorkbench.buildHost` picks where it happens. The default,
   `auto`, uses Docker when it's running.
   * **Docker (recommended):** command palette → **AI Compiler Workbench: Set Up Docker Build**.
     * It builds an Ubuntu 24.04 image with gcc-13, like upstream's Ubuntu CI (`engine/docker/Dockerfile.build`,
       about 1 GB, built once).
     * It starts one build container with a Docker volume (`nntr-wb-<id>`) and the workbench folder
       mounted at `/wb`.
     * The checkout is **copied** into the volume, file by file. Later runs copy only what changed.
       Build scripts are converted to LF line endings on the way, because your checkout uses
       `core.autocrlf=true`.
     * Your checkout is never mounted, so the container can't change it. Results come back to the
       workbench folder only.
     * nntrainer is built in the volume, at `/work/src/build-wb`, like upstream's usual `builddir`.
       Building there is much faster than through a Windows mount. Copies of `build.ninja` and
       `compile_commands.json` are kept in `tools/agentic-ai-workbench/docker/build`.
     * See **Docker on any computer** below for the checks and tools that make this work everywhere.
   * **Native:** **AI Compiler Workbench: Set Up nntrainer Build**, or **⚙ Set up build** in the Review tab.
     * On Windows it uses MSVC with meson and `configurations/windows-native.ini`, into
       `tools/agentic-ai-workbench/nb`.
     * meson and ninja go into `tools/agentic-ai-workbench/.buildenv`.
   * Both builds use `-Denable-test=false`, because with tests on, meson re-extracts upstream's fixtures
     into `test/`.
   * Setup won't install things that live outside the workbench folder. If one is missing, it says so with
     the command to run:
     * git submodules: `git submodule sync && git submodule update --init --depth 1`
     * for Docker: Docker Desktop
     * for native Windows: Visual Studio Build Tools (C++), plus Rust for the tokenizer library
       (`winget install Rustlang.Rustup`, then `rustup default stable`)
2. **Verify** (Review tab) runs once nothing is waiting for review. With `aiCompilerWorkbench.autoVerify`
   on (the default), the pipeline also runs it after a passing compile check. It does four things:
   * It makes a tiny random-weight copy of the architecture (2 layers, hidden size 64) with
     transformers, and converts its weights with the generated `weight_converter.py`.
   * It compiles the generated `.cpp` and a test harness with the build's own flags, then links them
     against the build's libraries.
   * It runs upstream's `runFp32DifferentialChecks`
     (`test/unittest/models/causallm_test_utils.cpp`). That is the same rule the reference tests use:
     fp32 logits within 0.01 of Hugging Face, and all greedy tokens equal.
   * It shows the result in the Review tab: the largest logit difference and both token lists.
3. **The result:**
   * **Pass:** the approved parts become `verified` in the bank, and the next model with the same features
     reuses them without asking Claude.
   * **Mismatch:** the Claude-written parts become `failed verification`. **Fix with Claude** sends the
     numbers back. The new code needs review again before it is verified.
   * **Build errors, a crash, or a converter that fails on the tiny model** don't change the bank.
     Fix with Claude is offered for these too.

The tiny model's weights use `initializer_range` 0.2, and its norm weights and biases get noise. With the
usual 0.02 init and zero biases, attention is almost uniform and biases vanish. A wrong RoPE, a missing
bias or an ignored norm weight could then still match within 0.01.

Output: `generated/<model>/verify/` (fixture, harness, `gtest.json`).

### Docker on any computer

The Docker build is meant to work on any **x86-64** or **64-bit ARM** computer (Windows or macOS with
Docker Desktop, or Linux with Docker Engine).

#### Which laptops work

The brand (Samsung, Dell, HP, Lenovo, …) does not matter; the CPU does. **Check Docker Setup** has a
**CPU** line that names the CPU Docker runs on and the nntrainer build it gets.

| CPU | Examples | Works? |
|---|---|---|
| x86-64 with AVX2, FMA and F16C | Intel Core i3/i5/i7/i9 from 2013 on (4th gen "Haswell" and newer), Core Ultra, Intel N100/N200, AMD Ryzen | Yes: nntrainer's default x86 build |
| x86-64 without AVX2 | Celeron / Pentium Silver N4020, N4500, N5030, N5100, N6000; Pentium Gold before about 2020; Core CPUs before 2013 | Yes, with a checkout that has nntrainer's `x86-simd` option (`git apply tools/agentic-ai-workbench/patches/0001-x86-build-without-avx2.patch` adds it): **Set Up Docker Build** then builds with `-Dx86-simd=none` (no AVX instructions; slower, see below). On a checkout without the option the CPU check fails and says so |
| 64-bit ARM with NEON, dotprod and i8mm | Snapdragon X laptops (Galaxy Book4 Edge, XPS 13 9345, Surface Laptop 7), Apple M2 and newer | Yes: nntrainer's aarch64 build. **Set Up Docker Build** also builds the tokenizer library from its Rust crate once (the checkout's prebuilt is x86-64 only), which needs crates.io, builds with FP16 on (`-Denable-fp16=true`, as upstream's Android builds; CausalLM's ARM attention needs it) and turns off nntrainer's warnings-as-errors (`-Dwerror=false`: some of its ARM C files stop on a missing-folder warning otherwise) |
| 64-bit ARM without i8mm | Apple M1, Snapdragon 7c / 8cx | Yes for the workbench's FP32 models (Verify, Run, training): checked on an emulated Cortex-A76, which has dotprod but no i8mm. nntrainer's quantized kernels (int4, Q4_0, Q8_0) use i8mm and stop with "Illegal instruction" there; the CPU check warns |

* **Speed without AVX2.** Matrix products still go through OpenBLAS, which picks the best kernels the CPU
  has when it runs; the rest of nntrainer's kernels are plain C++. Expect Run to be noticeably slower than
  on an AVX2 laptop of the same class.
* **Memory.** 8 GB of RAM is the practical minimum: Docker Desktop gets about half of it, enough for the
  build and for models up to about 0.6B parameters. 16 GB is comfortable.
* **The build follows the CPU.** The build records the CPU it was made for (`build-wb/.workbench_cpu`).
  If the volume ends up on a computer with another CPU, **Set Up Docker Build** reconfigures the build
  (and the per-layer timing build) for it; the next Verify or Run rebuilds the libraries and the runner.
  The runner bundle of an ARM build is `deploy/linux-aarch64` (x86-64: `deploy/linux-x86_64`).
* **Python on Windows on ARM.** Verify computes its reference with PyTorch in the workbench's Python
  environment on the host, not in Docker. Install the ARM64 Python 3.12 from python.org; if pip finds no
  PyTorch wheel for it, the x64 Python also works under Windows' x64 emulation, more slowly.
* **Building for another CPU type (advanced).** Set `WORKBENCH_DOCKER_PLATFORM=linux/arm64` (or
  `linux/amd64`) before starting VS Code to build and run for that CPU type under Docker's emulation, for
  example to try the ARM build on an x86 PC. Everything is several times slower. The image, container and
  volume get their own names (`…-arm64`), and so do the host-side copies under `docker/`
  (`build-arm64`, `src_manifest-arm64.json`, `selftest-arm64`), so the PC's own build is not touched;
  Clean Up treats them apart.

* **System check.** Command palette → **AI Compiler Workbench: Check Docker Setup**. It also runs by itself
  before Set Up Docker Build, Verify and Run in Docker, and stops a step only for what that step needs.
  It checks: Docker installed and running, that it builds for x86-64 or 64-bit ARM, the CPU (see above),
  Docker's memory and CPUs, free disk (here and inside Docker), the git submodules, the Python packages,
  the Claude CLI, the proxy, whether Docker Hub, the Ubuntu servers and Hugging Face (and crates.io on
  ARM) can be reached, how much the workbench keeps in Docker, and the last self-test. Each problem comes with a fix. The Review tab shows the last result under
  **Docker setup**.
* **Memory.** Builds run as many parallel compiles as Docker's memory allows (one per 1.5 GB, at most one
  per CPU). If the compiler is still killed for lack of memory, the build retries once with half the
  jobs, then says to give Docker more memory. Below 6 GB the system check warns. On Windows with the WSL 2
  backend, Docker's memory is set in `%UserProfile%\.wslconfig` (`[wsl2]` → `memory=12GB`, then
  `wsl --shutdown` and restart Docker Desktop).
* **Proxy.** `HTTP_PROXY` / `HTTPS_PROXY` / `NO_PROXY` from the environment, or VS Code's own `http.proxy`
  / `http.noProxy`, are passed to the Docker image build and the container. A proxy on `localhost` is
  reached as `host.docker.internal`. Passwords in a proxy URL never appear on a command line or in a log.
* **Same image for everyone.** `engine/docker/Dockerfile.build` pins the Ubuntu base image by digest; the
  image tag is the Dockerfile's hash, so a change rebuilds it once. Your build in the volume is kept.
* **Self-test.** **AI Compiler Workbench: Run Docker Self-Test** proves the whole Docker path once: the
  system check, the build setup, a full `ninja -C /work/src/build-wb` (every target), then upstream's own
  tiny Qwen3 reference test (`unittest_causallm_qwen3_reference.cpp`) against Hugging Face, fp32 within
  0.01. No Claude call and no model download. The fixture is unpacked only inside Docker, never into your
  checkout. Result: `tools/agentic-ai-workbench/docker/selftest/` (`result.json`, `log.txt`). The first
  run takes a while because of the full build.
* **Clean Up Docker.** **AI Compiler Workbench: Clean Up Docker** lists what the workbench keeps in Docker
  with sizes, then removes either **Old images only** (build images of an earlier Dockerfile, run images
  older than the newest one of each model; the build stays) or **Everything** (also the build container
  and its volume; the next Docker step sets the build up again). It asks before removing anything.

## 7. Build, run and profile on a device

Once a model has passed Verify, it is run with its **real** weights and profiled:

* **Automatically in the pipeline** (`aiCompilerWorkbench.autoProfile`, on by default): after Verify passes,
  the pipeline waits for its background weight download and then does everything below with the **Run**
  settings. When it can't, one log line says why (Verify did not pass, Docker is not running, the weights
  are not on this computer, the model does not fit Docker's memory, or the setting is off).
* **By hand:** **Build, Run & Profile on a device** (Review tab), or the command
  **AI Compiler Workbench: Build, Run & Profile Generated Model**.

1. **Weights.** It uses the model's Hugging Face safetensors already on this computer: the local folder,
   the pipeline's download for this model (`.ai_compiler_cache/<model>/weights`, or `.w/<short id>` on
   Windows), or the weights of the last run. If there are none, it asks before downloading them into
   `tools/agentic-ai-workbench/.w`. They are converted by the generated `weight_converter.py`, and the
   result, `generated/<model>/run/model/nntr_<model>_fp32.bin`, is reused while nothing changes.
   Before anything slow, the memory the run needs is estimated from the checkpoint's tensor shapes
   (FP32 weights × 1.15, the KV cache and 0.4 GB; Qwen2.5-0.5B: 2.7 GB estimated, 2.6 GB measured). If it
   can't fit in Docker's memory, or in the **Memory** limit you set, the run stops there and says so.
2. **Build in Docker.** A small runner app is compiled with the Docker build's flags. It is modelled on
   upstream's `Applications/CausalLM/main.cpp`, with the chat template and the generated class.
3. **Load it on the device.** For **This PC**, the runner and its libraries
   (`generated/<model>/deploy/linux-x86_64`) become a runtime image,
   `nntr-workbench-run:<model>-<hash>`, on this computer. The weights are copied once per version into
   Docker's storage and read from there (reading them through the Windows mount took about a minute).
   A run the out-of-memory killer stops (exit 137) is reported as "ran out of memory", with the numbers.
4. **Run and profile.** The image runs the prompt *Runs* times. The Review tab and the **Profiler**
   panel show:
   * the generated text;
   * prefill and generation tokens/s, total time, peak memory and load time for each run;
   * earlier runs, for comparison.

   **CPUs** / **Memory** (for example `2` and `4g`) limit the container, to imitate a smaller device.
5. **Per-layer timing.** This is on by default: the **Per-layer timing** box in the Run section, and
   `aiCompilerWorkbench.autoProfilePerLayer` for the pipeline. After the measured runs, the model runs
   once more against a second nntrainer build with its profiler on, and every layer is timed.
   * **Phases.** A run reads the whole prompt in one call, then makes one call per generated token. Each
     layer's time is kept apart for the two, and every view has a **Whole run / Prompt / Generating**
     switch. Reading the prompt is limited by computation; generating, by reading the weights from memory.
   * **The Profiler panel** shows the time per layer type, then the slowest single layers (for example
     `output_of_causallm (tie_word_embeddings)`, the output head that turns the last hidden state into a
     score for every word).
   * **The per-layer view** opens from the **⤢ All N layers + block map** button, in the panel or in the
     Run section:
     * **Table.** Every layer, in the order it ran: its type, its decoder block, the prompt call's ms, ms per
       generated token, the total and its share. Click a column to sort, filter by type or name, and use
       **Show all** for more than the top 40. The 5 slowest layers are marked ●.
     * **GB/s.** For the layers with at least 1 MB of weights: the weights (read once per generated token,
       sizes from the checkpoint) divided by the time per token. When every weight layer reaches about the
       same GB/s, the time is set by memory speed, not by a slow layer.
     * **Block map.** The decoder blocks (rows) by the layers in a block (columns: `wq`, `ffn_up`, ...),
       coloured by time per call. A square outlined in amber is more than 1.5× the same layer's median over
       the blocks, by at least 1% of the call: one block is slower than the others. (The prompt is a single
       call per layer, so smaller gaps are mostly noise.) Click a square to find its row in the table. Below
       the map, **Outside the blocks** lists the layers that aren't in a block, such as the output head.
   * **Overlap.** nntrainer times each layer type and each layer, and these overlap. Shares are computed
     within the types and within the layers, so nothing is counted twice.
   * **Accuracy.** The profiled run is slower than the normal build. Compare layers by their shares, not
     by their ms. The tokens/s shown come from the normal runs.
   * **First time.** nntrainer is built with its profiler on (`-Denable-profile=true`). Docker sets up
     that second build in the same volume (`/work/src/build-wb-prof`, mirror
     `tools/agentic-ai-workbench/docker/build-prof`); this takes about as long as the first normal build.
     Its runner and image are separate (`deploy/linux-x86_64-prof`, `nntr-workbench-run:<model>-prof-<hash>`).
   * **Disk.** If the profiled run's prompt takes far longer than in the measured runs (the weights were
     read from disk), it is timed once more.

### Compute: CPU, NVIDIA GPU or a phone

The model's C++ is the same everywhere. The device is a build option plus the environment it runs with.

| Compute | Where | Status |
|---|---|---|
| CPU | this PC, in Docker | everything above |
| NVIDIA GPU (CUDA) | this PC, in Docker (`--gpus all`) | Verify and Run |
| GPU (OpenCL: Intel Xe / Arc) | a Linux PC, in Docker | set up only: it needs 4-bit weights, which the workbench does not make yet |
| Android phone CPU | the phone, with `adb` | Run and LoRA training, from a bundle built in Docker |
| Snapdragon NPU (8 Elite, 8 Elite Gen 5) | the phone, with `adb` | the same bundle started with `npu`; it needs Qualcomm-side libraries you bring |

**NVIDIA GPU.**

Needs:
- an NVIDIA driver;
- Docker Desktop with WSL 2 (Windows), or the NVIDIA Container Toolkit (Linux);
- an x86-64 CPU with AVX2.

Steps:
1. **Check Docker Setup**. Its **GPU** line must name the GPU.
2. Review tab, **Verify on GPU**. The first time, this builds a CUDA image (+1.8 GB) and nntrainer
   for CUDA (`/work/src/build-wb-cuda`, about 5 minutes at 4 jobs). The CPU's Verify result stays as
   it is.
3. In **Build, Run & Profile**, set **Compute: NVIDIA GPU (CUDA)**.

From a terminal: `codegen_review <review.json> verify|run --device gpu-cuda`, or set
`WORKBENCH_DEVICE=gpu-cuda`.

Limits:
- With the workbench's FP32 weights under Docker Desktop on Windows, the GPU reads the weights over
  PCIe every token. It can be slower than the CPU: Qwen3-0.6B gave 2.7 tok/s on an RTX 4060 Laptop
  GPU, against 6.4 on the CPU. The fast path needs 4-bit weights.
- **Run with an adapter** always uses the CPU.

**Android phone (CPU or NPU).** A Docker image can't run on Android, so the workbench builds a folder
to push with `adb`. From `tools/agentic-ai-workbench/extension/engine`:

```
python -m agents.android_bundle setup                               # once: NDK r26d image + upstream's build_android.sh
python -m agents.android_bundle ../../generated/<model>/review.json # the bundle
```

The bundle needs:
- Verify passed;
- the converted weights from a PC Run;
- about 6 GB of free disk;
- internet (the NDK, Rust crates, OpenBLAS).

It goes to `generated/<model>/deploy/android-arm64-v8a/`. That folder's `README.md` has every `adb`
command for that model: copy, run, train, pull the adapter back, and the NPU libraries. A training run
pulled from the phone comes back with `android_bundle <review.json> import <folder>`; then **Run with an
adapter** can use it on the PC. The plans document (`docs/workbench/WORKBENCH_PLANS.md`, "How to run on
a GPU or a phone") has the same steps.

On the phone:
- `run_on_phone.sh npu` without a prompt uses a built-in prompt of about 130 tokens. The NPU only
  takes a prompt of 64 tokens or more, and the script says when one was shorter.
- nntrainer writes its messages (a library that did not load, work the NPU sent back to the CPU) to
  the phone's log, not to the output. The scripts save that log next to the output and show the
  lines that matter.
- The build uses 4 OpenBLAS threads, upstream's advice for NPU training. If generation on the phone
  is slow, set `WORKBENCH_ANDROID_OPENBLAS_THREADS=1` and run both commands again: the build is
  redone with one thread.

Settings: `autoProfile` (on), `autoProfilePerLayer` (on), `runMaxNewTokens` (64), `runRepeats` (3), `runCpus`, `runMemory`, `buildHost`.

## 8. Fine-tuning (LoRA)

A verified model can be fine-tuned with LoRA in Docker on this PC. The base weights stay frozen; small
`loraA` / `loraB` matrices next to each adapted `fully_connected` layer are trained and saved on their own,
as an adapter. This needs an nntrainer checkout that can train: one with `Transformer::initializeForTraining`
and LoRA in the core `fully_connected` layer (first in the `npu-lora-htp-training` branch). On a checkout
without it, the Review tab says so and nothing below is offered.

Everything is in the Review tab, in this order:

1. **Training readiness** runs by itself after Verify passes (or **▶ Check**). It lists every layer the
   model uses and whether it has a backward pass (`calcDerivative`, plus `calcGradient` for a layer whose
   weights train), and checks the graph code's training wiring:
   * each `fully_connected` takes the LoRA properties (`hasLoRA` / `appendLoRAProps`) or is frozen;
   * `mha_core` gets only `{q, k, v}` when `FOR_TRAINING` (with the KV-cache inputs its backward pass
     returns at once and the gradient silently stops);
   * `mha_core`'s training path has no sliding window, attention sink or soft-capping.

   A layer without a backward pass (LFM2's `causal_conv1d`, Gemma's `geglu`, MoE layers) makes the model
   "not ready", with the reason; the Claude CLI can write one (step 6). So does a layer whose
   `calcDerivative` reads its inputs when nntrainer no longer keeps them in training (LFM2's
   `custom_multiply`: the input gradient may share the input's buffer, so the gradient would be computed
   from overwritten memory) unless it keeps its own copy. A layer the graph creates only for inference
   (`createLayer(FOR_TRAINING ? "x_train" : "x", ...)`) is ok: its row names the training variant. The
   loss is the next token at every position when the embeddings are tied, else the last token of each
   packed sequence.
2. **Fine-tune (LoRA) → ▶ Verify training** (a few minutes) checks the training code before any real
   training:
   * It builds Verify's tiny random copy of the model and runs 2 LoRA steps on 8 fixed tokens in nntrainer
     (Docker), with random non-zero `loraB` so the gradients reach both matrices. It then resumes from the
     adapter saved after step 1 and runs step 2 again.
   * The same steps run in PyTorch in float64, on the Hugging Face model with the same LoRA added by hand and
     Adam written exactly as nntrainer's `adam.cpp` (a large epsilon, so the update follows each gradient's
     size, not only its sign).
   * **Pass:** the loss within 1e-4 (relative) at every step and after resuming; every `loraA` / `loraB`
     after each step within 1e-3 of the size of its update; the adapter saved before training loads back
     unchanged; no weight other than LoRA trains.
   * **Controls:** three wrong references must each fail the same comparison: a 5% higher learning rate,
     alpha + 1, and one adapted layer left out. If one passes, the result is "inconclusive": the check could
     not tell a wrong step from a right one.
   * The result holds until the generated code or the training runner changes; then the check runs again.
3. **Fine-tune** (enabled once the check passed for these files):

   | Setting | Default | Note |
   |---|---|---|
   | Data | the built-in sample text | `.txt` / `.md` (paragraphs) or `.jsonl` (`text`, `prompt` + `completion`, or `messages`) |
   | Targets | every layer the graph code adapts | for example `wq,wv` |
   | Rank / Alpha | 8 / 16 | |
   | Learning rate | 1e-4 | Adam |
   | Epochs / Steps | 1 / 0 | Steps: at most this many per epoch; 0 = all the data |
   | Seq len / Batch | 64 / 1 | `mha_core`'s backward pass is single-threaded: keep these small |
   | CPUs / Memory | no limit | as in the Run section |
   | Per-layer timing | off | trains against the profiling build (slower steps) |

   * The data is tokenized on this computer with the model's own tokenizer and packed into windows of
     *Seq len* tokens without padding; every 10th window is kept for validation once there are enough.
   * Before anything slow, the memory is estimated (FP32 weights loaded twice, the activations of every
     layer, the logits; Qwen3-0.6B at seq 64: 6.4 GB estimated, 4.7 GB measured). If it can't fit, the run
     stops and says so.
   * The training runner is built in Docker like Run's runner (`deploy/linux-x86_64-train`, image
     `nntr-workbench-run:<model>-train-<hash>`).
   * While it trains, the loss of every step is drawn live (hover or use the arrow keys for a step's value;
     a NaN step breaks the line and is marked).
   * **Results:** the loss chart, first / last / lowest loss, ms per step, tokens/s, peak memory against the
     estimate, the loss and validation loss per epoch, and earlier fine-tunes.
   * **Adapter:** `generated/<model>/train/runs/<id>/lora_adapter.bin` (raw FP32, in graph order) with
     `lora_adapter.json` (model class, rank, alpha, targets, every tensor's name and size, sha256). The last
     5 runs are kept.
4. **▶ Run with this adapter** runs the base model with the adapter loaded, with the Run section's prompt.
   Before loading, the adapter is checked against its `lora_adapter.json` (size, sha256, model class), and
   the runner checks the list of tensors against its own graph: a raw adapter that does not fit would
   otherwise be read silently into the wrong places. The answer is shown next to the base model's answer
   for the same prompt. (This runner is its own bundle, `deploy/linux-x86_64-lora`.)
5. **Per-layer timing of a fine-tune** (the box above): every layer's forward, backward (`calcDerivative`)
   and weight-gradient (`calcGradient`) time over the run, the slowest layers of the backward pass, and
   **⤢ All N layers + block map**, whose switch is **Whole step / Forward / Backward / Weight gradients**.
6. **A layer without a backward pass** (Training readiness → **✎ Write backward (Claude)**, Docker): the
   Claude CLI writes a training subclass of the layer, `<type>_train_layer.h` / `.cpp` in the generated
   model's `layers/` folder, registered as `<type>_train`. Its `forwarding(training)` computes the whole
   sequence, and it adds `calcDerivative` / `calcGradient`. Upstream's layer is not changed.
   * A gtest the workbench generates for any layer builds it from what its `finalize()` requests and runs
     in Docker against the nntrainer build:

     | Check | Passes when |
     |---|---|
     | `finalize()` and `supportBackwarding()` | the layer builds and says it can train |
     | `forwarding(training)` = `incremental_forwarding(0, T)` | the training forward equals the inference path (which Verify compared with Hugging Face) within 1e-5 |
     | `calcDerivative` vs finite differences | every input gradient within 2e-3 + 2% of central differences of sum(y · dy) |
     | `calcGradient` vs finite differences | the same for each weight that trains (skipped when every weight is frozen) |
     | `calcDerivative` with dx in x's overwritten buffer | the same dx when it shares x's buffer and that buffer holds other data (nntrainer writes each input gradient there) |

   * A failed check goes back to Claude with the wrong values and their positions (at most 3 attempts).
     Claude may add `<type>_train_check.json` (input shapes, properties) when the default shape, one
     1×1×5×6 input, does not fit the layer.
   * A layer whose backward pass reads freed inputs gets its own task: keep a copy of each input it
     reads (`requestTensor` with `ITERATION_LIFESPAN`) and compute from the copy.
   * A `final` upstream layer cannot be derived from: Claude writes a `nntrainer::Layer` that holds the
     upstream layer as a `base_` member and forwards inference (`setProperty`, `finalize`,
     `incremental_forwarding`, `exportTo`, `setBatch`) to it. A `#define final` trick is rejected.
   * The result waits for your **✔ Approve** (of these exact files: a change needs a new check) or
     **✖ Reject**. Until the graph creates `<type>_train` when `FOR_TRAINING`, the layer still blocks
     training, and readiness says so.
   * Approved files join the build: compile, Verify, Run and Train add the approved
     `layers/<type>_train_layer.{h,cpp}` (unchanged since the check) to the model's sources and
     `include_directories('.', 'layers')`. An edited or unapproved file is left out.
   * LFM2 on `npu-lora-htp-training`:
     * `causal_conv1d`: passed on the first attempt (dx within 4e-6 of finite differences, the training
       forward identical to inference).
     * `custom_multiply` (its backward reads freed inputs, and the class is `final`): a wrapper that keeps
       both inputs passed on the first attempt (dx within 4.5e-6, exact with dx in x's overwritten
       buffer, where upstream's pass is wrong in 96 of 96 values).
     * With the graph edited for training (LoRA on `wq`/`wk`/`wv`/`wo`, `conv_in_proj`/`conv_out_proj`
       and the FFN; norms and the conv weights frozen; `mha_core` gets `{q, k, v}`; both `_train` layers
       when `FOR_TRAINING`), Verify passed (max |diff| 2.38e-4), Verify training matched PyTorch (loss
       diff 4e-7, 24 tensors within 1.5e-5) and a 30-step fine-tune of LFM2-350M took the loss from
       4.92 to 0.046 with no NaN, at 2.8 GB peak.
7. **A whole-model copy without the training wiring** (Training readiness → **✎ Make trainable
   (Claude)**, shown for LFM2, Gemma4 and other models copied whole from upstream). A generated model
   gets the LoRA wiring from the TRAINING rules; a copy is upstream's code, so the Claude CLI edits it:
   * Claude gets the problems readiness lists, the approved training variants (step 6) with their
     headers, what the edit cannot fix (a layer still without a backward pass, `mha_core`'s limits),
     this checkout's own `Transformer::createAttention` / `createMlp` / `createTransformerDecoderBlock`
     and `CausalLM::buildLmHeadOutput` as the pattern, and the copy's files.
   * The rule: inference does not change. Every change is inert when `LORA_RANK` is 0 and
     `FOR_TRAINING` is false (`hasLoRA(...)`, `LORA_RANK > 0`, `FOR_TRAINING ? ... : ...`); every layer,
     name and property stays.
   * Each reply is checked before you see it: readiness on the proposed files finds nothing the edit
     should have fixed and nothing new; each training variant it creates is included and registered;
     the files compile in the Docker build. Failures go back to Claude (at most 3 attempts).
   * The result is a proposal with its diff: the model's files do not change until you click
     **✔ Apply** (or **✖ Discard**). Apply keeps the replaced files for **↶ Undo**, marks the copied
     parts accepted by you, and resets compile and Verify. Then **Compile**, **Verify** (inference still
     matches Hugging Face) and **Verify training** (the training path matches PyTorch) run again.
   * Readiness also checks what this edit has to add to a copy: a weight created through a variable
     type (`createLayer(embedding_type, ...)`) must be frozen, and an LM head the copy builds itself
     (`output_of_causallm`) needs `full_sequence` when the embeddings are tied. A comment that mentions
     `"trainable"` does not count.
   * LFM2 on `npu-lora-htp-training`, from upstream's copy without the wiring (10 problems listed):
     * the edit passed on attempt 2 (+120 −80 lines). Attempt 1 did not compile (the copy's stale
       `#include <swiglu.h>`), and the compile error went back to Claude;
     * readiness afterwards: ready, nothing left that the edit cannot fix;
     * after Apply: Compile passed, Verify passed (max |diff| 2.38e-4, the same argmax) and Verify
       training matched PyTorch (loss diff 4e-7, update within 1.5e-5, the 3 broken controls caught);
     * Claude gives `conv_in_proj` / `conv_out_proj` the LoRA names `ffn_up` / `ffn_down` (the TRAINING
       rule "another projection uses the closest of these names"), so `trainTargets` with `ffn_up` or
       `ffn_down` also adapts the conv projections.
8. **The training code, to read or to take away.**
   * The **C++ Code** tab shows the model's files, then the backward passes written for it (`layers/`),
     then the training program `train_<model>.cpp`, the C++ that Fine-tune builds. The workbench makes
     that program for each fine-tune, so it has no **Open** button; export it to keep a copy.
   * **⤓ Export training code** (Training readiness, once it says ready) writes
     `generated/<model>/training_export/`, everything to build and train without the workbench:

     | File | What it is |
     |---|---|
     | the model's `.h` / `.cpp`, `layers/` | the graph code with its training wiring, the approved backward passes |
     | `train_<model>.cpp` | the training program |
     | `meson.build` | builds `train_<model>` inside nntrainer: copy the folder to `Applications/CausalLM/train_<model>` and add `subdir('train_<model>')` at the end of `Applications/CausalLM/meson.build` |
     | `weight_converter.py` | the Hugging Face weights → `model/nntr_<model>_fp32.bin` |
     | `prepare_data.py`, `train_defaults.json` | tokenizes a data file into what the program reads; the model's loss and LoRA targets, the last fine-tune's settings |
     | `model/` | `config.json` (as upstream's C++ reads it), `nntr_config.json`, the tokenizer |
     | `data/` | the last fine-tune's data, when there was one |
     | `README.md`, `export.json` | the steps; what was exported and which checks had passed on it |

   * The program runs as `train_<model> <model folder> <data folder> <adapter folder>` and saves
     `lora_adapter.bin` after every epoch.
   * Adding the `subdir()` line makes meson configure again, and `libcausallm` rebuilds once (about
     30 files). With little memory (Docker Desktop's default VM has 8 GB), limit the jobs:
     `ninja -j4`. One compile job per core can stall the VM.
   * Verify and Verify training are recorded in the export (README.md, export.json), not required.
   * Exporting again replaces only the files the last export wrote. Weights and adapters you put in
     the folder stay. A file you edited stops the export instead of being overwritten.
   * `prepare_data.py` is the workbench's own data code (`knowledge/train_data.py`). It needs only
     `transformers` (for the tokenizer).
   * Checked on LFM2 (the Make trainable copy), following the README in a container with a copy of
     the Docker build:
     * `prepare_data.py` ran outside the workbench (3 windows of 32 tokens);
     * the folder, with its one `subdir()` line, built `train_lfm2` (40 steps, 65 s at `-j6`);
     * 3 steps on the real LFM2-350M weights: loss 7.17 → 4.99 → 6.24, no NaN, peak 2.8 GB, and a
       12 MB `lora_adapter.bin`.

Also: the command **AI Compiler Workbench: Fine-Tune Generated Model (LoRA, Docker, this PC)** starts a
fine-tune with the settings' defaults.

Settings: `trainEpochs` (1), `trainLearningRate` (1e-4), `trainRank` (8), `trainAlpha` (16), `trainSeqLen`
(64), `trainBatchSize` (1), `trainMaxSteps` (0), `trainTargets`, `trainCpus`, `trainMemory`, `trainPerLayer`.

## 9. Models already on your computer

A plain folder from `save_pretrained` or a manual download works without downloading anything. It needs:
`config.json`, the `*.safetensors` weights, and the tokenizer files. You can:

* click **📁** and pick the folder; the bar shows what is in it (architecture, weight size, parameter count,
  tokenizer), or what is missing;
* paste the folder path into the model box. Quotes around it are fine.

A run from a folder is fully offline. Nothing is sent to or fetched from the Hugging Face Hub. GGUF-only
folders are not supported yet.

**⚡ Check only** (also *Check Model Only* in the command palette) is the quick look. It reads only
`config.json` and the tensor headers (names and shapes), then runs the checklist, writes the plan and
generates the C++. The model is never loaded into memory, so it suits big models. For a Hub id it downloads
only the config and the safetensors headers. It builds no graphs; a full **Run** does that.

## If something fails

The **AI Compiler Workbench** output panel shows every command and its output. Common fixes:

| Message | Fix |
|---|---|
| No Python 3.10 or newer was found | Install Python 3.12, then click **Check Env** again |
| no working venv module | Debian/Ubuntu: `sudo apt install python3-venv` |
| torch has no build for Python 3.x | Handled automatically when another Python is installed; otherwise install Python 3.12 |
| Windows path-length limit | Enable long paths (Settings → System → For developers), or set `aiCompilerWorkbench.venvPath` to a short folder such as `C:\wbenv` |
| network problem | Check the connection / proxy. `HTTPS_PROXY` (or VS Code's `http.proxy`) is honoured by pip, the downloads and Docker |
| Claude Code CLI not found | Install Claude Code and run `claude` once, or set `aiCompilerWorkbench.claudePath` |
| No C++ compiler found (Compile) | Install Visual Studio Build Tools with the C++ workload or `winget install LLVM.LLVM` (Windows) / install `g++`, or set `aiCompilerWorkbench.cxxCompiler` |
| Verify: "the workbench's nntrainer build is not set up yet" | Run **Set Up nntrainer Build** once |
| Set Up nntrainer Build: "git submodules" missing | `git submodule sync && git submodule update --init --depth 1` in the checkout |
| Set Up nntrainer Build: "path_too_long" | Enable long paths (Settings → System → For developers), or move the checkout to a shorter folder |
| Verify: fixture_failed with "auto_map" | Models with custom Hugging Face code are not verified yet (built-in transformers architectures only) |
| Docker is installed but not running | Start Docker Desktop, then try again |
| Docker setup check: "not x86-64 or 64-bit ARM" | The Docker build supports x86-64 and 64-bit ARM computers only |
| Set Up Docker Build: "the tokenizer library did not build" (ARM) | It needs crates.io once: check the connection or `HTTPS_PROXY`, then run **Set Up Docker Build** again |
| Docker setup check, CPU: "has no AVX2 …, which this nntrainer checkout's x86 build always uses" | Add the option to the checkout: in the nntrainer checkout run `git apply tools/agentic-ai-workbench/patches/0001-x86-build-without-avx2.patch`, then **Set Up Docker Build** again (see **Which laptops work**) |
| "the program used a CPU instruction this computer does not have (SIGILL)" | The build was made for another CPU (an AVX2 build on a CPU without AVX2): run **Set Up Docker Build** again |
| "the compiler ran out of memory in Docker" | Give Docker more memory (see **Docker on any computer**), then try again |
| Run: "needs about X GB of memory to run" | Give Docker more memory, raise or clear `runMemory`, or use a smaller model |
| Docker setup check: old images can be freed | **Clean Up Docker** → Old images only |
| Docker self-test failed | Read `tools/agentic-ai-workbench/docker/selftest/log.txt`; the failing stage is named in the message |
| Run: "verify the model against Hugging Face first" | Click **Verify** in the Review tab; only verified code runs with real weights |
| Run: the weights are not on this computer yet | Accept the download prompt, or run the pipeline on the model folder first |
| Pipeline: "Profiling skipped: …" | The rest of the line says why; fix that, or use **Build, Run & Profile** in the Review tab |
| "Per-layer timing did not run: the runner printed no per-layer report" | The profiling build is not in use; run **Set Up Docker Build**, then tick **Per-layer timing** again |
| Weight download: `[Errno 2] ... .incomplete` | Windows path-length limit. Fixed in 0.4.3 (weights go to a short `.w/` folder); enabling long paths also works |
| Training readiness: "This nntrainer checkout cannot train" | Check out a branch with LoRA training (`Transformer::initializeForTraining`), then **Check** again |
| Training readiness: "calcDerivative throws: no backward pass" (or "is empty") | That layer cannot train on this checkout yet. Click **✎ Write backward (Claude)** under it (section 8, step 6) |
| Write backward: "did not pass after 3 attempt(s)" | Read the failed checks (the wrong values and their positions) and the files, then **↻ Write again** |
| Write backward: "the files ... changed after the check" | The files were edited after the check: **↻ Write again** (or check them again) before approving |
| Training readiness lists wiring problems in a model copied from upstream (LFM2, Gemma4) | Click **✎ Make trainable (Claude)** (section 8, step 7), read the diff, then **✔ Apply** |
| Make trainable: "the model's files changed since the proposal" | The files were edited after Claude's proposal: **↻ Make again** |
| Make trainable: "undo would lose those changes" | The files were edited after Apply: undo by hand from `.codegen/make_trainable/before/` |
| Export training code: "these exported files changed since the last export" | You edited a file in `training_export/`: move it away (or delete it), then export again |
| Export training code: "would overwrite files it did not write" | A file of yours has the name of one the export writes (often `data/` from `prepare_data.py`): move it away; keep your own data in another folder (`--out my_data`) |
| Export training code: "Not exported: check its training readiness first" | The model's files changed since Training readiness ran: **↻ Check again**, then export |
| Fine-tune: "check a training step against PyTorch first" | Click **Verify training**; after a change to the generated code or the runner it runs again |
| Verify training: "inconclusive" | The steps were too small to tell a wrong reference from the right one; report it with `generated/<model>/verify_train/spec.json` |
| Fine-tune: "needs about X GB of memory (estimate)" | Lower **Seq len** or **Batch**, or give Docker more memory |
| Fine-tune: the loss became NaN | Lower the learning rate |
| Run with the adapter: "the adapter does not fit this graph" | The model's graph changed since the adapter was trained: fine-tune again |

To start over, delete the venv folder and click **Check Env**.
