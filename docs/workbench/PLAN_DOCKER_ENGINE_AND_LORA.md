# Plan: Docker from the terminal, then LoRA fine-tuning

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

## Contents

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

## 0. Decisions

| Topic | Decision |
|---|---|
| CPU / GPU / NPU choice | Parked. The findings are in [section 4](#4-parked-cpu--gpu--npu-choice). |
| Backprop | LoRA fine-tuning on the training support of the `npu-lora-htp-training` branch (2026-12-06: "LoRA, then Claude backward"). |
| Order | Part B first (2026-12-06); part A parked. |
| Optimizations | Later, after this plan. |

---

## 1. Findings

### 1.1 Docker installed from the terminal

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

### 1.2 Backprop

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

## 2. Part A: Docker installed from the terminal

**Size:** small.
**Files:** `docker_host.py`, `preflight.py`, `codegen.py`, `webview/main.html`,
`docs/SETUP.md`, tests.

### A1. Engine kind

- Detect from `docker info` whether Docker is Docker Desktop, Docker Engine or
  rootless Docker Engine.
- The system check shows it, for example "Docker 29.x (Docker Engine)".

### A2. Instructions per kind

| Problem | Docker Desktop | Docker Engine |
|---|---|---|
| Not installed | Install Docker Desktop, or open the folder in VS Code's WSL window where Docker Engine is installed | Link to the Docker Engine install docs |
| Not running | "Start Docker Desktop" | `sudo systemctl start docker` |
| Not enough memory | Today's text (raise Docker Desktop's memory limit) | Close other programs or add RAM |

The compile hint and the Run section show the same kind-specific fix.

### A3. Permission denied

- Detected separately from "not running".
- The message: "Docker is running but this user may not use it".
- The fix shown: `sudo usermod -aG docker $USER`, then log out and back in.

### A4. No root-owned files on Linux

- On Linux and macOS only, commands in the build container run as the user's
  own uid and gid.
- When the container is first created, the build volume is given to the user
  once. A marker file in the volume stops it from repeating.
- Windows is unchanged.

### A5. Proxy on Linux Engine

- When a proxy is set and the engine isn't Docker Desktop,
  `--add-host=host.docker.internal:host-gateway` is added to the image build,
  the build container and the run container.
- Command lines on Docker Desktop stay unchanged.

### A6. Tests, docs, package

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

## 3. Part B: LoRA fine-tuning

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

### Step 0. Make the checkout buildable (done)

`Applications/CausalLM/meson.build` always compiles `xgrammar/cpp/*.cc` into `libcausallm.so`, and the
submodule was empty after the branch switch, so every Docker build failed. Fetched with
`git submodule update --init --depth 1 Applications/CausalLM/xgrammar` (AGENTS.md's first-time step);
tracked files unchanged.

### T1. Checker and code bank follow the training code (done)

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

### T2. Training readiness (done)

`training_readiness.py` → `review["training_readiness"]` (action `trainready`, also after Verify passes,
and a Review-tab section): every layer type with its backward pass, the LoRA / `FOR_TRAINING` wiring of
each hook (generated or inherited), `mha_core`'s training limits (sliding window, sink, soft-capping),
the loss mode (every position with tied embeddings, else the last token of packed sequences), the LoRA
targets the graph adapts, and whether the checkout can train at all.

**Checkpoint 1 (passed):** Qwen3 and Qwen2.5 ready; LFM2 blocked (`causal_conv1d` has no backward, no
wiring); Gemma3 blocked (`geglu`, soft-capping, sliding window).

### T3. Training runner (done)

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

### T4. Verify training against PyTorch (done)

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

### T5. Fine-tune UI, Run with the adapter, training profile (done)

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

### T6. Tests, docs, package (done)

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

### Stage 2. Claude writes missing backward passes (done for LFM2)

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

## 4. Parked: CPU / GPU / NPU choice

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

## 5. Risks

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

## 6. Verification

Every stage is checked with:
- the full engine test suite: the 205 tests that pass today plus the new ones,
  with the 1 known failure (a test that compares Windows paths with `/`);
- syntax checks on the extension and webview scripts;
- Docker runs: for part A, the system check, a Qwen2 run and the self-test are
  unchanged on Docker Desktop; for part B, as described in each step (T3, T4, checkpoint 3);
- the webview loaded in a headless browser on real data, with no page errors;
- `git status`, which must show changes only under `tools/agentic-ai-workbench`.

---

## 7. Order and checkpoints

Part B: step 0 → T1 → T2 → **Checkpoint 1** → T3 → T4 → **Checkpoint 2** → T5 → T6 →
**Checkpoint 3** (0.4.18, passed) → stage 2 (0.4.18) → LFM2 trains end to end (0.4.19, passed) →
the "make trainable" action (0.4.20, passed on LFM2) → the training code in the C++ Code tab and
its export (0.4.21). Part A (A1–A6 → **Checkpoint A**) is parked.

---

## 8. Other open work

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

## 9. Any laptop: x86 without AVX2 and 64-bit ARM

**Asked 2026-12-09:** make the workbench usable on any laptop, including ones without AVX
(Samsung, Dell and others). Decided: both kinds, x86 first; the nntrainer change goes in the
checkout as its own commit; ARM is tested by emulation on this PC with capped resources.

**Before:** every build needed AVX2, FMA and F16C (`meson.build` always adds
`-mavx2 -mfma -mf16c`), and preflight stopped any Docker engine that is not x86-64. That left
out Celeron and Pentium Silver N4020/N4500/N5100/N6000, older Pentium Gold, CPUs from before
2013, Snapdragon X laptops (Galaxy Book4 Edge, XPS 13 9345, Surface Laptop 7) and Apple
Silicon Macs.

### 9.1 x86 without AVX2 (0.4.22)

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

### 9.2 64-bit ARM (0.4.23)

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
