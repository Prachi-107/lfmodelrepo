# npu-lora-htp-training: a reading guide

This checkout is on the local branch `npu-lora-htp-training`, made on
2026-12-06 from github.com/b-saianirud/nntrainer, branch
`npu-lora-htp-training`, at commit 5dd5a5f9 (2026-11-19, by b-saianirud).

- **Based on:** origin/main 22978a69 (2026-11-16).
- **The branch's own changes:** 20 commits, 72 files, about 8,500 lines added.
  The rest of the tree is upstream main at that point.
- **The workbench:** `tools/agentic-ai-workbench`, `docs/workbench` and
  `.github/workflows/workbench_engine_tests.yml` are untracked files on this
  branch; their content is unchanged.
- **The previous state:** `pr-4354` (56f6a761) is unchanged. Its uncommitted
  workbench changes are also kept in `git stash` ("workbench working-tree
  changes on pr-4354 ...").

## Submodules

`Applications/CausalLM/xgrammar` is new on this branch and its folder is
empty: `git submodule update --init Applications/CausalLM/xgrammar` fetches it.
The other submodules are the same versions as before. `subprojects/CLBlast`,
a submodule upstream removed, is left as an untracked folder.

## What it does in one paragraph

It adds LoRA fine-tuning of Qwen3 to CausalLM:
- The base weights stay frozen and only small `loraA` / `loraB` matrices in
  the linear layers train.
- Every layer in the Qwen3 stack gets a backward pass, plus a new loss layer
  and a `Transformer::initializeForTraining()`.
- `nntr_lora_train` is the training program; it saves an adapter file that
  `nntr_causallm` can load for inference.
- On a Snapdragon phone, the heavy matrix products can run on the Hexagon NPU.
  That part is optional and off in an x86 build.

## Reading order

Paths are from the repository root.

| # | File(s) | What to look for |
|---|---|---|
| 1 | `Applications/CausalLM/LORA_TRAINING.md` | The full story: design, the NaN bugs (`thread_local`, the tensor aliasing in SwiGLU), the LoRA init order, verification, how to train. Read this first. |
| 2 | `Applications/CausalLM/train_qwen3_lora.cpp` | What one training run does: read the configs, default the LoRA settings, `initializeForTraining()`, `load_weight_lora()`, the dataset, `train()`, the summary after each epoch, saving the adapter. |
| 3 | `Applications/CausalLM/lora_train.h`, `lora_train.cpp` | `TrainingDataGenerator`: tokenizes a text or chat file, pads to `seq_len`, shuffles, finds each sample's last real token. |
| 4 | `Applications/CausalLM/models/transformer.h` | The training API: `initializeForTraining`, `setDataset`, `train`, `load_weight_lora`, `save_weight_lora`, `hasLoRA`, `appendLoRAProps`, and the `LORA_*`, `TRAIN_NORMS`, `FOR_TRAINING`, `FULL_SEQ_LOSS` fields. |
| 5 | `Applications/CausalLM/models/transformer.cpp` | How those work: the TRAIN compile and the loss layer; `load_weight_lora` building a LoRA-free copy of the graph to load the normal weight file by name; the freeze rules in `createAttention` / `createMlp`. |
| 6 | `Applications/CausalLM/models/qwen3/qwen3_causallm.cpp` | **The pattern a model must follow to be trainable.** Each linear layer gets LoRA (`hasLoRA` + `appendLoRAProps`) or `trainable=false`. The norms are frozen unless `TRAIN_NORMS`. In training, `mha_core` takes only Q, K and V (no KV-cache wiring). The workbench's generated C++ would need the same. |
| 7 | `nntrainer/layers/fc_layer.cpp` | LoRA inside the fully connected layer: `loraA` / `loraB`, the scale alpha/rank, A random and B zero at the start, and a frozen (also quantized) base weight. |
| 8 | Backward passes: `Applications/CausalLM/layers/rms_norm.cpp`, `reshaped_rms_norm.cpp`; `nntrainer/layers/llm/swiglu_layer.cpp`, `lm_head.cpp`, `tie_word_embedding.cpp` | `calcDerivative` (input gradient) and `calcGradient` (weight gradient). Note how SwiGLU reads its inputs before writing the outputs, because nntrainer may give the output gradient the input's memory. |
| 9 | `Applications/CausalLM/layers/mha_core.h`, `mha_core_train.cpp` | The hardest part: the attention forward for a full sequence that keeps Q, K and the softmax for the backward; then dV, the softmax backward, dQ / dK, and RoPE undone on the gradients. It rejects sliding window, attention sink and softcapping. |
| 10 | `Applications/CausalLM/layers/causal_lm_loss.h`, `.cpp` | The loss over every position (`--full_seq_loss`), with the padding masked out. |
| 11 | `nntrainer/optimizers/adam.cpp` | Adam's update for FP32 in one pass. |
| 12 | Tests: `Applications/CausalLM/layers/unittest_norm_backward.cpp`, `unittest_mha_core_train.cpp`, `unittest_causal_lm_loss.cpp`; `Applications/CausalLM/models/unittest_qwen3_lora_training_smoke.cpp`; `test/unittest/layers/unittest_layers_llm_backward.cpp`, `unittest_layers_fully_connected_lora.cpp` | Finite-difference gradient checks for every layer, and a tiny Qwen3 that trains a few steps and saves and loads its adapter. Good for seeing how each piece is called. |
| 13 | Only for the NPU (skip for x86): `nntrainer/hexagon/*`, `nntrainer/htp_context.*`, `nntrainer/tensor/cpu_backend/hexagon_repack.*`, the `fc_frozen*` ops in `nntrainer/tensor/cpu_backend/compute_ops.h` / `cpu_ops_table.cpp` | How matrix products go to the DSP through FastRPC and ggml-hexagon, with a CPU fallback. |

## The 20 commits, oldest first

```
f1f2e2fc [layer_context] Add a by-name compute engine query to RunLayerContext
0de13097 [tensor_pool] Make finalize() idempotent for PERSIST_END_ORDER tensors
102eab64 [tensor] Fix Q4_0 dequantize layout and batched quantized dot
3e885384 [compute_ops] Add fc_frozen / fc_frozen_dgrad whole-ops for frozen base weights
f6fb3cb9 [fc_layer] Train LoRA adapters on a frozen quantized base weight
77d355d3 [hexagon] Add the FastRPC bridge backend to the htp context for NPU LoRA training
9278716b [llm layers] Add backward passes for swiglu, lm_head and tie_word_embedding
6615f72a [CausalLM] Add backward passes for rms_norm and reshaped_rms_norm
98896f3a [CausalLM] Add the mha_core training path (forward caches + backward)
32e23858 [CausalLM] Add the causal_lm_loss layer for full-sequence next-token loss
45b605eb [CausalLM] Build the Qwen3 graph for LoRA training
a952753c [CausalLM] Add nntr_lora_train, the LoRA fine-tuning driver
3593acd6 [compute_ops] Add fc_frozen_nt and fc_frozen_nt_dgrad for a frozen [out x in] weight
c03d1d04 [llm layers] Run the tied lm_head's training projection through the context's ops table
84330631 [hexagon] Run the lm_head projection on the DSP in vocabulary chunks
df985b9b [CausalLM] Create the tied lm_head under the NPU context when training on it
9d75f123 [optimizer] Update FP32 Adam in one fused pass
52a34a14 [CausalLM] Compute the causal LM loss rows in parallel
014bd634 [llm layers] Split large SwiGLU tensors across the compute threads
5dd5a5f9 [CausalLM] Document the NPU lm_head and the OpenBLAS thread count in LORA_TRAINING.md
```

## Useful commands (run from the repo root)

```bash
# What the branch changed, file by file, against the main it started from
git diff --stat 22978a69 refs/remotes/b-saianirud/npu-lora-htp-training

# One file's changes (e.g. the Qwen3 graph)
git diff 22978a69 refs/remotes/b-saianirud/npu-lora-htp-training -- Applications/CausalLM/models/qwen3/qwen3_causallm.cpp

# One commit with its message
git show 45b605eb

# Get the branch's newer commits later (then merge or rebase this branch)
git fetch --no-tags https://github.com/b-saianirud/nntrainer.git npu-lora-htp-training:refs/remotes/b-saianirud/npu-lora-htp-training
```

## Limits to keep in mind for the workbench

- **Qwen3 only.**
  - `nntr_lora_train` always builds `Qwen3CausalLM`.
  - Only Qwen3 and the base `Transformer` attention / MLP add LoRA to their
    linear layers. Qwen2, Gemma and LFM2 build their own layers without it.
- **Not trainable yet:** sliding window, attention sink, softcapping, MoE and
  `causal_conv1d` (LFM2).
- **Slow on x86:** the attention training path is plain single-threaded C++.
- **Adapter format:** a raw FP32 `.bin` of the `loraA` / `loraB` weights, not
  safetensors. For inference, set `lora_file_name` in `nntr_config.json`.
- **Not merged:** this is b-saianirud's branch; it is not in nntrainer's main.
