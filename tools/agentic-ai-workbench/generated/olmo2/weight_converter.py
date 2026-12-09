# SPDX-License-Identifier: Apache-2.0
## @file weight_converter.py
## @brief Convert HF allenai/OLMo-2-0425-1B safetensors to nntrainer .bin
##
## Tensor order (must match layer creation order in the C++ model):
##   embedding
##   per layer: q_proj, q_norm, k_proj, k_norm, v_proj, o_proj,
##              post_attention_layernorm, up_proj, gate_proj, down_proj,
##              post_feedforward_layernorm
##   final norm
##   lm_head (unless tied)
## Fully connected weights are transposed ([out,in] -> [in,out]).
##
## Usage:
##   python3 weight_converter.py --model_path <hf_dir_or_repo_id> \
##       --output_name nntr_olmo2_fp32.bin --dtype float32

import argparse
import glob
import json
import os

import numpy as np
import torch


def load_state_dict(model_path):
    if os.path.isdir(model_path):
        from safetensors import safe_open

        files = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))
        if files:
            params = {}
            for fn in files:
                with safe_open(fn, framework="pt", device="cpu") as f:
                    for k in f.keys():
                        params[k] = f.get_tensor(k)
            return params, model_path
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float32
    )
    return model.state_dict(), model_path


def to_np(t, dtype):
    return t.detach().to(torch.float32).cpu().numpy().astype(dtype)


def save_olmo2_for_nntrainer(params, n_layers, dtype, f, tie_word_embeddings=False):
    def get(name):
        if name in params:
            return params[name]
        return params["model." + name]

    def write(name, transpose=False):
        arr = to_np(get(name), dtype)
        if transpose:
            arr = arr.T
        np.ascontiguousarray(arr).tofile(f)

    # embedding
    write("embed_tokens.weight")

    for i in range(n_layers):
        p = f"layers.{i}."
        write(p + "self_attn.q_proj.weight", True)
        write(p + "self_attn.q_norm.weight")
        write(p + "self_attn.k_proj.weight", True)
        write(p + "self_attn.k_norm.weight")
        write(p + "self_attn.v_proj.weight", True)
        write(p + "self_attn.o_proj.weight", True)
        write(p + "post_attention_layernorm.weight")
        write(p + "mlp.up_proj.weight", True)
        write(p + "mlp.gate_proj.weight", True)
        write(p + "mlp.down_proj.weight", True)
        write(p + "post_feedforward_layernorm.weight")

    # final norm
    write("norm.weight")

    # lm head
    if not tie_word_embeddings:
        if "lm_head.weight" in params:
            arr = to_np(params["lm_head.weight"], dtype).T
        else:
            arr = to_np(get("embed_tokens.weight"), dtype).T
        np.ascontiguousarray(arr).tofile(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert OLMo-2 weights for nntrainer")
    parser.add_argument("--model_path", type=str, default="allenai/OLMo-2-0425-1B")
    parser.add_argument("--output_name", type=str, default="./nntr_olmo2_fp32.bin")
    parser.add_argument("--dtype", type=str, default="float32",
                        choices=["float32", "float16"])
    args = parser.parse_args()

    params, path = load_state_dict(args.model_path)

    n_layers = 0
    tie = False
    cfg_path = os.path.join(path, "config.json") if os.path.isdir(path) else None
    if cfg_path and os.path.exists(cfg_path):
        with open(cfg_path) as cf:
            cfg = json.load(cf)
        n_layers = cfg["num_hidden_layers"]
        tie = cfg.get("tie_word_embeddings", False)
    else:
        n_layers = 1 + max(
            int(k.split("layers.")[1].split(".")[0])
            for k in params
            if "layers." in k
        )

    with open(args.output_name, "wb") as f:
        save_olmo2_for_nntrainer(params, n_layers, args.dtype, f, tie)
    print(f"saved {args.output_name}")
