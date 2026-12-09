# SPDX-License-Identifier: Apache-2.0
# @file weight_converter.py
# @brief weight conversion script for LFM2 (LiquidAI/LFM2-350M) model

import argparse

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM


def tensor_to_numpy(tensor, dtype, transpose=False):
    """Convert torch tensor to contiguous numpy array."""
    if transpose:
        tensor = tensor.permute(1, 0)
    return np.ascontiguousarray(tensor.detach().cpu().float().numpy().astype(dtype))


def save_lfm2_for_nntrainer(params, config, dtype, file):
    """Convert and save weights as nntrainer binary format for LFM2."""
    np_dtype = {"float32": np.float32}.get(dtype, np.float32)

    prefix = "model." if "model.embed_tokens.weight" in params else ""

    def get(name):
        return params[prefix + name]

    def save(tensor, transpose=False):
        tensor_to_numpy(tensor, np_dtype, transpose=transpose).tofile(file)

    def save_mlp(lp):
        # nntrainer order: up (w3), gate (w1), down (w2)
        save(get(f"{lp}feed_forward.w3.weight"), transpose=True)
        save(get(f"{lp}feed_forward.w1.weight"), transpose=True)
        save(get(f"{lp}feed_forward.w2.weight"), transpose=True)

    tie = getattr(config, "tie_word_embeddings", True)

    # embedding0 is the first weighted layer
    save(get("embed_tokens.weight"))

    for i in range(config.num_hidden_layers):
        lp = f"layers.{i}."
        lt = config.layer_types[i]
        if lt in ("full_attention", "attention"):
            save(get(f"{lp}operator_norm.weight"))
            save(get(f"{lp}self_attn.q_proj.weight"), transpose=True)
            save(get(f"{lp}self_attn.q_layernorm.weight"))
            save(get(f"{lp}self_attn.k_proj.weight"), transpose=True)
            save(get(f"{lp}self_attn.k_layernorm.weight"))
            save(get(f"{lp}self_attn.v_proj.weight"), transpose=True)
            save(get(f"{lp}self_attn.out_proj.weight"), transpose=True)
            save(get(f"{lp}ffn_norm.weight"))
            save_mlp(lp)
        elif lt == "conv":
            save(get(f"{lp}operator_norm.weight"))
            save(get(f"{lp}conv.in_proj.weight"), transpose=True)
            # HF conv weight: [C, 1, K]; tap k multiplies x_{t-(K-1-k)}.
            # nntrainer: [K, C]; row 0 = current token, row 1 = t-1, row 2 = t-2.
            w = get(f"{lp}conv.conv.weight").detach().cpu().float()
            w = w[:, 0, :]              # [C, K]
            w = torch.flip(w, dims=[1])  # index 0 = current token
            w = w.permute(1, 0)         # [K, C]
            np.ascontiguousarray(w.numpy().astype(np_dtype)).tofile(file)
            save(get(f"{lp}conv.out_proj.weight"), transpose=True)
            save(get(f"{lp}ffn_norm.weight"))
            save_mlp(lp)
        else:
            raise ValueError(f"Unsupported layer type: {lt}")

    save(get("embedding_norm.weight"))

    if not tie:
        save(params["lm_head.weight"], transpose=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="LiquidAI/LFM2-350M",
                        help="Hugging Face model path or local model directory")
    parser.add_argument("--output_name", type=str,
                        default="./nntr_lfm2_350m_fp32.bin",
                        help="Output weight file path")
    parser.add_argument("--data_type", type=str, default="float32",
                        choices=["float32"], help="Output data type")
    return parser.parse_args()


def main():
    args = parse_args()
    config = AutoConfig.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.float32, trust_remote_code=True
    )
    model.eval()
    params = model.state_dict()

    with open(args.output_name, "wb") as f:
        save_lfm2_for_nntrainer(params, config, args.data_type, f)
    print(f"Saved binary: {args.output_name}")


if __name__ == "__main__":
    main()
