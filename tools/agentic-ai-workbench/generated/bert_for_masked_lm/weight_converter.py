# SPDX-License-Identifier: Apache-2.0
## @file weight_converter.py
## @brief Convert HF BertForMaskedLM safetensors into nntrainer .bin.
##
## Order: word embeddings; embeddings norm (gamma);
## per layer: wq, wk, wv, attention_out (weight^T, bias), attention norm,
## ffn_up, ffn_down, output norm; head transform dense, head norm.
## Norms are rms_norm layers (gamma only); LayerNorm beta is not written.
## The decoder is tied to the word embeddings and is not written.
##
## Tensors that the graph does not contain and that are therefore
## intentionally skipped (see SKIPPED below):
##   bert.embeddings.position_embeddings.weight
##   bert.embeddings.token_type_embeddings.weight
##   cls.seq_relationship.weight / cls.seq_relationship.bias
##   bert.pooler.*, cls.predictions.bias
##
## Usage: python3 weight_converter.py --model_path <dir> --output_name out.bin

import argparse
import json
import os

import numpy as np
import torch
from safetensors.torch import load_file

SKIPPED = [
    "bert.embeddings.position_embeddings.weight",
    "bert.embeddings.token_type_embeddings.weight",
    "cls.seq_relationship.weight",
    "cls.seq_relationship.bias",
    "bert.pooler.dense.weight",
    "bert.pooler.dense.bias",
    "cls.predictions.bias",
]


def load_state(model_path):
    st = os.path.join(model_path, "model.safetensors")
    if os.path.exists(st):
        return load_file(st)
    return torch.load(os.path.join(model_path, "pytorch_model.bin"),
                      map_location="cpu")


def get(params, name):
    if name in params:
        return params[name]
    alt = name.replace(".gamma", ".weight").replace(".beta", ".bias")
    if alt in params:
        return params[alt]
    raise KeyError(name)


def save_tensor(f, t, transpose=False):
    t = t.detach().to(torch.float32).cpu()
    if transpose:
        t = t.t()
    f.write(np.ascontiguousarray(t.numpy(), dtype="float32").tobytes())


def save_norm(f, params, prefix):
    # rms_norm has only a gamma weight
    save_tensor(f, get(params, prefix + ".gamma"))


def save_fc(f, params, prefix):
    save_tensor(f, params[prefix + ".weight"], transpose=True)
    save_tensor(f, params[prefix + ".bias"])


def convert(params, num_layers, f):
    save_tensor(f, params["bert.embeddings.word_embeddings.weight"])
    save_norm(f, params, "bert.embeddings.LayerNorm")
    for i in range(num_layers):
        p = f"bert.encoder.layer.{i}."
        save_fc(f, params, p + "attention.self.query")
        save_fc(f, params, p + "attention.self.key")
        save_fc(f, params, p + "attention.self.value")
        save_fc(f, params, p + "attention.output.dense")
        save_norm(f, params, p + "attention.output.LayerNorm")
        save_fc(f, params, p + "intermediate.dense")
        save_fc(f, params, p + "output.dense")
        save_norm(f, params, p + "output.LayerNorm")
    save_fc(f, params, "cls.predictions.transform.dense")
    save_norm(f, params, "cls.predictions.transform.LayerNorm")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="./")
    ap.add_argument("--output_name", default="./nntr_bert_fp32.bin")
    args = ap.parse_args()

    with open(os.path.join(args.model_path, "config.json")) as cf:
        cfg = json.load(cf)
    params = load_state(args.model_path)
    with open(args.output_name, "wb") as out:
        convert(params, cfg["num_hidden_layers"], out)
    print("saved", args.output_name, "(skipped:", ", ".join(SKIPPED), ")")
