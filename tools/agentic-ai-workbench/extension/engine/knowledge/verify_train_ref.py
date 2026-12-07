# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.

##
# @file verify_train_ref.py
# @brief The PyTorch side of "Verify training": LoRA steps on the tiny fixture.
# @author prachi-t17 <prachi.t@samsung.com>

"""
The PyTorch side of "Verify training" (knowledge/verify_train.py). It runs
in the Python that has torch and transformers, like verify_fixture.py:

  fixture    Verify's tiny Hugging Face fixture of the generated model
             (verify_fixture.build), plus what the training check needs:
             the model's state (reference_model.pt) and its Linear layers in
             the order the generated converter writes them (linears.json)
  reference  the same LoRA training steps as nntrainer, in float64:
             y = x W^T + b + s (x A) B with s = alpha / rank on the Linear
             layers the adapter maps to; the same loss (the mean next-token
             cross-entropy over the labelled positions, or the last token's);
             Adam exactly as nntrainer's adam.cpp updates (m and v, the
             bias-corrected learning rate, m / (sqrt(v) + eps)). Every step's
             loss and every loraA / loraB after each step are compared with
             nntrainer's, and three deliberately wrong references (learning
             rate 5% off, alpha + 1, one adapted layer left out) must fail,
             or the check is inconclusive.

The pure parts (mapping, adapter files, Adam, comparison) take plain Python
lists so the engine's tests run them without torch. The last stdout line is
a JSON summary.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from array import array
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Adam as nntrainer sets it up (adam.cpp: b1.set(0.9f), b2.set(0.999f) -- float
# constants widened to double).
BETA1 = 0.8999999761581421
BETA2 = 0.9990000128746033

#: A step's loss: |nntrainer - torch| <= LOSS_RTOL * max(1, |torch|).
LOSS_RTOL = 1e-4
#: The adapter after a step: max |nntrainer - torch| over a tensor, divided by
#: the largest change torch made to it since the start, at most UPDATE_RTOL
#: (Qwen3's tiny fixture: 8.5e-6 -- float32 against float64).
UPDATE_RTOL = 1e-3
#: Below this a tensor's change is noise and is not compared relatively.
MIN_UPDATE = 1e-9
#: The wrong references the check must reject (else it cannot tell).
CONTROLS = (("learning rate 5% higher", {"lr_scale": 1.05}),
            ("LoRA alpha + 1", {"alpha_add": 1}),
            ("one adapted layer left out", {"drop_first": True}))


class RefError(RuntimeError):
    """The reference could not be computed."""


# ------------------------------------------------------------------ pure parts
def map_lora(fc_layout: Sequence[dict], linears: Sequence[dict]) -> Dict[str, str]:
    """nntrainer fully_connected layer name -> Hugging Face Linear module, for
    the layers with LoRA. Both lists are in the order the weights are stored
    (nntrainer's graph order; the converter writes the checkpoint in it), and
    every pair must have the same [in, out]."""
    if len(fc_layout) != len(linears):
        raise RefError(
            f"the nntrainer graph has {len(fc_layout)} fully_connected layer(s) but the converter"
            f" writes {len(linears)} Linear weight(s): they cannot be paired")
    out: Dict[str, str] = {}
    for layer, lin in zip(fc_layout, linears):
        shape = list(layer.get("weight") or [])
        if shape != [lin["in"], lin["out"]]:
            raise RefError(
                f"{layer['name']} is {shape} in nntrainer but the Linear the converter writes in"
                f" its place, {lin['key']}, is [{lin['in']}, {lin['out']}]")
        if layer.get("lora"):
            out[layer["name"]] = lin["key"]
    if not out:
        raise RefError("no fully_connected layer has LoRA")
    return out


def split_adapter(data: bytes, layout: Sequence[dict]) -> Dict[str, List[float]]:
    """A raw FP32 adapter file cut into its tensors by the runner's layout."""
    values = array("f")
    if values.itemsize != 4:
        raise RefError("this Python's float array is not 32-bit")
    values.frombytes(data[: len(data) - len(data) % 4])
    need = sum(int(t["len"]) for t in layout)
    if len(data) != need * 4:
        raise RefError(f"the adapter has {len(data)} bytes, its layout needs {need * 4}")
    out, pos = {}, 0
    for tensor in layout:
        size = int(tensor["len"])
        out[tensor["name"]] = values[pos:pos + size].tolist()
        pos += size
    return out


def lora_shape(tensor: dict) -> Tuple[int, int]:
    """[rows, cols] of loraA ([in, rank]) or loraB ([rank, out]) from its dim."""
    dim = tensor["dim"]
    return int(dim[2]), int(dim[3])


# pylint: disable-next=too-many-arguments  # the terms of the update
def adam_update(param, grad, mean, var, iteration: int, rate: float, eps: float):
    """One Adam step as nntrainer's adam.cpp does it (its fused FP32 path):
    m = b1 m + (1 - b1) g, v = b2 v + (1 - b2) g^2, then
    param -= lr * sqrt(1 - b2^t) / (1 - b1^t) * m / (sqrt(v) + eps), t = iteration + 1
    (mean = m, var = v, rate = lr). Works on floats and on torch tensors alike;
    returns (param, m, v)."""
    mean = mean * BETA1 + grad * (1.0 - BETA1)
    var = var * BETA2 + grad * grad * (1.0 - BETA2)
    step = iteration + 1
    rate_t = rate * math.sqrt(1.0 - BETA2 ** step) / (1.0 - BETA1 ** step)
    return param - rate_t * (mean / (var ** 0.5 + eps)), mean, var


def compare(got: Dict[str, Sequence[float]], ref: Dict[str, Sequence[float]],
            start: Dict[str, Sequence[float]]) -> Tuple[float, str, int]:
    """(worst relative error, its tensor, tensors compared): per tensor
    max |got - ref| / max |ref - start| (the change torch made)."""
    worst, worst_name, compared = 0.0, "", 0
    for name, ref_t in ref.items():
        got_t, start_t = got[name], start[name]
        change = max((abs(r - s) for r, s in zip(ref_t, start_t)), default=0.0)
        diff = max((abs(g - r) for g, r in zip(got_t, ref_t)), default=0.0)
        if change < MIN_UPDATE:
            rel = 0.0 if diff < MIN_UPDATE else math.inf
        else:
            rel = diff / change
        compared += 1
        if rel > worst or not worst_name:
            worst, worst_name = rel, name
    return worst, worst_name, compared


def loss_ok(got: Optional[float], ref: float) -> bool:
    """A step's loss matches."""
    return got is not None and math.isfinite(got) and \
        abs(got - ref) <= LOSS_RTOL * max(1.0, abs(ref))


def finite(obj):
    """obj with every NaN / infinity as None (JSON has neither, and the webview
    parses review.json strictly)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite(v) for v in obj]
    return obj


# --------------------------------------------------------------- torch parts
def fixture(args) -> Dict[str, Any]:
    """Verify's tiny fixture, the model's state and its Linear layers in the
    converter's order."""
    # pylint: disable-next=import-outside-toplevel,import-error  # optional package
    import torch
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    # pylint: disable-next=import-outside-toplevel,import-error  # a sibling script, not a package
    import verify_fixture as vf

    extras: Dict[str, Any] = {}
    out = args.out.resolve()
    summary = vf.build(args.config.resolve(), args.converter.resolve(),
                       args.nntr_config.resolve(), out, args.seed, args.layers, extras=extras)
    model = extras["model"]
    linears, seen = [], set()
    for key in extras["order"] or []:
        if key in seen or not key.endswith(".weight"):
            continue
        seen.add(key)
        try:
            module = model.get_submodule(key[: -len(".weight")])
        except AttributeError:
            continue
        if isinstance(module, torch.nn.Linear):
            linears.append({"key": key[: -len(".weight")], "in": module.in_features,
                            "out": module.out_features})
    if not linears:
        raise RefError("the converter read no Linear weight by name (the training check needs it"
                       " to read params[\"<name>.weight\"])")
    torch.save(model.state_dict(), out / "reference_model.pt")
    (out / "linears.json").write_text(json.dumps(linears, indent=1), encoding="utf-8")
    summary["linears"] = len(linears)
    return summary


# pylint: disable-next=too-many-locals,too-many-arguments
def run_reference(fixture_dir: pathlib.Path, spec: dict, start: Dict[str, List[float]],
                  mapping: Dict[str, str], lr_scale: float = 1.0, alpha_add: int = 0,
                  drop_first: bool = False) -> Tuple[List[float], List[Dict[str, List[float]]]]:
    """Every step's loss and the adapter after it, in float64 (the keyword
    arguments make the deliberately wrong references of CONTROLS)."""
    # pylint: disable-next=import-outside-toplevel,import-error  # optional package
    import torch
    # pylint: disable-next=import-outside-toplevel,import-error  # optional package
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(str(fixture_dir))
    try:
        model = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
    except TypeError:
        model = AutoModelForCausalLM.from_config(config)
    state = torch.load(fixture_dir / "reference_model.pt", weights_only=True)
    model.load_state_dict(state)
    model = model.double().eval()
    for param in model.parameters():
        param.requires_grad_(False)

    layout = spec["lora_layout"]
    scale = (spec["alpha"] + alpha_add) / spec["rank"]
    tensors = {}
    for tensor in layout:
        rows, cols = lora_shape(tensor)
        tensors[tensor["name"]] = torch.tensor(start[tensor["name"]], dtype=torch.float64) \
            .reshape(rows, cols).requires_grad_(True)
    hooks = []
    for index, (layer, key) in enumerate(mapping.items()):
        if drop_first and index == 0:
            continue
        lora_a, lora_b = tensors[layer + ":loraA"], tensors[layer + ":loraB"]

        def hook(_module, inputs, output, lora_a=lora_a, lora_b=lora_b):
            return output + scale * ((inputs[0] @ lora_a) @ lora_b)
        hooks.append(model.get_submodule(key).register_forward_hook(hook))

    ids = torch.tensor([spec["input_ids"]], dtype=torch.long)
    labels = torch.tensor(spec["labels"], dtype=torch.long)
    moments = {n: (torch.zeros_like(t), torch.zeros_like(t)) for n, t in tensors.items()}
    losses, states = [], []
    rate = spec["lr"] * lr_scale
    for step in range(int(spec["steps"])):
        for tensor in tensors.values():
            tensor.grad = None
        logits = model(input_ids=ids, use_cache=False).logits[0]
        if spec["full_seq"]:
            loss = torch.nn.functional.cross_entropy(logits, labels, ignore_index=-1)
        else:
            loss = torch.nn.functional.cross_entropy(logits[-1:], labels.reshape(1))
        loss.backward()
        losses.append(float(loss.item()))
        with torch.no_grad():
            for name, tensor in tensors.items():
                mean, var = moments[name]
                grad = tensor.grad if tensor.grad is not None else torch.zeros_like(tensor)
                new, mean, var = adam_update(tensor.detach(), grad, mean, var, step, rate,
                                             spec["adam_eps"])
                tensor.copy_(new)
                moments[name] = (mean, var)
        states.append({n: t.detach().flatten().tolist() for n, t in tensors.items()})
    for handle in hooks:
        handle.remove()
    return losses, states


# pylint: disable-next=too-many-locals
def reference(args) -> Dict[str, Any]:
    """Compare nntrainer's training steps (adapters + losses in the spec) with torch's."""
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    fixture_dir = args.fixture.resolve()
    linears = json.loads((fixture_dir / "linears.json").read_text(encoding="utf-8"))
    mapping = map_lora(spec["fc_layout"], linears)
    layout = spec["lora_layout"]
    names = {t["name"].rsplit(":", 1)[0] for t in layout}
    if names != set(mapping):
        raise RefError("the adapter's layers and the fully_connected layers with LoRA differ: "
                       + ", ".join(sorted(names ^ set(mapping))[:6]))
    start = split_adapter(pathlib.Path(spec["adapters"]["start"]).read_bytes(), layout)
    got = [split_adapter(pathlib.Path(p).read_bytes(), layout)
           for p in spec["adapters"]["steps"]]
    losses, states = run_reference(fixture_dir, spec, start, mapping)
    steps = []
    passed = True
    for i, (ref_loss, ref_state) in enumerate(zip(losses, states)):
        got_loss = spec["losses"][i] if i < len(spec["losses"]) else None
        rel, worst, _n = compare(got[i], ref_state, start)
        good = loss_ok(got_loss, ref_loss) and rel <= UPDATE_RTOL
        passed = passed and good
        steps.append({"step": i + 1, "loss_nntrainer": got_loss, "loss_torch": ref_loss,
                      "loss_diff": None if got_loss is None else abs(got_loss - ref_loss),
                      "update_rel": rel, "worst_tensor": worst, "ok": good})
    resume = None
    if spec.get("resume_loss") is not None and len(losses) > 1:
        good = loss_ok(spec["resume_loss"], losses[1])
        passed = passed and good
        resume = {"loss_nntrainer": spec["resume_loss"], "loss_torch": losses[1], "ok": good}
    controls = []
    for label, change in CONTROLS:
        c_losses, c_states = run_reference(fixture_dir, spec, start, mapping, **change)
        rel = max(compare(got[i], c_states[i], start)[0] for i in range(len(c_states)))
        loss_caught = any(not loss_ok(spec["losses"][i] if i < len(spec["losses"]) else None, x)
                          for i, x in enumerate(c_losses))
        controls.append({"name": label, "update_rel": rel,
                         "caught": rel > UPDATE_RTOL or loss_caught})
    sensitive = all(c["caught"] for c in controls)
    status = "passed" if passed and sensitive else ("mismatch" if not passed else "inconclusive")
    return {
        "ok": True, "status": status, "steps": steps, "resume": resume, "controls": controls,
        "mapping": [{"layer": k, "hf": v} for k, v in mapping.items()],
        "tensors": len(layout), "lora_params": sum(int(t["len"]) for t in layout),
        "tolerances": {"loss_rtol": LOSS_RTOL, "update_rtol": UPDATE_RTOL},
    }


def main(argv=None) -> int:
    """Command line: `fixture` (before nntrainer's run) or `reference` (after it)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    fix = sub.add_parser("fixture")
    fix.add_argument("--config", required=True, type=pathlib.Path)
    fix.add_argument("--converter", required=True, type=pathlib.Path)
    fix.add_argument("--nntr-config", required=True, type=pathlib.Path)
    fix.add_argument("--out", required=True, type=pathlib.Path)
    fix.add_argument("--seed", type=int, default=42)
    fix.add_argument("--layers", type=int, default=2)
    ref = sub.add_parser("reference")
    ref.add_argument("--fixture", required=True, type=pathlib.Path)
    ref.add_argument("--spec", required=True, type=pathlib.Path)
    args = parser.parse_args(argv)
    try:
        summary = fixture(args) if args.mode == "fixture" else reference(args)
    except RefError as exc:
        summary = {"ok": False, "error": str(exc)}
    except Exception as exc:  # pylint: disable=broad-except  # torch / transformers failures
        summary = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(finite(summary)))
    return 0 if summary.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
