# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.

##
# @file training_readiness.py
# @brief Whether a generated CausalLM model can be fine-tuned with LoRA.
# @author prachi-t17 <prachi.t@samsung.com>

"""Whether a generated CausalLM model can be fine-tuned with LoRA.

A checkout with LoRA training (Transformer::initializeForTraining, hasLoRA,
appendLoRAProps; first in b-saianirud's npu-lora-htp-training branch) trains
a model when:
  * every layer it uses has a backward pass (calcDerivative, and calcGradient
    for a layer whose weights train), and
  * its graph code is wired for training: each fully_connected takes the LoRA
    properties or is frozen, the other weight-bearing layers are frozen, and
    mha_core gets only {q, k, v} when FOR_TRAINING (with the KV-cache inputs
    its backward pass returns at once and the gradient silently stops).

This module holds the pieces the capture, the validator and the Review tab
share: how a backward pass is classified, whether the checkout can train, and
the wiring check.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from .cpp_extract import (CppDefinition, find_classes, find_definitions, find_inline_methods,
                          layer_types_used, mask_non_code)

#: Backward-pass states: a real implementation, an unconditional throw, an
#: empty body (the gradient silently stops), or no definition in the class.
IMPLEMENTED, THROWS, EMPTY, NONE = "implemented", "throws", "empty", "none"

#: The bank entry that holds transformer.h.
FRAMEWORK_ID = "framework:causallm-base"

#: Weight-bearing layer types, other than fully_connected, that LoRA training
#: must freeze: the adapter file holds only the loraA / loraB weights, so
#: anything else that trains is lost when the run ends.
FROZEN_WEIGHT_TYPES = frozenset({
    "rms_norm", "reshaped_rms_norm", "rms_reverse_norm", "rms_norm_gpu",
    "embedding_layer", "tie_word_embeddings", "lm_head", "causal_conv1d",
    "qkv_layer", "shared_fully_connected", "layer_normalization",
})
#: Norm types that may train with the adapters when TRAIN_NORMS is set.
NORM_TYPES = frozenset({"rms_norm", "reshaped_rms_norm", "rms_reverse_norm", "rms_norm_gpu",
                        "layer_normalization"})
#: Layers that turn their backward pass off when created with inplace=true
#: (CustomMultiplyLayer::initializeInPlace).
IN_PLACE_NO_BACKWARD = frozenset({"custom_multiply"})
#: The type a written backward pass registers: "<type>_train" (it must match
#: knowledge/backward_writer.TRAIN_SUFFIX).
TRAIN_SUFFIX = "_train"

_THROW_STATEMENT = re.compile(r"\bthrow\b[^;]*;|\bNNTR_THROW_IF\s*\([^;]*;")
_NO_WORK = re.compile(r"\(\s*void\s*\)\s*\w+\s*;|\breturn\s*;|\bUNUSED\s*\([^;]*\)\s*;|[{}\s]")


def body_status(body: str) -> str:
    """IMPLEMENTED, THROWS or EMPTY for a method body (with its braces):
    THROWS when the body does nothing but throw, EMPTY when it does nothing."""
    code = mask_non_code(body)
    without_throws = _THROW_STATEMENT.sub(" ", code)
    if _NO_WORK.sub("", without_throws):
        return IMPLEMENTED
    return THROWS if without_throws != code else EMPTY


BACKWARD_METHODS = (("derivative", "calcDerivative"), ("gradient", "calcGradient"))


def _state(definitions: Sequence[CppDefinition]) -> str:
    states = [body_status(d.body) for d in definitions]
    return (IMPLEMENTED if IMPLEMENTED in states
            else THROWS if THROWS in states
            else EMPTY if states else NONE)


def class_backward(methods: Mapping[str, Sequence[CppDefinition]]) -> Dict[str, str]:
    """{"derivative": state, "gradient": state} of a class from its method
    definitions ({method name: [definitions]}); a method defined more than once
    (CPU and GPU builds) counts as implemented when any definition is."""
    return {key: _state(methods.get(method, [])) for key, method in BACKWARD_METHODS}


#: The "inputs" state of a calcDerivative that reads the layer's inputs
#: although nntrainer has freed them by then (see reads_freed_inputs).
FREED = "freed"

_READS_INPUT = re.compile(r"\bgetInputs?\s*\(")
#: A tensor that lives from forwarding into calcDerivative (a cache).
_KEEPS = re.compile(r"\b(?:ITERATION|EPOCH|MAX|FORWARD_DERIV)_LIFESPAN\b")


def _lineage(cls: str, bases_of: Callable[[str], Sequence[str]]) -> List[str]:
    """`cls` and its base classes, nearest first."""
    todo, out = [cls], []
    while todo:
        name = todo.pop(0)
        if name not in out:
            out.append(name)
            todo += [b.rsplit("::", maxsplit=1)[-1] for b in bases_of(name) or []]
    return out


def reads_freed_inputs(cls: str,
                       methods_of: Callable[[str], Mapping[str, Sequence[CppDefinition]]],
                       bases_of: Callable[[str], Sequence[str]]) -> bool:
    """True when the class's calcDerivative reads its inputs but nothing keeps
    them. In training nntrainer keeps a layer's inputs only through forwarding
    and calcGradient (Manager::resolveInputLifespans: FORWARD_GRAD_LIFESPAN, or
    FORWARD_FUNC_LIFESPAN for a frozen layer), and gives each input's gradient
    a lifespan that does not overlap them, so the planner may put the outgoing
    derivative in the input's own buffer. A layer that reads an input in
    calcDerivative must keep it: declare getInputLifespan(), or copy it in
    forwarding into a tensor it requests with ITERATION_LIFESPAN (RMSNormLayer,
    SwiGLULayer). Loss layers are exempt: their calcDerivative runs straight
    after their own forwarding."""
    chain = _lineage(cls, bases_of)
    if cls.endswith("LossLayer"):
        return False
    derivative: Sequence[CppDefinition] = []
    for name in chain:
        derivative = (methods_of(name) or {}).get("calcDerivative", [])
        if derivative:
            break
    if not any(_READS_INPUT.search(mask_non_code(d.body)) for d in derivative):
        return False
    for name in chain:
        methods = methods_of(name) or {}
        if "getInputLifespan" in methods or any(
                _KEEPS.search(mask_non_code(d.body)) for found in methods.values() for d in found):
            return False
    return True


def resolved_backward(cls: str, methods_of: Callable[[str], Mapping[str, Sequence[CppDefinition]]],
                      bases_of: Callable[[str], Sequence[str]]) -> Dict[str, str]:
    """class_backward, where a method the class does not define is taken from
    its nearest base class that does (nntrainer::Layer declares calcDerivative
    pure virtual, so a concrete layer always has one somewhere), plus
    "inputs": FREED when that calcDerivative reads inputs nothing keeps."""
    out = {}
    for key, method in BACKWARD_METHODS:
        todo, seen, state = [cls], set(), NONE
        while todo and state == NONE:
            name = todo.pop(0)
            if name in seen:
                continue
            seen.add(name)
            state = _state((methods_of(name) or {}).get(method, []))
            todo += [b.rsplit("::", maxsplit=1)[-1] for b in bases_of(name) or []]
        out[key] = state
    if out["derivative"] == IMPLEMENTED and reads_freed_inputs(cls, methods_of, bases_of):
        out["inputs"] = FREED
    return out


def typed_classes(header: str) -> Dict[str, str]:
    """{layer type: class} for the classes in a header that declare a layer
    type (`static constexpr const char *type = "..."` inside the class); export
    macros (class WIN_EXPORT MoELayer) are skipped."""
    classes = [(m.start(), m.group(1))
               for m in re.finditer(r"\bclass\s+(?:[A-Z_]*EXPORT[A-Z_]*\s+)*(\w+)\b[^;{]*\{",
                                    mask_non_code(header))]
    out: Dict[str, str] = {}
    for match in re.finditer(r'\btype\s*=\s*"([A-Za-z0-9_]+)"', header):
        owner = [name for start, name in classes if start < match.start()]
        if owner:
            out.setdefault(match.group(1), owner[-1])
    return out


class SourceIndex:  # pylint: disable=too-few-public-methods
    """Classes, bases and method definitions of a set of C++ sources, to look
    up the layer types they declare and their backward passes."""

    def __init__(self, sources: Mapping[str, str]):
        self.types: Dict[str, str] = {}
        self.bases: Dict[str, List[str]] = {}
        self.methods: Dict[str, Dict[str, List[CppDefinition]]] = {}
        for name, text in sorted(sources.items()):
            for found_class in find_classes(text):
                self.bases.setdefault(found_class.name, found_class.bases)
            if name.endswith((".h", ".hpp")):
                for layer_type, cls in typed_classes(text).items():
                    self.types.setdefault(layer_type, cls)
            found = (find_definitions(text) if name.endswith(".cpp") else [])
            for item in found + find_inline_methods(text):
                self.methods.setdefault(item.class_name, {}).setdefault(item.method, []).append(
                    item)

    def backward(self, layer_type: str) -> Dict[str, str]:
        """The backward states of the class that declares `layer_type` ({} when
        these sources do not declare it)."""
        cls = self.types.get(layer_type)
        if not cls:
            return {}
        states = resolved_backward(cls, lambda c: self.methods.get(c, {}),
                                   lambda c: self.bases.get(c, []))
        return dict(states, **{"class": cls})


_CORE_CACHE: Dict[str, SourceIndex] = {}


def _cpu_source(path: Path) -> bool:
    """False for the OpenCL / GPU variants of nntrainer's layers (not in the
    workbench's CPU build)."""
    parts = {p.lower() for p in path.parts}
    stem = path.stem.lower()
    return not ("cl_layers" in parts or stem.endswith(("_cl", "_gpu")) or stem.startswith("cl_"))


def core_index(root: Optional[Path]) -> SourceIndex:
    """The SourceIndex of nntrainer's own layers (nntrainer/layers/**) in a
    checkout, read once per checkout."""
    key = str(Path(root).resolve()) if root else ""
    if key not in _CORE_CACHE:
        layers = Path(key) / "nntrainer" / "layers" if key else None
        sources = {}
        if layers is not None and layers.is_dir():
            for path in sorted(layers.rglob("*")):
                if path.suffix in (".h", ".hpp", ".cpp") and path.is_file() and _cpu_source(path):
                    sources[path.relative_to(layers).as_posix()] = path.read_text(
                        encoding="utf-8", errors="replace")
        _CORE_CACHE[key] = SourceIndex(sources)
    return _CORE_CACHE[key]


def training_api(bank) -> bool:
    """True when the captured checkout can fine-tune with LoRA: its
    transformer.h has initializeForTraining, hasLoRA and appendLoRAProps."""
    entry = bank.get(FRAMEWORK_ID) if bank else None
    header = ((entry or {}).get("files") or {}).get("models/transformer.h", "")
    code = mask_non_code(header)
    return all(re.search(rf"\b{name}\s*\(", code)
               for name in ("initializeForTraining", "hasLoRA", "appendLoRAProps"))


def _uses(code: str, name: str) -> bool:
    return re.search(rf"\b{name}\b", code) is not None


def _in_code(body: str, pattern: str, code: Optional[str] = None) -> bool:
    """True when `pattern` matches `body` in code, not in a comment: a match
    whose first character mask_non_code blanked is inside a comment (a string
    literal keeps its opening quote)."""
    code = mask_non_code(body) if code is None else code
    return any(code[m.start()] != " " for m in re.finditer(pattern, body))


#: The layer types method_wiring_issues looks for, also when the type is
#: chosen at run time (createLayer(embedding_type, ...)).
WIRING_TYPES = FROZEN_WEIGHT_TYPES | IN_PLACE_NO_BACKWARD | {"fully_connected", "mha_core"}
#: The name every CausalLM model gives its LM head.
LM_HEAD_NAME = "output_of_causallm"


def method_wiring_issues(label: str, body: str) -> List[str]:
    """What keeps one method's graph code from LoRA training (empty when it is
    wired as Transformer::createAttention / createMlp are)."""
    types = set(created_types(body, WIRING_TYPES))
    code = mask_non_code(body)
    frozen = _in_code(body, r'"trainable"', code)
    issues = []
    if "fully_connected" in types and not (_uses(code, "hasLoRA") or frozen):
        issues.append(
            f"training: {label} creates fully_connected layers without hasLoRA() /"
            " appendLoRAProps() or trainable=false, so LoRA fine-tuning can neither adapt nor"
            " freeze them"
        )
    weights = sorted(types & FROZEN_WEIGHT_TYPES)
    if weights and not (frozen or _uses(code, "TRAIN_NORMS")):
        issues.append(
            f"training: {label} creates {', '.join(weights)} without trainable=false when"
            " LORA_RANK > 0, so they would train too and be lost (the adapter file keeps only"
            " the LoRA weights)"
        )
    if "mha_core" in types and not _uses(code, "FOR_TRAINING"):
        issues.append(
            f"training: {label} wires mha_core to the KV cache also when FOR_TRAINING, so its"
            " backward pass returns at once and the gradient stops (pass only {q, k, v} in"
            " training)"
        )
    if types & IN_PLACE_NO_BACKWARD and _in_code(
            body, r'withKey\s*\(\s*"inplace"\s*,\s*"true"\s*\)', code):
        issues.append(
            f"training: {label} creates {', '.join(sorted(types & IN_PLACE_NO_BACKWARD))} with"
            " inplace=true also when FOR_TRAINING; an in-place one has no backward pass (pass"
            ' inplace=false in training: withKey("inplace", FOR_TRAINING ? "false" : "true"))'
        )
    return issues


def head_issues(methods: Mapping[str, str], tied: bool) -> List[str]:
    """A method that builds the LM head itself (a whole-model copy) without
    full_sequence: with tied embeddings the loss is the next token at every
    position, and such a head projects only the last one
    (CausalLM::buildLmHeadOutput adds it when FOR_TRAINING && FULL_SEQ_LOSS)."""
    if not tied:
        return []
    return [
        f"training: {label} builds the LM head ({LM_HEAD_NAME}) itself without full_sequence,"
        " so the full-sequence loss (tied embeddings) would see only the last position: call"
        " buildLmHeadOutput() as CausalLM::constructModel does"
        for label, body in methods.items()
        if _in_code(body, f'"{LM_HEAD_NAME}"') and not _in_code(body, r'"full_sequence"')
    ]


def wiring_issues(definitions: Mapping[str, Mapping[str, CppDefinition]],
                  classes: Iterable[str]) -> List[str]:
    """method_wiring_issues for every method of the given classes."""
    out: List[str] = []
    for cls in classes:
        for method, found in sorted((definitions.get(cls) or {}).items()):
            out += method_wiring_issues(f"{cls}::{method}", found.body)
    return out


# --------------------------------------------------------------- readiness
#: The base hooks a generated model inherits when it does not override them.
BASE_HOOKS = ("Transformer::constructModel", "Transformer::createTransformerDecoderBlock",
              "Transformer::createAttention", "Transformer::createMlp",
              "CausalLM::constructModel")
#: The graph's first layer: its input gradient is never needed.
FIRST_LAYER_TYPES = frozenset({"embedding_layer", "embedding", "input"})
#: Layers whose weights train under LoRA (their calcGradient must work).
LORA_TYPES = frozenset({"fully_connected"})

READY, BLOCKED, NO_TRAINING = "ready", "blocked", "unsupported_checkout"


def _model_classes(index: SourceIndex) -> List[str]:
    """The generated classes that are (or derive from) Transformer / CausalLM."""
    found = {"Transformer", "CausalLM"}
    grew = True
    while grew:
        grew = False
        for cls, bases in index.bases.items():
            if cls not in found and set(bases) & found:
                found.add(cls)
                grew = True
    return sorted(found - {"Transformer", "CausalLM"})


def _base_hook(cls: str, method: str, index: SourceIndex) -> Optional[str]:
    """The base hook `cls::method(...)` runs: the nearest of Transformer /
    CausalLM that defines it, None when a generated class defines it (its code
    is already in) or it is not a hook."""
    todo, seen = [cls], set()
    while todo:
        name = todo.pop(0)
        if name in seen:
            continue
        seen.add(name)
        if name in ("CausalLM", "Transformer"):
            for base in (name, "Transformer"):
                if f"{base}::{method}" in BASE_HOOKS:
                    return f"{base}::{method}"
            continue
        if method in index.methods.get(name, {}):
            return None
        todo += index.bases.get(name, [])
    return None


def effective_methods(files: Mapping[str, str], bank) -> Dict[str, str]:
    """{label: code} of the graph code a generated model runs: every method of
    its own classes, each base hook (BASE_HOOKS, from the code bank) they do
    not override, and each one that code calls explicitly
    (CausalLM::constructModel calling Transformer::constructModel, or
    XTransformer::constructModel() where XTransformer does not define it)."""
    index = SourceIndex({n: t for n, t in files.items() if n.endswith((".h", ".hpp", ".cpp"))})
    out: Dict[str, str] = {}
    for cls in _model_classes(index):
        for method, found in sorted(index.methods.get(cls, {}).items()):
            if method not in (cls, f"~{cls}"):             # constructors build no graph
                out[f"{cls}::{method}"] = "\n".join(d.body for d in found)
    own = {label.split("::", 1)[1] for label in out}
    hooks ={hook for hook in BASE_HOOKS if hook.split("::", 1)[1] not in own}
    done: set = set()
    while hooks - done:
        for hook in sorted(hooks - done):
            done.add(hook)
            entry = bank.get(f"hook:{hook}") if bank else None
            if entry:
                out[f"{hook} (inherited)"] = entry.get("code", "")
        for cls, method in re.findall(r"\b(\w+)::(\w+)\s*\(", mask_non_code("\n".join(
                out.values()))):
            hook = _base_hook(cls, method, index)
            if hook:
                hooks.add(hook)
    return out


def created_types(body: str, known: Iterable[str]) -> List[str]:
    """The layer types a method creates: createLayer("type", ...), and among
    the `known` types also those chosen at run time --
    createLayer(TIED ? "a" : "b", ...) or createLayer(name, ...) with
    `name = TIED ? "a" : "b";` (Transformer::constructModel's embedding)."""
    known = set(known)
    types = set(layer_types_used(body))
    masked = mask_non_code(body)
    for match in re.finditer(r"createLayer\s*\(\s*([A-Za-z_]\w*)\s*[,)]", masked):
        for assigned in re.finditer(rf"\b{match.group(1)}\s*=\s*([^;]*);", masked):
            text = body[assigned.start(1):assigned.end(1)]
            types |= {t for t in re.findall(r'"([A-Za-z0-9_]+)"', text) if t in known}
    for match in re.finditer(r"createLayer\s*\(\s*[^,;\"]*\?([^,;]*)", masked):
        text = body[match.start(1):match.end(1)]
        types |= {t for t in re.findall(r'"([A-Za-z0-9_]+)"', text) if t in known}
    return sorted(types)


def _bank_backward(bank, layer_type: str) -> Dict[str, str]:
    """The backward states the code bank recorded for a CausalLM layer type
    (layer:<type> first: a GPU variant declares the same type)."""
    entries = [e for e in (bank.list(kind="layer") if bank else [])
               if layer_type in ((e.get("evidence") or {}).get("layer_types") or [])
               and e.get("status") not in ("withdrawn", "rejected")]
    entries.sort(key=lambda e: (e["id"] != f"layer:{layer_type}", e["id"]))
    for entry in entries:
        backward = (entry.get("evidence") or {}).get("backward")
        if backward is not None:
            return dict(backward, **{"entry": entry["id"]})
    return {"entry": entries[0]["id"], "class": ""} if entries else {}


def _layer_row(layer_type: str, backward: Dict[str, str], where: str) -> dict:
    derivative, gradient = backward.get("derivative", NONE), backward.get("gradient", NONE)
    row = {"type": layer_type, "where": where, "class": backward.get("class", ""),
           "derivative": derivative, "gradient": gradient, "ok": True, "note": ""}
    if where == "unknown":
        row.update(ok=False, note="layer type not found in the checkout or the generated files")
    elif layer_type in FIRST_LAYER_TYPES:
        row["note"] = "first layer: no input gradient needed (frozen)"
    elif derivative != IMPLEMENTED:
        row.update(ok=False, note={
            THROWS: "calcDerivative throws: no backward pass",
            EMPTY: "calcDerivative is empty: the gradient would silently stop here",
        }.get(derivative, "no calcDerivative found (re-capture the code bank?)"))
    elif backward.get("inputs") == FREED:
        row.update(ok=False, inputs=FREED, note=(
            "calcDerivative reads the layer's inputs, which nntrainer does not keep for it in"
            " training (the outgoing derivative may even share their buffer), and the layer"
            " keeps no copy: its gradient would be computed from overwritten memory"))
    elif layer_type in LORA_TYPES and gradient != IMPLEMENTED:
        row.update(ok=False, note="calcGradient missing: the LoRA weights cannot train")
    elif layer_type in NORM_TYPES:
        row["note"] = ("can also train with lora_train_norms" if gradient == IMPLEMENTED
                       else "frozen (calcGradient missing, so lora_train_norms is not possible)")
    return row


def inference_only(code: str, layer_type: str) -> bool:
    """True when the graph code creates `layer_type` only as the inference side
    of `FOR_TRAINING ? "<type>_train" : "<type>"`."""
    twin = rf'FOR_TRAINING\s*\?\s*"{re.escape(layer_type + TRAIN_SUFFIX)}"\s*:\s*' \
           rf'"{re.escape(layer_type)}"'
    return (re.search(twin, code) is not None
            and len(re.findall(rf'"{re.escape(layer_type)}"', code))
            == len(re.findall(twin, code)))


def use_training_twins(layers: List[dict], code: str) -> List[dict]:
    """A layer without a usable backward pass does not block training when the
    graph creates it only for inference and its "<type>_train" twin (a written
    backward pass, knowledge/backward_writer.py) in training."""
    rows = {row["type"]: row for row in layers}
    for row in layers:
        twin = rows.get(row["type"] + TRAIN_SUFFIX)
        if row["ok"] or not twin or not twin["ok"] or not inference_only(code, row["type"]):
            continue
        row.update(ok=True, training=twin["type"],
                   note=f"inference only: training creates {twin['type']} ({twin['class']})")
        twin["note"] = (twin["note"] + "; " if twin["note"] else "") + (
            f"the training variant of {row['type']}")
    return layers


def lora_targets(code: str) -> List[str]:
    """The module names the graph code can adapt: hasLoRA("wq"), ... (the
    names nntr_config's lora_target lists)."""
    return sorted(set(re.findall(r'\bhasLoRA\s*\(\s*"([A-Za-z0-9_]+)"\s*\)', code)))


def attention_blockers(raw_config: Mapping, code: str) -> List[str]:
    """mha_core's training path rejects sliding-window attention, attention
    sinks, logit softcapping and non-causal attention."""
    cfg = raw_config or {}
    out = []
    if cfg.get("sliding_window") and cfg.get("use_sliding_window", True) is not False:
        out.append(f"sliding-window attention (sliding_window={cfg['sliding_window']})")
    if cfg.get("attn_logit_softcapping"):
        out.append(f"attention logit softcapping ({cfg['attn_logit_softcapping']})")
    if re.search(r'withKey\(\s*"use_sink"\s*,\s*"true"', code) or "Sink" in "".join(
            cfg.get("architectures") or []):
        out.append("attention sinks")
    if cfg.get("is_causal") is False or cfg.get("use_bidirectional_attention"):
        out.append("non-causal (bidirectional) attention")
    return out


# pylint: disable-next=too-many-locals
def check(files: Mapping[str, str], raw_config: Mapping, bank, root: Optional[Path]) -> dict:
    """Whether a generated model (its C++ `files`, Hugging Face `raw_config`)
    can be fine-tuned with LoRA on the checkout at `root` (code bank `bank`)."""
    if not training_api(bank):
        return {
            "status": NO_TRAINING, "layers": [], "wiring": [], "attention": [], "blockers": [],
            "stage2": [], "loss": "", "lora_targets": [],
            "summary": "This nntrainer checkout cannot train: its Transformer has no"
                       " initializeForTraining / hasLoRA (LoRA training is in the"
                       " npu-lora-htp-training branch).",
        }
    methods = effective_methods(files, bank)
    code = "\n".join(methods.values())
    generated = SourceIndex({n: t for n, t in files.items() if n.endswith((".h", ".hpp", ".cpp"))})
    core = core_index(root)
    known = set(generated.types) | set(core.types) | {
        t for e in (bank.list(kind="layer") if bank else [])
        for t in (e.get("evidence") or {}).get("layer_types") or []}
    layers = []
    for layer_type in sorted({t for body in methods.values() for t in created_types(body, known)}):
        # A bank entry without a backward record (captured under older rules,
        # or left from a checkout where the layer was still a CausalLM one --
        # swiglu moved into nntrainer) does not hide nntrainer's own layer.
        in_bank = _bank_backward(bank, layer_type)
        for where, backward in (("generated", generated.backward(layer_type)),
                                ("causallm", in_bank if "derivative" in in_bank else {}),
                                ("nntrainer", core.backward(layer_type)),
                                ("causallm", in_bank)):
            if backward:
                layers.append(_layer_row(layer_type, backward, where))
                break
        else:
            layers.append(_layer_row(layer_type, {}, "unknown"))
    use_training_twins(layers, code)
    tied = bool((raw_config or {}).get("tie_word_embeddings", False))
    wiring = [issue for label, body in methods.items()
              for issue in method_wiring_issues(label, body)] + head_issues(methods, tied)
    targets = lora_targets(code)
    if not targets and not wiring:
        wiring.append("training: the graph code calls hasLoRA() for no layer, so LoRA has"
                      " nothing to adapt")
    uses_mha = any(row["type"] == "mha_core" for row in layers)
    attention = attention_blockers(raw_config, code) if uses_mha else []
    blockers = ([f"{row['type']}: {row['note']}" for row in layers if not row["ok"]]
                + wiring + [f"mha_core cannot train with {a}" for a in attention])
    return {
        "status": BLOCKED if blockers else READY,
        "layers": layers,
        "wiring": wiring,
        "attention": attention,
        "blockers": blockers,
        "stage2": sorted({row["type"] for row in layers
                          if not row["ok"] and (row["derivative"] in (THROWS, EMPTY)
                                                or row.get("inputs") == FREED)}),
        "loss": "full_sequence" if tied else "last_token",
        "lora_targets": targets,
        "summary": ("Ready for LoRA fine-tuning" if not blockers
                    else f"Not trainable yet: {len(blockers)} problem(s)"),
        "methods": sorted(methods),
    }


def note_backward(readiness: dict, backward: Mapping[str, dict]) -> dict:
    """Readiness with each Stage 2 layer's written backward pass noted
    (review["backward"], knowledge/backward_writer.py). The layer still blocks
    training until the graph creates its "<type>_train" class when FOR_TRAINING."""
    for row in readiness.get("layers") or []:
        entry = (backward or {}).get(row.get("type"))
        if not entry or row.get("ok"):
            continue
        if entry.get("approved"):
            row["backward"] = "approved"
            row["note"] += (f"; {entry.get('class')} ({entry.get('train_type')}) has an approved"
                            " backward pass: the graph must create it when FOR_TRAINING")
        elif entry.get("ok"):
            row["backward"] = "written"
            row["note"] += (f"; {entry.get('class')} passed its gradient check and waits for"
                            " approval")
        else:
            row["backward"] = "failed"
    return readiness


def graph_fixes(readiness: Mapping) -> List[str]:
    """What an edit of the graph code alone fixes (knowledge/make_trainable.py):
    the wiring problems, and each layer whose approved training variant the
    graph does not create yet (note_backward marks it "approved")."""
    return list(readiness.get("wiring") or []) + [
        f"{row['type']}: the graph does not create its approved training variant"
        f" {row['type']}{TRAIN_SUFFIX} when FOR_TRAINING"
        for row in readiness.get("layers") or []
        if not row.get("ok") and row.get("backward") == "approved"
    ]


def blockers_beyond_the_graph(readiness: Mapping) -> List[str]:
    """What still blocks training after such an edit: a layer without an
    approved backward pass (Write backward first), an unknown layer type, or
    one of mha_core's training limits."""
    return [f"{row['type']}: {row['note']}" for row in readiness.get("layers") or []
            if not row.get("ok") and row.get("backward") != "approved"] + [
        f"mha_core cannot train with {a}" for a in readiness.get("attention") or []]
