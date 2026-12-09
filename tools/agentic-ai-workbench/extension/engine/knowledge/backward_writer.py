# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.

##
# @file backward_writer.py
# @brief Claude writes the backward pass of a layer that has none; a generated gtest checks it.
# @author prachi-t17 <prachi.t@samsung.com>

"""Stage 2 of fine-tuning: the backward pass of a layer that has none.

A layer whose calcDerivative throws (LFM2's causal_conv1d) stops LoRA
training at that layer. The Claude CLI writes a subclass of it,
`<type>_train_layer.{h,cpp}` in the generated model's layers/ folder,
registered as "<type>_train": its forwarding(training) computes the whole
sequence and it adds calcDerivative / calcGradient. Upstream's layer is not
touched.

The check is a gtest the workbench generates for any layer: it builds the
layer from what its finalize() requests and runs in Docker against the
nntrainer build.
  * forward: forwarding(training) gives what incremental_forwarding(0, T)
    gives (the inference path, which Verify compared with Hugging Face);
  * calcDerivative against central finite differences of sum(y * dy);
  * calcGradient likewise, for the weights the layer trains;
  * calcDerivative again with dx in x's own buffer, overwritten after the
    forward pass (nntrainer writes each outgoing derivative there).
Together these tie the backward pass to the verified forward pass. Failures
go back to Claude (at most 3 attempts). The result waits in
review["backward"][type] for a person to approve it; nothing uses it before.
"""

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Tuple

from . import codegen as cg
from . import docker_host
from . import verify
from .codegen_validator import ValidationResult
from .cpp_extract import find_classes, find_definitions, find_inline_methods, mask_non_code
from .training_readiness import EMPTY, THROWS, body_status, typed_classes

Log = Callable[[str], None]

TRAIN_SUFFIX = "_train"
MAX_ATTEMPTS = 3
#: The default shape of the check: one [B, C, H, W] input (B x 1 x T x W, as
#: the CausalLM sequence layers take it), one output, no properties.
DEFAULT_SPEC = {"inputs": [[1, 1, 5, 6]], "outputs": 1, "properties": []}
MAX_CHECK_VALUES = 512     # inputs (and trained weights) in all: two forwards per value
EPS, ATOL, RTOL = 1e-3, 2e-3, 2e-2
GRADCHECK_LINE = "WORKBENCH_GRADCHECK "
TESTS = ("Setup", "TrainingForwardMatchesInference", "InputGradientMatchesFiniteDifference",
         "WeightGradientMatchesFiniteDifference", "InputGradientSurvivesBufferReuse")
#: What each test checks, for the Review tab and the messages to Claude.
TEST_LABEL = {
    "Setup": "finalize() and supportBackwarding()",
    "TrainingForwardMatchesInference": "forwarding(training) = incremental_forwarding(0, T)",
    "InputGradientMatchesFiniteDifference": "calcDerivative vs finite differences",
    "WeightGradientMatchesFiniteDifference": "calcGradient vs finite differences",
    "InputGradientSurvivesBufferReuse": "calcDerivative with dx in x's overwritten buffer",
}

_SAFE_PROP = re.compile(r"^[A-Za-z0-9_]+=[A-Za-z0-9_.:,+-]*$")
#: The member a training layer of a `final` base wraps it in.
WRAPPED = "base_"


class BackwardError(RuntimeError):
    """The backward pass cannot be written or checked (missing layer, no Docker, bad state)."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ names
def train_class(base_class: str) -> str:
    """CausalConv1DLayer -> CausalConv1DTrainLayer; Foo -> FooTrain."""
    return (base_class[:-5] + "TrainLayer") if base_class.endswith("Layer") \
        else base_class + "Train"


def train_names(layer_type: str, base_class: str) -> Dict[str, str]:
    """The files, class and layer type of the training subclass of a layer."""
    return {
        "type": layer_type + TRAIN_SUFFIX,
        "class": train_class(base_class),
        "header": f"{layer_type}_train_layer.h",
        "source": f"{layer_type}_train_layer.cpp",
        "check": f"{layer_type}_train_check.json",
    }


def files_hash(files: Mapping[str, str]) -> str:
    """A short hash of the written files (an approval is for these exact files;
    codegen includes approved files in the model's sources by this hash)."""
    return cg.backward_files_hash(dict(files))


# ------------------------------------------------------------- the layer
def is_final(header: str, cls: str) -> bool:
    """True when the header declares `class [EXPORT] cls final`: it cannot be
    derived from, so the training layer wraps it instead."""
    return re.search(rf"\bclass\s+(?:[A-Z_]*EXPORT[A-Z_]*\s+)*{re.escape(cls)}\s+final\b",
                     mask_non_code(header)) is not None


def base_layer(bank, layer_type: str) -> dict:
    """The CausalLM layer that declares `layer_type`, from the code bank:
    {entry, class, namespace, header_name, header, source_name, source}."""
    entries = [e for e in (bank.list(kind="layer") if bank else [])
               if layer_type in ((e.get("evidence") or {}).get("layer_types") or [])
               and e.get("status") not in ("withdrawn", "rejected")]
    entries.sort(key=lambda e: (e["id"] != f"layer:{layer_type}", e["id"]))
    for listed in entries:
        entry = bank.get(listed["id"]) or listed
        files = entry.get("files") or {}
        headers = {n: t for n, t in files.items() if n.endswith((".h", ".hpp"))}
        for name, text in sorted(headers.items()):
            cls = typed_classes(text).get(layer_type)
            if not cls:
                continue
            stem = os.path.splitext(os.path.basename(name))[0]
            source_name = next((n for n in files if n.endswith(".cpp")
                                and os.path.splitext(os.path.basename(n))[0] == stem), "")
            namespace = re.search(r"\bnamespace\s+(\w+)\s*\{", mask_non_code(text))
            return {"entry": entry["id"], "class": cls, "final": is_final(text, cls),
                    "namespace": namespace.group(1) if namespace else "",
                    "header_name": os.path.basename(name), "header": text,
                    "source_name": os.path.basename(source_name),
                    "source": files.get(source_name, "")}
    raise BackwardError(f"the code bank has no CausalLM layer that declares {layer_type!r}"
                        " (capture the code bank from this checkout first)")


def _definitions(text: str, cls: str, methods: Tuple[str, ...]) -> List[str]:
    found = find_definitions(text) + find_inline_methods(text)
    return [d.text for d in found if d.class_name == cls and d.method in methods]


def examples(root: Optional[Path]) -> str:
    """The branch's own backward passes, as examples: RMSNormLayer's caching
    and calcDerivative, and the note on aliasing from swiglu."""
    parts = []
    if root:
        rms = Path(root) / "Applications" / "CausalLM" / "layers" / "rms_norm.cpp"
        if rms.is_file():
            text = rms.read_text(encoding="utf-8", errors="replace")
            defs = _definitions(text, "RMSNormLayer", ("finalize", "calcDerivative"))
            if defs:
                parts.append("// Applications/CausalLM/layers/rms_norm.cpp (this branch)\n"
                             + "\n\n".join(defs))
        swiglu = Path(root) / "nntrainer" / "layers" / "llm" / "swiglu_layer.cpp"
        if swiglu.is_file():
            text = swiglu.read_text(encoding="utf-8", errors="replace")
            note = re.search(r"/\*\*(?:(?!\*/).)*aliases each outgoing derivative(?:(?!\*/).)*\*/",
                             text, re.S)
            if note:
                parts.append("// nntrainer/layers/llm/swiglu_layer.cpp (this branch)\n"
                             + note.group(0))
    return "\n\n".join(parts)


# ---------------------------------------------------------------- prompt
SYSTEM = """You write the backward pass of one nntrainer layer so a CausalLM model that uses it can
be fine-tuned with LoRA. You write C++17 against nntrainer's layer API (layer_impl.h,
layer_context.h), FP32 only. Correctness first: plain loops over getData<float>() are fine.

Reply with the files only, each as
<<<FILE: name>>>
...contents...
<<<END FILE>>>
and nothing else."""


#: Why a layer needs a training subclass, by its Training readiness row.
PROBLEM_NO_BACKWARD = ("has no backward pass:\ncalcDerivative / calcGradient throw or do nothing,"
                       " so LoRA training cannot pass a gradient\nthrough it")
PROBLEM_FREED_INPUTS = (
    "has a calcDerivative that reads\nits inputs (context.getInput), which nntrainer does not keep"
    " for calcDerivative in training\n(rule 3), so its gradient is computed from overwritten"
    " memory. If the base can run in place\n(an `inplace` property), the training layer always"
    " runs with inplace=false")


def problem_of(review: dict, layer_type: str) -> str:
    """PROBLEM_FREED_INPUTS for a layer whose backward pass reads freed inputs,
    else PROBLEM_NO_BACKWARD."""
    rows = (review.get("training_readiness") or {}).get("layers") or []
    row = next((r for r in rows if r.get("type") == layer_type), {})
    return PROBLEM_FREED_INPUTS if row.get("inputs") == "freed" else PROBLEM_NO_BACKWARD


# pylint: disable-next=too-many-arguments
def prompt(layer_type: str, base: dict, names: Dict[str, str], example_text: str,
           problem: str = PROBLEM_NO_BACKWARD) -> str:
    """The user prompt for Claude."""
    full = f"{base['namespace']}::{base['class']}" if base["namespace"] else base["class"]
    if base.get("final"):
        shape = (
            f"Write a training layer that wraps it. {full} is declared `final`, so it cannot be\n"
            "derived from (do not get around that, e.g. with `#define final`):\n\n"
            f"- {names['header']}: declares `class {names['class']} : public nntrainer::Layer`\n"
            f"  holding one `{full} {WRAPPED}` member, in namespace"
            f" {base['namespace'] or '(the same as the base)'}")
        rule1 = (
            f"1. Do not change the base layer; wrap it. Forward to {WRAPPED} everything inference\n"
            f"   does -- setProperty(), finalize(), incremental_forwarding(), forwarding(context,"
            " false),\n   exportTo(), setBatch() -- so the inference paths run the base's own"
            f" code. {WRAPPED}.finalize(context)\n   requests the base's weights and tensors in"
            " the context in order (the first requestWeight is\n   weight 0); request what you"
            " add after it (your indices follow the base's).")
    else:
        shape = (
            "Write a training subclass of it:\n\n"
            f"- {names['header']}: declares `class {names['class']} : public {full}`\n"
            f"  in namespace {base['namespace'] or '(the same as the base)'}")
        rule1 = (
            "1. Do not change the base layer; derive from it. Members it keeps private are not"
            " yours:\n   get weights and tensors by the index they were requested in (finalize()"
            " requests them in\n   order, the first requestWeight is weight 0), or override"
            " finalize(), call the base's\n   finalize() first and request what you add after it"
            " (your indices follow the base's).")
    rules = f"""# Task
The layer type "{layer_type}" (class {full}, header {base['header_name']}) {problem}.
{shape}, with
  `inline static const std::string type = "{names['type']}";`, getType() returning it, and
  supportBackwarding() returning true. Include the base header as
  `#include <{base['header_name']}>`.
- {names['source']}: its definitions.
- Optionally {names['check']}: {{"inputs": [[B, C, H, W], ...], "outputs": n,
  "properties": ["key=value", ...]}} for the gradient check, when the default
  {json.dumps(DEFAULT_SPEC)} does not fit this layer (at most {MAX_CHECK_VALUES} input values
  in all; properties go to setProperty()).

# Rules
{rule1}
2. Training calls forwarding(context, true) on the whole sequence (the input's height),
   never incremental_forwarding. It must compute exactly what incremental_forwarding(context,
   0, T, false) computes for every position. Leave the inference paths as they are.
3. nntrainer calls calcGradient first, then calcDerivative. It writes each outgoing derivative
   (context.getOutgoingDerivative(i)) into input i's own buffer, which may also hold other
   data by then: calcDerivative must not read context.getInput(i). Whatever the backward pass
   needs from the forward pass, cache it in forwarding(training) in a tensor requested in
   finalize() with nntrainer::TensorLifespan::ITERATION_LIFESPAN (as rms_norm's x_cache
   below). Assign every element of each outgoing derivative (never +=).
4. calcGradient is called whenever the layer node is trainable, even when every weight was
   requested with trainable=false (most CausalLM weights are frozen under LoRA). For such
   weights it must do nothing and must not throw (say so in a comment). For a weight that
   trains (context.weightHasGradient(i)), write its gradient into context.getWeightGrad(i):
   assign when context.isGradientFirstAccess(i), add otherwise.
5. Handle every batch row. Include only headers the base layer already uses and the standard
   library. No printing, no new dependencies.

# How it is checked
A generated gtest builds {names['class']} from what its finalize() requests (inputs filled with
values in [-0.5, 0.5), weights likewise) and checks:
- forwarding(training) equals incremental_forwarding(0, T, false) on the same input;
- calcDerivative against central finite differences of loss = sum(y * dy)
  (eps {EPS}, |analytic - numeric| <= {ATOL} + {RTOL} * |numeric|);
- calcGradient the same way, for the weights that train;
- calcDerivative again with dx sharing x's buffer, which holds other values after the
  forward pass and calcGradient.
"""
    parts = [rules, f"# The base layer: {base['header_name']}\n```cpp\n{base['header']}\n```"]
    if base.get("source"):
        parts.append(f"# The base layer: {base['source_name']}\n```cpp\n{base['source']}\n```")
    if example_text:
        parts.append("# Examples of backward passes in this nntrainer branch\n```cpp\n"
                     + example_text + "\n```")
    return "\n\n".join(parts)


# ----------------------------------------------------------------- checks
def check_spec(files: Mapping[str, str], names: Dict[str, str]) -> Tuple[dict, List[str]]:
    """The gradient check's shape: Claude's <type>_train_check.json, else the default."""
    text = files.get(names["check"])
    if not text:
        return dict(DEFAULT_SPEC), []
    try:
        raw = json.loads(text)
    except ValueError as exc:
        return dict(DEFAULT_SPEC), [f"{names['check']}: not JSON ({exc})"]
    errors = []
    inputs = raw.get("inputs", DEFAULT_SPEC["inputs"])
    if not (isinstance(inputs, list) and inputs and all(
            isinstance(d, list) and len(d) == 4 and all(isinstance(v, int) and v > 0 for v in d)
            for d in inputs)):
        errors.append(f"{names['check']}: inputs must be a list of [B, C, H, W] positive ints")
        inputs = DEFAULT_SPEC["inputs"]
    total = sum(d[0] * d[1] * d[2] * d[3] for d in inputs)
    if total > MAX_CHECK_VALUES:
        errors.append(f"{names['check']}: {total} input values; at most {MAX_CHECK_VALUES}")
    outputs = raw.get("outputs", 1)
    if not isinstance(outputs, int) or not 1 <= outputs <= 8:
        errors.append(f"{names['check']}: outputs must be an int from 1 to 8")
        outputs = 1
    props = raw.get("properties", [])
    if not isinstance(props, list) or not all(isinstance(p, str) and _SAFE_PROP.match(p)
                                              for p in props):
        errors.append(f"{names['check']}: properties must be \"key=value\" strings")
        props = []
    return {"inputs": inputs, "outputs": outputs, "properties": props}, errors


def _wrapper_errors(header: str, source: str, names: Dict[str, str], base: dict) -> List[str]:
    """What is wrong with the wrapper of a `final` base layer: it must not
    define `final` away, must hold the base as WRAPPED and run the base's
    incremental_forwarding for inference."""
    code = mask_non_code(header + "\n" + source)
    errors = []
    if re.search(r"#\s*(?:define|undef)\s+final\b", code):
        errors.append(f"{base['class']} is final: wrap it (a {WRAPPED} member), do not define"
                      " `final` away")
    if not re.search(rf"\b(?:\w+::)*{re.escape(base['class'])}\s+{WRAPPED}\s*[;{{]",
                     mask_non_code(header)):
        errors.append(f"{names['class']} must hold the base layer as `{base['class']}"
                      f" {WRAPPED};` ({base['class']} is final)")
    forward = _definitions(header + "\n" + source, names["class"], ("incremental_forwarding",))
    if not forward or not re.search(rf"\b{WRAPPED}\s*\.\s*incremental_forwarding\s*\(",
                                    mask_non_code(forward[0])):
        errors.append(f"{names['class']}::incremental_forwarding must call"
                      f" {WRAPPED}.incremental_forwarding (inference runs the base's code)")
    return errors


def _class_errors(header: str, source: str, names: Dict[str, str], base: dict) -> List[str]:
    """The training class is declared and derives from (or, for a final base,
    wraps) the base layer."""
    classes = {c.name: c.bases for c in find_classes(header)}
    if names["class"] not in classes:
        return [f"{names['header']} does not declare class {names['class']}"]
    if base.get("final"):
        return _wrapper_errors(header, source, names, base)
    if not any(b.rsplit("::", maxsplit=1)[-1] == base["class"] for b in classes[names["class"]]):
        return [f"{names['class']} does not derive from {base['class']}"]
    return []


def static_errors(files: Mapping[str, str], names: Dict[str, str], base: dict) -> List[str]:
    """What is wrong with Claude's files before anything is compiled."""
    errors = [f"{n} is missing" for n in (names["header"], names["source"]) if not files.get(n)]
    if errors:
        return errors
    header, source = files[names["header"]], files[names["source"]]
    if not re.search(r"#\s*include\s*[<\"]" + re.escape(base["header_name"]) + r"[>\"]", header):
        errors.append(f"{names['header']} does not include <{base['header_name']}>")
    errors += _class_errors(header, source, names, base)
    if typed_classes(header).get(names["type"]) != names["class"]:
        errors.append(f'{names["class"]} must declare type = "{names["type"]}"')
    support = _definitions(header + "\n" + source, names["class"], ("supportBackwarding",))
    if not support or not re.search(r"return\s+true\s*;", support[0]):
        errors.append(f"{names['class']}::supportBackwarding() must return true")
    for method in ("forwarding", "calcDerivative", "calcGradient"):
        bodies = [d for d in find_definitions(source) + find_inline_methods(header + "\n" + source)
                  if d.class_name == names["class"] and d.method == method]
        if not bodies:
            errors.append(f"{names['class']}::{method} is not overridden")
            continue
        state = body_status(bodies[0].body)
        if state == THROWS:
            errors.append(f"{names['class']}::{method} throws")
        elif state == EMPTY and method != "calcGradient":
            errors.append(f"{names['class']}::{method} is empty")
    if re.search(r"\b(?:std::cout|printf|std::cerr)\b", mask_non_code(source)):
        errors.append(f"{names['source']} prints; remove the output")
    if base.get("source_name") and re.search(
            r"#\s*include\s*[<\"]" + re.escape(base["source_name"]) + r"[>\"]", source):
        errors.append(f"{names['source']} includes the base layer's .cpp")
    return errors + check_spec(files, names)[1]


# ---------------------------------------------------------------- harness
HARNESS = r"""// Generated by the AI Compiler Workbench (knowledge/backward_writer.py).
// Checks the backward pass written for the "@@TYPE@@" layer: the layer is
// built from what its finalize() requests; finite differences of
// loss = sum(y * dy) are the reference.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <deque>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <layer_context.h>
#include <tensor.h>
#include <var_grad.h>
#include <weight.h>

#include "@@HEADER@@"

namespace {

using LayerUnderTest = @@CLASS@@;

const std::vector<std::array<unsigned int, 4>> kInputDims = {@@INPUTS@@};
const unsigned int kOutputs = @@OUTPUTS@@;
const std::vector<std::string> kProperties = {@@PROPERTIES@@};

constexpr float kEps = @@EPS@@f;
constexpr double kAtol = @@ATOL@@, kRtol = @@RTOL@@;
constexpr double kSameAtol = 1e-5, kSameRtol = 1e-5;
constexpr unsigned int kWeightSeed = 11, kInputSeed = 23, kGradSeed = 37;

/** Deterministic values in [-0.5, 0.5). */
void fill(nntrainer::Tensor &t, unsigned int seed) {
  unsigned int s = seed * 2654435761u + 1u;
  float *p = t.getData<float>();
  for (size_t i = 0; i < t.size(); ++i) {
    s = s * 1664525u + 1013904223u;
    p[i] = static_cast<float>((s >> 8) & 0xFFFFu) / 65536.0f - 0.5f;
  }
}

/** What another tensor might have left in a reused buffer. */
void scramble(nntrainer::Tensor &t) {
  float *p = t.getData<float>();
  for (size_t i = 0; i < t.size(); ++i)
    p[i] = 1.0e3f * static_cast<float>(i % 7 + 1);
}

std::string where(const nntrainer::TensorDim &d, size_t i) {
  const size_t w = d.width(), h = d.height(), c = d.channel();
  std::ostringstream o;
  o << "[b" << i / (c * h * w) << " c" << (i / (h * w)) % c << " h" << (i / w) % h << " w"
    << i % w << "]";
  return o.str();
}

std::string quoted(const std::string &s) {
  std::string out = "\"";
  for (char ch : s) {
    if (ch == '"' || ch == '\\')
      out += std::string("\\") + ch;
    else
      out += (static_cast<unsigned char>(ch) < 0x20) ? ' ' : ch;
  }
  return out + "\"";
}

/** One check's result, printed as a WORKBENCH_GRADCHECK line for the workbench. */
struct Report {
  std::string test, tensor;
  size_t count = 0, bad = 0;
  double worst = 0.0;
  std::vector<std::string> first;
  std::string note;

  void compare(const float *got, const std::vector<double> &want, const nntrainer::TensorDim &d,
               double atol, double rtol, const char *got_name, const char *want_name) {
    for (size_t i = 0; i < want.size(); ++i) {
      const double diff = std::fabs(static_cast<double>(got[i]) - want[i]);
      worst = std::max(worst, diff);
      ++count;
      if (!(diff <= atol + rtol * std::fabs(want[i]))) {
        ++bad;
        if (first.size() < 4) {
          std::ostringstream o;
          o << tensor << where(d, i) << " " << got_name << " " << got[i] << ", " << want_name
            << " " << want[i];
          first.push_back(o.str());
        }
      }
    }
  }

  void print() const {
    std::ostringstream o;
    o << "@@LINE@@{\"test\": " << quoted(test) << ", \"tensor\": " << quoted(tensor)
      << ", \"count\": " << count << ", \"bad\": " << bad
      << ", \"worst\": " << (std::isfinite(worst) ? worst : 1e300) << ", \"note\": " << quoted(note) << ", \"first\": [";
    for (size_t i = 0; i < first.size(); ++i)
      o << (i ? ", " : "") << quoted(first[i]);
    o << "]}";
    std::printf("%s\n", o.str().c_str());
    std::fflush(stdout);
  }
};

/** The layer, its contexts and the tensors they point at. */
struct Rig {
  LayerUnderTest layer;
  std::unique_ptr<nntrainer::InitLayerContext> init;
  std::deque<nntrainer::Tensor> store;
  std::vector<nntrainer::Weight> weights;
  std::vector<nntrainer::Var_Grad> inputs, outputs, tensors;
  std::vector<bool> trains;
  std::vector<nntrainer::TensorLifespan> lifespans;
  std::unique_ptr<nntrainer::RunLayerContext> ctx;

  nntrainer::Tensor &make(const nntrainer::TensorDim &dim) {
    store.emplace_back(dim, true);
    store.back().setZero();
    return store.back();
  }

  explicit Rig(bool dx_in_x = false) {
    if (!kProperties.empty())
      layer.setProperty(kProperties);
    std::vector<nntrainer::TensorDim> dims;
    for (const auto &d : kInputDims)
      dims.emplace_back(d[0], d[1], d[2], d[3]);
    init = std::make_unique<nntrainer::InitLayerContext>(
      dims, std::vector<bool>(kOutputs, true), false, "wb_gradcheck", "", 0.0f,
      std::array<std::string, 3>{"NCHW", "FP32", "FP32"});
    layer.finalize(*init);

    const nntrainer::Tensor none;
    weights.reserve(init->getWeightsSpec().size());
    for (const auto &spec : init->getWeightsSpec()) {
      const bool trains_now = std::get<7>(spec);
      nntrainer::Tensor &v = make(std::get<0>(spec));
      const nntrainer::Tensor &g = trains_now ? make(std::get<1>(spec)) : none;
      weights.emplace_back(v, g, none, std::get<8>(spec));
      trains.push_back(trains_now);
    }
    tensors.reserve(init->getTensorsSpec().size());
    for (const auto &spec : init->getTensorsSpec()) {
      tensors.emplace_back(spec, true);
      lifespans.push_back(std::get<4>(spec));
    }
    inputs.reserve(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
      nntrainer::Tensor &x = make(init->getInputDimensions()[i]);
      nntrainer::Tensor &dx = dx_in_x ? x : make(init->getInputDimensions()[i]);
      inputs.emplace_back(x, dx, "input" + std::to_string(i));
    }
    outputs.reserve(init->getOutSpecs().size());
    for (const auto &spec : init->getOutSpecs()) {
      nntrainer::Tensor &y = make(spec.variable_spec.dim);
      nntrainer::Tensor &dy = make(spec.variable_spec.dim);
      outputs.emplace_back(y, dy, "output" + std::to_string(outputs.size()));
    }
    std::vector<nntrainer::Weight *> w;
    for (auto &item : weights)
      w.push_back(&item);
    auto view = [](std::vector<nntrainer::Var_Grad> &list) {
      std::vector<nntrainer::Var_Grad *> out;
      for (auto &item : list)
        out.push_back(&item);
      return out;
    };
    ctx = std::make_unique<nntrainer::RunLayerContext>(
      "wb_gradcheck", true, 0.0f, false, 1.0f, nullptr, false, w, view(inputs),
      view(outputs), view(tensors));
    for (size_t i = 0; i < weights.size(); ++i)
      fill(ctx->getWeight(i), kWeightSeed + i);
    for (size_t i = 0; i < inputs.size(); ++i)
      fill(ctx->getInput(i), kInputSeed + i);
    for (size_t i = 0; i < outputs.size(); ++i)
      fill(ctx->getOutputGradUnsafe(i), kGradSeed + i);
  }

  double loss() {
    double sum = 0.0;
    for (size_t o = 0; o < outputs.size(); ++o) {
      const nntrainer::Tensor &y = ctx->getOutput(o);
      const float *yp = y.getData<float>();
      const float *dyp = ctx->getOutputGradUnsafe(o).getData<float>();
      for (size_t j = 0; j < y.size(); ++j)
        sum += static_cast<double>(yp[j]) * static_cast<double>(dyp[j]);
    }
    return sum;
  }

  double lossAt(float *value, float to) {
    const float keep = *value;
    *value = to;
    layer.forwarding(*ctx, true);
    const double out = loss();
    *value = keep;
    return out;
  }

  /** calcGradient (nntrainer calls it for a trainable node), zeroing the gradients first. */
  void gradient() {
    for (size_t i = 0; i < weights.size(); ++i)
      if (trains[i])
        ctx->getWeightGrad(i).setZero();
    layer.calcGradient(*ctx);
  }

  /** Buffers whose lifespan ends before calcDerivative get other data. */
  void reuseForwardOnlyTensors() {
    for (size_t i = 0; i < tensors.size(); ++i) {
      const unsigned int ls = static_cast<unsigned int>(lifespans[i]);
      if (ls != 0 && (ls & static_cast<unsigned int>(
                             nntrainer::TensorLifespan::CALC_DERIV_LIFESPAN)) == 0)
        scramble(ctx->getTensor(i));
    }
  }
};

std::vector<double> copyOf(const nntrainer::Tensor &t) {
  const float *p = t.getData<float>();
  return std::vector<double>(p, p + t.size());
}

} // namespace

TEST(WorkbenchGradcheck, Setup) {
  Report report{"Setup", "layer"};
  std::unique_ptr<Rig> rig;
  try {
    rig = std::make_unique<Rig>();
  } catch (const std::exception &e) {
    report.note = std::string("building the layer threw: ") + e.what();
    report.bad = 1;
  }
  if (rig && !rig->layer.supportBackwarding()) {
    report.note = "supportBackwarding() returns false";
    report.bad = 1;
  }
  if (rig) {
    std::ostringstream o;
    o << rig->weights.size() << " weight(s), "
      << std::count(rig->trains.begin(), rig->trains.end(), true) << " trained; "
      << rig->tensors.size() << " tensor(s); " << rig->outputs.size() << " output(s)";
    report.note += (report.note.empty() ? "" : "; ") + o.str();
  }
  report.print();
  ASSERT_EQ(report.bad, 0u) << report.note;
}

TEST(WorkbenchGradcheck, TrainingForwardMatchesInference) {
  Rig train, infer;
  train.layer.forwarding(*train.ctx, true);
  Report report{"TrainingForwardMatchesInference", "output0"};
  try {
    infer.layer.incremental_forwarding(*infer.ctx, 0, kInputDims[0][2], false);
  } catch (const std::exception &e) {
    report.note = std::string("no inference path to compare with: ") + e.what();
    report.print();
    GTEST_SKIP() << report.note;
  }
  for (size_t o = 0; o < train.outputs.size(); ++o) {
    report.tensor = "output" + std::to_string(o);
    report.compare(train.ctx->getOutput(o).getData<float>(),
                   copyOf(infer.ctx->getOutput(o)), train.ctx->getOutput(o).getDim(),
                   kSameAtol, kSameRtol, "training", "inference");
  }
  report.print();
  EXPECT_EQ(report.bad, 0u) << report.first.size() << " shown; first: "
                            << (report.first.empty() ? "" : report.first[0]);
}

TEST(WorkbenchGradcheck, InputGradientMatchesFiniteDifference) {
  Rig rig;
  rig.layer.forwarding(*rig.ctx, true);
  rig.gradient();
  rig.layer.calcDerivative(*rig.ctx);
  std::vector<std::vector<double>> analytic;
  for (size_t i = 0; i < rig.inputs.size(); ++i)
    analytic.push_back(copyOf(rig.ctx->getOutgoingDerivative(i)));
  Report report{"InputGradientMatchesFiniteDifference", "dx0"};
  for (size_t i = 0; i < rig.inputs.size(); ++i) {
    nntrainer::Tensor &x = rig.ctx->getInput(i);
    float *xp = x.getData<float>();
    std::vector<double> numeric(x.size());
    for (size_t j = 0; j < x.size(); ++j)
      numeric[j] = (rig.lossAt(xp + j, xp[j] + kEps) - rig.lossAt(xp + j, xp[j] - kEps)) /
                   (2.0 * kEps);
    std::vector<float> got(analytic[i].begin(), analytic[i].end());
    report.tensor = "dx" + std::to_string(i);
    report.compare(got.data(), numeric, x.getDim(), kAtol, kRtol, "analytic", "numeric");
  }
  report.print();
  EXPECT_EQ(report.bad, 0u) << (report.first.empty() ? "" : report.first[0]);
}

TEST(WorkbenchGradcheck, WeightGradientMatchesFiniteDifference) {
  Rig rig;
  Report report{"WeightGradientMatchesFiniteDifference", ""};
  if (std::find(rig.trains.begin(), rig.trains.end(), true) == rig.trains.end()) {
    report.note = "no weight trains (every weight is requested with trainable=false)";
    report.print();
    GTEST_SKIP() << report.note;
  }
  rig.layer.forwarding(*rig.ctx, true);
  rig.gradient();
  for (size_t i = 0; i < rig.weights.size(); ++i) {
    if (!rig.trains[i])
      continue;
    const std::vector<double> analytic = copyOf(rig.ctx->getWeightGrad(i));
    nntrainer::Tensor &w = rig.ctx->getWeight(i);
    float *wp = w.getData<float>();
    const size_t n = std::min<size_t>(w.size(), @@MAX_VALUES@@);
    std::vector<double> numeric(n);
    for (size_t j = 0; j < n; ++j)
      numeric[j] = (rig.lossAt(wp + j, wp[j] + kEps) - rig.lossAt(wp + j, wp[j] - kEps)) /
                   (2.0 * kEps);
    std::vector<float> got(analytic.begin(), analytic.begin() + n);
    report.tensor = "dW" + std::to_string(i);
    report.compare(got.data(), numeric, w.getDim(), kAtol, kRtol, "analytic", "numeric");
  }
  report.print();
  EXPECT_EQ(report.bad, 0u) << (report.first.empty() ? "" : report.first[0]);
}

TEST(WorkbenchGradcheck, InputGradientSurvivesBufferReuse) {
  Rig plain, shared(true);
  plain.layer.forwarding(*plain.ctx, true);
  plain.gradient();
  plain.layer.calcDerivative(*plain.ctx);
  shared.layer.forwarding(*shared.ctx, true);
  shared.gradient();
  for (size_t i = 0; i < shared.inputs.size(); ++i)
    scramble(shared.ctx->getInput(i)); // x's buffer now belongs to dx
  shared.reuseForwardOnlyTensors();
  shared.layer.calcDerivative(*shared.ctx);
  Report report{"InputGradientSurvivesBufferReuse", "dx0"};
  for (size_t i = 0; i < shared.inputs.size(); ++i) {
    report.tensor = "dx" + std::to_string(i);
    report.compare(shared.ctx->getOutgoingDerivative(i).getData<float>(),
                   copyOf(plain.ctx->getOutgoingDerivative(i)),
                   shared.ctx->getInput(i).getDim(), kSameAtol, kSameRtol, "reused buffer",
                   "own buffer");
  }
  report.print();
  EXPECT_EQ(report.bad, 0u) << (report.first.empty() ? "" : report.first[0]);
}
"""


def _cpp_string(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def harness_source(names: Dict[str, str], namespace: str, spec: dict) -> str:
    """The gtest that checks the training subclass (see HARNESS)."""
    cls = f"{namespace}::{names['class']}" if namespace else names["class"]
    values = {
        "TYPE": names["type"], "HEADER": names["header"], "CLASS": cls,
        "INPUTS": ", ".join("{" + ", ".join(str(v) for v in d) + "}" for d in spec["inputs"]),
        "OUTPUTS": str(spec["outputs"]),
        "PROPERTIES": ", ".join(_cpp_string(p) for p in spec["properties"]),
        "EPS": repr(EPS), "ATOL": repr(ATOL), "RTOL": repr(RTOL),
        "MAX_VALUES": str(MAX_CHECK_VALUES), "LINE": GRADCHECK_LINE.replace('"', '\\"'),
    }
    out = HARNESS
    for key, value in values.items():
        out = out.replace(f"@@{key}@@", value)
    return out


def parse_gradcheck(output: str, tests: Mapping[str, dict]) -> Tuple[Dict[str, dict], List[str]]:
    """The checks ({test: {status, count, bad, worst, note, first}}) and the
    failures, in words, from the harness output and its gtest JSON."""
    checks: Dict[str, dict] = {}
    for line in output.splitlines():
        if line.startswith(GRADCHECK_LINE):
            try:
                item = json.loads(line[len(GRADCHECK_LINE):])
            except ValueError:
                continue
            checks[item.pop("test", "")] = item
    errors = []
    checks = {name: dict(checks.get(name) or {}, label=TEST_LABEL[name]) for name in TESTS}
    for name in TESTS:
        result = tests.get(name)
        item = checks[name]
        if result is None:
            item["status"] = "not run"
            errors.append(f"{TEST_LABEL[name]}: did not run (the harness crashed before it)")
            continue
        skipped = result.get("result") == "SKIPPED" or "SKIP" in result.get("status", "").upper()
        failed = bool(result.get("failures"))
        item["status"] = "skipped" if skipped else "failed" if failed else "passed"
        if failed:
            if item.get("bad") and item.get("count"):   # Setup reports a count-less failure
                errors.append(
                    f"{TEST_LABEL[name]}: {item['bad']} of {item['count']} value(s) differ"
                    f" (worst by {item.get('worst', 0):.3g}); first: "
                    + "; ".join(item.get("first") or []))
            else:
                reason = (item.get("note") or result["failures"][0]).strip().splitlines()
                errors.append(f"{TEST_LABEL[name]}: " + " ".join(reason[:6])[:600])
    return checks, errors


# ------------------------------------------------------------ Docker run
# pylint: disable-next=too-many-locals,too-many-arguments
def run_gradcheck(files: Mapping[str, str], names: Dict[str, str], base: dict, work: Path,
                  ex, ninja, bdir: Path, log: Log, timeout: int = 900) -> dict:
    """Build and run the check for Claude's files in Docker:
    {ok, status, checks, errors, log}."""
    spec, _ = check_spec(files, names)
    src_dir = work / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (src_dir / name).write_text(text, encoding="utf-8", newline="\n")
    harness = src_dir / f"wb_gradcheck_{names['type']}.cpp"
    harness.write_text(harness_source(names, base["namespace"], spec), encoding="utf-8",
                       newline="\n")
    sources = [src_dir / names["source"], harness]
    ok_, detail = ex.push([*sources, src_dir / names["header"]])
    if not ok_:
        return {"ok": False, "status": "build_failed", "checks": {},
                "errors": [f"copying into Docker: {detail[-300:]}"], "log": detail}
    obj_dir = work / "obj"
    ex.mkdirs([obj_dir])
    logs, errors = [], []
    for src in sources:
        log(f"Compiling {src.name} with the nntrainer build's flags ({ex.describe()}) ...")
        _ok, errs, text = verify.compile_source(ninja, bdir, src, obj_dir / (src.stem + ".o"),
                                                [src_dir], ex, timeout)
        logs.append(text)
        errors += errs
    if errors:
        return {"ok": False, "status": "build_failed", "checks": {},
                "errors": [f"compile: {e['file']}:{e['line']}: {e['message']}"
                           for e in errors[:12]], "log": "\n\n".join(logs)[-12000:]}
    exe = work / f"wb_gradcheck_{names['type']}"
    log("Linking the check against the nntrainer libraries ...")
    ok_, errs, text = verify.link_objects(ninja, bdir, [obj_dir / (s.stem + ".o") for s in sources],
                                          exe, ex, timeout, verify.link_extras(ex, gtest=True))
    logs.append(text)
    if not ok_:
        return {"ok": False, "status": "build_failed", "checks": {},
                "errors": [f"link: {e['message']}" for e in errs[:12]],
                "log": "\n\n".join(logs)[-12000:]}
    gjson = work / "gtest.json"
    if gjson.exists():
        gjson.unlink()
    log("Running the gradient check ...")
    code, out = ex.run([ex.path(exe), "--gtest_output=json:" + ex.path(gjson)], work, timeout,
                       env_extra=ex.lib_env(ex.lib_paths()))
    ex.pull(gjson)
    checks, errors = parse_gradcheck(out, verify.parse_gtest(gjson))
    passed = not errors and code == 0
    if not errors and code != 0:
        errors = [f"the check exited with {code}: {out.strip()[-400:]}"]
    return {"ok": passed, "status": "passed" if passed else "failed", "checks": checks,
            "errors": errors, "log": ("\n\n".join(logs) + "\n\n$ gradcheck\n" + out)[-16000:]}


# ------------------------------------------------------------------ action
def _layers_dir(review: dict) -> Path:
    return Path(review["out_dir"]) / "layers"


def _save(review_path: Path, layer_type: str, entry: dict) -> dict:
    fresh = cg.load_review(review_path)
    fresh.setdefault("backward", {})[layer_type] = entry
    fresh["updated_at"] = _now()
    review_path.write_text(json.dumps(fresh, indent=2, default=str), encoding="utf-8")
    return fresh


def needs_backward(review: dict) -> List[str]:
    """The layer types readiness found without a backward pass (Stage 2's list)."""
    return list((review.get("training_readiness") or {}).get("stage2") or [])


# pylint: disable-next=too-many-locals,too-many-arguments
def write_backward(review_path: os.PathLike, layer_type: str, bank, llm,
                   nntrainer_root: Optional[os.PathLike] = None,
                   max_attempts: int = MAX_ATTEMPTS, log: Log = print,
                   timeout: int = 900) -> dict:
    """Ask Claude for the backward pass of `layer_type`, check it in Docker,
    and keep the result in review["backward"][layer_type], unapproved."""
    review_path = Path(review_path)
    review = cg.load_review(review_path)
    if layer_type not in needs_backward(review):
        raise BackwardError(
            f"{layer_type!r} is not in Training readiness's list of layers without a backward"
            " pass (" + (", ".join(needs_backward(review)) or "none") + "); run Training"
            " readiness again first")
    passed, detail = docker_host.daemon_status()
    if not passed:
        raise BackwardError(detail)
    root = verify.resolve_root(nntrainer_root)
    base = base_layer(bank, layer_type)
    names = train_names(layer_type, base["class"])
    out_dir = Path(review["out_dir"])
    work = out_dir / ".codegen" / f"backward_{layer_type}"
    work.mkdir(parents=True, exist_ok=True)
    user = prompt(layer_type, base, names, examples(root), problem_of(review, layer_type))
    (work / "system_prompt.txt").write_text(SYSTEM, encoding="utf-8")
    (work / "user_prompt.txt").write_text(user, encoding="utf-8")

    ex = verify.DockerExecutor(root)
    status = verify.build_status(root, ex=ex)
    if status["ok"]:
        status = verify.ensure_libraries(root, log, ex=ex)
    if not status["ok"]:
        raise BackwardError("the nntrainer build in Docker is not ready: "
                            + str(status.get("why") or status.get("status")))
    bdir = Path(status["build_dir"])
    ninja = verify.Ninja(bdir / "build.ninja")
    last: Dict[str, dict] = {}

    def check(files: Dict[str, str]) -> ValidationResult:
        errors = static_errors(files, names, base)
        if errors:
            last["run"] = {"ok": False, "status": "invalid", "checks": {}, "errors": errors}
            return ValidationResult(errors=errors)
        attempt_dir = out_dir / "backward" / layer_type
        last["run"] = run_gradcheck(files, names, base, attempt_dir, ex, ninja, bdir, log, timeout)
        return ValidationResult(errors=list(last["run"]["errors"]))

    log(f"Claude CLI: writing the backward pass of {layer_type} ({base['class']}) as"
        f" {names['class']} ...")
    files, vres, attempts = cg._llm_loop(  # pylint: disable=protected-access
        None, bank, llm, SYSTEM, user, work, max_attempts, log, check=check,
        keep=(names["header"], names["source"], names["check"]), tag="backward_")
    run = last.get("run") or {"ok": False, "status": "no_reply", "checks": {},
                              "errors": list(vres.errors)}
    saved = {}
    if files:
        layers = _layers_dir(review)
        layers.mkdir(parents=True, exist_ok=True)
        for name in (names["header"], names["source"], names["check"]):
            if name not in files and (layers / name).is_file():
                (layers / name).unlink()             # left from an earlier attempt
        for name, text in files.items():
            (layers / name).write_text(text, encoding="utf-8", newline="\n")
            saved[name] = str(layers / name)
    entry = {
        "at": _now(), "ok": bool(run.get("ok")) and vres.passed,
        "status": run.get("status") if files else "no_reply",
        "attempts": attempts, "base_class": base["class"], "base_entry": base["entry"],
        "class": names["class"], "train_type": names["type"], "files": saved,
        "files_hash": files_hash(files) if files else "",
        "checks": run.get("checks") or {}, "errors": list(vres.errors)[:20],
        "log": str(run.get("log", ""))[-16000:],
        "approved": False, "approved_by": "", "approved_at": "",
    }
    if entry["ok"]:
        log(f"{layer_type}: the backward pass Claude wrote passed every check (attempt"
            f" {attempts}). It waits for your approval in the Review tab.")
    else:
        log(f"{layer_type}: the backward pass did not pass after {attempts} attempt(s): "
            + "; ".join(entry["errors"][:3]))
    return _save(review_path, layer_type, entry)


def current_files(entry: dict) -> Dict[str, str]:
    """The written files as they are on disk now ({} when one is gone)."""
    out = {}
    for name, path in (entry.get("files") or {}).items():
        if not Path(path).is_file():
            return {}
        out[name] = Path(path).read_text(encoding="utf-8")
    return out


def set_backward_status(review_path: os.PathLike, layer_type: str, action: str, actor: str,
                        reason: str = "") -> dict:
    """A person approves or rejects a written backward pass. Approval needs a
    passed check of the files exactly as they are now."""
    review_path = Path(review_path)
    review = cg.load_review(review_path)
    entry = (review.get("backward") or {}).get(layer_type)
    if not entry:
        raise BackwardError(f"no backward pass was written for {layer_type!r}")
    if action == "approve":
        if not entry.get("ok"):
            raise BackwardError(f"the backward pass of {layer_type} did not pass its check")
        if files_hash(current_files(entry)) != entry.get("files_hash"):
            raise BackwardError(f"the files of {layer_type}'s backward pass changed after the"
                                " check: write it again (or re-check) before approving")
        entry.update(approved=True, approved_by=actor, approved_at=_now(), rejected="")
    elif action == "reject":
        entry.update(approved=False, approved_by="", approved_at="",
                     rejected=f"{actor}: {reason}".strip(": "))
    else:
        raise BackwardError(f"unknown action {action!r}")
    return _save(review_path, layer_type, entry)


__all__ = [
    "BackwardError", "DEFAULT_SPEC", "base_layer", "check_spec", "examples",
    "harness_source", "parse_gradcheck", "prompt", "run_gradcheck",
    "set_backward_status", "static_errors", "train_names", "write_backward",
]
