# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.

##
# @file test_training.py
# @brief Tests for LoRA training support: backward-pass capture, wiring checks, readiness.
# @author prachi-t17 <prachi.t@samsung.com>

# Tests call private helpers and import the engine from the folder that run_all.py
# puts on sys.path at run time, which pylint cannot follow when it checks this file
# on its own.
# pylint: disable=protected-access,import-error,wrong-import-position

"""
A checkout with LoRA training (b-saianirud's npu-lora-htp-training branch:
Transformer::initializeForTraining, hasLoRA, appendLoRAProps, backward passes
for the Qwen3 layers) can fine-tune a generated model. These tests cover:
  * how a layer's backward pass is classified and recorded at capture;
  * the C++ reader ignoring code that only builds with FP16 / OpenCL / CUDA on;
  * properties given through withHexagonEngine(props), push_back and
    appendLoRAProps;
  * the training wiring warnings and the TRAINING rules in the prompt, both
    only on a checkout that can train;
  * the Review tab's training readiness: which layers a model runs (its own
    methods and the base hooks it inherits), where each is declared, what
    blocks training, and how the result is kept in review.json.
Synthetic inputs, so they pass on an older checkout too. Standard library only.
"""
import os
import sys
import tempfile
from pathlib import Path

_ENGINE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (_ENGINE_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if p not in sys.path:
        sys.path.insert(0, p)

import test_checklist as tc  # noqa: E402  (captured bank)
import test_codegen as tg  # noqa: E402  (a Qwen3 spec and its files)
from knowledge import capture_causallm as cc  # noqa: E402
from knowledge import codegen as cg  # noqa: E402
from knowledge import training_readiness as tr  # noqa: E402
from knowledge.causallm_kb import allowed_props  # noqa: E402
from knowledge.codegen_validator import _call_properties, validate  # noqa: E402
from knowledge.cpp_extract import CppDefinition, find_definitions  # noqa: E402


def _definition(body: str) -> CppDefinition:
    return CppDefinition("C", "calcDerivative", "void C::calcDerivative()", body, body, 1, 1)


class _Bank:
    """A captured bank whose transformer.h is replaced (to say whether the checkout trains)."""

    def __init__(self, bank, transformer_h: str):
        self.bank = bank
        self.transformer_h = transformer_h

    def get(self, entry_id):
        """The bank's entry, with the framework's transformer.h replaced."""
        entry = self.bank.get(entry_id)
        if entry_id == tr.FRAMEWORK_ID:
            entry = dict(entry or {}, files=dict((entry or {}).get("files") or {}))
            entry["files"]["models/transformer.h"] = self.transformer_h
        return entry

    def __getattr__(self, name):
        return getattr(self.bank, name)


TRAINING_H = """class Transformer {
  virtual void initializeForTraining(float lr, unsigned int epochs);
  bool hasLoRA(const std::string &module_type) const;
  void appendLoRAProps(std::vector<std::string> &props) const;
};"""


# ------------------------------------------------------------ backward passes
def test_a_backward_body_is_implemented_throws_or_empty():
    """A body that only throws or does nothing is not a backward pass."""
    assert tr.body_status('{\n  throw std::runtime_error("not supported");\n}') == tr.THROWS
    assert tr.body_status('{ NNTR_THROW_IF(true, std::invalid_argument) << "no"; }') == tr.THROWS
    assert tr.body_status("{ /* throw std::runtime_error(\"x\"); */ }") == tr.EMPTY
    assert tr.body_status("{ (void)context; return; }") == tr.EMPTY
    assert tr.body_status(
        "{ if (!train) return;\n  dx.copy(dy); /* the gradient */ }") == tr.IMPLEMENTED


def test_a_class_trains_when_any_definition_implements_it():
    """A CPU definition next to a GPU one that throws still counts."""
    states = tr.class_backward({
        "calcDerivative": [_definition('{ throw std::runtime_error("gpu"); }'),
                           _definition("{ dx.add_i(dy); }")],
    })
    assert states == {"derivative": tr.IMPLEMENTED, "gradient": tr.NONE}


SOURCE_WITH_GPU_BRANCHES = """
void L::computeNorm(Tensor &in) {
  bool done = false;
#if defined(ENABLE_OPENCL)
  if (use_svm) {
    if (fp32) {
      run_cl();
#ifdef ENABLE_FP16
    } else if (fp16) {
      run_cl_fp16();
#endif
    }
#endif // ENABLE_OPENCL
#ifndef ENABLE_FP16
  host_fp32();
#else
  host_fp16(;
#endif
  if (!done) { host(); }
}

void L::calcDerivative(RunLayerContext &context) {
  dx.copy(dy);
}
"""


def test_code_for_switched_off_builds_does_not_hide_the_next_method():
    """OpenCL / FP16 branches need not balance their braces on their own: the
    workbench builds without them, so the reader ignores them."""
    found = {d.method: d for d in find_definitions(SOURCE_WITH_GPU_BRANCHES)}
    assert set(found) == {"computeNorm", "calcDerivative"}
    assert found["calcDerivative"].start_line > found["computeNorm"].end_line
    assert "host_fp32" in found["computeNorm"].body          # the body text is kept as written


def test_layer_classes_skip_export_macros_and_property_classes():
    """class WIN_EXPORT MoELayer declares the layer type; props classes do not."""
    header = (
        'namespace props { class Experts : public Property<int> {\n'
        ' static constexpr const char *key = "num_experts"; }; }\n'
        "class WIN_EXPORT MoELayer : public nntrainer::LayerImpl {\n"
        ' public:\n  static constexpr const char *type = "qwen_moe";\n};\n'
    )
    assert cc.layer_classes(header) == ["MoELayer"]


def test_captured_layers_record_their_backward_pass():
    """Each captured layer says whether it has calcDerivative / calcGradient."""
    bank = tc._captured_bank()
    states = {tr.IMPLEMENTED, tr.THROWS, tr.EMPTY, tr.NONE}
    norm = bank.get("layer:rms_norm")["evidence"]["backward"]
    assert norm["class"] == "RMSNormLayer"
    assert {norm["derivative"], norm["gradient"]} <= states
    if tr.training_api(bank):               # a checkout with LoRA training
        assert norm["derivative"] == norm["gradient"] == tr.IMPLEMENTED
        mha = bank.get("layer:mha_core")["evidence"]["backward"]
        assert mha["derivative"] == tr.IMPLEMENTED
        if bank.get("layer:causal_conv1d"):
            conv = bank.get("layer:causal_conv1d")["evidence"]["backward"]
            assert conv["derivative"] == tr.THROWS


# ------------------------------------------------------------- properties
def test_properties_through_a_helper_push_back_and_lora_are_checked():
    """createLayer("fully_connected", withHexagonEngine(wq_props)), with keys
    added by push_back and appendLoRAProps."""
    text = (
        'std::vector<std::string> wq_props = {\n  withKey("name", "layer0_wq"),\n'
        '  withKey("unit", 8)};\nif (hasLoRA("wq")) appendLoRAProps(wq_props);\n'
        'else if (LORA_RANK > 0) wq_props.push_back(withKey("trainable", "false"));\n'
        'LayerHandle wq(createLayer("fully_connected", withHexagonEngine(wq_props)));\n'
    )
    call = text[text.index('createLayer("fully_connected"'):text.rindex("));") + 1]
    assert _call_properties(call, text) == [
        "name", "unit", "trainable", "lora_rank", "lora_alpha", "clip_grad_by_norm"]
    assert _call_properties('createLayer("fully_connected", wrap(elsewhere))', text) is None


def test_lora_properties_belong_to_fully_connected_only():
    """lora_rank / lora_alpha are fc_layer properties; a norm rejects them."""
    assert {"lora_rank", "lora_alpha"} <= allowed_props("fully_connected")
    assert "lora_rank" not in allowed_props("rms_norm")


# ------------------------------------------------------------------ wiring
WIRED = """{
  std::vector<std::string> wq_props = {withKey("name", "wq")};
  if (hasLoRA("wq")) appendLoRAProps(wq_props);
  else if (LORA_RANK > 0) wq_props.push_back(withKey("trainable", "false"));
  LayerHandle wq(createLayer("fully_connected", wq_props));
  LayerHandle mha(createLayer("mha_core", mha_props));
  Tensor a = FOR_TRAINING ? mha({q, k, v}) : mha({q, k, v, ck, cv});
}"""
UNWIRED = """{
  LayerHandle wq(createLayer("fully_connected", {withKey("name", "wq")}));
  LayerHandle qn(createLayer("reshaped_rms_norm", {withKey("name", "q_norm")}));
  LayerHandle mha(createLayer("mha_core", {withKey("name", "attn")}));
  Tensor a = mha({q, k, v, ck, cv});
}"""


def test_wiring_issues_name_what_keeps_a_method_from_training():
    """LoRA wiring as Transformer::createAttention has it passes; without it the
    linear layers, the norm and mha_core are each named."""
    assert not tr.method_wiring_issues("T::createAttention", WIRED)
    issues = tr.method_wiring_issues("T::createAttention", UNWIRED)
    assert len(issues) == 3, issues
    assert "fully_connected" in issues[0] and "reshaped_rms_norm" in issues[1]
    assert "mha_core" in issues[2] and "{q, k, v}" in issues[2]
    norms = '{ createLayer("rms_norm", ...); if (LORA_RANK > 0 && !TRAIN_NORMS) freeze(); }'
    assert not tr.method_wiring_issues("T::block", norms)


def test_training_api_is_read_from_the_captured_transformer_h():
    """Only a transformer.h with initializeForTraining, hasLoRA and appendLoRAProps trains."""
    bank = tc._captured_bank()
    assert tr.training_api(_Bank(bank, TRAINING_H))
    assert not tr.training_api(_Bank(bank, "class Transformer { void initialize(); };"))
    assert not tr.training_api(None)


def test_training_warnings_and_rules_only_for_a_checkout_that_trains():
    """The validator warns about unwired graph code, and the prompt has the
    TRAINING rules, only when the checkout can fine-tune."""
    bank = tc._captured_bank()
    spec, files = tg._spec_and_files(bank)
    files["qwen3_workbench_causallm.cpp"] = files["qwen3_workbench_causallm.cpp"].replace(
        "} // namespace causallm",
        "Tensor Qwen3WorkbenchTransformer::createMlp(const int layer_id, int dim, int hidden_dim,"
        " Tensor input) " + UNWIRED.replace("Tensor a =", "return") + "\n} // namespace causallm",
    )
    trains = validate(files, spec, _Bank(bank, TRAINING_H)).warnings
    assert any(w.startswith("training: Qwen3WorkbenchTransformer::createMlp") for w in trains)
    older = validate(files, spec, _Bank(bank, "class Transformer {};")).warnings
    assert not any(w.startswith("training:") for w in older), older

    spec.training = True
    assert "TRAINING (this checkout fine-tunes" in cg.build_system_prompt(spec)
    assert "mha({q, k, v})" in cg.build_system_prompt(spec)
    spec.training = False
    assert "TRAINING (" not in cg.build_system_prompt(spec)


# --------------------------------------------------------------- readiness
def test_a_missing_method_is_taken_from_the_nearest_base_class():
    """A layer that does not define calcGradient uses its base class's; a
    base-class loop does not hang."""
    methods = {
        "Derived": {},
        "Middle": {"calcDerivative": [_definition("{ dx.copy(dy); }")]},
        "Layer": {"calcGradient": [_definition("{}")],
                  "calcDerivative": [_definition('{ throw std::runtime_error("x"); }')]},
    }
    bases = {"Derived": ["nntrainer::Middle"], "Middle": ["Layer", "Derived"]}
    states = tr.resolved_backward("Derived", methods.get, lambda c: bases.get(c, []))
    assert states == {"derivative": tr.IMPLEMENTED, "gradient": tr.EMPTY}
    assert tr.resolved_backward("Alone", methods.get, lambda c: []) == {
        "derivative": tr.NONE, "gradient": tr.NONE}


def test_created_types_follow_variables_and_ternaries():
    """Transformer::constructModel picks its embedding at run time."""
    body = """{
  std::string embedding_type = TIE ? "tie_word_embeddings" : "embedding_layer";
  LayerHandle emb(createLayer(embedding_type, {withKey("name", "embedding0")}));
  LayerHandle head(createLayer(TIE ? "tie_word_embeddings" : "lm_head", {withKey("name", "x")}));
  LayerHandle fc(createLayer("fully_connected", {withKey("name", "fc")}));
}"""
    known = {"tie_word_embeddings", "embedding_layer", "lm_head", "fully_connected"}
    assert tr.created_types(body, known) == sorted(known)
    assert tr.created_types(body, {"fully_connected"}) == ["fully_connected"]


MODEL_H = """namespace causallm {
class MyTransformer : virtual public Transformer {
public:
  Tensor createAttention(const int layer_id, int seq_len, int n_heads, int head_dim,
                         Tensor query, Tensor key, Tensor value) override;
};
class MyCausalLM : public CausalLM, public MyTransformer {
public:
  MyCausalLM(json &cfg) : Transformer(cfg), CausalLM(cfg), MyTransformer(cfg) {}
};
} // namespace causallm
"""
MODEL_CPP = """namespace causallm {
Tensor MyTransformer::createAttention(const int layer_id, int seq_len, int n_heads,
                                      int head_dim, Tensor query, Tensor key, Tensor value) {
  std::vector<std::string> wq_props = {withKey("name", "wq")};
  if (hasLoRA("wq")) appendLoRAProps(wq_props);
  else if (LORA_RANK > 0) wq_props.push_back(withKey("trainable", "false"));
  LayerHandle wq(createLayer("fully_connected", wq_props));
  LayerHandle gate(createLayer("my_gate", {withKey("name", "gate")}));
  LayerHandle mha(createLayer("mha_core", {withKey("name", "attn")}));
  return FOR_TRAINING ? mha({q, k, v}) : mha({q, k, v, ck, cv});
}
} // namespace causallm
"""
GATE_H = """class MyGateLayer : public nntrainer::Layer {
public:
  static constexpr const char *type = "my_gate";
  void calcDerivative(nntrainer::RunLayerContext &context) override {
    throw std::runtime_error("my_gate has no backward pass");
  }
};
"""
HOOKS = {
    "Transformer::constructModel": """std::pair<Tensor, Tensor> Transformer::constructModel() {
  LayerHandle in(createLayer("input", {withKey("name", "input0")}));
  std::string embedding_type = TIE_WORD_EMBEDDINGS ? "tie_word_embeddings" : "embedding_layer";
  LayerHandle emb(createLayer(embedding_type, {withKey("trainable", "false")}));
  for (int i = 0; i < NUM_LAYERS; ++i) x = createTransformerDecoderBlock(i, x);
}""",
    "Transformer::createTransformerDecoderBlock": """Tensor
Transformer::createTransformerDecoderBlock(const int layer_id, Tensor input) {
  std::vector<std::string> norm_props = {withKey("name", "norm")};
  if (LORA_RANK > 0 && !TRAIN_NORMS) norm_props.push_back(withKey("trainable", "false"));
  LayerHandle norm(createLayer("rms_norm", norm_props));
  LayerHandle add(createLayer("addition", {withKey("name", "add")}));
}""",
    "Transformer::createAttention": '{ LayerHandle q(createLayer("fully_connected", {})); }',
    "Transformer::createMlp": """Tensor Transformer::createMlp(const int layer_id, int dim,
                                    int hidden_dim, Tensor input) {
  std::vector<std::string> up_props = {withKey("name", "up")};
  if (hasLoRA("ffn_up")) appendLoRAProps(up_props);
  else if (LORA_RANK > 0) up_props.push_back(withKey("trainable", "false"));
  LayerHandle up(createLayer("fully_connected", up_props));
  LayerHandle act(createLayer("swiglu", {withKey("name", "act")}));
}""",
    "CausalLM::constructModel": """std::pair<Tensor, Tensor> CausalLM::constructModel() {
  auto [x, h] = Transformer::constructModel();
  LayerHandle head(createLayer(TIE_WORD_EMBEDDINGS ? "tie_word_embeddings" : "lm_head",
                               {withKey("trainable", "false")}));
}""",
}
CORE = {
    "fc_layer.h": 'class FullyConnectedLayer : public LayerImpl {\n'
                  ' static constexpr const char *type = "fully_connected";\n};\n',
    "fc_layer.cpp": "void FullyConnectedLayer::calcDerivative(RunLayerContext &context) {\n"
                    "  dx.dot(w);\n}\n"
                    "void FullyConnectedLayer::calcGradient(RunLayerContext &context) {\n"
                    "  dw.dot(x);\n}\n",
    # An OpenCL twin declaring the same type sorts first; the CPU build never has it.
    "cl_layers/fc_layer_cl.h": 'class FullyConnectedLayerCl : public LayerImpl {\n'
                               ' static constexpr const char *type = "fully_connected";\n'
                               ' void calcDerivative(RunLayerContext &context) override {\n'
                               '   throw std::runtime_error("gpu"); }\n};\n',
    "addition_layer.h": 'class AdditionLayer : public Layer {\n'
                        ' static constexpr const char *type = "addition";\n'
                        ' void calcDerivative(RunLayerContext &context) override { dx.copy(dy); }\n'
                        '};\n',
    "embedding.h": 'class EmbeddingLayer : public LayerImpl {\n'
                   ' static constexpr const char *type = "embedding_layer";\n'
                   ' void calcDerivative(RunLayerContext &context) override {\n'
                   '   throw std::invalid_argument("first layer"); }\n};\n',
    "input_layer.h": 'class InputLayer : public Layer {\n'
                     ' static constexpr const char *type = "input";\n'
                     ' void calcDerivative(RunLayerContext &context) override {}\n};\n',
}


class _FakeBank:
    """A code bank with only the entries the readiness check reads."""

    def __init__(self, trains=True):
        self.entries = {tr.FRAMEWORK_ID: {"id": tr.FRAMEWORK_ID, "kind": "framework", "files": {
            "models/transformer.h": TRAINING_H if trains else "class Transformer {};"}}}
        for hook, code in HOOKS.items():
            self.entries[f"hook:{hook}"] = {"id": f"hook:{hook}", "kind": "hook", "code": code}
        for layer_type, cls, gradient in (("mha_core", "MHACoreLayer", tr.NONE),
                                          ("rms_norm", "RMSNormLayer", tr.IMPLEMENTED),
                                          ("swiglu", "SwiGLULayer", tr.NONE),
                                          ("tie_word_embeddings", "TieWordEmbedding",
                                           tr.IMPLEMENTED),
                                          ("lm_head", "LmHeadLayer", tr.IMPLEMENTED)):
            self.entries[f"layer:{layer_type}"] = {
                "id": f"layer:{layer_type}", "kind": "layer",
                "evidence": {"layer_types": [layer_type], "backward": {
                    "derivative": tr.IMPLEMENTED, "gradient": gradient, "class": cls}}}

    def get(self, entry_id):
        """The entry with this id, or None."""
        return self.entries.get(entry_id)

    def list(self, kind=None, **_filters):
        """The entries of a kind."""
        return [e for e in self.entries.values() if kind in (None, e["kind"])]


def _core_root(tmp: str) -> str:
    for rel, text in CORE.items():
        path = Path(tmp, "nntrainer", "layers", *rel.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return tmp


def test_nntrainer_layers_are_read_without_their_gpu_variants():
    """fully_connected is the CPU FullyConnectedLayer, not the OpenCL twin."""
    with tempfile.TemporaryDirectory() as tmp:
        core = tr.core_index(Path(_core_root(tmp)))
        assert core.types["fully_connected"] == "FullyConnectedLayer"
        assert core.backward("fully_connected") == {
            "derivative": tr.IMPLEMENTED, "gradient": tr.IMPLEMENTED,
            "class": "FullyConnectedLayer"}
        assert core.backward("addition")["gradient"] == tr.NONE
        assert core.backward("no_such_layer") == {}
    assert not tr.core_index(None).types


def test_a_model_runs_its_own_methods_and_the_base_hooks_it_does_not_override():
    """MyTransformer overrides createAttention only: the other hooks come from
    the bank, and CausalLM::constructModel brings Transformer::constructModel."""
    files = {"my_causallm.h": MODEL_H, "my_causallm.cpp": MODEL_CPP}
    labels = set(tr.effective_methods(files, _FakeBank()))
    assert labels == {"MyTransformer::createAttention",
                      "Transformer::constructModel (inherited)",
                      "Transformer::createTransformerDecoderBlock (inherited)",
                      "Transformer::createMlp (inherited)",
                      "CausalLM::constructModel (inherited)"}
    # MyCausalLM::constructModel replaces CausalLM's and calls the Transformer's
    # through MyTransformer, which does not define it.
    own = MODEL_CPP.replace("} // namespace causallm", (
        "std::pair<Tensor, Tensor> MyCausalLM::constructModel() {\n"
        "  auto [x, h] = MyTransformer::constructModel();\n  return {x, h};\n}\n"
        "} // namespace causallm"))
    labels = set(tr.effective_methods({"my_causallm.h": MODEL_H, "my_causallm.cpp": own},
                                      _FakeBank()))
    assert "CausalLM::constructModel (inherited)" not in labels
    assert {"MyCausalLM::constructModel", "Transformer::constructModel (inherited)"} <= labels


def test_readiness_lists_every_layer_and_what_blocks_training():
    """Each layer is found where it is declared (generated, the bank's CausalLM
    layers, nntrainer); a generated layer that throws blocks training and goes
    to stage 2; mha_core's unsupported options block it too."""
    files = {"my_causallm.h": MODEL_H, "my_causallm.cpp": MODEL_CPP, "layers/my_gate.h": GATE_H}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(_core_root(tmp))
        res = tr.check(files, {"tie_word_embeddings": True}, _FakeBank(), root)
        rows = {row["type"]: row for row in res["layers"]}
        assert set(rows) == {"input", "embedding_layer", "tie_word_embeddings", "rms_norm",
                             "addition", "fully_connected", "swiglu", "my_gate", "mha_core",
                             "lm_head"}
        assert [rows[t]["where"] for t in ("my_gate", "mha_core", "fully_connected")] == [
            "generated", "causallm", "nntrainer"]
        assert rows["embedding_layer"]["ok"] and "first layer" in rows["embedding_layer"]["note"]
        assert [t for t, row in rows.items() if not row["ok"]] == ["my_gate"]
        assert res["status"] == tr.BLOCKED and res["stage2"] == ["my_gate"]
        assert res["blockers"] == ["my_gate: calcDerivative throws: no backward pass"]
        assert not res["wiring"] and not res["attention"] and res["loss"] == "full_sequence"
        assert res["lora_targets"] == ["ffn_up", "wq"]           # its own and the inherited MLP's

        # Everything frozen, nothing adapted: LoRA would have no weights to train.
        frozen = {"my_causallm.h": MODEL_H, "my_causallm.cpp": MODEL_CPP.replace(
            'if (hasLoRA("wq")) appendLoRAProps(wq_props);\n  else ', "")}
        bank = _FakeBank()
        bank.entries["hook:Transformer::createMlp"]["code"] = HOOKS[
            "Transformer::createMlp"].replace('if (hasLoRA("ffn_up")) appendLoRAProps(up_props);\n'
                                              "  else ", "")
        none = tr.check(frozen, {}, bank, root)
        assert none["lora_targets"] == [] and any("nothing to adapt" in w for w in none["wiring"])

        ready = tr.check({"my_causallm.h": MODEL_H, "my_causallm.cpp": MODEL_CPP.replace(
            '"my_gate"', '"addition"')}, {"sliding_window": 4096}, _FakeBank(), root)
        assert ready["status"] == tr.BLOCKED and ready["loss"] == "last_token"
        assert ready["blockers"] == ["mha_core cannot train with sliding-window attention"
                                     " (sliding_window=4096)"]
        assert tr.check({"my_causallm.h": MODEL_H, "my_causallm.cpp": MODEL_CPP.replace(
            '"my_gate"', '"addition"')}, {"sliding_window": 4096, "use_sliding_window": False},
            _FakeBank(), root)["status"] == tr.READY

        older = tr.check(files, {}, _FakeBank(trains=False), root)
        assert older["status"] == tr.NO_TRAINING and not older["layers"]

        # An entry left from a checkout where addition was a CausalLM layer, with
        # no backward record: nntrainer's own layer is used; with nothing else,
        # the entry is reported.
        stale = _FakeBank()
        for layer_type in ("addition", "mystery"):
            stale.entries[f"layer:{layer_type}"] = {
                "id": f"layer:{layer_type}", "kind": "layer",
                "evidence": {"layer_types": [layer_type]}}
        rows = {row["type"]: row for row in tr.check(
            {"my_causallm.h": MODEL_H, "my_causallm.cpp": MODEL_CPP.replace(
                '"my_gate"', '"mystery"')}, {}, stale, root)["layers"]}
        assert rows["addition"]["where"] == "nntrainer" and rows["addition"]["ok"]
        assert rows["mystery"]["where"] == "causallm" and not rows["mystery"]["ok"]
        assert "re-capture" in rows["mystery"]["note"]


def test_unwired_graph_code_and_unknown_layers_block_training():
    """The pre-LoRA createAttention is named, and a layer type nobody declares
    is not taken for trainable."""
    cpp = MODEL_CPP.replace('if (hasLoRA("wq")) appendLoRAProps(wq_props);\n', "").replace(
        'else if (LORA_RANK > 0) wq_props.push_back(withKey("trainable", "false"));\n', "").replace(
        "FOR_TRAINING ? mha({q, k, v}) : ", "").replace('"my_gate"', '"mystery"')
    with tempfile.TemporaryDirectory() as tmp:
        res = tr.check({"my_causallm.h": MODEL_H, "my_causallm.cpp": cpp}, {}, _FakeBank(),
                       Path(_core_root(tmp)))
    assert res["status"] == tr.BLOCKED
    assert len(res["wiring"]) == 2 and all(
        w.startswith("training: MyTransformer::createAttention") for w in res["wiring"])
    mystery = next(row for row in res["layers"] if row["type"] == "mystery")
    assert mystery["where"] == "unknown" and not mystery["ok"]
    assert not res["stage2"]


def test_readiness_is_kept_in_review_json_until_the_files_change():
    """check_training stores the result with the files hash; a re-check keeps
    it while the files are the same and drops it once they change."""
    bank = tc._bank_copy()
    review = cg.generate(tg._facts(tg.OLMO2, tg.OLMO2_TENSORS), bank, tg._fake_llm(tg._olmo_files),
                         out_root=tg._out(), model_id="allenai/OLMo-2-test", log=lambda m: None)
    path = review["review_path"]
    with tempfile.TemporaryDirectory() as tmp:
        root = _core_root(tmp)
        older = cg.check_training(path, _Bank(bank, "class Transformer {};"), root)
        assert older["training_readiness"]["status"] == tr.NO_TRAINING
        review = cg.check_training(path, _Bank(bank, TRAINING_H), root)
    readiness = review["training_readiness"]
    assert readiness["files_hash"] == review["files_hash"] and readiness["checked_at"]
    assert readiness["status"] == tr.BLOCKED           # written before the LoRA wiring rules
    assert any(w.startswith("training: Olmo2WorkbenchTransformer::createAttention")
               for w in readiness["wiring"]), readiness["wiring"]
    assert cg.load_review(path)["training_readiness"] == readiness
    assert cg.recheck(path, bank)["training_readiness"] == readiness
    cpp_path = os.path.join(review["out_dir"], "olmo2_workbench_causallm.cpp")
    text = Path(cpp_path).read_text(encoding="utf-8")
    Path(cpp_path).write_text(text + "\n// edited\n", encoding="utf-8")
    assert cg.recheck(path, bank)["training_readiness"] is None


# ------------------------------------------- inputs freed by calcDerivative
MUL_TRAIN_H = """namespace causallm {
class MyMulTrainLayer : public nntrainer::Layer {
public:
  inline static const std::string type = "my_mul_train";
  void finalize(nntrainer::InitLayerContext &context) override;
  void calcDerivative(nntrainer::RunLayerContext &context) override;
};
} // namespace causallm
"""
MUL_TRAIN_CPP = """namespace causallm {
void MyMulTrainLayer::finalize(nntrainer::InitLayerContext &context) {
  idx = context.requestTensor(dim, "x", nntrainer::Initializer::NONE, false,
                              nntrainer::TensorLifespan::ITERATION_LIFESPAN);
}
void MyMulTrainLayer::calcDerivative(nntrainer::RunLayerContext &context) {
  context.getOutgoingDerivative(0).copy(context.getTensor(idx));
}
} // namespace causallm
"""


def test_a_backward_pass_that_reads_freed_inputs_is_found():
    """nntrainer keeps a layer's inputs through forwarding and calcGradient
    only: a calcDerivative that reads them needs a cache (a tensor requested
    with ITERATION_LIFESPAN) or getInputLifespan(); a loss layer is exempt."""
    reads = "{ dx0.copy(dy.multiply(context.getInput(1))); }"
    cache = ('{ idx = context.requestTensor(d, "x", Initializer::NONE, false,'
             " TensorLifespan::ITERATION_LIFESPAN); }")
    methods = {
        "MyMul": {"calcDerivative": [_definition(reads)]},
        "Cached": {"calcDerivative": [_definition(reads)], "finalize": [_definition(cache)]},
        "Kept": {"calcDerivative": [_definition(reads)],
                 "getInputLifespan": [_definition("{ return std::nullopt; }")]},
        "SubOfCached": {},
        "MyLossLayer": {"calcDerivative": [_definition(reads)]},
        "NoRead": {"calcDerivative": [_definition("{ dx.copy(dy); }")]},
    }
    bases = {"SubOfCached": ["Cached"]}
    states = tr.resolved_backward("MyMul", methods.get, lambda c: bases.get(c, []))
    assert states == {"derivative": tr.IMPLEMENTED, "gradient": tr.NONE, "inputs": tr.FREED}
    for cls in ("Cached", "Kept", "SubOfCached", "MyLossLayer", "NoRead"):
        assert "inputs" not in tr.resolved_backward(cls, methods.get,
                                                    lambda c: bases.get(c, [])), cls


def test_a_layer_with_freed_inputs_trains_through_its_checked_training_variant():
    """custom_multiply's backward reads freed inputs: it blocks training and
    goes to stage 2, and created in place it has no backward pass at all. Once
    the graph creates its "_train" variant when FOR_TRAINING (the plain layer
    only for inference), it no longer blocks; the plain layer anywhere else
    still does."""
    in_place = '{ LayerHandle m(createLayer("custom_multiply", {withKey("inplace", "true")})); }'
    assert any("inplace=true" in issue for issue in tr.method_wiring_issues("T::conv", in_place))
    assert not tr.method_wiring_issues("T::conv", in_place.replace(
        '"true"', 'FOR_TRAINING ? "false" : "true"'))

    bank = _FakeBank()
    bank.entries["layer:my_mul"] = {"id": "layer:my_mul", "kind": "layer", "evidence": {
        "layer_types": ["my_mul"], "backward": {
            "derivative": tr.IMPLEMENTED, "gradient": tr.NONE, "inputs": tr.FREED,
            "class": "MyMulLayer"}}}
    plain = MODEL_CPP.replace('createLayer("my_gate", {withKey("name", "gate")})',
                              'createLayer("my_mul", {withKey("name", "mul")})')
    twin = plain.replace('createLayer("my_mul",',
                         'createLayer(FOR_TRAINING ? "my_mul_train" : "my_mul",')
    files = {"my_causallm.h": MODEL_H, "my_causallm.cpp": plain}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(_core_root(tmp))
        res = tr.check(files, {}, bank, root)
        row = {r["type"]: r for r in res["layers"]}["my_mul"]
        assert not row["ok"] and row["inputs"] == tr.FREED
        assert "overwritten memory" in row["note"]
        assert res["status"] == tr.BLOCKED and res["stage2"] == ["my_mul"]

        files.update({"my_causallm.cpp": twin, "layers/my_mul_train_layer.h": MUL_TRAIN_H,
                      "layers/my_mul_train_layer.cpp": MUL_TRAIN_CPP})
        res = tr.check(files, {}, bank, root)
        rows = {r["type"]: r for r in res["layers"]}
        assert rows["my_mul"]["ok"] and rows["my_mul"]["training"] == "my_mul_train"
        assert "inference only" in rows["my_mul"]["note"]
        assert rows["my_mul_train"]["where"] == "generated" and rows["my_mul_train"]["ok"]
        assert res["status"] == tr.READY, res["blockers"]

        files["my_causallm.cpp"] = twin.replace(
            "  LayerHandle mha(",
            '  LayerHandle m2(createLayer("my_mul", {}));\n  LayerHandle mha(')
        assert not tr.inference_only(files["my_causallm.cpp"], "my_mul")
        assert tr.check(files, {}, bank, root)["stage2"] == ["my_mul"]
