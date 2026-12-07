# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.

##
# @file test_backward_writer.py
# @brief Tests for Stage 2: the backward pass Claude writes for a layer that has none.
# @author prachi-t17 <prachi.t@samsung.com>

# Tests call private helpers and import the engine from the folder that run_all.py
# puts on sys.path at run time, which pylint cannot follow when it checks this file
# on its own.
# pylint: disable=protected-access,import-error,wrong-import-position

"""
Stage 2 (knowledge/backward_writer.py): the base layer from the code bank,
the prompt, the static checks of Claude's subclass, the generated gradient
check and how its output becomes checks and messages for Claude, the result
waiting for a person's approval (only of the files that were checked), the
note in Training readiness, and the Review actions and buttons. Docker and
the Claude CLI are never called. Standard library only.
"""
import json
import sys
import tempfile
from pathlib import Path

_TESTS = Path(__file__).resolve().parent
for _path in (str(_TESTS.parent), str(_TESTS)):          # the engine, then these tests
    if _path not in sys.path:
        sys.path.insert(0, _path)

import test_pipeline_steps as tps  # noqa: E402  (_patched)
from agents import codegen_review as cr  # noqa: E402
from knowledge import backward_writer as bw  # noqa: E402
from knowledge import codegen as cg  # noqa: E402
from knowledge import cpp_extract, docker_host as dh, verify  # noqa: E402
from knowledge import training_readiness as tr  # noqa: E402

_patched = tps._patched
EXTENSION = _TESTS.parent.parent

BASE_H = """// my_conv_layer.h
#include <layer_impl.h>
namespace causallm {
class MyConvLayer : public nntrainer::LayerImpl {
public:
  void finalize(nntrainer::InitLayerContext &context) override;
  void calcDerivative(nntrainer::RunLayerContext &context) override;
  inline static const std::string type = "my_conv";
};
} // namespace causallm
"""
BASE_CPP = """#include "my_conv_layer.h"
namespace causallm {
void MyConvLayer::calcDerivative(nntrainer::RunLayerContext &context) {
  throw std::runtime_error("inference only");
}
} // namespace causallm
"""
GOOD_H = """#include <my_conv_layer.h>
namespace causallm {
class MyConvTrainLayer : public MyConvLayer {
public:
  void forwarding(nntrainer::RunLayerContext &context, bool training) override;
  void calcDerivative(nntrainer::RunLayerContext &context) override;
  void calcGradient(nntrainer::RunLayerContext &context) override;
  bool supportBackwarding() const override { return true; }
  const std::string getType() const override { return type; }
  inline static const std::string type = "my_conv_train";
};
} // namespace causallm
"""
GOOD_CPP = """#include "my_conv_train_layer.h"
namespace causallm {
void MyConvTrainLayer::forwarding(nntrainer::RunLayerContext &context, bool training) {
  context.getOutput(0).copy(context.getInput(0));
}
void MyConvTrainLayer::calcDerivative(nntrainer::RunLayerContext &context) {
  context.getOutgoingDerivative(0).copy(context.getIncomingDerivative(0));
}
void MyConvTrainLayer::calcGradient(nntrainer::RunLayerContext &context) {
  // the kernel is frozen (trainable=false): no weight gradient
}
} // namespace causallm
"""


class _Bank:
    """A code bank with one CausalLM layer that has no backward pass."""

    def __init__(self):
        self.entries = {"layer:my_conv": {
            "id": "layer:my_conv", "kind": "layer", "status": "approved",
            "evidence": {"layer_types": ["my_conv"],
                         "backward": {"class": "MyConvLayer", "derivative": tr.THROWS,
                                      "gradient": tr.NONE}},
            "files": {"layers/my_conv_layer.h": BASE_H, "layers/my_conv_layer.cpp": BASE_CPP}}}

    def get(self, entry_id):
        """The entry with this id, or None."""
        return self.entries.get(entry_id)

    def list(self, kind=None, **_filters):
        """The entries of a kind."""
        return [e for e in self.entries.values() if kind in (None, e["kind"])]


def _tmp() -> Path:
    return Path(tempfile.mkdtemp(dir=tps._tmp()))


def _names():
    return bw.train_names("my_conv", "MyConvLayer")


def _base():
    return bw.base_layer(_Bank(), "my_conv")


def _good():
    names = _names()
    return {names["header"]: GOOD_H, names["source"]: GOOD_CPP}


def _review(stage2=("my_conv",)) -> Path:
    out = _tmp()
    path = out / "review.json"
    path.write_text(json.dumps({"out_dir": str(out), "slug": "m", "parts": [],
                                "validation": {"ok": True, "errors": []},
                                "training_readiness": {"stage2": list(stage2)}}),
                    encoding="utf-8")
    return path


def test_the_training_subclass_is_named_after_the_base_layer():
    """The training subclass is named after the base layer."""
    assert bw.train_class("CausalConv1DLayer") == "CausalConv1DTrainLayer"
    assert bw.train_class("ShortConv") == "ShortConvTrain"
    names = bw.train_names("causal_conv1d", "CausalConv1DLayer")
    assert names == {"type": "causal_conv1d_train", "class": "CausalConv1DTrainLayer",
                     "header": "causal_conv1d_train_layer.h",
                     "source": "causal_conv1d_train_layer.cpp",
                     "check": "causal_conv1d_train_check.json"}


def test_the_base_layer_comes_from_the_code_bank():
    """The base layer comes from the code bank."""
    base = _base()
    assert base["class"] == "MyConvLayer" and base["namespace"] == "causallm"
    assert base["header_name"] == "my_conv_layer.h" and base["source_name"] == "my_conv_layer.cpp"
    assert base["header"] == BASE_H and base["source"] == BASE_CPP
    try:
        bw.base_layer(_Bank(), "other_layer")
    except bw.BackwardError as exc:
        assert "declares 'other_layer'" in str(exc)
    else:
        raise AssertionError("a layer the bank does not have")


def test_the_prompt_gives_claude_the_rules_the_layer_and_the_examples():
    """The prompt gives Claude the rules, the layer and the examples."""
    text = bw.prompt("my_conv", _base(), _names(), "void RMSNormLayer::calcDerivative() {}")
    for words in ("class MyConvTrainLayer : public causallm::MyConvLayer",
                  'type = "my_conv_train"', "#include <my_conv_layer.h>",
                  "my_conv_train_check.json", "incremental_forwarding(context,",
                  "calcGradient first, then calcDerivative", "must not read context.getInput(i)",
                  "ITERATION_LIFESPAN", "never +=", "trainable=false", "isGradientFirstAccess",
                  BASE_H.strip(), BASE_CPP.strip(), "void RMSNormLayer::calcDerivative() {}",
                  f"eps {bw.EPS}"):
        assert words in text, words
    assert "<<<FILE: name>>>" in bw.SYSTEM


def test_static_checks_catch_a_subclass_that_cannot_train():
    """Static checks catch a subclass that cannot train."""
    names, base = _names(), _base()
    assert not bw.static_errors(_good(), names, base)

    def errors(header=GOOD_H, source=GOOD_CPP, check=None):
        files = {names["header"]: header, names["source"]: source}
        if check is not None:
            files[names["check"]] = check
        return " | ".join(bw.static_errors(files, names, base))
    assert "my_conv_train_layer.cpp is missing" in " ".join(
        bw.static_errors({names["header"]: GOOD_H}, names, base))
    assert "does not include <my_conv_layer.h>" in errors(
        header=GOOD_H.replace("#include <my_conv_layer.h>", "#include <other.h>"))
    assert "does not derive from MyConvLayer" in errors(
        header=GOOD_H.replace("public MyConvLayer", "public nntrainer::LayerImpl"))
    assert 'must declare type = "my_conv_train"' in errors(
        header=GOOD_H.replace('"my_conv_train"', '"my_conv"'))
    assert "supportBackwarding() must return true" in errors(
        header=GOOD_H.replace("{ return true; }", "{ return false; }"))
    assert "calcDerivative throws" in errors(source=GOOD_CPP.replace(
        "context.getOutgoingDerivative(0).copy(context.getIncomingDerivative(0));",
        'throw std::runtime_error("todo");'))
    assert "forwarding is not overridden" in errors(source=GOOD_CPP.replace(
        "MyConvTrainLayer::forwarding", "helperForwarding"))
    assert "prints" in errors(source=GOOD_CPP.replace("// the kernel", 'std::cout << "x";\n  //'))
    assert "includes the base layer's .cpp" in errors(
        source='#include "my_conv_layer.cpp"\n' + GOOD_CPP)
    assert "at most 512" in errors(check='{"inputs": [[1, 1, 64, 64]]}')
    assert '"key=value"' in errors(check='{"properties": ["unit=4; rm -rf"]}')
    assert errors(check='{"inputs": [[1, 1, 4, 8]], "properties": ["unit=4"]}') == ""


def test_the_check_shape_defaults_and_bounds():
    """The check shape defaults and bounds."""
    names = _names()
    assert bw.check_spec({}, names) == (bw.DEFAULT_SPEC, [])
    spec, errors = bw.check_spec({names["check"]: '{"inputs": [[2, 1, 3, 4], [2, 1, 3, 1]],'
                                                  ' "outputs": 2, "properties": ["k=3"]}'}, names)
    assert not errors and spec == {"inputs": [[2, 1, 3, 4], [2, 1, 3, 1]], "outputs": 2,
                                   "properties": ["k=3"]}
    _spec, errors = bw.check_spec({names["check"]: "not json"}, names)
    assert "not JSON" in errors[0]
    spec, errors = bw.check_spec({names["check"]: '{"inputs": [[1, 0, 2, 2]], "outputs": 9}'},
                                 names)
    assert len(errors) == 2 and spec["inputs"] == bw.DEFAULT_SPEC["inputs"] and \
        spec["outputs"] == 1


def test_the_harness_builds_the_layer_from_its_finalize_requests():
    """The harness builds the layer from its finalize requests."""
    names = _names()
    src = bw.harness_source(names, "causallm", {"inputs": [[1, 1, 5, 6], [1, 1, 5, 1]],
                                                "outputs": 2, "properties": ['k="3"']})
    assert '#include "my_conv_train_layer.h"' in src
    assert "using LayerUnderTest = causallm::MyConvTrainLayer;" in src
    assert "kInputDims = {{1, 1, 5, 6}, {1, 1, 5, 1}};" in src
    assert "kOutputs = 2;" in src and 'kProperties = {"k=' in src and "@@" not in src
    assert 'o << "WORKBENCH_GRADCHECK {' in src
    for name in bw.TESTS:
        assert f"TEST(WorkbenchGradcheck, {name})" in src, name
    for spec in ("init->getWeightsSpec()", "init->getTensorsSpec()", "init->getOutSpecs()",
                 "std::get<7>(spec)"):
        assert spec in src, spec
    reuse = src[src.index("InputGradientSurvivesBufferReuse) {"):]
    order = [reuse.index(s) for s in ("shared.gradient();", "scramble(shared.ctx->getInput(i))",
                                      "shared.reuseForwardOnlyTensors();",
                                      "shared.layer.calcDerivative")]
    assert order == sorted(order) and "Rig plain, shared(true);" in reuse
    assert "nntrainer::Tensor &dx = dx_in_x ? x : make(" in src


def _line(test, **values):
    return bw.GRADCHECK_LINE + json.dumps(dict({"test": test, "tensor": "dx0", "count": 30,
                                                "bad": 0, "worst": 1e-6, "note": "",
                                                "first": []}, **values))


def test_the_harness_output_becomes_checks_and_messages_for_claude():
    """The harness output becomes checks and messages for Claude."""
    fine = {"result": "COMPLETED", "status": "RUN", "failures": []}
    out = "\n".join([_line("Setup", count=0, note="1 weight(s), 0 trained"),
                     _line("TrainingForwardMatchesInference"),
                     _line("InputGradientMatchesFiniteDifference", bad=3, worst=0.21,
                           first=["dx0[b0 c0 h1 w2] analytic 0.1, numeric 0.31"]),
                     _line("WeightGradientMatchesFiniteDifference", count=0,
                           note="no weight trains"),
                     "noise"])
    gtest = {"Setup": fine, "TrainingForwardMatchesInference": fine,
             "InputGradientMatchesFiniteDifference": dict(fine, failures=["Expected equality"]),
             "WeightGradientMatchesFiniteDifference": dict(fine, result="SKIPPED")}
    checks, errors = bw.parse_gradcheck(out, gtest)
    assert list(checks) == list(bw.TESTS)
    assert [checks[n]["status"] for n in bw.TESTS] == ["passed", "passed", "failed", "skipped",
                                                      "not run"]
    assert checks["Setup"]["label"] == bw.TEST_LABEL["Setup"]
    assert errors[0].startswith("calcDerivative vs finite differences: 3 of 30 value(s) differ"
                                " (worst by 0.21); first: dx0[b0 c0 h1 w2]")
    assert "did not run (the harness crashed before it)" in errors[1] and len(errors) == 2
    # A failure without numbers (the layer threw) is reported with gtest's message.
    _checks, errors = bw.parse_gradcheck("", {n: dict(fine, failures=[
        "C++ exception with description \"[X] calcGradient not implemented\" thrown"])
        for n in bw.TESTS})
    assert errors[0].startswith("finalize() and supportBackwarding(): C++ exception")


class _Executor:  # pylint: disable=too-few-public-methods
    kind = "docker"


def _write(path, llm_replies, run_results):
    seen = {"prompts": [], "runs": []}

    def llm(_system, user):
        seen["prompts"].append(user)
        return llm_replies.pop(0)

    def fake_run(files, names, base, work, *_a, **_k):
        seen["runs"].append((dict(files), names["class"], base["class"], work))
        return run_results.pop(0)
    lines = []
    with (
        _patched(dh, daemon_status=lambda: (True, "Docker 29")),
        _patched(verify, DockerExecutor=lambda root: _Executor(),
                 build_status=lambda root, ex=None: {"ok": True, "status": "ready",
                                                     "build_dir": str(_tmp())},
                 ensure_libraries=lambda root, log, ex=None: {"ok": True, "status": "ready",
                                                              "build_dir": str(_tmp())},
                 Ninja=lambda path: None, resolve_root=lambda root: _tmp()),
        _patched(bw, run_gradcheck=fake_run),
    ):
        review = bw.write_backward(path, "my_conv", _Bank(), llm, log=lines.append)
    return review, seen, lines


def _reply(files):
    return "\n".join(f"<<<FILE: {n}>>>\n{t}\n<<<END FILE>>>" for n, t in files.items())


PASSED = {"ok": True, "status": "passed", "errors": [], "log": "ok",
          "checks": {n: {"status": "passed"} for n in bw.TESTS}}


def test_writing_a_backward_pass_keeps_it_waiting_for_approval():
    """Writing a backward pass keeps it waiting for approval."""
    path = _review()
    names = _names()
    stale = path.parent / "layers" / names["check"]        # from an earlier write
    stale.parent.mkdir(parents=True)
    stale.write_text("{}", encoding="utf-8")
    broken = dict(_good())
    broken[names["header"]] = GOOD_H.replace("{ return true; }", "{ return false; }")
    failed = {"ok": False, "status": "failed", "log": "",
              "errors": ["calcDerivative vs finite differences: 3 of 30 value(s) differ"],
              "checks": {}}
    review, seen, lines = _write(path, [_reply(broken), _reply(_good()), _reply(_good())],
                                 [failed, PASSED])
    entry = review["backward"]["my_conv"]
    assert entry["ok"] and entry["status"] == "passed" and entry["attempts"] == 3
    assert entry["approved"] is False and entry["class"] == "MyConvTrainLayer"
    assert entry["train_type"] == "my_conv_train" and entry["base_entry"] == "layer:my_conv"
    # Static problems never reach Docker; each failure goes back to Claude.
    assert len(seen["runs"]) == 2 and seen["runs"][0][1:3] == ("MyConvTrainLayer", "MyConvLayer")
    assert "supportBackwarding() must return true" in seen["prompts"][1]
    assert "3 of 30 value(s) differ" in seen["prompts"][2]
    out = Path(json.loads(path.read_text(encoding="utf-8"))["out_dir"])
    assert entry["files"] == {n: str(out / "layers" / n) for n in _good()}
    assert not stale.exists()
    assert (out / "layers" / names["source"]).read_text(encoding="utf-8").strip() == \
        GOOD_CPP.strip()
    assert entry["files_hash"] == bw.files_hash(bw.current_files(entry))
    assert (out / ".codegen" / "backward_my_conv" / "user_prompt.txt").is_file()
    assert any("waits for your approval" in line for line in lines)
    assert json.loads(path.read_text(encoding="utf-8"))["backward"]["my_conv"]["ok"]
    try:
        _write(_review(stage2=()), [], [])
    except bw.BackwardError as exc:
        assert "not in Training readiness's list" in str(exc)
    else:
        raise AssertionError("wrote a backward pass readiness did not ask for")


def test_a_backward_pass_that_never_passes_is_kept_as_failed():
    """A backward pass that never passes is kept as failed."""
    failed = {"ok": False, "status": "failed", "log": "", "checks": {},
              "errors": ["calcDerivative with dx in x's overwritten buffer: 30 of 30 differ"]}
    review, _seen, lines = _write(_review(), [_reply(_good())] * 3, [failed] * 3)
    entry = review["backward"]["my_conv"]
    assert not entry["ok"] and entry["attempts"] == 3 and entry["errors"] == failed["errors"]
    assert any("did not pass after 3 attempt(s)" in line for line in lines)


def test_approval_needs_a_passed_check_of_the_same_files():
    """Approval needs a passed check of the same files."""
    path = _review()
    _write(path, [_reply(_good())], [dict(PASSED)])

    def refused(action, words):
        try:
            bw.set_backward_status(path, "my_conv", action, "prachi")
        except bw.BackwardError as exc:
            assert words in str(exc), exc
            return
        raise AssertionError(f"{action} accepted")
    entry = cg.load_review(path)["backward"]["my_conv"]
    source = Path(entry["files"][_names()["source"]])
    source.write_text(GOOD_CPP + "// edited\n", encoding="utf-8")
    refused("approve", "changed after the check")
    source.write_text(GOOD_CPP.strip() + "\n", encoding="utf-8")
    review = bw.set_backward_status(path, "my_conv", "approve", "prachi")
    entry = review["backward"]["my_conv"]
    assert entry["approved"] and entry["approved_by"] == "prachi" and entry["approved_at"]
    entry = bw.set_backward_status(path, "my_conv", "reject", "prachi", "wrong layout")[
        "backward"]["my_conv"]
    assert not entry["approved"] and entry["rejected"] == "prachi: wrong layout"
    refused("frobnicate", "unknown action")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["backward"]["my_conv"]["ok"] = False
    path.write_text(json.dumps(data), encoding="utf-8")
    refused("approve", "did not pass its check")
    try:
        bw.set_backward_status(_review(), "my_conv", "approve", "prachi")
    except bw.BackwardError as exc:
        assert "no backward pass was written" in str(exc)
    else:
        raise AssertionError("approved a backward pass that was never written")


def test_readiness_notes_a_written_backward_pass():
    """Readiness notes a written backward pass."""
    def readiness():
        return {"layers": [{"type": "my_conv", "ok": False, "note": "calcDerivative throws"},
                           {"type": "rms_norm", "ok": True, "note": ""}]}
    entry = {"ok": True, "class": "MyConvTrainLayer", "train_type": "my_conv_train",
             "approved": False}
    rows = tr.note_backward(readiness(), {"my_conv": entry})["layers"]
    assert rows[0]["backward"] == "written" and "waits for approval" in rows[0]["note"]
    assert "backward" not in rows[1] and rows[0]["ok"] is False
    rows = tr.note_backward(readiness(), {"my_conv": dict(entry, approved=True)})["layers"]
    assert rows[0]["backward"] == "approved" and "when FOR_TRAINING" in rows[0]["note"]
    rows = tr.note_backward(readiness(), {"my_conv": dict(entry, ok=False)})["layers"]
    assert rows[0]["backward"] == "failed" and rows[0]["note"] == "calcDerivative throws"
    assert tr.note_backward(readiness(), {}) == readiness()


def test_the_review_actions_and_buttons_for_stage2():
    """The review actions and buttons for stage2."""
    source = (_TESTS.parent / "agents" / "codegen_review.py").read_text(encoding="utf-8")
    for action in ("writebackward", "approvebackward", "rejectbackward"):
        assert f'"{action}",' in source, action
    assert "bw.write_backward(" in source and "bw.BackwardError" in source
    assert cr.report_backward("my_conv", {"checks": PASSED["checks"]}) is None
    ext = (EXTENSION / "extension.js").read_text(encoding="utf-8")
    assert '"writebackward", "approvebackward", "rejectbackward"]' in ext
    html = (EXTENSION / "webview" / "main.html").read_text(encoding="utf-8")
    for words in ("function backwardHtml(review, t)", "wireBackwardButtons();",
                  'codegenAction("writebackward", el.dataset.bwwrite)',
                  'codegenAction("approvebackward", el.dataset.bwapprove)',
                  "+ backwardHtml(review, t)",
                  '"writebackward", "approvebackward", "rejectbackward"].includes(action)'):
        assert words in html, words


def test_inline_methods_with_several_qualifiers_are_found():
    """Inline methods with several qualifiers are found."""
    found = cpp_extract.find_inline_methods(
        "struct A {\n  bool supportBackwarding() const override { return true; }\n"
        "  int f() const noexcept { return 1; }\n  auto g() const -> int { return 2; }\n};\n")
    assert [(d.method, d.body) for d in found] == [
        ("supportBackwarding", "{ return true; }"), ("f", "{ return 1; }"),
        ("g", "{ return 2; }")]


WRAP_H = """#include <my_conv_layer.h>
namespace causallm {
class MyConvTrainLayer : public nntrainer::Layer {
public:
  void incremental_forwarding(nntrainer::RunLayerContext &context, unsigned int from,
                              unsigned int to, bool training) override {
    base_.incremental_forwarding(context, from, to, training);
  }
  void forwarding(nntrainer::RunLayerContext &context, bool training) override;
  void calcDerivative(nntrainer::RunLayerContext &context) override;
  void calcGradient(nntrainer::RunLayerContext &context) override;
  bool supportBackwarding() const override { return true; }
  const std::string getType() const override { return type; }
  inline static const std::string type = "my_conv_train";
private:
  MyConvLayer base_;
};
} // namespace causallm
"""


def test_a_final_base_layer_is_wrapped_not_derived_from():
    """A `final` base cannot be derived from: Claude is asked for a wrapper
    (a base_ member running the base's inference code), and a subclass that
    defines `final` away, or a wrapper that does not delegate, is refused."""
    assert bw.is_final("class WIN_EXPORT MyConvLayer final : public nntrainer::Layer {",
                       "MyConvLayer")
    assert bw.is_final("WIN_EXPORT class MyConvLayer final : public X {", "MyConvLayer")
    assert not bw.is_final("class MyConvLayer : public X { void f() final; };", "MyConvLayer")
    assert not _base()["final"]
    base, names = dict(_base(), final=True), _names()
    text = bw.prompt("my_conv", base, names, "")
    assert "public nntrainer::Layer" in text and "base_" in text and "#define final" in text
    assert "derive from it" not in text
    assert "derive from it" in bw.prompt("my_conv", _base(), names, "")

    def errors(header, source=GOOD_CPP):
        return bw.static_errors({names["header"]: header, names["source"]: source}, names, base)

    assert not errors(WRAP_H)
    hacked = "#define final\n" + GOOD_H + "#undef final\n"
    assert any("do not define `final` away" in e for e in errors(hacked))
    assert any("must hold the base layer" in e for e in errors(hacked))
    lazy = WRAP_H.replace("base_.incremental_forwarding(context, from, to, training);", "")
    assert any("must call base_.incremental_forwarding" in e for e in errors(lazy))


def test_a_layer_whose_backward_reads_freed_inputs_gets_its_own_task():
    """Readiness says why a layer needs a training variant; Claude is told."""
    review = {"training_readiness": {"layers": [{"type": "my_mul", "inputs": "freed"},
                                                {"type": "my_conv", "ok": False}]}}
    assert bw.problem_of(review, "my_mul") == bw.PROBLEM_FREED_INPUTS
    assert bw.problem_of(review, "my_conv") == bw.PROBLEM_NO_BACKWARD
    assert bw.problem_of({}, "my_conv") == bw.PROBLEM_NO_BACKWARD
    text = bw.prompt("my_mul", _base(), _names(), "", bw.PROBLEM_FREED_INPUTS)
    assert "reads\nits inputs (context.getInput)" in text and "inplace=false" in text
    # A Setup failure has no values to count: its reason is reported.
    fine = {"result": "COMPLETED", "status": "RUN", "failures": []}
    _checks, errors = bw.parse_gradcheck(
        _line("Setup", count=0, bad=1, note="supportBackwarding() returns false"),
        {"Setup": dict(fine, failures=["Expected true"])})
    assert errors[0] == ("finalize() and supportBackwarding(): supportBackwarding() returns"
                         " false")
    assert bw.files_hash({"a": "x"}) == cg.backward_files_hash({"a": "x"})
