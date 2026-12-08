# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.

##
# @file test_make_trainable.py
# @brief Tests for Make trainable: Claude's LoRA edit of a whole-model copy, checked and applied.
# @author prachi-t17 <prachi.t@samsung.com>

# Tests call private helpers and import the engine from the folder that run_all.py
# puts on sys.path at run time, which pylint cannot follow when it checks this file
# on its own.
# pylint: disable=protected-access,import-error,wrong-import-position

"""
A whole-model copy (LFM2) is upstream's C++ without the LoRA / FOR_TRAINING
wiring; Make trainable asks Claude for that edit. These tests cover:
  * the readiness rules the edit is checked by: a frozen weight created
    through a variable type, an LM head built without full_sequence, and
    comments that do not count as code;
  * what an edit of the graph can fix and what stays (a layer without an
    approved backward pass, mha_core's limits);
  * the checks of a reply: readiness left and new problems, the training
    variants' include and registration, the diff;
  * the real LFM2 copy: what it lacks and what Claude is told;
  * the action: a reply that fails goes back to Claude, a passing one waits
    as a proposal, Apply replaces the files (kept for Undo) and resets
    compile and Verify, Discard drops it, a stale proposal is refused, a
    generated model is refused, and the review action reports errors.
Claude, the compile in Docker and (in the flow test) readiness are stand-ins.
"""
import json
import os
import sys
from pathlib import Path

_ENGINE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (_ENGINE_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if p not in sys.path:
        sys.path.insert(0, p)

import test_checklist as tc  # noqa: E402  (captured bank)
import test_codegen as tg  # noqa: E402  (a generated model)
import test_compile_and_chat as tcc  # noqa: E402  (environment)
import test_graph_pipeline as tps  # noqa: E402  (events, patching)
import test_lfm2 as tl  # noqa: E402  (a whole-model LFM2 copy)
import test_training as tt  # noqa: E402  (a checkout that trains)
from agents import codegen_review as cr  # noqa: E402
from knowledge import codegen as cg  # noqa: E402
from knowledge import make_trainable as mt  # noqa: E402
from knowledge import training_readiness as tr  # noqa: E402

MARK = "// trainable now"


# ------------------------------------------------------------ readiness rules
def test_frozen_weights_are_found_through_a_variable_type_and_comments_do_not_count():
    """createLayer(embedding_type, ...) creates an embedding that must be
    frozen; a comment that mentions "trainable" freezes nothing."""
    body = ('{ const std::string embedding_type =\n'
            '    TIE ? "tie_word_embeddings" : "embedding_layer";\n'
            '  LayerHandle e(createLayer(embedding_type, {withKey("name", "embedding0")})); }')
    issues = tr.method_wiring_issues("M::constructModel", body)
    assert any("embedding_layer, tie_word_embeddings without trainable=false" in i
               for i in issues), issues
    frozen = body.replace('{withKey("name", "embedding0")}',
                          '{withKey("name", "embedding0"), withKey("trainable", "false")}')
    assert not tr.method_wiring_issues("M::constructModel", frozen)
    comment = body.replace("{ const", '{ // "trainable" is set elsewhere\n const')
    assert tr.method_wiring_issues("M::constructModel", comment) == issues
    in_place = ('{ LayerHandle m(createLayer("custom_multiply", {}));\n'
                '  // withKey("inplace", "true")\n}')
    assert not any("inplace" in i for i in tr.method_wiring_issues("M::conv", in_place))


def test_a_copied_lm_head_needs_full_sequence_when_the_embeddings_are_tied():
    """With tied embeddings the loss covers every position; a head the copy
    builds itself must say full_sequence (buildLmHeadOutput does)."""
    own = {"M::constructModel": '{ lm(createLayer(t, {withKey("name", "output_of_causallm")})); }'}
    assert len(tr.head_issues(own, tied=True)) == 1
    assert not tr.head_issues(own, tied=False)
    fixed = {"M::constructModel": own["M::constructModel"].replace(
        "})); }", '}, withKey("full_sequence", "true"))); }')}
    assert not tr.head_issues(fixed, tied=True)
    noted = {"M::constructModel": own["M::constructModel"].replace(
        "{ lm", '{ // "full_sequence" later\n lm')}
    assert len(tr.head_issues(noted, tied=True)) == 1
    assert not tr.head_issues({"M::constructModel": "{ return buildLmHeadOutput(h, false); }"},
                              tied=True)


def test_an_edit_fixes_the_wiring_and_the_approved_variants_only():
    """graph_fixes: the wiring and a layer whose approved variant the graph
    does not create; a layer without one and mha_core's limits stay."""
    readiness = {
        "wiring": ["training: M::attn wires mha_core to the KV cache"],
        "attention": ["attention sinks"],
        "layers": [
            {"type": "conv", "ok": False, "note": "calcDerivative throws", "backward": "approved"},
            {"type": "gate", "ok": False, "note": "calcDerivative throws"},
            {"type": "fully_connected", "ok": True, "note": ""},
        ],
    }
    assert tr.graph_fixes(readiness) == [
        "training: M::attn wires mha_core to the KV cache",
        "conv: the graph does not create its approved training variant conv_train when"
        " FOR_TRAINING"]
    assert tr.blockers_beyond_the_graph(readiness) == [
        "gate: calcDerivative throws", "mha_core cannot train with attention sinks"]


# ------------------------------------------------------------ the checks
VARIANT = {"type": "conv", "train_type": "conv_train", "class": "ConvTrainLayer",
           "header": "conv_train_layer.h", "header_text": "class ConvTrainLayer {};"}


def test_a_training_variant_must_be_included_and_registered():
    """Readiness sees the variant created; the include and the registration
    are checked here (a missing registration fails only at run time)."""
    uses = 'createLayer(FOR_TRAINING ? "conv_train" : "conv", props);\n'
    errors = mt.variant_errors({"m.cpp": uses}, [VARIANT])
    assert len(errors) == 2 and "not included" in errors[0] and "not registered" in errors[1]
    full = ('#include "layers/conv_train_layer.h"\n' + uses
            + "tryRegister(nntrainer::createLayer<causallm::ConvTrainLayer>);\n")
    assert not mt.variant_errors({"m.cpp": full}, [VARIANT])
    commented = full.replace("tryRegister", "// tryRegister")
    assert any("not registered" in e for e in mt.variant_errors({"m.cpp": commented}, [VARIANT]))
    assert not mt.variant_errors({"m.cpp": "createLayer(\"conv\", props);"}, [VARIANT])


def test_a_reply_is_checked_for_what_is_left_and_new_problems():
    """What readiness still lists is an error, and so is a blocker the reply
    added; the diff covers the changed files only."""
    before = {"status": tr.BLOCKED, "wiring": ["w1", "w2"], "layers": [],
              "blockers": ["w1", "w2", "gate: no backward"]}
    after = {"status": tr.BLOCKED, "wiring": ["w2"], "layers": [],
             "blockers": ["w2", "gate: no backward", "mystery: layer type not found"]}
    assert mt.proposal_errors(before, after) == ["w2", "new problem: mystery: layer type not found"]
    done = {"status": tr.BLOCKED, "wiring": [], "layers": [], "blockers": ["gate: no backward"]}
    assert not mt.proposal_errors(before, done)
    diff, added, removed = mt.diff_text({"m.cpp": "a\nb\n", "m.h": "h\n"},
                                        {"m.cpp": "a\nc\nd\n", "m.h": "h\n"})
    assert (added, removed) == (2, 1) and "--- a/m.cpp" in diff and "m.h" not in diff


# ------------------------------------------------------------ the LFM2 copy
def _lfm2(bank=None):
    bank = bank or tc._bank_copy()
    review = tl._generate(bank, tl.fake_llm(tl._reply(tl.CONVERTER_OK)))
    return bank, review["review_path"], Path(review["out_dir"])


def _source(out: Path) -> Path:
    return next(p for p in out.glob("*_workbench.cpp") if not p.name.startswith("register_"))


def test_the_lfm2_copy_lacks_the_training_wiring_and_claude_is_told_what_to_fix():
    """Upstream's LFM2 creates fully_connected layers without LoRA, wires
    mha_core to the KV cache and multiplies in place; the prompt names each
    problem, the reference wiring and the copy's files."""
    bank, path, out = _lfm2()
    trains = tt._Bank(bank, tt.TRAINING_H)
    review = cg.load_review(path)
    spec, *_rest = cg._reload(review)
    files = cg._current_files(out, spec, review)
    readiness = mt._readiness(review, files, json.loads(
        (out / "res" / "config.json").read_text(encoding="utf-8")), trains, None)
    fixes = tr.graph_fixes(readiness)
    assert any("creates fully_connected layers without hasLoRA()" in f for f in fixes), fixes
    assert any("wires mha_core to the KV cache" in f for f in fixes), fixes
    assert any("custom_multiply with inplace=true" in f for f in fixes), fixes
    own = mt.model_files(files)
    assert own and all(not n.startswith(("layers/", "register_")) for n in own)
    prompt = mt.user_prompt(review, own, fixes, ["causal_conv1d: no backward"], [VARIANT],
                            {"Transformer::createAttention": "Tensor attn() {}"})
    for text in fixes[:3] + ["causal_conv1d: no backward", "conv -> conv_train",
                             '#include "layers/conv_train_layer.h"',
                             "## Transformer::createAttention", f"<<<FILE: {_source(out).name}>>>"]:
        assert text in prompt, text
    assert "FOR_TRAINING ? mha({q, k, v})" in mt.system_prompt()


def _fake_readiness(need):
    """Readiness as the stand-in sees it: one wiring problem for each line of
    `need` the model source does not have yet."""
    def readiness(review, files, raw, bank, root):
        del review, raw, bank, root
        cpp = "\n".join(t for n, t in files.items() if n.endswith(".cpp")).splitlines()
        wiring = [f"training: M::attn wires mha_core to the KV cache ({line})"
                  for line in need if line not in cpp]
        return {"status": tr.BLOCKED if wiring else tr.READY, "wiring": wiring, "layers": [],
                "attention": [], "blockers": list(wiring), "lora_targets": ["wq"]}
    return readiness


def _propose(path, *replies, need=(MARK,)):
    llm = tl.fake_llm(*replies)
    compiled = []

    def compile_check(files, folder):
        compiled.append((sorted(files), folder))
        return {"status": "ok", "ok": True, "errors": []}
    with tps._patched(mt, _readiness=_fake_readiness(need)):
        review = mt.propose(path, tc._bank_copy(), llm, log=lambda m: None,
                            compile_check=compile_check)
    return review, llm, compiled


def _refused(call, text):
    """call() raises MakeTrainableError saying `text`."""
    try:
        call()
    except mt.MakeTrainableError as exc:
        assert text in str(exc), str(exc)
        return
    raise AssertionError(f"not refused: expected {text!r}")


def test_a_proposal_is_checked_retried_and_applied_only_when_a_person_says_so():
    """A reply that leaves a problem goes back to Claude with it; a passing
    one waits as a proposal (the model's files unchanged). Apply replaces
    them, keeps the old ones, marks the hooks accepted and resets Verify;
    Undo puts them back."""
    bank, path, out = _lfm2()
    source = _source(out)
    original = source.read_text(encoding="utf-8")
    data = cg.load_review(path)
    data["verify"] = {"status": "passed", "files_hash": "old"}
    Path(path).write_text(json.dumps(data), encoding="utf-8")
    edited = original + MARK + "\n"
    review, llm, compiled = _propose(
        path, f"<<<FILE: {source.name}>>>\n{original}<<<END FILE>>>",
        f"<<<FILE: {source.name}>>>\n{edited}<<<END FILE>>>")
    record = review["make_trainable"]
    assert record["ok"] and record["status"] == "passed" and record["attempts"] == 2, record
    assert "wires mha_core to the KV cache" in llm.calls[1][1]          # fed back to Claude
    assert "Your previous answer failed these checks" in llm.calls[1][1]
    assert len(compiled) == 1 and source.name in compiled[0][0]
    assert (compiled[0][1] / source.name).read_text(encoding="utf-8") == edited
    assert f"+{MARK}" in record["diff"] and (record["added"], record["removed"]) == (1, 0)
    assert source.read_text(encoding="utf-8") == original               # nothing applied yet
    assert Path(record["files"][source.name]).read_text(encoding="utf-8") == edited

    applied = mt.apply(path, bank, "Reviewer")
    assert source.read_text(encoding="utf-8") == edited
    assert applied["make_trainable"]["applied"]
    assert applied["make_trainable"]["applied_by"] == "Reviewer"
    assert Path(applied["make_trainable"]["before"][source.name]).read_text(
        encoding="utf-8") == original
    hooks = [p for p in applied["parts"] if p["kind"] == "hook"]
    assert hooks and all(p["status"] == "accepted" for p in hooks)
    assert hooks[0]["history"][-1]["note"] == "Make trainable applied"
    assert applied["verify"]["status"] == "not_run"                     # the files changed
    assert "training_readiness" in applied and applied["files_hash"] != data["files_hash"]
    _refused(lambda: mt.apply(path, bank, "Reviewer"), "no passed")

    assert mt.undo(path, bank, "Reviewer")["make_trainable"]["status"] == "undone"
    assert source.read_text(encoding="utf-8") == original
    _refused(lambda: mt.undo(path, bank, "Reviewer"), "nothing to undo")


def test_a_proposal_can_be_discarded_and_a_stale_one_is_not_applied():
    """Discard leaves the files alone; a proposal made before the model's
    files changed is refused; a new proposal keeps the last applied edit
    undoable."""
    bank, path, out = _lfm2()
    source = _source(out)
    original = source.read_text(encoding="utf-8")
    reply = f"<<<FILE: {source.name}>>>\n{original}{MARK}\n<<<END FILE>>>"
    _propose(path, reply)
    discarded = mt.discard(path, "Reviewer", "not now")
    assert discarded["make_trainable"]["status"] == "discarded"
    assert source.read_text(encoding="utf-8") == original
    _refused(lambda: mt.apply(path, bank, "R"), "no passed")
    _refused(lambda: mt.discard(path, "R"), "no unapplied")

    _propose(path, reply)
    source.write_text(original + "// edited by hand\n", encoding="utf-8")
    _refused(lambda: mt.apply(path, bank, "R"), "changed since the proposal")

    source.write_text(original, encoding="utf-8")
    _propose(path, reply)
    mt.apply(path, bank, "R")
    # A backward pass approved later: the graph has one more thing to fix.
    again, _llm, _compiled = _propose(path, reply.replace(MARK, f"{MARK}\n{MARK} again"),
                                      need=(MARK, MARK + " again"))
    assert again["make_trainable"]["status"] == "passed", again["make_trainable"]
    assert mt.undoable(again["make_trainable"])["before"]          # the applied edit
    mt.undo(path, bank, "R")
    assert source.read_text(encoding="utf-8") == original


def test_a_failed_or_empty_reply_is_recorded_and_nothing_changes():
    """No passing reply after the attempts: the record says why; a reply that
    changes nothing is "no_change"."""
    _bank, path, out = _lfm2()
    source = _source(out)
    original = source.read_text(encoding="utf-8")
    same = f"<<<FILE: {source.name}>>>\n{original}<<<END FILE>>>"
    review, _llm, compiled = _propose(path, same, same, same)
    record = review["make_trainable"]
    assert record["status"] == "no_change" and not record["ok"] and record["attempts"] == 3
    assert any("mha_core" in e for e in record["errors"]) and not compiled
    other = f"<<<FILE: other.cpp>>>\n{MARK}\n<<<END FILE>>>"         # not a model file
    review, _llm, _compiled = _propose(path, other, other, other)
    assert any("no <<<FILE: ...>>> blocks for" in e for e in review["make_trainable"]["errors"])
    assert source.read_text(encoding="utf-8") == original
    assert mt.discard(path, "R")["make_trainable"]["status"] == "discarded"


def test_make_trainable_is_for_whole_model_copies_only():
    """A generated model gets the wiring from the TRAINING rules instead."""
    bank = tc._bank_copy()
    review = cg.generate(tg._facts(tg.OLMO2, tg.OLMO2_TENSORS), bank,
                         tg._fake_llm(tg._olmo_files), out_root=tg._out(),
                         model_id="allenai/OLMo-2-test", log=lambda m: None)
    _refused(lambda: mt.propose(review["review_path"], bank, tl.fake_llm(), log=lambda m: None),
             "whole-model copies")


def test_the_review_action_reports_each_step():
    """maketrainable apply without a proposal is an error event; an unknown
    step is refused."""
    bank, path, _out = _lfm2()
    with tcc._env(WORKBENCH_CODE_BANK=str(bank.path)):
        code, events = tps._events(lambda: cr.main([path, "maketrainable", "apply"]))
        assert code == 1 and any("no passed Make trainable proposal" in e.get("message", "")
                                 for e in events if e["event"] == "error"), events
        code, events = tps._events(lambda: cr.main([path, "maketrainable", "sideways"]))
        assert code == 1 and any("unknown step" in e.get("message", "")
                                 for e in events if e["event"] == "error"), events


def test_the_extension_and_the_webview_offer_make_trainable():
    """The extension accepts the action and the Review tab wires its buttons."""
    extension = Path(_ENGINE_ROOT).parent
    ext = (extension / "extension.js").read_text(encoding="utf-8")
    assert '"rejectbackward", "maketrainable",' in ext
    assert '(action === "maketrainable" && !partId)' in ext
    html = (extension / "webview" / "main.html").read_text(encoding="utf-8")
    for words in ("function makeTrainableHtml(review, t)", "+ makeTrainableHtml(review, t)",
                  'data-mtstep="${step}"',
                  'codegenAction("maketrainable", el.dataset.mtstep === "propose" ? ""',
                  '"rejectbackward", "maketrainable",'):
        assert words in html, words
