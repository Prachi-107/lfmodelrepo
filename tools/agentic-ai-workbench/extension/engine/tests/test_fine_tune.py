# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.

##
# @file test_fine_tune.py
# @brief Tests for running a generated model with a LoRA adapter and timing its training.
# @author prachi-t17 <prachi.t@samsung.com>

# Tests call private helpers and import the engine from the folder that run_all.py
# puts on sys.path at run time, which pylint cannot follow when it checks this file
# on its own.
# pylint: disable=protected-access,import-error,wrong-import-position

"""
After a fine-tune: Run with the adapter it saved (knowledge/run_model.py --
the adapter and its lora_adapter.json checked first, the run folder's LoRA
keys and layout, the runner that checks the layout before
load_weight_lora, its own bundle, the record next to the base answer), the
per-layer timing of a training run (train_model.parse_train_profile, kept
out of the log), and the Review actions and buttons around them
(codegen_review --adapter / --per-layer, fine_tune_gate, a NaN step).
Docker is never called. Standard library only.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

_TESTS = Path(__file__).resolve().parent
for _path in (str(_TESTS.parent), str(_TESTS)):          # the engine, then these tests
    if _path not in sys.path:
        sys.path.insert(0, _path)

import test_train_model as ttm  # noqa: E402  (a trainable review, temp folders)
from agents import codegen_review as cr  # noqa: E402
from knowledge import (codegen as cg, docker_host as dh, run_model as rm,  # noqa: E402
                       train_model as tm, verify)

tc, tcc, tps = ttm.tc, ttm.tcc, ttm.tps
_patched = tps._patched

TENSORS = [{"name": "layer0_wq:loraA", "dim": [1, 1, 4, 2], "len": 8},
           {"name": "layer0_wq:loraB", "dim": [1, 1, 2, 4], "len": 8}]


def _adapter(review: dict, folder: Path, **changes) -> Path:
    """An adapter file (16 FP32 values) and its lora_adapter.json, as a fine-tune saves them."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "lora_adapter.bin"
    path.write_bytes(bytes(range(64)))
    sidecar = {"class": (review.get("classes") or {}).get("causallm"), "rank": 2, "alpha": 4,
               "targets": ["wq"], "tensors": TENSORS, "bytes": 64,
               "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "complete": True}
    sidecar.update(changes)
    (folder / "lora_adapter.json").write_text(json.dumps(sidecar), encoding="utf-8")
    return path


def _review(bank) -> dict:
    return cg.load_review(ttm._trainable_review(bank))


def test_an_adapter_is_checked_before_a_run_loads_it():
    """An adapter is checked before a run loads it."""
    review = _review(tc._bank_copy())
    folder = ttm._tmp()
    path, sidecar = rm.adapter_for_run(review, _adapter(review, folder / "ok"))
    assert path.name == "lora_adapter.bin" and sidecar["rank"] == 2

    def fails(adapter, words):
        try:
            rm.adapter_for_run(review, adapter)
        except rm.RunError as exc:
            assert words in str(exc), exc
            return
        raise AssertionError(f"accepted: {adapter}")
    fails(folder / "none" / "lora_adapter.bin", "no adapter at")
    changed = _adapter(review, folder / "changed")
    changed.write_bytes(bytes(64))                  # same size, other bytes
    fails(changed, "not the file that was trained")
    fails(_adapter(review, folder / "class", **{"class": "OtherCausalLM"}),
          "trained for OtherCausalLM")
    fails(_adapter(review, folder / "layout", tensors=TENSORS[:1]), "do not add up")
    fails(_adapter(review, folder / "targets", targets=[]), "has no targets")
    lonely = folder / "lonely"
    lonely.mkdir()
    (lonely / "lora_adapter.bin").write_bytes(bytes(64))
    fails(lonely / "lora_adapter.bin", "no readable lora_adapter.json")


def test_the_run_folder_gets_the_adapter_and_its_layout_or_neither():
    """The run folder gets the adapter and its layout, or neither."""
    review = _review(tc._bank_copy())
    lora = rm.adapter_for_run(review, _adapter(review, ttm._tmp()))
    model_dir, run_dir = ttm._tmp(), ttm._tmp() / "run"
    config = rm.prepare_run_dir(review, model_dir, run_dir, Path("nntr.bin"), 16, lora)
    nntr = json.loads(config.read_text(encoding="utf-8"))
    assert nntr["lora_rank"] == 2 and nntr["lora_alpha"] == 4 and nntr["lora_target"] == ["wq"]
    assert nntr["lora_file_name"] == rm.ADAPTER_FILE and nntr["lora_train_norms"] is False
    assert (run_dir / rm.ADAPTER_FILE).read_bytes() == bytes(range(64))
    layout = (run_dir / (rm.ADAPTER_FILE + ".layout")).read_text(encoding="utf-8")
    assert layout == "layer0_wq:loraA 8\nlayer0_wq:loraB 8\n"
    # The next run without an adapter: the base model again, nothing left over.
    nntr = json.loads(rm.prepare_run_dir(review, model_dir, run_dir, Path("nntr.bin"), 16)
                      .read_text(encoding="utf-8"))
    assert not [k for k in nntr if k.startswith("lora_")]
    assert not (run_dir / rm.ADAPTER_FILE).exists()
    assert not (run_dir / (rm.ADAPTER_FILE + ".layout")).exists()


def test_the_adapter_runner_checks_the_layout_before_loading_it():
    """The adapter runner checks the layout before loading it."""
    review = _review(tc._bank_copy())
    cls = review["classes"]["causallm"]
    base, lora = rm.runner_source(review), rm.lora_runner_source(review)
    assert "model->load_weight(weights);" in base
    assert "lora" not in base.lower() and "layer_context.h" not in base
    assert f"void checkLoraLayout(causallm::{cls} &model" in lora
    assert "#include <layer_context.h>" in lora and "#include <fstream>" in lora
    check, load = lora.index('checkLoraLayout(*model, adapter + ".layout")'), \
        lora.index("model->load_weight_lora(weights, adapter)")
    assert check < load and "model->load_weight(weights);" in lora     # without an adapter
    assert "$cls" not in lora and "{lora_" not in lora and "{load_weights}" not in base


def test_each_runner_has_its_own_bundle_and_build_folder():
    """Each runner has its own bundle and build folder."""
    out = Path("gen") / "m"
    deploy = out / "deploy"
    assert rm.runner_kind(deploy / "linux-x86_64") == "run"
    assert rm.runner_kind(deploy / "linux-x86_64-prof") == "run"
    assert rm.runner_kind(deploy / "linux-x86_64-train-prof") == "train"
    assert rm.runner_kind(deploy / "linux-x86_64-lora") == "lora"
    assert rm.work_dir_for(deploy / "linux-x86_64-lora") == out / "lora" / "build"
    assert rm.work_dir_for(deploy / "linux-x86_64-train-prof") == out / "train" / "build-prof"

    class _Ex:      # pylint: disable=too-few-public-methods
        variant = ""
    assert rm.deploy_dir({"out_dir": str(out)}, _Ex(), kind="lora") == deploy / "linux-x86_64-lora"


def test_a_run_with_an_adapter_keeps_the_base_answer():
    """A run with an adapter uses its own runner and keeps the base answer."""
    bank = tc._bank_copy()
    path = ttm._trainable_review(bank)
    review = cg.load_review(path)
    base = {"ok": True, "text": "Paris.", "prompt": "Hi"}
    data = json.loads(path.read_text(encoding="utf-8"))
    data["run"] = base
    path.write_text(json.dumps(data), encoding="utf-8")
    adapter = _adapter(review, ttm._tmp())
    weights = ttm._tmp()
    seen = {}
    line = "WORKBENCH_RUN " + json.dumps({"prefill_tokens": 4, "prefill_ms": 40.0,
                                          "generation_tokens": 2, "generation_ms": 20.0,
                                          "text": "Paris, with the adapter"}) + "\n"

    def fake_convert(_review, _model_dir, run_dir, *_args, **_kwargs):
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir / "nntr.bin"

    def fake_bundle(_review, _ex, _log, _timeout, kind="run", source=None):
        seen["bundle"] = (kind, source)
        return Path("d"), "abc"

    def fake_memory(*_args, **kwargs):
        seen["extra"] = kwargs.get("extra")
        return 0, 0, ""
    with (
        _patched(dh, daemon_status=lambda: (True, "Docker 29"), stream=lambda *a, **k: (0, line)),
        _patched(rm, find_model_dir=lambda r, hint=None: weights, check_memory=fake_memory,
                 checkpoint_bytes_fp32=lambda model_dir: 1000, convert_weights=fake_convert,
                 prepare_run_dir=lambda *a: seen.setdefault("lora", a[-1]),
                 bundle=fake_bundle,
                 load_image=lambda review, deploy, digest, log: "nntr-workbench-run:m-lora-abc",
                 stage_model=lambda ex, rd, slug, log: "/work/models/m"),
        tcc._env(WORKBENCH_CODE_BANK=str(bank.path)),
    ):
        logs = []
        out = rm.run_generated(path, prompt="Hi", repeat=1, log=logs.append, per_layer=True,
                               adapter=adapter)
    assert seen["bundle"] == ("lora", rm.lora_runner_source)
    assert seen["lora"][0] == adapter and seen["lora"][1]["rank"] == 2
    assert seen["extra"] == 1000                   # the base graph load_weight_lora builds
    rec = out["run_adapter"]
    assert rec["ok"] and rec["adapter"]["path"] == str(adapter) and rec["per_layer"] is False
    assert rec["text"] == "Paris, with the adapter" and rec["adapter"]["rank"] == 2
    assert out["run"] == base                      # the base answer stays next to it
    assert any("Per-layer timing is for the base model only" in m for m in logs)
    assert (Path(review["out_dir"]) / "run" / "report_adapter.json").is_file()


PROFILE = "\n".join([
    "WORKBENCH_TRAIN_PROFILE_BEGIN",
    "L\tlayer0_wq:forward(fully_connected)\t3\t300\t90\t110",
    "L\tlayer0_wq:calcDeriv(fully_connected)\t3\t600\t190\t210",
    "L\tlayer0_wq:calcGrad(fully_connected)\t3\t90\t25\t35",
    "L\tlayer0_attn:forward(mha_core)\t3\t500\t150\t180",
    "L\tlayer0_attn:calcDeriv(mha_core)\t3\t1500\t450\t550",
    "L\tlayer0_attn/split:forward(split)\t3\t10\t3\t4",
    "L\tlayer1_wq:forward(fully_connected)\t3\t310\t100\t110",
    "L\tlayer1_wq:calcDeriv(fully_connected)\t3\t610\t200\t210",
    "L\tlayer1_wq:calcGrad(fully_connected)\t3\t95\t30\t35",
    "L\toutput_of_lm_head:forward(lm_head)\t3\t1000\t330\t340",
    "L\tfully_connected\t9\t1000\t1\t500",
    "L\tlayer1_wq:forward(fully_connected)\tthree\t1\t1\t1",
    "WORKBENCH_TRAIN_PROFILE_END",
])


def test_a_training_run_times_every_layer_forward_and_backward():
    """A training run times every layer's forward and backward pass."""
    assert tm.parse_train_profile("no report here", 3) is None
    prof = tm.parse_train_profile("before\n" + PROFILE + "\nafter", 3)
    names = [r["name"] for r in prof["layers"]]
    assert names == ["layer0_wq", "layer0_attn", "layer0_attn/split", "layer1_wq",
                     "output_of_lm_head"]                       # per-type lines left out
    first = prof["layers"][0]
    assert (first["forward_us"], first["calcDeriv_us"], first["calcGrad_us"]) == (300, 600, 90)
    assert first["backward_us"] == 690 and first["total_us"] == 990
    assert first["calcDeriv_calls"] == 3
    assert prof["totals"] == {"forward_us": 2120, "calcDeriv_us": 2710, "calcGrad_us": 185,
                              "total_us": 5015}
    assert math.isclose(sum(r["pct"] for r in prof["layers"]), 100.0, abs_tol=0.05)
    assert math.isclose(prof["per_step_ms"], 5015 / 3 / 1000, abs_tol=0.01)
    assert prof["layers"][prof["slowest_backward"][0]]["name"] == "layer0_attn"
    assert prof["map"] == {"blocks": [0, 1], "roles": ["wq", "attn"],
                           "grid": [[0, 1], [3, None]]}
    assert prof["layers"][4]["block"] is None
    assert [(k["key"], k["layers"], k["total_us"]) for k in prof["types"][:2]] == [
        ("fully_connected", 2, 2005), ("mha_core", 1, 2000)]


def test_the_log_skips_the_layouts_and_the_per_layer_report():
    """The log skips the layouts and the per-layer report, and every step still counts."""
    logs, steps = [], []
    out = tm.step_log(logs.append, steps.append, every=100)
    lines = ["WORKBENCH_FC_LAYOUT []", "WORKBENCH_LORA_LAYOUT []",
             "#1/1 [ 0 ] ( Training Loss: 2.5 )", *PROFILE.splitlines(),
             "#1/1 [ 1 ] ( Training Loss: nan )", "WORKBENCH_TRAIN_DONE {}"]
    for line in lines:
        out(line)
    assert [s["index"] for s in steps] == [1, 2] and math.isnan(steps[1]["loss"])
    assert not [m for m in logs if "LAYOUT" in m or "\t" in m or "PROFILE" in m]
    assert any("step 2" in m for m in logs)          # a NaN step is always logged
    assert "WORKBENCH_TRAIN_DONE {}" in logs


def test_the_review_actions_pass_the_adapter_and_per_layer():
    """The Review actions pass the adapter and per-layer timing on."""
    bank = tc._bank_copy()
    path = str(ttm._trainable_review(bank))
    got = {}

    def fake_run(review_path, **kwargs):
        got["run"] = kwargs
        review = cg.load_review(review_path)
        review["run_adapter"] = {"ok": True, "device": "this PC", "summary": {}, "runs": [],
                                 "text": "x", "adapter": {"path": "a.bin"}}
        return review

    def fake_train(review_path, **kwargs):
        got["train"] = kwargs
        kwargs["progress"]({"epoch": 1, "epochs": 1, "step": 1, "loss": float("nan"), "index": 1})
        review = cg.load_review(review_path)
        review["train"] = {"ok": True, "summary": {"steps": 1}, "epochs": [], "adapter": {},
                           "layer_profile": tm.parse_train_profile(PROFILE, 1)}
        return review
    with tcc._env(WORKBENCH_CODE_BANK=str(bank.path)), \
            _patched(cr, docker_ready=lambda kind, step: None), \
            _patched(rm, run_generated=fake_run), _patched(tm, train_generated=fake_train):
        code, events = tps._events(lambda: cr.main([path, "run", "--adapter", "a.bin"]))
        assert code == 0 and got["run"]["adapter"] == "a.bin"
        assert not [e for e in events if e["event"] == "profile"]   # the Profiler: base runs only
        assert any("With the LoRA adapter a.bin" in e.get("message", "") for e in events)
        code, events = tps._events(lambda: cr.main([path, "train", "--per-layer"]))
    assert code == 0 and got["train"]["per_layer"] is True
    step = next(e for e in events if e["event"] == "train_progress")
    assert step["loss"] is None                     # NaN is not JSON
    logs = " ".join(e.get("message", "") for e in events if e["event"] == "log")
    assert "Slowest in the backward pass: layer0_attn (mha_core)" in logs


def test_the_fine_tune_buttons_follow_the_engine_gates():
    """The Fine-tune buttons follow the engine's gates, sent with the review."""
    bank = tc._bank_copy()
    path = ttm._trainable_review(bank)
    review = cg.load_review(path)
    assert cr.fine_tune_gate(review) == {"verify_train": {"ok": True, "why": ""},
                                         "train": {"ok": True, "why": ""}}
    review["verify_train"]["runner_hash"] = "older"
    gate = cr.fine_tune_gate(review)
    assert gate["verify_train"]["ok"] and not gate["train"]["ok"]
    assert "the training runner changed since" in gate["train"]["why"]
    review["verify"] = {"status": "mismatch", "files_hash": verify.current_verify_hash(review)}
    gate = cr.fine_tune_gate(review)
    assert not gate["verify_train"]["ok"] and "verify the model" in gate["verify_train"]["why"]
    with tcc._env(WORKBENCH_CODE_BANK=str(bank.path)):
        code, events = tps._events(lambda: cr.main([str(path), "show"]))
    shown = next(e for e in events if e["event"] == "codegen")["data"]
    assert code == 0 and shown["fine_tune_gate"]["train"]["ok"]
    assert "fine_tune_gate" not in json.loads(path.read_text(encoding="utf-8"))   # not saved
