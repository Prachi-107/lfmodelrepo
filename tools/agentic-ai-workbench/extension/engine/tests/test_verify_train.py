# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.

##
# @file test_verify_train.py
# @brief Tests for checking LoRA training steps against PyTorch (knowledge/verify_train.py).
# @author prachi-t17 <prachi.t@samsung.com>

# Tests call private helpers and import the engine from the folder that run_all.py
# puts on sys.path at run time, which pylint cannot follow when it checks this file
# on its own.
# pylint: disable=protected-access,import-error,wrong-import-position

"""
"Verify training" (knowledge/verify_train.py and the pure parts of
knowledge/verify_train_ref.py): pairing nntrainer's fully_connected layers
with the converter's Linear weights, cutting an adapter file by its layout,
Adam exactly as nntrainer's adam.cpp (against numbers worked out by hand),
the comparison (a perturbed gradient must fail), the runner's verify mode,
the run files, whole checks with Docker and PyTorch faked (passed, and each
way it fails), the gate it opens for training, and the Review action.
Standard library only: torch, Hugging Face and Docker are never called.
"""
import json
import math
import sys
import tempfile
from array import array
from pathlib import Path

_TESTS = Path(__file__).resolve().parent
for _path in (str(_TESTS.parent), str(_TESTS)):          # the engine, then these tests
    if _path not in sys.path:
        sys.path.insert(0, _path)

import test_train_model as ttm  # noqa: E402  (its trainable review and runner output)
from agents import codegen_review as cr  # noqa: E402
from knowledge import (codegen as cg, docker_host as dh, run_model as rm,  # noqa: E402
                       train_model as tm, verify, verify_fixture as vf, verify_train as vt,
                       verify_train_ref as ref)

tc, tg, tcc, tps = ttm.tc, ttm.tg, ttm.tcc, ttm.tps
_patched = tps._patched


def _tmp() -> Path:
    return Path(tempfile.mkdtemp(dir=tg._TMP))


FC = [{"name": "layer0_wq", "weight": [64, 128], "lora": True},
      {"name": "layer0_wk", "weight": [64, 32], "lora": False},
      {"name": "layer0_wv", "weight": [64, 32], "lora": True}]
LINEARS = [{"key": "model.layers.0.self_attn.q_proj", "in": 64, "out": 128},
           {"key": "model.layers.0.self_attn.k_proj", "in": 64, "out": 32},
           {"key": "model.layers.0.self_attn.v_proj", "in": 64, "out": 32}]
LAYOUT = [{"name": "layer0_wq:loraA", "dim": [1, 1, 64, 2], "len": 128},
          {"name": "layer0_wq:loraB", "dim": [1, 1, 2, 128], "len": 256}]


# --------------------------------------------------------------- pure parts
def test_lora_layers_pair_with_the_converters_linear_weights_in_order():
    """LoRA layers pair with the converter's Linear weights in order."""
    assert ref.map_lora(FC, LINEARS) == {"layer0_wq": "model.layers.0.self_attn.q_proj",
                                         "layer0_wv": "model.layers.0.self_attn.v_proj"}
    cases = [
        (FC[:2], "cannot be paired"),
        ([FC[1], FC[0], FC[2]], "is [64, 32] in nntrainer"),
        ([dict(f, lora=False) for f in FC], "no fully_connected layer has LoRA"),
    ]
    for fcs, why in cases:
        try:
            ref.map_lora(fcs, LINEARS)
            raise AssertionError("expected RefError")
        except ref.RefError as exc:
            assert why in str(exc), (why, str(exc))


def test_an_adapter_file_is_cut_by_its_layout():
    """An adapter file is cut by its layout."""
    data = array("f", [float(i) for i in range(384)]).tobytes()
    parts = ref.split_adapter(data, LAYOUT)
    assert parts["layer0_wq:loraA"][:3] == [0.0, 1.0, 2.0] and len(parts["layer0_wq:loraA"]) == 128
    assert parts["layer0_wq:loraB"][0] == 128.0 and len(parts["layer0_wq:loraB"]) == 256
    assert ref.lora_shape(LAYOUT[0]) == (64, 2) and ref.lora_shape(LAYOUT[1]) == (2, 128)
    try:
        ref.split_adapter(data[:-4], LAYOUT)
        raise AssertionError("expected RefError")
    except ref.RefError as exc:
        assert "its layout needs 1536" in str(exc)


# pylint: disable-next=too-many-locals  # one per hand-worked term
def test_adam_updates_exactly_as_nntrainer_by_hand():
    """Adam updates exactly as nntrainer by hand."""
    beta1, beta2 = ref.BETA1, ref.BETA2
    assert abs(beta1 - 0.9) < 1e-7 and abs(beta2 - 0.999) < 1e-7      # 0.9f / 0.999f widened
    # step 1, g = 0.5: m = 0.05, v = 0.00025, lr_t = lr sqrt(0.001) / 0.1
    param, mean, var = ref.adam_update(1.0, 0.5, 0.0, 0.0, 0, 0.1, 1.0)
    m_hand = 0.5 * (1 - beta1)
    v_hand = 0.25 * (1 - beta2)
    lr_t = 0.1 * math.sqrt(1 - beta2) / (1 - beta1)
    assert abs(mean - m_hand) < 1e-15 and abs(var - v_hand) < 1e-15
    assert abs(param - (1.0 - lr_t * m_hand / (math.sqrt(v_hand) + 1.0))) < 1e-15
    assert abs(param - (1.0 - 0.0316228 * 0.05 / (0.0158114 + 1.0))) < 1e-6
    # a tiny epsilon makes the first step about lr * sign(g); a large one follows g
    assert abs(ref.adam_update(1.0, 0.5, 0.0, 0.0, 0, 0.1, 1e-7)[0] - 0.9) < 1e-5
    assert abs(ref.adam_update(1.0, -0.5, 0.0, 0.0, 0, 0.1, 1e-7)[0] - 1.1) < 1e-5
    small = 1.0 - ref.adam_update(1.0, 0.01, 0.0, 0.0, 0, 1.0, 1.0)[0]
    large = 1.0 - ref.adam_update(1.0, 0.02, 0.0, 0.0, 0, 1.0, 1.0)[0]
    assert abs(large / small - 2.0) < 1e-3
    # step 2 uses the moments and the bias correction of t = 2
    param2, mean2, var2 = ref.adam_update(param, 0.25, mean, var, 1, 0.1, 1.0)
    m2_hand = m_hand * beta1 + 0.25 * (1 - beta1)
    v2_hand = v_hand * beta2 + 0.0625 * (1 - beta2)
    lr2 = 0.1 * math.sqrt(1 - beta2 ** 2) / (1 - beta1 ** 2)
    assert abs(mean2 - m2_hand) < 1e-15 and abs(var2 - v2_hand) < 1e-15
    assert abs(param2 - (param - lr2 * m2_hand / (math.sqrt(v2_hand) + 1.0))) < 1e-15


def test_the_comparison_catches_a_perturbed_gradient():
    """The comparison catches a perturbed gradient."""
    start = {"a": [0.0, 0.0, 0.0], "b": [1.0, 1.0, 1.0]}
    torch_ = {"a": [0.01, -0.02, 0.005], "b": [1.0, 1.0, 1.0]}
    assert ref.compare(torch_, torch_, start) == (0.0, "a", 2)
    noise = {"a": [0.01 + 1e-8, -0.02, 0.005], "b": [1.0, 1.0, 1.0]}
    assert ref.compare(noise, torch_, start)[0] <= ref.UPDATE_RTOL
    wrong = {"a": [0.01, -0.02 * 1.05, 0.005], "b": [1.0, 1.0, 1.0]}   # one gradient 5% off
    rel, name, _n = ref.compare(wrong, torch_, start)
    assert name == "a" and rel > ref.UPDATE_RTOL and abs(rel - 0.05) < 1e-9
    moved = {"a": torch_["a"], "b": [1.0, 1.001, 1.0]}  # nntrainer moved what torch did not
    assert ref.compare(moved, torch_, start) == (math.inf, "b", 2)
    assert ref.loss_ok(2.00001, 2.0) and not ref.loss_ok(2.001, 2.0)
    assert not ref.loss_ok(None, 2.0) and not ref.loss_ok(float("nan"), 2.0)
    assert ref.finite({"x": [math.inf, 1.5], "y": float("nan")}) == {"x": [None, 1.5], "y": None}


def test_the_fixture_records_the_order_the_converter_reads_the_weights():
    """The fixture records the order the converter reads the weights."""
    folder = _tmp()
    conv = folder / "weight_converter.py"
    conv.write_text(
        "def save_tiny_for_nntrainer(params, n_layers, dtype, file):\n"
        "    for key in ('model.b.weight', 'model.a.weight'):\n"
        "        file.write(bytes(params[key]))\n"
        "    params.get('missing.weight')\n", encoding="utf-8")
    order = []
    name = vf.convert(conv, None, None, 1, folder / "out.bin",
                      params_dict={"model.a.weight": [1], "model.b.weight": [2]}, order=order)
    assert name == "save_tiny_for_nntrainer" and order == ["model.b.weight", "model.a.weight"]
    assert (folder / "out.bin").read_bytes() == bytes([2, 1])


# ---------------------------------------------------------- runner + files
def test_the_runner_has_a_verify_mode_and_its_lines_are_parsed():
    """The runner has a verify mode and its lines are parsed."""
    cpp = tm.TRAIN_RUNNER.template
    for needle in ('tc.contains("verify")', "WORKBENCH_FC_LAYOUT", "lora_initial.bin",
                   '"/lora_epoch"', "WORKBENCH_TRAINABLE", "w->hasGradient()",
                   "normal(rng)"):
        assert needle in cpp, needle
    out = ("WORKBENCH_FC_LAYOUT " + json.dumps(FC) + "\n"
           + ttm._output([3.0]) + 'WORKBENCH_TRAINABLE ["layer0_attn_norm:gamma"]\n')
    parsed = tm.parse_train(out)
    assert parsed["fc_layout"] == FC and parsed["trainable"] == ["layer0_attn_norm:gamma"]
    lines = []
    log = tm.step_log(lines.append, None, 1)
    log("WORKBENCH_FC_LAYOUT " + json.dumps(FC))
    assert not lines


def _fixture(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps({"vocab_size": 32}), encoding="utf-8")
    (folder / "generation_config.json").write_text("{}", encoding="utf-8")
    (folder / "tokenizer.json").write_text("{}", encoding="utf-8")
    (folder / "nntr_config.json").write_text(json.dumps(
        {"model_file_name": "nntr_m_tiny_fp32.bin", "tokenizer_file": "C:/abs/tokenizer.json",
         "init_seq_len": 4, "max_seq_len": 8, "lora_clip_grad_by_norm": 1.0}), encoding="utf-8")
    (folder / "nntr_m_tiny_fp32.bin").write_bytes(b"\1" * 64)
    return folder


def _ints(path: Path) -> list:
    arr = array("i")
    arr.frombytes(path.read_bytes())
    return arr.tolist()


def test_the_run_files_ask_for_verify_mode_and_the_reload():
    """The run files ask for verify mode and the reload."""
    work = _tmp()
    fixture = _fixture(work / "fixture")
    assert vt.model_files(fixture, work / "model") == "nntr_m_tiny_fp32.bin"
    assert len((work / "model" / ".weights_key").read_text(encoding="utf-8")) == 64
    vt.train_files(work / "a", fixture, ["wq", "wv"], True, 2)
    nntr = json.loads((work / "a" / "nntr_config.json").read_text(encoding="utf-8"))
    assert nntr["tokenizer_file"] == "tokenizer.json" and nntr["lora_target"] == ["wq", "wv"]
    assert nntr["lora_rank"] == vt.RANK and nntr["init_seq_len"] == vt.SEQ_LEN
    assert "lora_clip_grad_by_norm" not in nntr and nntr["lora_train_norms"] is False
    train = json.loads((work / "a" / "train.json").read_text(encoding="utf-8"))
    assert train["verify"]["b_std"] == vt.B_STD and train["epochs"] == 2 and not train["resume"]
    assert train["adam_eps"] == vt.ADAM_EPS and train["vocab_size"] == 32
    assert _ints(work / "a" / "train.tokens") == vt.INPUT_IDS + vt.FULL_LABELS
    (work / "epoch1.bin").write_bytes(b"\2" * 8)
    vt.train_files(work / "b", fixture, ["wq"], False, 1, resume=work / "epoch1.bin")
    train = json.loads((work / "b" / "train.json").read_text(encoding="utf-8"))
    assert train["verify"]["b_std"] == 0.0 and train["resume"] == "resume.lora"
    assert (work / "b" / "resume.lora").read_bytes() == b"\2" * 8
    assert _ints(work / "b" / "train.tokens") == vt.INPUT_IDS + [vt.NEXT_ID]


# pylint: disable-next=too-few-public-methods
class _Host:
    """A Docker host stand-in that copies nothing."""
    volume = "nntr-wb-vol"

    def __init__(self):
        self.scripts = []

    def exec(self, script, *_args, **_kwargs):
        """Record the script."""
        self.scripts.append(script)
        return 0, ""


# pylint: disable-next=too-few-public-methods
class _Ex:
    """A Docker executor stand-in."""

    def __init__(self, root=None):
        self.root = root
        self.host = _Host()

    @staticmethod
    def live(path):
        """The container path of a host folder."""
        return "/wb/" + Path(path).name


def test_one_verify_run_parses_its_output_and_fetches_its_files():
    """One verify run parses its output and fetches its files."""
    out = "WORKBENCH_FC_LAYOUT " + json.dumps(FC) + "\n" + ttm._output([3.0])
    work = _tmp()
    ex = _Ex()

    def fake_stream(_args, _timeout, log):
        for line in out.splitlines():
            log(line)
        (work / "out").mkdir(exist_ok=True)
        (work / "out" / "lora_initial.bin").write_bytes(b"\0")
        return 0, out
    lines = []
    with _patched(dh, stream=fake_stream):
        res = vt.run_once(ex, "img:tag", "/work/models/m", work, "m-vtrain", work / "out", 60,
                          lines.append)
    assert not res["error"] and res["parsed"]["fc_layout"] == FC
    assert res["files"] == ["lora_initial.bin"]
    assert any("cp -f /work/train/m-vtrain/out/*" in s for s in ex.host.scripts)
    assert (work / "out" / "output.log").is_file()
    assert not any(line.startswith("WORKBENCH_FC_LAYOUT") for line in lines)


# ------------------------------------------------------------- whole check
STEPS_OK = [{"step": 1, "loss_nntrainer": 5.1, "loss_torch": 5.1, "loss_diff": 1e-7,
             "update_rel": 8e-6, "worst_tensor": "layer0_wq:loraA", "ok": True},
            {"step": 2, "loss_nntrainer": 3.9, "loss_torch": 3.9, "loss_diff": 1e-7,
             "update_rel": 7e-6, "worst_tensor": "layer0_wq:loraA", "ok": True}]
CONTROLS = [{"name": "learning rate 5% higher", "update_rel": 0.05, "caught": True}]


def _ref_result(**change):
    res = {"ok": True, "status": "passed", "steps": STEPS_OK, "controls": CONTROLS,
           "resume": {"loss_nntrainer": 3.9, "loss_torch": 3.9, "ok": True},
           "mapping": [{"layer": "layer0_wq", "hf": "q_proj"}], "tensors": 2,
           "lora_params": 384, "tolerances": {"loss_rtol": 1e-4, "update_rtol": 1e-3}}
    res.update(change)
    return res


# pylint: disable-next=too-many-arguments
def _check(path, ref_result=None, trainable=(), roundtrip=True, error_a="", fixture_ok=True):
    calls = {"python": [], "runs": []}

    def fake_python(_python, args, _cwd):
        calls["python"].append(args[0])
        if args[0] == "fixture":
            if not fixture_ok:
                return {"ok": False, "error": "the converter read no Linear weight by name"}
            _fixture(Path(args[args.index("--out") + 1]))
            return {"ok": True, "layers": 2}
        return ref_result or _ref_result()

    # pylint: disable-next=too-many-arguments
    def fake_run(_ex, _tag, _model_c, data_dir, name, out_dir, _timeout, _log):
        calls["runs"].append(name)
        out_dir.mkdir(parents=True, exist_ok=True)
        if name.endswith("-b"):
            first = out_dir.parent / "out_a" / "lora_epoch1.bin"
            (out_dir / "lora_initial.bin").write_bytes(
                first.read_bytes() if roundtrip else bytes(8))
            assert (data_dir / "resume.lora").read_bytes() == first.read_bytes()
            epochs = [{"epoch": 1, "train_loss": 3.9}]
        else:
            for name_ in ("lora_initial.bin", "lora_epoch1.bin", "lora_epoch2.bin"):
                (out_dir / name_).write_bytes(name_.encode("utf-8"))
            epochs = [{"epoch": 1, "train_loss": 5.1}, {"epoch": 2, "train_loss": 3.9}]
        parsed = {"layout": LAYOUT, "fc_layout": FC, "trainable": list(trainable),
                  "epochs": epochs, "steps": [], "done": {"epochs": len(epochs)}}
        return {"parsed": parsed, "files": sorted(p.name for p in out_dir.iterdir()),
                "error": error_a if not name.endswith("-b") else "", "exit_code": 0, "log": ""}
    lines = []
    with (
        _patched(dh, daemon_status=lambda: (True, "Docker 29")),
        _patched(verify, DockerExecutor=_Ex),
        _patched(rm, bundle=lambda review, ex, log, t, kind="run", source=None: (Path("d"), "abc"),
                 load_image=lambda review, deploy, digest, log: "nntr-workbench-run:m-train-abc",
                 stage_model=lambda ex, rd, slug, log: f"/work/models/{slug}"),
        _patched(vt, _python_step=fake_python, run_once=fake_run),
    ):
        review = vt.verify_training(path, log=lines.append)
    return review, calls, lines


def _ready_review(bank):
    path = ttm._trainable_review(bank)
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("verify_train", None)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_a_whole_check_passes_records_and_lets_training_start():
    """A whole check passes, records and lets training start."""
    bank = tc._bank_copy()
    path = _ready_review(bank)
    with tcc._env(WORKBENCH_CODE_BANK=str(bank.path)):
        try:
            tm.gates(cg.load_review(path))
            raise AssertionError("training must wait for the check")
        except cg.CodegenError as exc:
            assert "against PyTorch first" in str(exc)
        review, calls, lines = _check(path)
        rec = review["verify_train"]
        assert rec["status"] == "passed" and rec["ok"] and rec["roundtrip"], rec
        assert rec["runner_hash"] == tm.runner_hash(review) and rec["image"].endswith("-abc")
        assert rec["settings"]["targets"] == ["wq", "wv"] and rec["settings"]["loss"] == \
            "full_sequence"
        assert calls["python"] == ["fixture", "reference"]
        slug = review.get("slug") or Path(review["out_dir"]).name
        assert calls["runs"] == [f"{slug}-vtrain", f"{slug}-vtrain-b"]
        spec = json.loads((Path(review["out_dir"]) / "verify_train" / "spec.json")
                          .read_text(encoding="utf-8"))
        assert spec["losses"] == [5.1, 3.9] and spec["resume_loss"] == 3.9
        assert spec["fc_layout"] == FC and spec["labels"] == vt.FULL_LABELS
        assert any(line.startswith("Training verified against PyTorch") for line in lines)
        assert tm.gates(cg.load_review(path))["loss"] == "full_sequence"


def test_a_check_fails_on_trained_base_weights_a_bad_reload_or_a_mismatch():
    """A check fails on trained base weights, a bad reload or a mismatch."""
    bank = tc._bank_copy()
    path = _ready_review(bank)
    bad_step = dict(STEPS_OK[1], ok=False, update_rel=0.2)
    cases = [
        ({"trainable": ["layer0_attn_norm:gamma"]}, "mismatch", "besides loraA / loraB"),
        ({"roundtrip": False}, "mismatch", "did not read back unchanged"),
        ({"ref_result": _ref_result(status="mismatch", steps=[STEPS_OK[0], bad_step])},
         "mismatch", "step 2: loss 3.9 vs torch 3.9, layer0_wq:loraA off by 0.2"),
        ({"ref_result": _ref_result(status="inconclusive", controls=[
            dict(CONTROLS[0], caught=False)])}, "inconclusive", "learning rate 5% higher"),
        ({"ref_result": {"ok": False, "error": "RefError: no fully_connected layer"}}, "error",
         "the PyTorch reference: RefError"),
        ({"error_a": "std::bad_alloc"}, "crashed", "out of memory: std::bad_alloc"),
        ({"fixture_ok": False}, "fixture_failed", "read no Linear weight"),
    ]
    with tcc._env(WORKBENCH_CODE_BANK=str(bank.path)):
        for kwargs, status, why in cases:
            rec = _check(path, **kwargs)[0]["verify_train"]
            assert rec["status"] == status and why in rec["why"], (kwargs, rec)
            assert not rec["ok"]
            try:
                tm.gates(cg.load_review(path))
                raise AssertionError("a failed check must keep training closed")
            except cg.CodegenError:
                pass


def test_the_verifytrain_action_reports_the_result():
    """The verifytrain action reports the result."""
    bank = tc._bank_copy()
    path = str(_ready_review(bank))

    def fake_check(review_path, **_kwargs):
        review = cg.load_review(review_path)
        review["verify_train"] = {"status": "mismatch", "why": "step 1: loss 2 vs torch 3",
                                  "steps": [dict(STEPS_OK[0], ok=False)]}
        return review
    with tcc._env(WORKBENCH_CODE_BANK=str(bank.path)), \
            _patched(cr, docker_ready=lambda kind, step: None), \
            _patched(vt, verify_training=fake_check):
        code, events = tps._events(lambda: cr.main([path, "verifytrain"]))
    assert code == 0, events
    logs = [e.get("message", "") for e in events if e["event"] == "log"]
    assert any("Training check mismatch: step 1: loss 2 vs torch 3" in m for m in logs), logs

    def failing(_review_path, **_kwargs):
        raise tm.TrainError("Docker is not running")
    with tcc._env(WORKBENCH_CODE_BANK=str(bank.path)), \
            _patched(cr, docker_ready=lambda kind, step: None), \
            _patched(vt, verify_training=failing):
        code, events = tps._events(lambda: cr.main([path, "verifytrain"]))
    assert code == 1 and any(e["event"] == "error" for e in events)
