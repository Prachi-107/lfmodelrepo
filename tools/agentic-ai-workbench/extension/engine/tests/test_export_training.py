# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.

##
# @file test_export_training.py
# @brief Tests of the training export and of the training code in the C++ Code tab.
# @author prachi-t17 <prachi.t@samsung.com>

# Tests call private helpers and import the engine from the folder that run_all.py
# puts on sys.path at run time, which pylint cannot follow when it checks this file
# on its own.
# pylint: disable=protected-access,import-error,wrong-import-position

"""
The training code leaves the workbench in two ways: the C++ Code tab shows
the training program next to the model's files and its backward passes, and
Export training code (knowledge/export_training.py) writes everything to build
and train without the workbench into generated/<slug>/training_export. These
tests cover:

  * prepare_data.py (knowledge/train_data.py) running on its own, with the
    export's train_defaults.json;
  * what an export holds (the C++, meson.build, the tools, model/, data/,
    README.md, export.json) and its record in the review;
  * a new export keeping the weights and adapters put in the folder, and
    stopping on a file edited since, or one it did not write;
  * the gate (Training readiness, as Fine-tune);
  * publish() sending the training program, and picking the model's own
    header and source over a backward pass under layers/;
  * the review action, the extension and the webview.

The tokenizer and the Hugging Face model folder are stand-ins; the real build
and run of an export is in docs/SETUP.md (LFM2).
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.dirname(_HERE), _HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import test_checklist as tc  # noqa: E402  (a bank)
import test_codegen as tg  # noqa: E402  (temp folders)
import test_compile_and_chat as tcc  # noqa: E402  (environment)
import test_pipeline_steps as tps  # noqa: E402  (events, patching)
import test_train_model as ttm  # noqa: E402  (a trainable review, a tokenizer)
from agents import causallm_codegen as ccg  # noqa: E402
from agents import codegen_review as cr  # noqa: E402
from knowledge import codegen as cg  # noqa: E402
from knowledge import export_training as et  # noqa: E402
from knowledge import run_model as rm  # noqa: E402
from knowledge import train_data  # noqa: E402
from knowledge import train_model as tm  # noqa: E402

_patched = tps._patched
EXTENSION = Path(_HERE).parent.parent


def _tmp() -> Path:
    return Path(tempfile.mkdtemp(dir=tg._TMP))


def _tool(defaults: dict):
    """prepare_data.py and train_defaults.json in a folder of their own, loaded
    as a module that is not part of the engine."""
    folder = _tmp()
    script = folder / "prepare_data.py"
    script.write_bytes(Path(train_data.__file__).read_bytes())
    (folder / train_data.DEFAULTS_FILE).write_text(json.dumps(defaults), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("exported_prepare_data", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.load_tokenizer = lambda model_dir: ttm._Tok()
    return folder, script, module


def _model_dir() -> Path:
    model = _tmp()
    (model / "config.json").write_text(json.dumps({"vocab_size": 100}), encoding="utf-8")
    (model / "nntr_config.json").write_text(
        json.dumps({"model_file_name": "nntr_m_fp32.bin", "max_seq_len": 32}), encoding="utf-8")
    return model


def test_the_data_tool_runs_on_its_own_with_the_exports_defaults():
    """prepare_data.py needs nothing from the workbench; train_defaults.json
    gives the model's loss, targets and settings; bad options stop it."""
    defaults = dict(train_data.DEFAULTS, loss="full_sequence", lora_targets=["wq", "wv"],
                    targets=["wq"], epochs=3, lr=0.0003)
    folder, script, module = _tool(defaults)
    out = subprocess.run([sys.executable, "-I", "-B", str(script), "--help"], cwd=str(folder),
                         capture_output=True, text=True, timeout=60, check=False)
    assert out.returncode == 0, out.stderr
    assert "wq, wv" in out.stdout and "--resume" in out.stdout
    model, data = _model_dir(), _tmp() / "data"
    lines = []
    assert module.main(["--model-dir", str(model), "--out", str(data), "--seq-len", "16"],
                       log=lines.append) == 0, lines
    train = json.loads((data / "train.json").read_text(encoding="utf-8"))
    assert train["full_seq_loss"] is True and train["epochs"] == 3 and train["lr"] == 0.0003
    nntr = json.loads((data / "nntr_config.json").read_text(encoding="utf-8"))
    assert nntr["lora_target"] == ["wq"] and nntr["model_file_name"] == "nntr_m_fp32.bin"
    assert nntr["init_seq_len"] == 16 and (data / "train.tokens").is_file()
    for argv, why in ((["--targets", "wk"], "not in this model's graph code"),
                      (["--rank", "0"], "rank must be at least 1"),
                      (["--resume", str(model / "none.bin")], "no adapter to resume")):
        lines = []
        assert module.main(["--model-dir", str(model), "--out", str(_tmp())] + argv,
                           log=lines.append) == 1
        assert why in lines[-1], (why, lines)
    lines = []
    assert module.main(["--model-dir", str(_tmp()), "--out", str(_tmp())], log=lines.append) == 1
    assert "has no nntr_config.json" in lines[-1]


def _hf_folder(review_path: Path) -> Path:
    """A stand-in for the Hugging Face model on this computer."""
    out = review_path.parent
    hf_dir = _tmp()
    (hf_dir / "config.json").write_bytes((out / "res" / "config.json").read_bytes())
    (hf_dir / "tokenizer.json").write_text('{"model": {}}', encoding="utf-8")
    (hf_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    return hf_dir


def _fine_tuned(review_path: Path) -> None:
    """The prepared data and the record of a fine-tune, as Fine-tune leaves them."""
    data = review_path.parent / "train" / "data"
    data.mkdir(parents=True, exist_ok=True)
    (data / "train.json").write_text(json.dumps({"seq_len": 16}), encoding="utf-8")
    (data / "train.tokens").write_bytes(b"\0" * 64)
    (data / "nntr_config.json").write_text("{}", encoding="utf-8")
    (data / "data.json").write_text(json.dumps({"source": "notes.txt", "seq_len": 16,
                                                "train": {"count": 2}}), encoding="utf-8")
    review = json.loads(review_path.read_text(encoding="utf-8"))
    review["train"] = {"ok": True, "id": "20261208-101010",
                       "config": {"epochs": 4, "lr": 0.0002, "rank": 16, "alpha": 32,
                                  "seq_len": 16, "batch_size": 1, "seed": 7,
                                  "targets": ["wv", "gone"]}}
    review_path.write_text(json.dumps(review), encoding="utf-8")


def _export(review_path: Path, hf_dir: Path):
    lines = []
    with _patched(rm, find_model_dir=lambda review, hint=None: hf_dir):
        review = et.export(review_path, log=lines.append)
    return review, lines


def test_an_export_holds_everything_to_build_and_train_without_the_workbench():
    """The C++ (no registration), the training program the workbench builds,
    meson.build, the tools and their defaults, model/, data/, README.md and
    export.json; the review records it."""
    bank = tc._bank_copy()
    path = ttm._trainable_review(bank)
    _fine_tuned(path)
    hf_dir = _hf_folder(path)
    with tcc._env(WORKBENCH_CODE_BANK=str(bank.path)):
        review, lines = _export(path, hf_dir)
    dest = path.parent / et.EXPORT_DIR
    got = sorted(str(p.relative_to(dest)).replace(os.sep, "/") for p in dest.rglob("*")
                 if p.is_file())
    assert got == sorted([
        "README.md", "export.json", "meson.build", "olmo2_workbench_causallm.cpp",
        "olmo2_workbench_causallm.h", "train_olmo2.cpp", "weight_converter.py",
        "prepare_data.py", "train_defaults.json", "model/config.json",
        "model/generation_config.json", "model/nntr_config.json", "model/tokenizer.json",
        "model/tokenizer_config.json", "data/train.json", "data/train.tokens",
        "data/nntr_config.json", "data/data.json"]), got
    assert (dest / "train_olmo2.cpp").read_text(encoding="utf-8") == tm.train_runner_source(review)
    assert (dest / "prepare_data.py").read_bytes() == Path(train_data.__file__).read_bytes()
    meson = (dest / "meson.build").read_text(encoding="utf-8")
    assert "executable('train_olmo2'," in meson and "subdir('train_olmo2')" in meson
    assert "'olmo2_workbench_causallm.cpp'," in meson and "'train_olmo2.cpp'," in meson
    assert "include_directories('.')" in meson and "causallm_dep]" in meson.replace("\n", "")
    assert "register_" not in meson
    defaults = json.loads((dest / "train_defaults.json").read_text(encoding="utf-8"))
    assert defaults["loss"] == "full_sequence" and defaults["lora_targets"] == ["wq", "wv"]
    assert defaults["targets"] == ["wv"] and defaults["rank"] == 16 and defaults["epochs"] == 4
    nntr = json.loads((dest / "model" / "nntr_config.json").read_text(encoding="utf-8"))
    assert nntr["model_file_name"] == "nntr_olmo2_fp32.bin"
    manifest = json.loads((dest / "export.json").read_text(encoding="utf-8"))
    assert set(manifest["files"]) == set(got) - {"export.json"} and manifest["tokenizer"] is True
    assert manifest["checks"]["verify"]["passed"] and manifest["checks"]["verify_train"]["passed"]
    readme = (dest / "README.md").read_text(encoding="utf-8")
    for words in ("subdir('train_olmo2')", "--output_name model/nntr_olmo2_fp32.bin",
                  "train_olmo2 model data out", "the last fine-tune in the workbench",
                  "**Verify training against PyTorch:** passed", "notes.txt: 2 window(s)"):
        assert words in readme, words
    rec = review["training_export"]
    assert rec["files"] == 17 and rec["verified"] and rec["training_checked"] and rec["data"]
    assert Path(rec["readme"]).is_file() and et.export_current(review)
    assert lines and "Exported the training code" in lines[-1]


def test_a_new_export_keeps_what_it_did_not_write_and_stops_on_edits():
    """Weights and adapters put in the folder stay; files the export dropped go;
    an edited exported file, or a file it did not write, stops it."""
    bank = tc._bank_copy()
    path = ttm._trainable_review(bank)
    _fine_tuned(path)
    hf_dir = _hf_folder(path)
    dest = path.parent / et.EXPORT_DIR
    with tcc._env(WORKBENCH_CODE_BANK=str(bank.path)):
        _export(path, hf_dir)
        (dest / "model" / "nntr_olmo2_fp32.bin").write_bytes(b"weights")
        (dest / "out").mkdir()
        (dest / "out" / "lora_adapter.bin").write_bytes(b"adapter")
        for name in os.listdir(path.parent / "train" / "data"):
            os.remove(path.parent / "train" / "data" / name)
        _review, lines = _export(path, hf_dir)
        assert "removed 4 file(s)" in lines[-1], lines
        assert not any((dest / "data").iterdir())
        assert (dest / "model" / "nntr_olmo2_fp32.bin").read_bytes() == b"weights"
        assert (dest / "out" / "lora_adapter.bin").read_bytes() == b"adapter"
        program = dest / "train_olmo2.cpp"
        kept = program.read_bytes()
        program.write_bytes(kept + b"// my change\n")
        _refused(lambda: _export(path, hf_dir), "changed since the last export: train_olmo2.cpp")
        program.write_bytes(kept)
        (dest / "data").mkdir(exist_ok=True)
        (dest / "data" / "train.json").write_text("{}", encoding="utf-8")   # the user's own
        _fine_tuned(path)
        _refused(lambda: _export(path, hf_dir), "overwrite files it did not write:"
                 " data/train.json")
        other = path.parent / "other"
        other.mkdir()
        (other / "notes.txt").write_text("mine", encoding="utf-8")
        with _patched(et, export_dir=lambda review: other):
            _refused(lambda: _export(path, hf_dir), "is not a training export")


def _refused(call, text: str) -> None:
    try:
        call()
    except et.ExportError as exc:
        assert text in str(exc), (text, str(exc))
        return
    raise AssertionError(f"expected ExportError: {text}")


def test_the_export_waits_for_training_readiness():
    """As Fine-tune: Training readiness must say ready for the current files;
    Verify and Verify training are recorded, not required."""
    bank = tc._bank_copy()
    path = ttm._trainable_review(bank)
    hf_dir = _hf_folder(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    with tcc._env(WORKBENCH_CODE_BANK=str(bank.path)):
        for readiness, why in (({}, "Not exported: check its training readiness first"),
                               (dict(ttm.READY, status="blocked", files_hash=data["files_hash"],
                                     summary="geglu has no backward"), "geglu has no backward")):
            path.write_text(json.dumps(dict(data, training_readiness=readiness)),
                            encoding="utf-8")
            _refused(lambda: _export(path, hf_dir), why)
        path.write_text(json.dumps(dict(data, verify={}, verify_train={})), encoding="utf-8")
        review, _lines = _export(path, hf_dir)
    rec = review["training_export"]
    assert not rec["verified"] and not rec["training_checked"]
    readme = (path.parent / et.EXPORT_DIR / "README.md").read_text(encoding="utf-8")
    assert "not passed on these files: the output is not checked" in readme


def test_the_cpp_code_tab_gets_the_training_program_and_the_models_own_files():
    """publish() sends the training program once readiness ran, names it in the
    review event, and points the pipeline at the model's header and source,
    not at a backward pass under layers/."""
    bank = tc._bank_copy()
    path = ttm._trainable_review(bank)
    review = cg.load_review(path)
    layers = path.parent / "layers"
    layers.mkdir()
    for name in ("my_train_layer.h", "my_train_layer.cpp"):
        (layers / name).write_text(f"// {name}\n", encoding="utf-8")
    review["files"] = dict({f"layers/{n}": str(layers / n)
                            for n in ("my_train_layer.cpp", "my_train_layer.h")},
                           **review["files"])
    state = {}
    with tcc._env(WORKBENCH_CODE_BANK=str(bank.path)):
        _code, events = tps._events(lambda: ccg.publish(review, state))
        _code, without = tps._events(lambda: ccg.publish(dict(review, training_readiness={})))
    sent = [e["filename"] for e in events if e["event"] == "code"]
    assert sent[-1] == "train_olmo2.cpp" and "layers/my_train_layer.h" in sent
    shown = next(e["data"] for e in events if e["event"] == "codegen")
    assert shown["training_program"] == "train_olmo2.cpp"
    assert shown["training_export_current"] is False and "training_program" not in review
    assert state["causallm_header_path"].endswith("olmo2_workbench_causallm.h")
    assert state["causallm_source_path"].endswith("olmo2_workbench_causallm.cpp")
    assert "train_olmo2.cpp" not in [e.get("filename") for e in without]


def test_the_review_action_the_extension_and_the_webview_offer_the_export():
    """exporttraining reports what it wrote or why not; the extension allows it
    and shows a folder; the Review tab and the C++ Code tab wire it."""
    bank = tc._bank_copy()
    path = ttm._trainable_review(bank)
    hf_dir = _hf_folder(path)
    with tcc._env(WORKBENCH_CODE_BANK=str(bank.path)), \
            _patched(rm, find_model_dir=lambda review, hint=None: hf_dir):
        code, events = tps._events(lambda: cr.main([str(path), "exporttraining"]))
        assert code == 0 and any("Exported the training code" in e.get("message", "")
                                 for e in events if e["event"] == "log"), events
        data = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps(dict(data, training_readiness={})), encoding="utf-8")
        code, events = tps._events(lambda: cr.main([str(path), "exporttraining"]))
        assert code == 1 and any("Not exported" in e.get("message", "")
                                 for e in events if e["event"] == "error"), events
    ext = (EXTENSION / "extension.js").read_text(encoding="utf-8")
    assert '"maketrainable", "exporttraining"];' in ext
    assert 'executeCommand("revealFileInOS", vscode.Uri.file(target))' in ext
    html = (EXTENSION / "webview" / "main.html").read_text(encoding="utf-8")
    for words in ("function exportTrainingHtml(review, t)", "+ exportTrainingHtml(review, t)",
                  'each("data-exporttraining", () => codegenAction("exporttraining", ""))',
                  '"exporttraining"].includes(action)',
                  "if (review.training_program) names.add(review.training_program);",
                  "function isTrainingProgram(n)"):
        assert words in html, words
