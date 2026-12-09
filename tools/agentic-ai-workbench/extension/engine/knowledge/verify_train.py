# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.

##
# @file verify_train.py
# @brief Verify training: LoRA steps of the generated model in nntrainer vs PyTorch.
# @author prachi-t17 <prachi.t@samsung.com>

"""
Verify training: LoRA training steps of the generated model in nntrainer, on
Verify's tiny fixture, against the same steps in PyTorch
(knowledge/verify_train_ref.py). It checks that the backward passes, the loss
and the optimizer behind the model's graph compute what PyTorch computes,
before a real fine-tune (knowledge/train_model.py) is allowed.

    fixture   verify_train_ref.py fixture: Verify's tiny Hugging Face model
              (same seed, so the model Verify checked), its .bin from the
              generated converter, its state, and its Linear layers in the
              order the converter writes them
    run A     the training runner -- the very image a real fine-tune uses --
              in verify mode: loraB random (it starts at zero), the adapter
              saved before training and after each of STEPS steps on one
              fixed window
    run B     load_weight_lora's adapter path: it loads run A's adapter
              after step 1 and trains one step. The adapter must read back
              byte for byte, and the loss must be torch's step-2 loss
    compare   verify_train_ref.py reference: every step's loss and every
              loraA / loraB after each step against torch in float64; three
              deliberately wrong references must fail, or the result is
              "inconclusive"
    record    review.json "verify_train"; train_model.gates needs it passed
              for the current generated files and the current runner
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, List, Optional

from . import docker_host
from . import run_model as rm
from . import train_model as tm
from . import verify
from .codegen import load_review

Log = Callable[[str], None]

REF_SCRIPT = Path(__file__).with_name("verify_train_ref.py")
STEPS = 2
SEQ_LEN = 8                         # the fixture's max_seq_len
LR = 1.0
#: A large epsilon: Adam's step then follows the gradient's size (not only its
#: sign), so a wrong gradient shows as a wrong update.
ADAM_EPS = 1.0
RANK, ALPHA = 4, 8
B_STD = 0.05
INPUT_IDS = [1, 4, 2, 3, 5, 6, 7, 8]  # no id 0: the tied lm_head projects every row
NEXT_ID = 9
#: Next-token labels; position 0 carries no loss (as a prompt token would not).
FULL_LABELS = [-1, 2, 3, 5, 6, 7, 8, NEXT_ID]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _last_json(text: str) -> Optional[dict]:
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                continue
    return None


def _python_step(python: Optional[str], args: List[str], cwd: Path) -> dict:
    """verify_train_ref.py with these arguments; its JSON summary."""
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONIOENCODING="utf-8")
    code, out = verify.run_command([python or sys.executable, "-E", str(REF_SCRIPT), *args], cwd,
                                   env, 900)
    summary = _last_json(out)
    if not summary:
        return {"ok": False, "error": out[-3000:] or f"verify_train_ref.py exit {code}"}
    return summary


def model_files(fixture: Path, dest: Path) -> str:
    """The runner's model folder from the fixture: configs, tokenizer, weights
    (+ .weights_key, so the weights are copied into Docker only when they change)."""
    dest.mkdir(parents=True, exist_ok=True)
    nntr = json.loads((fixture / "nntr_config.json").read_text(encoding="utf-8"))
    for name in ("config.json", "generation_config.json", "tokenizer.json"):
        shutil.copyfile(fixture / name, dest / name)
    bin_name = nntr["model_file_name"]
    shutil.copyfile(fixture / bin_name, dest / bin_name)
    digest = hashlib.sha256((fixture / bin_name).read_bytes()).hexdigest()
    (dest / ".weights_key").write_text(digest, encoding="utf-8")
    return bin_name


# pylint: disable-next=too-many-arguments
def train_files(data_dir: Path, fixture: Path, targets: List[str], full_seq: bool, epochs: int,
                resume: Optional[Path] = None) -> None:
    """nntr_config.json, train.json (verify mode) and train.tokens for one run."""
    data_dir.mkdir(parents=True, exist_ok=True)
    nntr = json.loads((fixture / "nntr_config.json").read_text(encoding="utf-8"))
    nntr.update({
        "tokenizer_file": "tokenizer.json",
        "lora_rank": RANK, "lora_alpha": ALPHA, "lora_target": list(targets),
        "lora_train_norms": False, "batch_size": 1, "init_seq_len": SEQ_LEN,
        "max_seq_len": max(int(nntr.get("max_seq_len") or 0), SEQ_LEN),
    })
    nntr.pop("lora_clip_grad_by_norm", None)
    (data_dir / "nntr_config.json").write_text(json.dumps(nntr, indent=2), encoding="utf-8")
    config = json.loads((fixture / "config.json").read_text(encoding="utf-8"))
    label = FULL_LABELS if full_seq else NEXT_ID
    tm.write_windows(data_dir / "train.tokens", [INPUT_IDS], [label])
    train = {
        "lr": LR, "epochs": epochs, "full_seq_loss": full_seq, "adam_eps": ADAM_EPS,
        "lr_decay_steps": 0, "seed": 42, "seq_len": SEQ_LEN,
        "vocab_size": int(tm.text_config(config)["vocab_size"]),
        "train": {"file": "train.tokens", "count": 1}, "valid": None,
        "resume": "resume.lora" if resume else "",
        "verify": {"b_std": 0.0 if resume else B_STD, "seed": 7},
    }
    if resume:
        shutil.copyfile(resume, data_dir / "resume.lora")
    (data_dir / "train.json").write_text(json.dumps(train, indent=2), encoding="utf-8")


# pylint: disable-next=too-many-arguments
def run_once(ex, tag: str, model_c: str, data_dir: Path, name: str, out_dir: Path,
             timeout: int, log: Log) -> dict:
    """One verify-mode run of the training runner: its parsed output and files."""
    train_c = tm.stage_train(ex, data_dir, name)
    code, out = docker_host.stream(
        tm.train_args(ex, tag, model_c, train_c, tm.container_name(name), None, None), timeout,
        tm.step_log(log, None, 1))
    parsed = tm.parse_train(out)
    files = tm.fetch_outputs(ex, train_c, out_dir)
    (out_dir / "output.log").write_text(out, encoding="utf-8")
    error = (parsed.get("done") or {}).get("error") or ""
    if not parsed.get("done"):
        error = f"the runner printed no result (exit {code}):\n" + "\n".join(
            out.splitlines()[-15:])
    return {"parsed": parsed, "files": files, "error": error, "exit_code": code,
            "log": out[-6000:]}


def _losses(parsed: dict) -> List[Optional[float]]:
    """Every epoch's training loss (one step per epoch here; 9 digits, unlike
    the progress line's 6)."""
    return [e.get("train_loss") for e in parsed.get("epochs") or []]


def crash_result(run: dict) -> dict:
    """The verify_train result of a run that stopped early: an illegal
    instruction (the CPU, not the code), out of memory, or a crash."""
    text = run["log"] + "\n" + run["error"]
    if verify.illegal_instruction(text, run["exit_code"]):
        return {"status": "error", "why": verify.ILLEGAL_INSTRUCTION_WHY, "log": run["log"]}
    oom = verify.out_of_memory(text, run["exit_code"])
    return {"status": "crashed", "why": ("out of memory: " if oom else "") + run["error"][:2000],
            "log": run["log"]}


# pylint: disable-next=too-many-arguments,too-many-locals,too-many-return-statements
# pylint: disable-next=too-many-statements
def verify_training(review_path: os.PathLike, nntrainer_root: Optional[os.PathLike] = None,
                    python: Optional[str] = None, log: Log = print,
                    timeout: int = 1800) -> dict:
    """Check LoRA training steps of the generated model against PyTorch on the
    tiny fixture; stores review["verify_train"]."""
    review_path = Path(review_path)
    review = load_review(review_path)
    ready = tm.gates(review, training_check=False)
    targets = list(ready.get("lora_targets") or [])
    full_seq = ready.get("loss") == "full_sequence"
    passed, detail = docker_host.daemon_status()
    if not passed:
        raise tm.TrainError(detail)
    root = verify.resolve_root(nntrainer_root)
    out_dir = Path(review["out_dir"])
    slug = review.get("slug") or out_dir.name
    work = out_dir / "verify_train"
    res = {
        "at": _now(), "ok": False,
        "files_hash": verify.current_verify_hash(review), "runner_hash": tm.runner_hash(review),
        "settings": {"steps": STEPS, "seq_len": SEQ_LEN, "lr": LR, "adam_eps": ADAM_EPS,
                     "rank": RANK, "alpha": ALPHA, "b_std": B_STD, "targets": targets,
                     "loss": "full_sequence" if full_seq else "last_token"},
    }

    def save(update: dict) -> dict:
        fresh = load_review(review_path)
        fresh["verify_train"] = dict(res, **update)
        review_path.write_text(json.dumps(fresh, indent=2, default=str), encoding="utf-8")
        if update.get("status") != "passed":
            log("Training not verified: " + str(update.get("why") or update.get("status")))
        return fresh

    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    fixture = work / "fixture" / f"{slug}_tiny"
    log("Verify training: making the tiny fixture (the model Verify checked) with Hugging Face ...")
    summary = _python_step(python, [
        "fixture", "--config", str(out_dir / "res" / "config.json"),
        "--converter", str(out_dir / "weight_converter.py"),
        "--nntr-config", str(out_dir / "res" / "nntr_config.json"), "--out", str(fixture)], work)
    if not summary.get("ok"):
        return save({"status": "fixture_failed", "why": summary.get("error", "")[-2000:]})

    model_files(fixture, work / "model")
    train_files(work / "data_a", fixture, targets, full_seq, STEPS)
    ex = verify.DockerExecutor(root)
    deploy, digest = rm.bundle(review, ex, log, timeout, kind="train",
                               source=tm.train_runner_source)
    tag = rm.load_image(review, deploy, digest, log)
    res["image"] = tag
    model_c = rm.stage_model(ex, work / "model", f"{slug}-vtrain", log)

    log(f"Run A: {STEPS} LoRA step(s) in nntrainer (rank {RANK}, alpha {ALPHA}, lr {LR},"
        f" {SEQ_LEN} tokens, {'every position' if full_seq else 'last token'}) ...")
    run_a = run_once(ex, tag, model_c, work / "data_a", f"{slug}-vtrain", work / "out_a",
                     timeout, log)
    parsed_a = run_a["parsed"]
    if run_a["error"]:
        return save(crash_result(run_a))
    missing = [n for n in ["lora_initial.bin"] + [f"lora_epoch{i + 1}.bin" for i in range(STEPS)]
               if n not in run_a["files"]]
    if missing or not parsed_a.get("fc_layout") or not parsed_a.get("layout"):
        return save({"status": "error", "log": run_a["log"],
                     "why": ("the run saved no " + ", ".join(missing)) if missing else
                     "the runner printed no layout (an old runner without verify mode?)"})
    others = parsed_a.get("trainable") or []

    log("Run B: loading the adapter after step 1 and training one more step ...")
    train_files(work / "data_b", fixture, targets, full_seq, 1,
                resume=work / "out_a" / "lora_epoch1.bin")
    run_b = run_once(ex, tag, model_c, work / "data_b", f"{slug}-vtrain-b", work / "out_b",
                     timeout, log)
    if run_b["error"]:
        return save({"status": "crashed", "why": "run B: " + run_b["error"][:2000],
                     "log": run_b["log"]})
    roundtrip = (work / "out_b" / "lora_initial.bin").is_file() and \
        (work / "out_b" / "lora_initial.bin").read_bytes() == \
        (work / "out_a" / "lora_epoch1.bin").read_bytes()
    resume_losses = _losses(run_b["parsed"])

    spec = {
        "fc_layout": parsed_a["fc_layout"], "lora_layout": parsed_a["layout"],
        "rank": RANK, "alpha": ALPHA, "lr": LR, "adam_eps": ADAM_EPS, "steps": STEPS,
        "full_seq": full_seq, "input_ids": INPUT_IDS,
        "labels": FULL_LABELS if full_seq else NEXT_ID,
        "losses": _losses(parsed_a),
        "resume_loss": resume_losses[0] if resume_losses else None,
        "adapters": {"start": str(work / "out_a" / "lora_initial.bin"),
                     "steps": [str(work / "out_a" / f"lora_epoch{i + 1}.bin")
                               for i in range(STEPS)]},
    }
    (work / "spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    log("Running the same steps in PyTorch (float64) and comparing ...")
    ref = _python_step(python, ["reference", "--fixture", str(fixture),
                                "--spec", str(work / "spec.json")], work)
    if not ref.get("ok"):
        return save({"status": "error", "why": "the PyTorch reference: "
                     + str(ref.get("error", ""))[-2000:]})
    result = {k: ref.get(k) for k in ("steps", "resume", "controls", "mapping", "tensors",
                                      "lora_params", "tolerances")}
    result.update(roundtrip=roundtrip, other_trainable=others[:20],
                  fixture_layers=summary.get("layers"))
    status = ref.get("status")
    why = ""
    if others:
        status, why = "mismatch", (
            f"{len(others)} weight(s) besides loraA / loraB get a gradient ({', '.join(others[:4])}"
            "): their updates would be lost, the adapter keeps only loraA / loraB")
    elif not roundtrip:
        status, why = "mismatch", ("the adapter did not read back unchanged: load_weight_lora reads"
                                   " it in another order than save_weight_lora writes it")
    elif status == "mismatch":
        bad = next(s for s in ref["steps"] + [ref.get("resume") or {"ok": True}]
                   if not s.get("ok"))
        why = (f"step {bad.get('step', 'after reload')}: loss {bad.get('loss_nntrainer')} vs torch"
               f" {bad.get('loss_torch')}" + (f", {bad['worst_tensor']} off by"
                                              f" {bad['update_rel']:.3g} of its update"
                                              if bad.get("worst_tensor") else ""))
    elif status == "inconclusive":
        why = "the check could not tell a wrong reference apart: " + ", ".join(
            c["name"] for c in ref["controls"] if not c["caught"])
    if status == "passed":
        worst = max(s["update_rel"] for s in ref["steps"])
        got = ", ".join(f"{s['loss_nntrainer']:.6f}" for s in ref["steps"])
        want = ", ".join(f"{s['loss_torch']:.6f}" for s in ref["steps"])
        log(f"Training verified against PyTorch: {STEPS} step(s), losses {got} (torch {want}),"
            f" every loraA / loraB within {worst:.2g} of its update ({ref.get('tensors')}"
            " tensors); the adapter reloads exactly.")
    return save(dict(result, status=status, ok=status == "passed", why=why))
