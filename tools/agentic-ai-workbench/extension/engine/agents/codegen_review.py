# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.

##
# @file codegen_review.py
# @brief Review actions for generated CausalLM code (the Review tab's buttons).
# @author prachi-t17 <prachi.t@samsung.com>

"""
Review actions for generated CausalLM code, run by the extension for each
button in the Review tab:

  python -m agents.codegen_review <review.json> <action> ...

  show
  approve    <part> [--actor A] [--comment C]
  reject     <part> [--actor A] [--comment C]
  regenerate <part> --comment C
  recheck          # after editing the files
  compile          # once nothing waits for review
  fixcompile       # send the compiler errors to Claude
  verify [--device D]  # build + run vs a tiny Hugging Face fixture; --device gpu-cuda:
                   # the same check on that device's build (kept apart from the CPU's)
  fixverify        # send a failed verification to Claude
  run [--prompt P] [--tokens N] [--repeat R] [--cpus C] [--memory M] [--adapter A]
      [--device D]
                   # build in Docker, load on this PC, run with the real weights, profile;
                   # --adapter: with a trained LoRA adapter (kept next to the base answer);
                   # --device: cpu (default) or gpu-cuda (knowledge/device_target.py)
  fetchweights     # download the model's weights for `run`
  trainready       # can the model be fine-tuned with LoRA on this checkout?
                   # (also checked after `verify` passes)
  verifytrain      # LoRA training steps on the tiny fixture vs the same steps in
                   # PyTorch (Docker); `train` needs it passed
  train [--data F] [--epochs E] [--lr LR] [--rank R] [--alpha A] [--targets wq,wv]
        [--seq-len S] [--batch B] [--steps N] [--resume ADAPTER] [--cpus C] [--memory M]
        [--per-layer]
                   # LoRA fine-tuning with the real weights in Docker (once verified,
                   # training-ready and `verifytrain` passed); the adapter goes to
                   # generated/<slug>/train/runs/; --per-layer: time every layer's
                   # forward / backward (profiling build)
  writebackward <type>   # the Claude CLI writes the backward pass of a layer Training
                   # readiness lists without one (<type>_train_layer.{h,cpp}), checked
                   # by finite differences in Docker; it then waits for approval
  approvebackward <type> [--actor A]
  rejectbackward <type> [--actor A] [--comment C]
  maketrainable [apply|discard|undo] [--actor A] [--comment C]
                   # a whole-model copy (LFM2, Gemma4): the Claude CLI edits its graph
                   # code for LoRA training (what Training readiness lists), checked by
                   # readiness and a compile in Docker; the proposal waits until a
                   # person applies it (undo puts the files back)
  exporttraining   # the training code (model C++, backward passes, training program,
                   # meson.build, weight converter, data tool, configs) to
                   # generated/<slug>/training_export, to build and train without the
                   # workbench (once Training readiness says ready)

Each prints JSON events (the updated review, logs, errors) like the pipeline.
Approving moves a generated part to `approved` in the code bank and saves its
learned checklist box; it is reused for other models only once verified
(`verify` passing marks the approved entries verified in the bank).
"""
import argparse
import getpass
import math
import os
import sys

from knowledge import backward_writer as bw
from knowledge import codegen as cg
from knowledge import device_target as dt
from knowledge import export_training as et
from knowledge import make_trainable as mt
from knowledge import preflight
from knowledge import run_model as rm
from knowledge import train_model as tm
from knowledge import verify
from knowledge import verify_train as vt
from knowledge.code_bank import CodeBank, CodeBankError

from .build_setup import emit_preflight
from .causallm_codegen import make_llm, publish
from .events import bus


# pylint: disable-next=too-many-branches,too-many-statements
def main(argv=None) -> int:
    """Command line of the Review tab's actions on a generated model's review.json."""
    parser = argparse.ArgumentParser(prog="python -m agents.codegen_review")
    parser.add_argument("review")
    parser.add_argument(
        "action",
        choices=[
            "show",
            "approve",
            "reject",
            "regenerate",
            "recheck",
            "compile",
            "fixcompile",
            "verify",
            "fixverify",
            "run",
            "fetchweights",
            "trainready",
            "verifytrain",
            "train",
            "writebackward",
            "approvebackward",
            "rejectbackward",
            "maketrainable",
            "exporttraining",
        ],
    )
    parser.add_argument("part", nargs="?", default="")
    parser.add_argument("--comment", default="")
    parser.add_argument("--actor", default="")
    parser.add_argument("--prompt", default="")
    parser.add_argument(
        "--tokens", type=int, default=int(os.environ.get("WORKBENCH_RUN_TOKENS") or 64)
    )
    parser.add_argument(
        "--repeat", type=int, default=int(os.environ.get("WORKBENCH_RUN_REPEATS") or 3)
    )
    parser.add_argument("--cpus", default=os.environ.get("WORKBENCH_RUN_CPUS") or "")
    parser.add_argument("--memory", default=os.environ.get("WORKBENCH_RUN_MEMORY") or "")
    parser.add_argument("--target", default="pc")
    parser.add_argument("--device", default=os.environ.get("WORKBENCH_DEVICE") or "cpu",
                        help="verify / run: the compute device (cpu, gpu-cuda, gpu-opencl)")
    parser.add_argument(
        "--per-layer",
        action="store_true",
        help="run: then one more run for the time of every layer (builds a profiling copy of "
        "nntrainer the first time); train: train against that copy, for every layer's forward "
        "and backward time",
    )
    parser.add_argument("--adapter", default="", help="run: with this trained LoRA adapter"
                        " (train/runs/<id>/lora_adapter.bin)")
    _train_arguments(parser)
    args = parser.parse_args(argv)

    actor = args.actor or _user()
    try:
        bank = CodeBank()
        if args.action == "show":
            review = cg.load_review(args.review)
        elif args.action in ("approve", "reject"):
            if not args.part:
                raise cg.CodegenError(f"{args.action} needs a part id")
            review = cg.set_part_status(
                args.review, args.part, args.action, actor, bank, reason=args.comment
            )
            bus.log(f"{args.part}: {args.action}d by {actor}")
        elif args.action == "recheck":
            review = cg.recheck(args.review, bank)
            validation = review["validation"]
            bus.log(
                (
                    "Re-check: every check passed"
                    if validation["ok"]
                    else f"Re-check: {len(validation['errors'])} problem(s)"
                ),
                "info" if validation["ok"] else "warn",
            )
            for error in validation["errors"]:
                bus.log(f"  {error}", "warn")
        elif args.action == "compile":
            bus.log(
                "Compile check: compiling the generated sources against the nntrainer headers..."
            )
            review = cg.compile_generated(args.review, log=bus.log)
            report_compile(review.get("compile") or {})
        elif args.action == "fixcompile":
            review = cg.fix_compile_errors(
                args.review,
                bank,
                make_llm(),
                max_attempts=int(os.environ.get("WORKBENCH_CODEGEN_ATTEMPTS") or 3),
                log=bus.log,
            )
        elif args.action == "verify":
            device = dt.normalize(args.device)
            if device != "cpu":
                docker_ready("docker", "verify")
                bus.log(f"Verify on the {dt.label(device)}: building the generated model for it"
                        " and comparing it with Hugging Face...")
                review = verify.verify_generated(args.review, bank, log=bus.log, device=device)
                report_verify((review.get("verify_devices") or {}).get(device) or {})
            else:
                docker_ready(verify.select_executor().kind, "verify")
                bus.log("Verify: building the generated model and comparing it with Hugging"
                        " Face...")
                review = verify.verify_generated(args.review, bank, log=bus.log)
                report_verify(review.get("verify") or {})
                if (review.get("verify") or {}).get("status") == "passed":
                    review = cg.check_training(args.review, bank)
                    report_training(review.get("training_readiness") or {})
        elif args.action == "trainready":
            review = cg.check_training(args.review, bank)
            report_training(review.get("training_readiness") or {})
        elif args.action == "verifytrain":
            docker_ready("docker", "run")
            bus.log("Verify training: LoRA steps in nntrainer against the same steps in PyTorch...")
            review = vt.verify_training(args.review, log=bus.log)
            report_verify_train(review.get("verify_train") or {})
        elif args.action in ("run", "fetchweights"):
            return _run_action(args)
        elif args.action == "train":
            return _train_action(args)
        elif args.action == "writebackward":
            if not args.part:
                raise cg.CodegenError("writebackward needs a layer type")
            docker_ready("docker", "run")
            review = bw.write_backward(
                args.review, args.part, bank, make_llm(),
                max_attempts=int(os.environ.get("WORKBENCH_CODEGEN_ATTEMPTS") or 3), log=bus.log)
            report_backward(args.part, (review.get("backward") or {}).get(args.part) or {})
            review = cg.check_training(args.review, bank)
        elif args.action in ("approvebackward", "rejectbackward"):
            if not args.part:
                raise cg.CodegenError(f"{args.action} needs a layer type")
            verb = args.action[:-len("backward")]
            bw.set_backward_status(args.review, args.part, verb, actor, args.comment)
            bus.log(f"{args.part}'s backward pass: {verb}d by {actor}")
            # An approved backward pass is one of the model's sources (meson.build,
            # Verify, Run, Fine-tune); a rejected one stops being one.
            cg.recheck(args.review, bank)
            review = cg.check_training(args.review, bank)
        elif args.action == "maketrainable":
            review = _make_trainable(args, bank, actor)
        elif args.action == "exporttraining":
            review = et.export(args.review, log=bus.log)
        elif args.action == "fixverify":
            review = cg.fix_verify_errors(
                args.review,
                bank,
                make_llm(),
                max_attempts=int(os.environ.get("WORKBENCH_CODEGEN_ATTEMPTS") or 3),
                log=bus.log,
            )
        else:
            if not args.part:
                raise cg.CodegenError("regenerate needs a part id")
            review = cg.regenerate(
                args.review,
                args.part,
                args.comment,
                bank,
                make_llm(),
                max_attempts=int(os.environ.get("WORKBENCH_CODEGEN_ATTEMPTS") or 3),
                log=bus.log,
            )
        publish_review(review)
        return 0
    except (cg.CodegenError, CodeBankError, tm.TrainError, rm.RunError, bw.BackwardError,
            mt.MakeTrainableError, et.ExportError, OSError, ValueError) as exc:
        bus.error("codegen_review", str(exc))
        return 1


def _make_trainable(args, bank, actor: str) -> dict:
    """maketrainable: propose (no part), apply, discard or undo."""
    step = args.part or "propose"
    if step == "propose":
        review = mt.propose(args.review, bank, make_llm(),
                            max_attempts=int(os.environ.get("WORKBENCH_CODEGEN_ATTEMPTS") or 3),
                            log=bus.log)
        record = review.get("make_trainable") or {}
        compiled = (record.get("compile") or {}).get("status", "not run")
        bus.log(f"  Make trainable: {record.get('status')}; compile {compiled}; still blocking"
                " after it: " + ("; ".join(record.get("beyond") or []) or "nothing"),
                "info" if record.get("ok") else "warn")
        return review
    if step == "apply":
        review = mt.apply(args.review, bank, actor)
        bus.log(f"Make trainable: applied by {actor}. Compile, Verify and Verify training run"
                " again on the edited files.")
        report_training(review.get("training_readiness") or {})
        return review
    if step == "discard":
        review = mt.discard(args.review, actor, args.comment)
        bus.log(f"Make trainable: the proposal was discarded by {actor}.")
        return review
    if step == "undo":
        review = mt.undo(args.review, bank, actor)
        bus.log(f"Make trainable: undone by {actor}; the files from before the edit are back.")
        report_training(review.get("training_readiness") or {})
        return review
    raise cg.CodegenError(f"maketrainable: unknown step {step!r} (apply, discard or undo)")


def _run_action(args) -> int:
    """run / fetchweights: their own errors (no weights, Docker not running) are
    reported as a `run_status` event the extension can act on."""
    try:
        review = cg.load_review(args.review)
        if args.action == "fetchweights":
            weights = rm.download_weights(review, log=bus.log)
            bus.log(f"Weights ready in {weights} ({rm.weights_size(weights) / 1e9:.2f} GB).")
            bus.emit({"event": "run_status", "status": "weights_ready", "path": str(weights)})
            return 0
        docker_ready("docker", "run")
        bus.emit({"event": "run_status", "status": "running", "target": args.target})
        review = rm.run_generated(
            args.review,
            prompt=args.prompt,
            tokens=args.tokens,
            repeat=args.repeat,
            cpus=args.cpus or None,
            memory=args.memory or None,
            target=args.target,
            log=bus.log,
            per_layer=args.per_layer,
            adapter=args.adapter or None,
            device=args.device,
        )
    except (rm.RunError, cg.CodegenError, OSError, ValueError) as exc:
        msg = str(exc)
        status = "no_weights" if msg.startswith("NO_WEIGHTS") else "error"
        if status == "no_weights":
            msg = msg.split(":", 1)[1].strip()
        bus.error("run", msg)
        bus.emit(
            {
                "event": "run_status",
                "status": status,
                "message": msg,
                "model": (
                    (cg.load_review(args.review) or {}).get("model", "")
                    if os.path.exists(args.review)
                    else ""
                ),
            }
        )
        return 1
    rec = review.get("run_adapter" if args.adapter else "run") or {}
    report_run(rec)
    if not args.adapter:              # the Profiler shows the base model's runs
        bus.profile(rm.profile_event(rec, review.get("model", "")))
    bus.emit(
        {
            "event": "run_status",
            "status": "done" if rec.get("ok") else "error",
            "message": rec.get("error", ""),
        }
    )
    publish_review(review)
    return 0 if rec.get("ok") else 1


def _train_arguments(parser: argparse.ArgumentParser) -> None:
    """The `train` action's options; unset ones take train_model.DEFAULTS."""
    parser.add_argument("--data", default="", help="train: a .txt or .jsonl file (default: a"
                        " built-in sample text)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--alpha", type=int, default=None)
    parser.add_argument("--targets", default="", help="train: comma-separated LoRA targets"
                        " (default: every layer the graph code adapts)")
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--steps", type=int, default=0, help="train: at most this many steps"
                        " per epoch (0: the whole data)")
    parser.add_argument("--resume", default="", help="train: an adapter to continue from")


def _train_action(args) -> int:
    """train: progress per step as `train_progress` events, the end as `train_status`."""
    def progress(step: dict) -> None:
        loss = step.get("loss")      # NaN is not JSON: the webview gets null
        bus.emit({"event": "train_progress", **step,
                  "loss": loss if isinstance(loss, float) and math.isfinite(loss) else None})

    try:
        docker_ready("docker", "run")
        bus.emit({"event": "train_status", "status": "running"})
        review = tm.train_generated(
            args.review,
            data_path=args.data or None,
            epochs=args.epochs,
            learning_rate=args.lr,
            rank=args.rank,
            alpha=args.alpha,
            targets=[t.strip() for t in args.targets.split(",") if t.strip()] or None,
            seq_len=args.seq_len,
            batch_size=args.batch,
            max_steps=args.steps,
            resume=args.resume or None,
            cpus=args.cpus or None,
            memory=args.memory or None,
            log=bus.log,
            progress=progress,
            per_layer=args.per_layer,
        )
    except (tm.TrainError, rm.RunError, cg.CodegenError, OSError, ValueError) as exc:
        msg = str(exc)
        status = "no_weights" if msg.startswith("NO_WEIGHTS") else "error"
        if status == "no_weights":
            msg = msg.split(":", 1)[1].strip()
        bus.error("train", msg)
        bus.emit({"event": "train_status", "status": status, "message": msg})
        return 1
    rec = review.get("train") or {}
    report_train(rec)
    bus.emit({"event": "train_status", "status": "done" if rec.get("ok") else "error",
              "message": rec.get("error", "")})
    publish_review(review)
    return 0 if rec.get("ok") else 1


def fine_tune_gate(review: dict) -> dict:
    """What the Review tab's Fine-tune buttons may start now, as train_model.gates
    decides it: the training check ("verify_train") and the fine-tune ("train"),
    each {"ok", "why"}."""
    out = {}
    for key, training_check in (("verify_train", False), ("train", True)):
        try:
            tm.gates(review, training_check=training_check)
            out[key] = {"ok": True, "why": ""}
        except (cg.CodegenError, tm.TrainError, OSError, KeyError, TypeError) as exc:
            out[key] = {"ok": False, "why": str(exc)}
    return out


def publish_review(review: dict) -> None:
    """Send the review to the webview with what its Fine-tune buttons may do."""
    review["fine_tune_gate"] = fine_tune_gate(review)
    publish(review)


def report_train(rec: dict) -> None:
    """Log a training run's result."""
    if not rec.get("ok"):
        bus.log("Training failed: " + str(rec.get("error") or "see the log"), "error")
        return
    summary = rec.get("summary") or {}
    for epoch in rec.get("epochs") or []:
        valid = (f", validation loss {epoch['valid_loss']:.4f}"
                 if isinstance(epoch.get("valid_loss"), (int, float)) else "")
        loss = epoch.get("train_loss")
        bus.log(f"  epoch {epoch.get('epoch')}: training loss "
                + (f"{loss:.4f}" if isinstance(loss, (int, float)) else str(loss)) + valid)
    bus.log(f"Fine-tuned on {rec.get('device')}: {summary.get('steps')} step(s),"
            f" {summary.get('tokens_per_s')} tokens/s, adapter"
            f" {(rec.get('adapter') or {}).get('path')}")
    prof = rec.get("layer_profile") or {}
    if prof.get("error"):
        bus.log("Per-layer timing did not run: " + prof["error"], "warn")
    elif prof.get("layers"):
        totals = prof["totals"]
        bus.log(f"Per-layer timing (profiling build): forward {totals['forward_us'] / 1000:.0f} ms,"
                f" backward {totals['calcDeriv_us'] / 1000:.0f} ms, weight gradients"
                f" {totals['calcGrad_us'] / 1000:.0f} ms over {prof.get('steps')} step(s).")
        slow = [prof["layers"][i] for i in prof.get("slowest_backward", [])[:3]]
        bus.log("  Slowest in the backward pass: " + ", ".join(
            f"{r['name']} ({r['type']}) {r['backward_us'] / 1000:.0f} ms" for r in slow))


def docker_ready(host_kind: str, step: str) -> None:
    """Before a Docker step: the system check (knowledge/preflight.py). A
    failure this step needs raises CodegenError with the summary; the
    details and fixes are logged and sent to the Review tab."""
    if host_kind != "docker":
        return
    result = preflight.gate(step, bus.log, emit_preflight)
    if not result["ok"]:
        raise cg.CodegenError(result["summary"])


def report_run(res: dict) -> None:
    """Report a Build, Run & Profile result in the log and the webview."""
    summary = res.get("summary") or {}
    if res.get("ok"):
        if res.get("adapter"):
            bus.log(f"With the LoRA adapter {res['adapter'].get('path')}:")
        bus.log(
            f"Ran on {res.get('device')}: prefill {summary.get('prefill_tps')} tok/s, generation"
            f" {summary.get('generation_tps')} tok/s, peak memory"
            f" {round((res.get('peak_memory_kb') or 0) / 1024)} MB (average of"
            f" {len(res.get('runs') or [])} run(s))."
        )
        if res.get("text"):
            bus.log("Output: " + res["text"][:500])
    else:
        bus.log("Run failed: " + str(res.get("error") or "see the log"), "error")


def report_compile(compile_res: dict) -> None:
    """Log a compile-check result (also used by the pipeline's compiler step)."""
    status = compile_res.get("status")
    if status == "ok":
        bus.log(
            f"Compile check passed ({os.path.basename(compile_res.get('compiler', ''))}, flags from"
            f" {compile_res.get('mode')})"
        )
    elif status == "failed":
        bus.log(f"Compile check failed: {len(compile_res.get('errors', []))} error(s)", "error")
        for error in compile_res.get("errors", [])[:12]:
            bus.log(f"  {error['file']}:{error['line']}: {error['message']}", "error")
    else:
        bus.log(compile_res.get("log", "Compile check did not run"), "warn")


def report_verify(verify_res: dict) -> None:
    """Log a verify result (also used by the pipeline's compiler step)."""
    status = verify_res.get("status")
    if status == "passed":
        num = len(verify_res.get("marked_verified") or [])
        bank = (f"{num} code bank entr{'y' if num == 1 else 'ies'} newly verified." if num
                else "No new code bank entries: the code it uses was already verified.")
        bus.log(
            "Verified against Hugging Face: max |logit diff|"
            f" {verify_res.get('max_abs_diff')} (atol {verify_res.get('atol')}), greedy tokens"
            f" match. {bank}"
        )
    elif status == "mismatch":
        bus.log(
            f"Not verified: max |logit diff| {verify_res.get('max_abs_diff')} (atol"
            f" {verify_res.get('atol')}), tokens {verify_res.get('tokens_got')} vs Hugging Face"
            f" {verify_res.get('tokens_ref')}",
            "error",
        )
        for failure in (verify_res.get("failures") or [])[:6]:
            bus.log("  " + " ".join(failure.split())[:300], "error")
    elif status == "build_failed":
        bus.log(f"Verify build failed: {len(verify_res.get('errors') or [])} error(s)", "error")
        for error in (verify_res.get("errors") or [])[:12]:
            bus.log(f"  {error['file']}:{error['line']}: {error['message']}", "error")
    else:
        bus.log(f"Verify {status}: " + str(verify_res.get("log", ""))[-1500:], "warn")


def report_verify_train(rec: dict) -> None:
    """Log a training check's result (the pass line is logged by verify_train)."""
    status = rec.get("status")
    if status == "passed":
        return
    bus.log(f"Training check {status}: {rec.get('why') or 'see the log'}",
            "error" if status in ("mismatch", "crashed") else "warn")
    for step in rec.get("steps") or []:
        bus.log(f"  step {step.get('step')}: loss {step.get('loss_nntrainer')} vs torch"
                f" {step.get('loss_torch')}, worst tensor {step.get('worst_tensor')}"
                f" {step.get('update_rel')}", "info" if step.get("ok") else "error")


def report_backward(layer_type: str, entry: dict) -> None:
    """Log each check of a written backward pass."""
    for name in bw.TESTS:
        item = (entry.get("checks") or {}).get(name) or {}
        status = item.get("status", "not run")
        detail = (f": {item['bad']} of {item['count']} differ, worst {item.get('worst', 0):.3g}"
                  if item.get("bad") else f" (worst {item['worst']:.2g})"
                  if item.get("count") else f" ({item['note']})" if item.get("note") else "")
        bus.log(f"  {layer_type} {bw.TEST_LABEL[name]}: {status}{detail}",
                "info" if status in ("passed", "skipped") else "warn")


def report_training(readiness: dict) -> None:
    """Log a training readiness result."""
    status = readiness.get("status")
    level = "info" if status == "ready" else "warn"
    bus.log(f"Training readiness: {readiness.get('summary', status)}", level)
    for blocker in (readiness.get("blockers") or [])[:12]:
        bus.log(f"  {blocker}", level)
    approved = {row["type"] for row in readiness.get("layers") or []
                if row.get("backward") == "approved"}
    missing = [t for t in readiness.get("stage2") or [] if t not in approved]
    if missing:
        bus.log("  No backward pass yet (the Claude CLI could write one): " + ", ".join(missing),
                level)
    unused = sorted(approved & set(readiness.get("stage2") or []))
    if unused:
        bus.log("  Approved backward passes the graph does not create yet: " + ", ".join(unused)
                + (" (Make trainable can add them)" if readiness.get("whole_model") else ""),
                level)


def _user() -> str:
    try:
        return getpass.getuser()
    except (OSError, KeyError, ImportError):            # no login name in this environment
        return "reviewer"


if __name__ == "__main__":
    sys.exit(main())
