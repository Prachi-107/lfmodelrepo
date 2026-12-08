# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.

##
# @file make_trainable.py
# @brief The Claude CLI edits a whole-model copy so it can be fine-tuned with LoRA.
# @author prachi-t17 <prachi.t@samsung.com>

"""Make a whole-model copy trainable with LoRA.

A whole-model copy (LFM2, Gemma4) is upstream's C++ with renamed classes, so it
has none of the LoRA / FOR_TRAINING wiring a generated model gets from the
TRAINING rules. Training readiness lists what is missing; this asks the Claude
CLI for the edit:
  * every fully_connected takes the LoRA properties (hasLoRA) or is frozen,
    and so is every other weight (norms unless TRAIN_NORMS, the embedding,
    the LM head);
  * mha_core gets only {q, k, v} when FOR_TRAINING;
  * a layer with an approved training variant (a backward pass written by
    knowledge/backward_writer.py) is created as that variant when
    FOR_TRAINING, included and registered;
  * an LM head the copy builds itself gets full_sequence (buildLmHeadOutput);
  * inference does not change: every change is inert when LORA_RANK is 0 and
    FOR_TRAINING is false.

Each reply is checked before a person sees it: Training readiness on the
proposed files finds nothing the edit should have fixed and nothing new, every
training variant it creates is included and registered, and the files compile
in the Docker build. Failures go back to Claude (at most 3 attempts).

The result is a proposal (.codegen/make_trainable/proposed/, with its diff in
review["make_trainable"]): the model's files do not change until a person
applies it. Applying keeps the files it replaces for Undo and resets compile
and Verify, since the files changed; Verify then shows inference still matches
Hugging Face, and Verify training checks the training path against PyTorch.
"""

import difflib
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Tuple

from . import codegen as cg
from . import training_readiness as tr
from . import verify
from .causallm_kb import render_training_rules
from .codegen_validator import ValidationResult
from .cpp_extract import find_definitions, mask_non_code

Log = Callable[[str], None]
#: (proposed model files, the folder they were written to) -> a compile result
#: ({"status": "ok" | "failed" | "skipped", "errors": [...], ...}).
Compile = Callable[[Dict[str, str], Path], dict]

MAX_ATTEMPTS = 3
WORK = "make_trainable"
#: The upstream code shown to Claude as the pattern to follow.
REFERENCE_HOOKS = ("Transformer::createAttention", "Transformer::createMlp",
                   "Transformer::createTransformerDecoderBlock")
CAUSAL_LM_SOURCE = ("Applications", "CausalLM", "models", "causal_lm.cpp")
MAX_DIFF = 60000

SYSTEM = (
    "You edit nntrainer CausalLM model code (C++17) that was copied from upstream (a"
    " whole-model copy) so that the model can be fine-tuned with LoRA on this nntrainer"
    " checkout: Transformer::initializeForTraining builds the graph with FOR_TRAINING true."
    " Inference must not change; Verify compares the edited model with Hugging Face again.\n"
    "\n"
    "RULES\n"
    "1. Inference stays as it is. LORA_RANK is 0 and FOR_TRAINING is false whenever the model"
    " runs for inference, so code under `if (hasLoRA(...))`, `else if (LORA_RANK > 0)`,"
    " `LORA_RANK > 0 && !TRAIN_NORMS` or `FOR_TRAINING ? <training> : <inference>` leaves it"
    " unchanged. Keep every layer, its name, its properties and inputs, and the order the"
    " layers are created in; moving a layer's properties into a std::vector<std::string> first"
    " is fine. Change nothing the listed problems do not need: keep the comments, the"
    " includes, the other functions and the code style (clang-format: 2-space indent, 80"
    " columns).\n"
    "2. A layer type listed under \"Training variants\" is created as"
    ' createLayer(FOR_TRAINING ? "<type>_train" : "<type>", <the same properties>) at every'
    " place the model creates it. A property that turns its backward pass off is set for"
    ' inference only: withKey("inplace", FOR_TRAINING ? "false" : "true"). Include its header'
    ' with the model source\'s other includes (#include "layers/<header>") and register its'
    " class next to the model's other custom layers, the way the file registers them (e.g."
    " tryRegister(nntrainer::createLayer<causallm::Name>)).\n"
    "3. Leave a layer listed under \"Not part of this edit\" as it is: it needs a backward"
    " pass first.\n"
    "4. The LM head: when the model builds the output projection (the layer named"
    ' "output_of_causallm") itself, call CausalLM\'s buildLmHeadOutput(<hidden>, LMHEAD_UNTIE'
    " && SKIP_PREFILL) instead, as CausalLM::constructModel does, when the class derives from"
    ' CausalLM; otherwise give the head withKey("full_sequence", "true") when FOR_TRAINING &&'
    ' FULL_SEQ_LOSS and withKey("trainable", "false") when LORA_RANK > 0, as'
    " buildLmHeadOutput (shown below) does.\n"
    "5. Reply with every file you change, whole, in this format (nothing else is read):\n"
    "<<<FILE: name>>>\n...the whole file...\n<<<END FILE>>>\n"
    "Use the file names given and add no files.\n"
    "\n"
)


class MakeTrainableError(RuntimeError):
    """The edit cannot be made, applied or undone in this state."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def system_prompt() -> str:
    """The rules Claude gets: the ones above and the generator's TRAINING section."""
    return SYSTEM + render_training_rules() + "\n"


# ------------------------------------------------------------ the inputs
def model_files(files: Mapping[str, str]) -> Dict[str, str]:
    """The copy's own C++ the edit may change: not the approved backward passes
    in layers/ (or the converter / register glue, which _current_files leaves out)."""
    return {n: t for n, t in files.items()
            if n.endswith((".h", ".cpp")) and not n.startswith(cg.BACKWARD_DIR + "/")}


def training_variants(review: Mapping) -> List[dict]:
    """The approved backward passes whose files are still the approved ones:
    [{type, train_type, class, header, header_text}]."""
    out = []
    for layer_type, entry in sorted((review.get("backward") or {}).items()):
        if not entry.get("approved"):
            continue
        paths = {name: Path(path) for name, path in (entry.get("files") or {}).items()}
        if not paths or not all(p.is_file() for p in paths.values()):
            continue
        texts = {name: p.read_text(encoding="utf-8") for name, p in paths.items()}
        if cg.backward_files_hash(texts) != entry.get("files_hash"):
            continue
        header = next((n for n in sorted(texts) if n.endswith(".h")), "")
        out.append({"type": layer_type, "train_type": entry.get("train_type", ""),
                    "class": entry.get("class", ""), "header": header,
                    "header_text": texts.get(header, "")})
    return out


def references(bank, root: Optional[Path]) -> Dict[str, str]:
    """{label: code} of this checkout's own LoRA wiring (the bank's base hooks)
    and CausalLM::buildLmHeadOutput (read from the checkout)."""
    out = {}
    for hook in REFERENCE_HOOKS:
        entry = bank.get(f"hook:{hook}") if bank else None
        if entry and entry.get("code"):
            out[hook] = entry["code"]
    source = Path(root, *CAUSAL_LM_SOURCE) if root else None
    if source and source.is_file():
        for found in find_definitions(source.read_text(encoding="utf-8", errors="replace")):
            if found.class_name == "CausalLM" and found.method == "buildLmHeadOutput":
                out["CausalLM::buildLmHeadOutput"] = found.text
    return out


def _fence(text: str) -> str:
    return f"```cpp\n{text.rstrip()}\n```"


# pylint: disable-next=too-many-arguments
def user_prompt(review: Mapping, files: Mapping[str, str], fixes: List[str],
                beyond: List[str], variants: List[dict], refs: Mapping[str, str]) -> str:
    """What Claude is asked: the problems, the training variants to use, what to
    leave alone, the reference code and the current files."""
    parts = [
        "# Model\n"
        f"{review.get('model', '')} ({review.get('architecture', '')}): a whole-model copy of"
        " upstream's code with renamed classes. Its files: " + ", ".join(sorted(files)) + ".",
        "# What keeps it from training (Training readiness on these files)\n"
        + "\n".join(f"- {fix}" for fix in fixes),
    ]
    if variants:
        parts.append("# Training variants (approved backward passes in layers/; use them)\n"
                     + "\n\n".join(
                         f"- {v['type']} -> {v['train_type']}: class {v['class']},"
                         f' #include "{cg.BACKWARD_DIR}/{v["header"]}"\n' + _fence(v["header_text"])
                         for v in variants))
    if beyond:
        parts.append("# Not part of this edit (these still block training afterwards)\n"
                     + "\n".join(f"- {item}" for item in beyond))
    if refs:
        parts.append("# Reference: the same wiring in this checkout\n" + "\n\n".join(
            f"## {label}\n{_fence(code)}" for label, code in refs.items()))
    parts.append("# Current files\n" + "\n".join(
        f"<<<FILE: {name}>>>\n{text}\n<<<END FILE>>>" for name, text in files.items()))
    return "\n\n".join(parts) + "\n"


# ------------------------------------------------------------ the checks
def variant_errors(files: Mapping[str, str], variants: List[dict]) -> List[str]:
    """Each training variant the edited graph creates must be included and
    registered (readiness checks it is created; the compiler cannot tell a
    missing registration: the layer type would be unknown at run time)."""
    code = "\n".join(mask_non_code(t) for t in files.values())
    raw = "\n".join(files.values())
    errors = []
    for var in variants:
        if f'"{var["train_type"]}"' not in raw:
            continue
        if not re.search(rf'#\s*include\s*[<"](?:[\w./]*/)?{re.escape(var["header"])}[>"]', raw):
            errors.append(f"{var['train_type']} is created but its header {var['header']} is"
                          f' not included (#include "{cg.BACKWARD_DIR}/{var["header"]}")')
        if not re.search(rf"createLayer\s*<\s*(?:\w+::)*{re.escape(var['class'])}\s*>", code):
            errors.append(f"{var['train_type']} is created but {var['class']} is not registered"
                          f" (tryRegister(nntrainer::createLayer<...{var['class']}>) next to the"
                          " model's other custom layers)")
    return errors


def proposal_errors(before: Mapping, after: Mapping) -> List[str]:
    """What the proposed files still need: every graph fix readiness lists
    after the edit, and any blocker the edit added."""
    errors = list(tr.graph_fixes(after))
    known = set(before.get("blockers") or [])
    errors += [f"new problem: {b}" for b in after.get("blockers") or []
               if b not in known and b not in errors]
    if after.get("status") == tr.NO_TRAINING:
        errors.append("this checkout cannot train")
    return errors


def diff_text(before: Mapping[str, str], after: Mapping[str, str]) -> Tuple[str, int, int]:
    """(unified diff of the changed files, lines added, lines removed)."""
    lines: List[str] = []
    for name in sorted(after):
        if after[name] == before.get(name):
            continue
        lines += difflib.unified_diff(before.get(name, "").splitlines(),
                                      after[name].splitlines(), f"a/{name}", f"b/{name}",
                                      lineterm="")
    added = sum(1 for l in lines if l.startswith("+") and not l.startswith("+++"))
    removed = sum(1 for l in lines if l.startswith("-") and not l.startswith("---"))
    text = "\n".join(lines)
    if len(text) > MAX_DIFF:
        text = text[:MAX_DIFF] + "\n... (diff cut)"
    return text, added, removed


def docker_compile(review: Mapping, root: Path, log: Log) -> Compile:
    """The compile check of the proposed files (already written to `folder`) in
    the Docker build (codegen.compile_in_docker), with the approved training
    variants' headers next to them in layers/; "skipped" when that build is not
    set up."""
    def run(files: Dict[str, str], folder: Path) -> dict:
        for header in approved_headers(review):
            target = folder / cg.BACKWARD_DIR / header.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(header.read_text(encoding="utf-8"), encoding="utf-8",
                              newline="\n")
        headers = sorted(folder.rglob("*.h"))
        fake = {"out_dir": str(folder), "slug": f"{review.get('slug', 'model')}_trainable",
                "files": {p.relative_to(folder).as_posix(): str(p) for p in headers}}
        sources = [folder / n for n in sorted(files) if n.endswith(".cpp")]
        result = cg.compile_in_docker(fake, sources, root, log=log)
        return result if result is not None else {
            "status": "skipped", "ok": True, "errors": [],
            "log": "the Docker build is not set up: Compile and Verify check it after Apply"}
    return run


def approved_headers(review: Mapping) -> List[Path]:
    """The headers of the approved backward passes (review["backward"])."""
    return [Path(p) for entry in (review.get("backward") or {}).values() if entry.get("approved")
            for p in (entry.get("files") or {}).values()
            if str(p).endswith(".h") and Path(p).is_file()]


def _compile_errors(result: Mapping) -> List[str]:
    return [f"does not compile: {e.get('file', '')}:{e.get('line', 0)}: {e.get('message', '')}"
            for e in (result.get("errors") or [])[:20]]


# ------------------------------------------------------------ the action
def _folder(review: Mapping) -> Path:
    return Path(review["out_dir"]) / ".codegen" / WORK


def _hash(files: Mapping[str, str]) -> str:
    return cg.backward_files_hash(dict(files))


def _readiness(review: Mapping, files: Mapping[str, str], raw: Mapping, bank,
               root: Optional[Path]) -> dict:
    result = tr.check(files, raw, bank, root)
    return tr.note_backward(result, review.get("backward") or {})


# pylint: disable-next=too-many-locals,too-many-arguments
def propose(review_path: os.PathLike, bank, llm, nntrainer_root: Optional[os.PathLike] = None,
            max_attempts: int = MAX_ATTEMPTS, log: Log = print,
            compile_check: Optional[Compile] = None) -> dict:
    """Ask Claude for the edit, check each reply, and keep the last one as a
    proposal in review["make_trainable"]; the model's files do not change."""
    review_path = Path(review_path)
    review = cg.load_review(review_path)
    spec, _report, _plan, out_dir, _hf, raw, _gen = cg._reload(review)  # pylint: disable=protected-access
    if not spec.whole_model:
        raise MakeTrainableError(
            "Make trainable is for whole-model copies; a generated model gets the LoRA wiring"
            " from the TRAINING rules when it is generated (regenerate a part to add it)")
    root = verify.resolve_root(nntrainer_root)
    current = cg._current_files(out_dir, spec, review)  # pylint: disable=protected-access
    own = model_files(current)
    before = _readiness(review, current, raw, bank, root)
    if before["status"] == tr.NO_TRAINING:
        raise MakeTrainableError(before["summary"])
    fixes = tr.graph_fixes(before)
    if not fixes:
        raise MakeTrainableError(
            "Training readiness finds nothing in the graph code to change"
            + ("; what blocks training is not in the graph: "
               + "; ".join(tr.blockers_beyond_the_graph(before)) if before["blockers"] else ""))
    variants = training_variants(review)
    beyond = tr.blockers_beyond_the_graph(before)
    work = _folder(review)
    work.mkdir(parents=True, exist_ok=True)
    for old in work.glob("attempt_*"):
        shutil.rmtree(old, ignore_errors=True)
    system = system_prompt()
    user = user_prompt(review, own, fixes, beyond, variants, references(bank, root))
    (work / "system_prompt.txt").write_text(system, encoding="utf-8")
    (work / "user_prompt.txt").write_text(user, encoding="utf-8")
    compile_check = compile_check or docker_compile(review, root, log)
    last: Dict[str, dict] = {}

    def check(reply: Dict[str, str]) -> ValidationResult:
        # _llm_loop keeps only the copy's own files of a reply (keep=...).
        merged = dict(current, **reply)
        after = _readiness(review, merged, raw, bank, root)
        errors = proposal_errors(before, after) + variant_errors(model_files(merged), variants)
        last["after"], last["compile"] = after, {"status": "not_run"}
        if not errors:
            attempt = work / f"attempt_{len(list(work.glob('attempt_*'))) + 1}"
            attempt.mkdir(parents=True, exist_ok=True)
            edited = model_files(merged)
            _write(attempt, edited)
            last["compile"] = compile_check(edited, attempt)
            errors += _compile_errors(last["compile"])
        return ValidationResult(errors=errors)

    log(f"Claude CLI: making {review.get('model', '')} trainable ({len(fixes)} problem(s) in"
        " the graph code)")
    reply, vres, attempts = cg._llm_loop(  # pylint: disable=protected-access
        None, bank, llm, system, user, work, max_attempts, log, check=check,
        keep=tuple(own), tag="trainable_")
    record = _record(review, own, dict(own, **reply), work,
                     {"passed": vres.passed, "errors": list(vres.errors), "attempts": attempts,
                      "fixes": fixes, "beyond": beyond, "variants": variants, **last})
    if record["ok"]:
        log(f"Make trainable: the edit passed every check (attempt {attempts};"
            f" +{record['added']} -{record['removed']} lines). It waits for you to apply it in"
            " the Review tab.")
    else:
        log(f"Make trainable: no edit passed after {attempts} attempt(s): "
            + "; ".join(record["errors"][:3]))
    return _save(review_path, record)


def _record(review: Mapping, own: Dict[str, str], proposed: Dict[str, str], work: Path,
            run: Mapping) -> dict:
    """review["make_trainable"] for Claude's last reply (`run`: the loop's
    result, the problems it was asked to fix, the last readiness / compile);
    the changed files are kept in work/proposed/."""
    changed = {n: t for n, t in proposed.items() if t != own[n]}
    saved = {}
    folder = work / "proposed"
    if folder.is_dir():
        shutil.rmtree(folder)
    if changed:
        folder.mkdir(parents=True)
        _write(folder, changed)
        saved = {name: str(folder / name) for name in changed}
    diff, added, removed = diff_text(own, proposed)
    after = run.get("after") or {}
    previous = review.get("make_trainable") or {}
    return {
        "at": _now(), "ok": run["passed"] and bool(changed),
        "status": ("passed" if run["passed"] and changed else "no_change" if not changed
                   else "failed"),
        "attempts": run["attempts"], "fixes": run["fixes"], "beyond": run["beyond"],
        "variants": [v["train_type"] for v in run["variants"]],
        "files": saved, "files_hash": _hash(changed) if changed else "",
        "base_hash": _hash(own), "diff": diff, "added": added, "removed": removed,
        "readiness_after": {"status": after.get("status", ""), "blockers": after.get(
            "blockers", []), "lora_targets": after.get("lora_targets", [])},
        "compile": {k: v for k, v in (run.get("compile") or {}).items() if k != "log"},
        "errors": run["errors"][:20],
        "applied": False, "applied_by": "", "applied_at": "", "before": {},
        # Undo of the edit applied before this proposal stays possible.
        "last_applied": _applied_part(previous) if previous.get("applied")
                        else previous.get("last_applied") or {},
    }


def _applied_part(record: Mapping) -> dict:
    """What Undo needs of an applied edit."""
    return {k: record.get(k) for k in ("before", "applied_hash", "applied_by", "applied_at")}


def _store(review_path: Path, review: dict) -> None:
    review["updated_at"] = _now()
    review_path.write_text(json.dumps(review, indent=2, default=str), encoding="utf-8")


def _save(review_path: Path, record: dict) -> dict:
    review = cg.load_review(review_path)
    review["make_trainable"] = record
    _store(review_path, review)
    return review


def _texts(paths: Mapping[str, str]) -> Dict[str, str]:
    out = {}
    for name, path in paths.items():
        if not Path(path).is_file():
            return {}
        out[name] = Path(path).read_text(encoding="utf-8")
    return out


def _own_now(review: Mapping) -> Dict[str, str]:
    # pylint: disable=protected-access
    spec, *_rest = cg._reload(review)
    return model_files(cg._current_files(Path(review["out_dir"]), spec, review))


def _write(out_dir: Path, files: Mapping[str, str]) -> None:
    for name, text in files.items():
        (out_dir / name).write_text(text, encoding="utf-8", newline="\n")


def _mark_parts(review: dict, actor: str, note: str) -> None:
    """The copied hooks are the edited code now: accepted by the person who applied it."""
    for part in review["parts"]:
        if part.get("kind") == "hook":
            part["status"] = "accepted"
            part.setdefault("history", []).append(
                {"action": "approve", "actor": actor, "at": _now(), "note": note})


def apply(review_path: os.PathLike, bank, actor: str,
          nntrainer_root: Optional[os.PathLike] = None) -> dict:
    """A person applies a passed proposal: the files it replaces are kept for
    Undo, the model is re-checked (compile and Verify start again) and its
    training readiness is checked again."""
    review_path = Path(review_path)
    review = cg.load_review(review_path)
    record = review.get("make_trainable") or {}
    if not record.get("ok") or record.get("applied"):
        raise MakeTrainableError("there is no passed Make trainable proposal to apply")
    proposed = _texts(record.get("files") or {})
    if not proposed or _hash(proposed) != record.get("files_hash"):
        raise MakeTrainableError("the proposed files changed after their check: make it again")
    own = _own_now(review)
    if _hash(own) != record.get("base_hash"):
        raise MakeTrainableError("the model's files changed since the proposal: make it again")
    out_dir = Path(review["out_dir"])
    keep = _folder(review) / "before"
    keep.mkdir(parents=True, exist_ok=True)
    _write(keep, {n: own[n] for n in proposed})
    _write(out_dir, proposed)
    record.update(applied=True, applied_by=actor, applied_at=_now(), status="applied",
                  before={n: str(keep / n) for n in proposed},
                  applied_hash=_hash(dict(own, **proposed)), last_applied={})
    review["make_trainable"] = record
    _mark_parts(review, actor, "Make trainable applied")
    _store(review_path, review)
    cg.recheck(review_path, bank)
    return cg.check_training(review_path, bank, nntrainer_root)


def discard(review_path: os.PathLike, actor: str, reason: str = "") -> dict:
    """A person discards a proposal that was not applied."""
    review_path = Path(review_path)
    record = cg.load_review(review_path).get("make_trainable") or {}
    if record.get("applied") or record.get("status") not in ("passed", "failed", "no_change"):
        raise MakeTrainableError("there is no unapplied Make trainable proposal to discard")
    record.update(ok=False, status="discarded",
                  discarded=f"{actor}: {reason}".strip(": "), discarded_at=_now())
    return _save(review_path, record)


def undoable(record: Mapping) -> dict:
    """The applied edit Undo would take back ({} when there is none): this
    record's, or the one applied before a newer proposal was made."""
    return _applied_part(record) if record.get("applied") else dict(
        record.get("last_applied") or {})


def undo(review_path: os.PathLike, bank, actor: str,
         nntrainer_root: Optional[os.PathLike] = None) -> dict:
    """Put back the files the last applied edit replaced (only while the model's
    files are still the applied ones, so no later edit is lost)."""
    review_path = Path(review_path)
    review = cg.load_review(review_path)
    record = review.get("make_trainable") or {}
    applied = undoable(record)
    if not applied.get("before"):
        raise MakeTrainableError("Make trainable has not been applied: nothing to undo")
    before = _texts(applied["before"])
    if not before:
        raise MakeTrainableError("the files from before the edit are gone: undo is not possible")
    if _hash(_own_now(review)) != applied.get("applied_hash"):
        raise MakeTrainableError("the model's files changed after Make trainable was applied:"
                                 " undo would lose those changes")
    _write(Path(review["out_dir"]), before)
    record.update(applied=False, ok=False, status="undone", undone_by=actor, undone_at=_now(),
                  last_applied={})
    review["make_trainable"] = record
    _mark_parts(review, actor, "Make trainable undone")
    _store(review_path, review)
    cg.recheck(review_path, bank)
    return cg.check_training(review_path, bank, nntrainer_root)


__all__ = [
    "MakeTrainableError", "apply", "diff_text", "discard", "docker_compile", "model_files",
    "proposal_errors", "propose", "references", "system_prompt", "training_variants", "undo",
    "undoable", "user_prompt", "variant_errors",
]
