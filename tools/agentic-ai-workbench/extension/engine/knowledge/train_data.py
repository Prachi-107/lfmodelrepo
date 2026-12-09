# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.

##
# @file train_data.py
# @brief LoRA fine-tuning data: tokenized, packed and written for the training program.
# @author prachi-t17 <prachi.t@samsung.com>

"""
Training data for LoRA fine-tuning of a generated nntrainer CausalLM model.

The workbench's Fine-tune (knowledge/train_model.py) uses it on the host, and
the training export (knowledge/export_training.py) ships this same file as
prepare_data.py, so it needs only the standard library (and transformers, to
tokenize).

    records   a data file as (prompt, text) pairs: .txt / .md paragraphs, or
              .jsonl / .json records ({"text"}, {"prompt", "completion"} and
              similar pairs, Alpaca's instruction + input + output, chat
              {"messages"}); no file: a built-in sample
    windows   the records tokenized with the model's own tokenizer, each ended
              with EOS, and packed into windows of seq_len tokens: every
              position is a next-token target with the full-sequence loss
              (tied embeddings), else the one token after each window (an
              untied lm_head reads the last row: no padding there)
    files     <train_dir>/train.tokens (+ valid.tokens): int32 inputs, then
              int32 labels; train.json (what the program trains with) and
              nntr_config.json (the model's, with the LoRA keys)

As a program (prepare_data.py in an export):

    python prepare_data.py --model-dir model --out data --data my.jsonl

train_defaults.json beside it (written by the export) gives the model's loss
and LoRA targets and the defaults of the other options.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
from array import array
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

Log = Callable[[str], None]

VALID_EVERY = 10            # every 10th window goes to validation ...
MIN_WINDOWS_FOR_VALID = 20  # ... once there are this many
DEFAULTS = {"epochs": 1, "lr": 1e-4, "rank": 8, "alpha": 16, "seq_len": 64, "batch_size": 1,
            "seed": 42}


class TrainError(RuntimeError):
    """A training run of the generated model could not be done."""


# --------------------------------------------------------------------- data
#: Used when no data file is given: short plain paragraphs, enough for a
#: smoke run (the loss must fall on text this small).
SAMPLE_TEXT = """\
The workbench turns a Hugging Face model into nntrainer C++ code, checks it against the original \
model, and runs it on this computer.

LoRA fine-tuning keeps the base weights frozen and trains two small matrices for each adapted \
linear layer. Only those matrices are saved, so the adapter file is small.

Training reads a batch of token windows, runs the model forward, computes the loss of every \
next-token prediction, runs the backward pass, and updates the adapter with Adam.

A falling loss shows that the adapter is learning the text. A loss that becomes NaN means that \
something in the forward or backward pass is wrong.

The adapter is saved after every epoch, so a run that stops early still leaves the last finished \
epoch on disk.
"""

#: Field pairs of a JSON record: (prompt key, answer key); the prompt's tokens
#: carry no loss with the full-sequence loss.
_PAIRS = (("prompt", "completion"), ("prompt", "response"), ("question", "answer"),
          ("input", "output"))


# pylint: disable-next=too-many-return-statements  # one per record format
def _record(obj, apply_chat: Optional[Callable[[list], str]]) -> Optional[Tuple[str, str]]:
    """(prompt, text) of one JSON record; None when it has no known fields."""
    if isinstance(obj, str):
        return ("", obj)
    if not isinstance(obj, dict):
        return None
    if isinstance(obj.get("messages"), list):
        if apply_chat is None:
            raise TrainError("chat records (\"messages\") need a tokenizer with a chat template")
        return ("", apply_chat(obj["messages"]))
    if isinstance(obj.get("text"), str):
        return ("", obj["text"])
    if isinstance(obj.get("instruction"), str) and isinstance(obj.get("output"), str):
        prompt = obj["instruction"] + (("\n" + obj["input"]) if obj.get("input") else "")
        return (prompt + "\n", obj["output"])
    for prompt_key, answer_key in _PAIRS:
        if isinstance(obj.get(prompt_key), str) and isinstance(obj.get(answer_key), str):
            return (obj[prompt_key], obj[answer_key])
    return None


def read_records(path: Optional[os.PathLike],
                 apply_chat: Optional[Callable[[list], str]] = None) -> List[Tuple[str, str]]:
    """The training records of a data file as (prompt, text) pairs:
    .txt / .md -- paragraphs (separated by blank lines), each a document;
    .jsonl / .json -- one record per line (or a JSON list): {"text"},
    {"prompt", "completion"} (and response / answer / output pairs, and
    Alpaca's instruction + input + output) or chat {"messages"}.
    No path: the built-in SAMPLE_TEXT."""
    if not path:
        text = SAMPLE_TEXT
        suffix = ".txt"
    else:
        path = Path(path)
        if not path.is_file():
            raise TrainError(f"no training data file at {path}")
        text = path.read_text(encoding="utf-8", errors="replace")
        suffix = path.suffix.lower()
    if suffix in (".jsonl", ".json"):
        stripped = text.strip()
        items = (json.loads(stripped) if stripped.startswith("[")
                 else [json.loads(line) for line in text.splitlines() if line.strip()])
        out = []
        for i, obj in enumerate(items):
            rec = _record(obj, apply_chat)
            if rec is None:
                raise TrainError(
                    f"record {i + 1} of {path} has none of the fields text / prompt+completion /"
                    " instruction+output / messages")
            out.append(rec)
        return [r for r in out if r[1].strip()]
    docs = [d.strip() for d in re.split(r"\n\s*\n", text.replace("\r\n", "\n"))]
    return [("", d) for d in docs if d]


def encode_records(tokenizer, records: Sequence[Tuple[str, str]],
                   eos_id: Optional[int]) -> Tuple[List[int], List[bool]]:
    """The records as one token stream, each ended with eos_id, and for every
    token whether predicting it carries loss (prompt tokens do not)."""
    ids: List[int] = []
    target: List[bool] = []
    for prompt, text in records:
        head = list(tokenizer.encode(prompt, add_special_tokens=True)) if prompt else []
        body = list(tokenizer.encode(text, add_special_tokens=not prompt))
        tail = [eos_id] if eos_id is not None else []
        ids += head + body + tail
        target += [False] * len(head) + [True] * (len(body) + len(tail))
    return ids, target


def pack_windows(ids: Sequence[int], target: Sequence[bool], seq_len: int,
                 full_seq: bool) -> Tuple[List[List[int]], list]:
    """Windows of seq_len input tokens over the stream, stride seq_len.
    full_seq: labels[i] = the token after input[i] (-1: no loss); the last
    window may be short and is padded with id 0, and no position after the
    window's last non-zero id carries loss -- the tied lm_head projects only
    the rows up to it (tie_word_embedding.cpp), so a later label would be
    scored against rows it never computed. Otherwise: windows of exactly
    seq_len (the untied lm_head reads the last row; no padding), each
    labelled with the one token after it."""
    inputs: List[List[int]] = []
    labels: list = []
    for start in range(0, max(0, len(ids) - 1), seq_len):
        seg = list(ids[start:start + seq_len + 1])
        if len(seg) < 2:
            break
        if full_seq:
            used = len(seg) - 1
            inp = seg[:used] + [0] * (seq_len - used)
            lab = [seg[i + 1] if target[start + i + 1] else -1 for i in range(used)]
            lab += [-1] * (seq_len - used)
            last_real = max((i for i, tok in enumerate(inp) if tok != 0), default=-1)
            lab = [t if i <= last_real else -1 for i, t in enumerate(lab)]
            if any(t >= 0 for t in lab):
                inputs.append(inp)
                labels.append(lab)
        elif len(seg) == seq_len + 1 and target[start + seq_len]:
            inputs.append(seg[:seq_len])
            labels.append(seg[seq_len])
    return inputs, labels


def split_valid(count: int, valid_fraction: float) -> Tuple[List[int], List[int]]:
    """(train, valid) window indices: every VALID_EVERY-th window (about
    valid_fraction of them) validates once there are MIN_WINDOWS_FOR_VALID."""
    if valid_fraction <= 0 or count < MIN_WINDOWS_FOR_VALID:
        return list(range(count)), []
    every = max(2, round(1 / valid_fraction))
    valid = [i for i in range(count) if i % every == every - 1]
    return [i for i in range(count) if i % every != every - 1], valid


def _int32(values: Iterable[int]) -> array:
    arr = array("i", values)
    if arr.itemsize != 4:  # C int is 32-bit on every platform the workbench runs on
        raise TrainError("this Python's C int is not 32-bit")
    return arr


def write_windows(path: Path, inputs: Sequence[Sequence[int]], labels: Sequence) -> None:
    """int32 (little-endian on the x86 host and container) inputs [n][seq_len],
    then the labels: [n][seq_len] or [n] -- as Windows::load reads them."""
    flat_in = _int32(t for row in inputs for t in row)
    flat_lab = _int32(t for row in labels for t in row) if labels and isinstance(
        labels[0], list) else _int32(labels)
    with open(path, "wb") as handle:
        handle.write(flat_in.tobytes())
        handle.write(flat_lab.tobytes())


def load_tokenizer(model_dir: Path):
    """The model's own Hugging Face tokenizer (from the weights folder)."""
    try:
        # pylint: disable-next=import-outside-toplevel,import-error  # only to tokenize
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise TrainError("transformers is not installed in this Python") from exc
    return AutoTokenizer.from_pretrained(str(model_dir))


def _chat_fn(tokenizer) -> Optional[Callable[[list], str]]:
    if not getattr(tokenizer, "chat_template", None):
        return None
    return lambda messages: tokenizer.apply_chat_template(messages, tokenize=False)


def _eos_id(tokenizer, config: dict) -> Optional[int]:
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is None:
        eos = config.get("eos_token_id")
    if isinstance(eos, list):
        eos = eos[0] if eos else None
    return int(eos) if eos is not None else None


def text_config(config: dict) -> dict:
    """The language model's config (text_config of a multimodal config)."""
    return config.get("text_config") if isinstance(config.get("text_config"), dict) else config


# pylint: disable-next=too-many-arguments,too-many-locals
def prepare_data(tokenizer, config: dict, data_dir: Path, data_path: Optional[os.PathLike],
                 seq_len: int, full_seq: bool, batch_size: int, max_steps: int = 0,
                 valid_fraction: float = 0.1, log: Log = print) -> dict:
    """Tokenize, pack and write train.tokens (+ valid.tokens) into data_dir;
    returns the data summary (train.json's "train" / "valid" and counts)."""
    vocab = int(text_config(config).get("vocab_size") or config.get("vocab_size") or 0)
    if not vocab:
        raise TrainError("the model's config.json has no vocab_size")
    records = read_records(data_path, _chat_fn(tokenizer))
    if not records:
        raise TrainError("the training data has no text")
    eos = _eos_id(tokenizer, config)
    ids, target = encode_records(tokenizer, records, eos)
    bad = [t for t in ids if t < 0 or t >= vocab]
    if bad:
        raise TrainError(f"the tokenizer gave id {bad[0]}, outside the model's vocabulary"
                         f" ({vocab})")
    inputs, labels = pack_windows(ids, target, seq_len, full_seq)
    train_idx, valid_idx = split_valid(len(inputs), valid_fraction)
    if max_steps:
        train_idx = train_idx[:max_steps * batch_size]
    if len(train_idx) < batch_size:
        raise TrainError(
            f"the data makes {len(train_idx)} training window(s) of {seq_len} tokens, fewer than"
            f" one batch ({batch_size}): give more text, or a smaller sequence length or batch")
    data_dir.mkdir(parents=True, exist_ok=True)

    def part(name: str, idx: List[int]) -> Optional[dict]:
        if not idx:
            return None
        rows_in = [inputs[i] for i in idx]
        rows_lab = [labels[i] for i in idx]
        write_windows(data_dir / f"{name}.tokens", rows_in, rows_lab)
        trained = (sum(1 for row in rows_lab for t in row if t >= 0) if full_seq
                   else len(rows_lab))
        return {"file": f"{name}.tokens", "count": len(idx), "trained_tokens": trained}

    summary = {
        "source": str(data_path) if data_path else "built-in sample text",
        "records": len(records),
        "tokens": len(ids),
        "seq_len": seq_len,
        "full_seq_loss": full_seq,
        "vocab_size": vocab,
        "eos_id": eos,
        "windows": len(inputs),
        "train": part("train", train_idx),
        "valid": part("valid", valid_idx),
    }
    steps = len(train_idx) // batch_size
    log(f"Training data: {len(records)} record(s), {len(ids)} tokens -> {len(train_idx)} training"
        f" window(s) of {seq_len} tokens ({steps} step(s) per epoch at batch {batch_size})"
        + (f", {len(valid_idx)} for validation" if valid_idx else ", no validation split"))
    (data_dir / "data.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ------------------------------------------------------------------- config
# pylint: disable-next=too-many-arguments
def write_train_files(run_dir: Path, data_dir: Path, data: dict, opts: dict,
                      resume: Optional[Path] = None) -> dict:
    """nntr_config.json (the run's, with the LoRA keys and training lengths)
    and train.json (what the runner trains with) into data_dir."""
    nntr = json.loads((run_dir / "nntr_config.json").read_text(encoding="utf-8"))
    seq = int(opts["seq_len"])
    nntr.update({
        "lora_rank": int(opts["rank"]),
        "lora_alpha": int(opts["alpha"]),
        "lora_target": list(opts["targets"]),
        "lora_train_norms": False,       # the adapter file keeps only loraA / loraB
        "batch_size": int(opts["batch_size"]),
        "init_seq_len": seq,
        "max_seq_len": max(int(nntr.get("max_seq_len") or 0), seq),
    })
    if float(opts.get("clip_grad") or 0) > 0:
        nntr["lora_clip_grad_by_norm"] = float(opts["clip_grad"])
    else:
        nntr.pop("lora_clip_grad_by_norm", None)
    (data_dir / "nntr_config.json").write_text(json.dumps(nntr, indent=2), encoding="utf-8")
    train = {
        "lr": float(opts["lr"]),
        "epochs": int(opts["epochs"]),
        "full_seq_loss": bool(data["full_seq_loss"]),
        "adam_eps": float(opts.get("adam_eps") or 0.0),
        "lr_decay_steps": int(opts.get("lr_decay_steps") or 0),
        "seed": int(opts.get("seed", DEFAULTS["seed"])),
        "seq_len": seq,
        "vocab_size": int(data["vocab_size"]),
        "train": data["train"],
        "valid": data["valid"],
        "resume": "resume.lora" if resume else "",
    }
    if resume:
        shutil.copyfile(resume, data_dir / "resume.lora")
    else:
        (data_dir / "resume.lora").unlink(missing_ok=True)
    (data_dir / "train.json").write_text(json.dumps(train, indent=2), encoding="utf-8")
    return train

def resolve_options(ready: dict, **opts) -> dict:
    """The run's options with the defaults filled in, checked. ready: the
    Training readiness record (its "lora_targets": what the graph adapts)."""
    out = dict(DEFAULTS)
    out.update({k: v for k, v in opts.items() if v is not None})
    available = list(ready.get("lora_targets") or [])
    targets = list(out.get("targets") or available)
    unknown = sorted(set(targets) - set(available))
    if unknown:
        raise TrainError(f"LoRA target(s) {', '.join(unknown)} are not in this model's graph code"
                         f" (it adapts: {', '.join(available) or 'nothing'})")
    if not targets:
        raise TrainError("no LoRA targets: the graph code calls hasLoRA() for no layer")
    out["targets"] = targets
    for key in ("epochs", "rank", "alpha", "seq_len", "batch_size"):
        if int(out[key]) < 1:
            raise TrainError(f"{key} must be at least 1")
    if math.isnan(float(out["lr"])) or float(out["lr"]) < 0:
        raise TrainError("the learning rate must be 0 or more")
    return out


# ---------------------------------------------------------------------- program
DEFAULTS_FILE = "train_defaults.json"   # beside this file in a training export
_INT_OPTIONS = (("--epochs", "epochs"), ("--rank", "rank"), ("--alpha", "alpha"),
                ("--seq-len", "seq_len"), ("--batch-size", "batch_size"), ("--seed", "seed"))


def export_defaults(folder: Optional[Path] = None) -> dict:
    """DEFAULTS with the export's train_defaults.json (in folder, by default
    this file's) over them: also "loss" and "lora_targets" (what the graph
    adapts) and "targets" (what to adapt)."""
    out = dict(DEFAULTS, loss="", lora_targets=[], targets=[])
    path = Path(folder or Path(__file__).resolve().parent) / DEFAULTS_FILE
    if path.is_file():
        out.update(json.loads(path.read_text(encoding="utf-8")))
    return out


def _parser(defaults: dict) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prepare_data.py",
        description="Tokenize a data file with the model's own tokenizer and write the folder the"
                    " training program reads: train.json, nntr_config.json and the token windows.")
    parser.add_argument("--model-dir", required=True,
                        help="the model folder: config.json, the tokenizer files, nntr_config.json")
    parser.add_argument("--out", required=True,
                        help="the folder to write (the program's train_dir)")
    parser.add_argument("--data", help=".txt / .md (paragraphs) or .jsonl / .json (records);"
                                       " none: a short built-in sample")
    parser.add_argument("--loss", choices=("full_sequence", "last_token"),
                        default=defaults["loss"] or None, required=not defaults["loss"],
                        help="the model's loss (train_defaults.json): full_sequence when the"
                             " embeddings are tied")
    parser.add_argument("--targets", default=",".join(defaults["targets"]),
                        help="the LoRA targets, comma separated (the graph adapts: "
                             + (", ".join(defaults["lora_targets"]) or "see the model") + ")")
    parser.add_argument("--lr", type=float, default=defaults["lr"])
    for flag, key in _INT_OPTIONS:
        parser.add_argument(flag, type=int, default=defaults[key])
    parser.add_argument("--max-steps", type=int, default=0, help="0: every window")
    parser.add_argument("--valid-fraction", type=float, default=0.1)
    parser.add_argument("--clip-grad", type=float, default=0.0)
    parser.add_argument("--adam-eps", type=float, default=0.0)
    parser.add_argument("--lr-decay-steps", type=int, default=0)
    parser.add_argument("--resume", help="an adapter (lora_adapter.bin) to continue training")
    return parser


def main(argv: Optional[Sequence[str]] = None, log: Log = print) -> int:
    """prepare_data.py: write the training program's train_dir."""
    defaults = export_defaults()
    args = _parser(defaults).parse_args(argv)
    targets = [t.strip() for t in str(args.targets).split(",") if t.strip()]
    try:
        opts = resolve_options(
            {"lora_targets": defaults["lora_targets"] or targets}, targets=targets,
            epochs=args.epochs, lr=args.lr, rank=args.rank, alpha=args.alpha,
            seq_len=args.seq_len, batch_size=args.batch_size, seed=args.seed,
            clip_grad=args.clip_grad, adam_eps=args.adam_eps, lr_decay_steps=args.lr_decay_steps)
        if args.resume and not Path(args.resume).is_file():
            raise TrainError(f"no adapter to resume from at {args.resume}")
        model_dir, out = Path(args.model_dir), Path(args.out)
        if not (model_dir / "nntr_config.json").is_file():
            raise TrainError(f"{model_dir} has no nntr_config.json (use the export's model"
                             " folder)")
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        data = prepare_data(load_tokenizer(model_dir), config, out, args.data,
                            int(opts["seq_len"]), args.loss == "full_sequence",
                            int(opts["batch_size"]), int(args.max_steps), args.valid_fraction, log)
        write_train_files(model_dir, out, data, opts, Path(args.resume) if args.resume else None)
    except (TrainError, OSError, ValueError) as exc:
        log(f"error: {exc}")
        return 1
    log(f"Wrote {out}: train.json, nntr_config.json and the token windows"
        f" (LoRA rank {opts['rank']} on {', '.join(opts['targets'])}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
