# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.

##
# @file test_train_model.py
# @brief Tests for LoRA fine-tuning of a generated model (knowledge/train_model.py).
# @author prachi-t17 <prachi.t@samsung.com>

# Tests call private helpers and import the engine from the folder that run_all.py
# puts on sys.path at run time, which pylint cannot follow when it checks this file
# on its own.
# pylint: disable=protected-access,import-error,wrong-import-position

"""
LoRA fine-tuning of a verified generated model (knowledge/train_model.py) and
the Review action that starts it (agents/codegen_review.py `train`): reading
and tokenizing the data, packing it into windows with the right labels for
each loss, the files the runner reads, the runner's source, parsing its
output, the memory estimate, the adapter size check, the gates, and a whole
training run with Docker faked. Docker and Hugging Face are never called.
Standard library only.
"""
import json
import os
import sys
import tempfile
from array import array
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.dirname(_HERE), _HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import test_checklist as tc  # noqa: E402
import test_codegen as tg  # noqa: E402
import test_compile_and_chat as tcc  # noqa: E402
import test_pipeline_steps as tps  # noqa: E402
from agents import codegen_review as cr  # noqa: E402
from knowledge import codegen as cg  # noqa: E402
from knowledge import docker_host as dh  # noqa: E402
from knowledge import run_model as rm  # noqa: E402
from knowledge import train_model as tm  # noqa: E402
from knowledge import verify  # noqa: E402

_patched = tps._patched


def _tmp() -> Path:
    return Path(tempfile.mkdtemp(dir=tg._TMP))


class _Tok:
    """A tokenizer stand-in: one id per character (never 0), 1 = BOS, 2 = EOS."""
    eos_token_id = 2

    def __init__(self, chat: bool = False):
        self.chat_template = "{{ messages }}" if chat else None

    @staticmethod
    def encode(text, add_special_tokens=True):
        """BOS (when asked) and one id per character."""
        return ([1] if add_special_tokens else []) + [3 + ord(c) % 90 for c in text]

    @staticmethod
    def apply_chat_template(messages, tokenize=False):
        """Role: content lines."""
        assert tokenize is False
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages)


def _read_ints(path: Path) -> list:
    arr = array("i")
    arr.frombytes(path.read_bytes())
    return arr.tolist()


# -------------------------------------------------------------------- data
def test_records_are_read_from_text_and_json_lines():
    """Records are read from text and JSON lines."""
    tmp = _tmp()
    (tmp / "a.txt").write_text("one\nline\n\n\n second  \n\n", encoding="utf-8")
    assert tm.read_records(tmp / "a.txt") == [("", "one\nline"), ("", "second")]
    lines = [{"text": "plain"}, {"prompt": "Q?", "completion": "A."},
             {"instruction": "Do", "input": "this", "output": "done"},
             {"question": "Why", "answer": "So"}, {"text": "   "}]
    (tmp / "b.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n\n",
                                 encoding="utf-8")
    assert tm.read_records(tmp / "b.jsonl") == [("", "plain"), ("Q?", "A."),
                                                ("Do\nthis\n", "done"), ("Why", "So")]
    (tmp / "c.json").write_text(json.dumps(["x", {"text": "y"}]), encoding="utf-8")
    assert tm.read_records(tmp / "c.json") == [("", "x"), ("", "y")]
    chat = tmp / "d.jsonl"
    chat.write_text(json.dumps({"messages": [{"role": "user", "content": "hi"}]}),
                    encoding="utf-8")
    assert tm.read_records(chat, _Tok(chat=True).apply_chat_template) == [("", "user: hi")]
    for bad, why in ((chat, "chat template"), (tmp / "none.txt", "no training data")):
        try:
            tm.read_records(bad)
            raise AssertionError("expected TrainError")
        except tm.TrainError as exc:
            assert why in str(exc)
    (tmp / "e.jsonl").write_text(json.dumps({"title": "?"}), encoding="utf-8")
    try:
        tm.read_records(tmp / "e.jsonl")
        raise AssertionError("expected TrainError")
    except tm.TrainError as exc:
        assert "record 1" in str(exc)
    assert tm.read_records(None)[0][1].startswith("The workbench")  # the built-in sample


def test_prompt_tokens_carry_no_loss_and_every_record_ends_with_eos():
    """Prompt tokens carry no loss and every record ends with EOS."""
    ids, target = tm.encode_records(_Tok(), [("ab", "c"), ("", "d")], eos_id=2)
    assert ids == [1, 3 + ord("a") % 90, 3 + ord("b") % 90, 3 + ord("c") % 90, 2,
                   1, 3 + ord("d") % 90, 2]
    assert target == [False, False, False, True, True, True, True, True]
    ids, _target = tm.encode_records(_Tok(), [("", "d")], eos_id=None)
    assert ids == [1, 3 + ord("d") % 90]


def test_full_sequence_windows_label_every_next_token_up_to_the_last_real_one():
    """Full-sequence windows label every next token up to the last real one."""
    ids = [5, 6, 7, 8, 9, 10, 11]
    inputs, labels = tm.pack_windows(ids, [True] * 7, 4, full_seq=True)
    assert inputs == [[5, 6, 7, 8], [9, 10, 0, 0]]
    assert labels == [[6, 7, 8, 9], [10, 11, -1, -1]]
    # a masked (prompt) target gets -1
    _inputs, labels = tm.pack_windows(ids, [True, False] + [True] * 5, 4, full_seq=True)
    assert labels[0] == [-1, 7, 8, 9]
    # id 0 is padding to the tied lm_head: nothing after the last non-zero input is scored
    inputs, labels = tm.pack_windows([5, 6, 7, 0, 9], [True] * 5, 4, full_seq=True)
    assert inputs == [[5, 6, 7, 0]] and labels == [[6, 7, 0, -1]]
    # a window with nothing to learn is left out
    assert tm.pack_windows(ids, [False] * 7, 4, full_seq=True) == ([], [])
    assert tm.pack_windows([5], [True], 4, full_seq=True) == ([], [])


def test_last_token_windows_are_full_and_labelled_with_the_token_after_them():
    """Last-token windows are full and labelled with the token after them."""
    ids = list(range(1, 11))
    inputs, labels = tm.pack_windows(ids, [True] * 10, 4, full_seq=False)
    assert inputs == [[1, 2, 3, 4], [5, 6, 7, 8]] and labels == [5, 9]
    target = [True] * 10
    target[4] = False                                    # the token after window 1 is a prompt
    assert tm.pack_windows(ids, target, 4, full_seq=False)[1] == [9]


def test_every_tenth_window_validates_once_there_are_enough():
    """Every tenth window validates once there are enough."""
    train, valid = tm.split_valid(25, 0.1)
    assert valid == [9, 19] and len(train) == 23 and not set(train) & set(valid)
    assert tm.split_valid(5, 0.1) == (list(range(5)), [])
    assert tm.split_valid(30, 0)[1] == []


def test_windows_are_written_as_int32_inputs_then_labels():
    """Windows are written as int32 inputs then labels."""
    tmp = _tmp()
    tm.write_windows(tmp / "a.tokens", [[1, 2], [3, 4]], [[2, -1], [4, 5]])
    assert _read_ints(tmp / "a.tokens") == [1, 2, 3, 4, 2, -1, 4, 5]
    tm.write_windows(tmp / "b.tokens", [[1, 2], [3, 4]], [7, 8])
    assert _read_ints(tmp / "b.tokens") == [1, 2, 3, 4, 7, 8]


def test_prepared_data_is_tokenized_packed_split_and_described():
    """Prepared data is tokenized, packed, split and described."""
    tmp = _tmp()
    lines = []
    config = {"text_config": {"vocab_size": 100}}
    data = tm.prepare_data(_Tok(), config, tmp, None, 16, True, 1, log=lines.append)
    count = data["train"]["count"]
    assert data["windows"] == count + data["valid"]["count"] and data["valid"]["count"] >= 2
    assert (tmp / "train.tokens").stat().st_size == count * 16 * 4 * 2
    assert json.loads((tmp / "data.json").read_text(encoding="utf-8"))["vocab_size"] == 100
    assert "training window(s) of 16 tokens" in lines[-1]
    capped = tm.prepare_data(_Tok(), config, _tmp(), None, 16, True, 2, max_steps=3,
                             log=lambda m: None)
    assert capped["train"]["count"] == 6
    last = tm.prepare_data(_Tok(), config, _tmp(), None, 16, False, 1, log=lambda m: None)
    assert last["train"]["trained_tokens"] == last["train"]["count"]
    for cfg, (seq, batch), why in (({"vocab_size": 50}, (16, 1), "outside the model's vocabulary"),
                                   (config, (100000, 2), "fewer than one batch"),
                                   ({}, (16, 1), "no vocab_size")):
        try:
            tm.prepare_data(_Tok(), cfg, _tmp(), None, seq, True, batch, log=lambda m: None)
            raise AssertionError("expected TrainError")
        except tm.TrainError as exc:
            assert why in str(exc)


def test_the_training_files_set_lora_and_the_lengths():
    """The training files set LoRA and the lengths."""
    run_dir, data_dir = _tmp(), _tmp()
    (run_dir / "nntr_config.json").write_text(json.dumps(
        {"model_file_name": "m.bin", "max_seq_len": 32, "lora_clip_grad_by_norm": 1.0}),
        encoding="utf-8")
    data = {"full_seq_loss": True, "vocab_size": 100, "train": {"file": "train.tokens",
                                                                 "count": 4}, "valid": None}
    opts = dict(tm.DEFAULTS, targets=["wq", "wv"], seq_len=64)
    train = tm.write_train_files(run_dir, data_dir, data, opts)
    nntr = json.loads((data_dir / "nntr_config.json").read_text(encoding="utf-8"))
    assert nntr["lora_rank"] == 8 and nntr["lora_alpha"] == 16
    assert nntr["lora_target"] == ["wq", "wv"] and nntr["lora_train_norms"] is False
    assert nntr["init_seq_len"] == 64 and nntr["max_seq_len"] == 64
    assert "lora_clip_grad_by_norm" not in nntr
    assert train["full_seq_loss"] and train["resume"] == "" and train["valid"] is None
    adapter = _tmp() / "old.bin"
    adapter.write_bytes(b"\0" * 8)
    train = tm.write_train_files(run_dir, data_dir, data, dict(opts, clip_grad=0.5), adapter)
    nntr = json.loads((data_dir / "nntr_config.json").read_text(encoding="utf-8"))
    assert nntr["lora_clip_grad_by_norm"] == 0.5 and train["resume"] == "resume.lora"
    assert (data_dir / "resume.lora").read_bytes() == b"\0" * 8
    tm.write_train_files(run_dir, data_dir, data, opts)
    assert not (data_dir / "resume.lora").exists()


# ------------------------------------------------------------------ runner
def test_the_runner_trains_the_generated_class_from_its_header():
    """The runner trains the generated class from its header."""
    tmp = _tmp()
    header = tmp / "my_causallm.h"
    header.write_text("namespace causallm {\nclass MyCausalLM : public CausalLM {\n};\n}\n",
                      encoding="utf-8")
    review = {"model": "org/my", "classes": {"causallm": "MyCausalLM"},
              "files": {"my_causallm.h": str(header)}}
    src = tm.train_runner_source(review)
    assert '#include "my_causallm.h"' in src and "std::make_unique<causallm::MyCausalLM>" in src
    assert "$" not in src
    for needed in ("initializeForTraining", "load_weight_lora", "save_weight_lora",
                   "MODE_TRAIN", "WORKBENCH_LORA_LAYOUT", "WORKBENCH_TRAIN_DONE",
                   "g_causal_lm_eval_stats"):
        assert needed in src, needed
    assert "os << '\\\\' << c;" in src and 'os << "\\\\n";' in src   # C++ escapes survive
    for broken, why in (({"classes": {}}, "names no CausalLM class"),
                        (dict(review, files={}), "no generated header")):
        try:
            tm.train_runner_source(broken)
            raise AssertionError("expected TrainError")
        except tm.TrainError as exc:
            assert why in str(exc)


LAYOUT = [{"name": "layer0_wq:loraA", "dim": [1, 1, 64, 8], "len": 512},
          {"name": "layer0_wq:loraB", "dim": [1, 1, 8, 64], "len": 512}]


def _output(losses, epochs=1, error=""):
    steps = "".join(f"#1/{epochs} [          {i}          ]  ( Training Loss: {x} )\r"
                    for i, x in enumerate(losses))
    done = (json.dumps({"error": error, "peak_rss_kb": 1000}) if error
            else json.dumps({"epochs": epochs, "train_ms": 400.0, "peak_rss_kb": 2048000}))
    return ("WORKBENCH_LORA_LAYOUT " + json.dumps(LAYOUT) + "\n"
            + 'WORKBENCH_TRAIN_START {"load_ms": 50, "rss_kb": 10, "train_windows": 4}\n'
            + steps + "#1/1 - Training Loss: 2.0\n"
            + 'WORKBENCH_TRAIN_EPOCH {"epoch": 1, "train_loss": 2.0, "steps": 4,'
              ' "epoch_ms": 400.0}\n'
            + "WORKBENCH_TRAIN_DONE " + done + "\n")


def test_the_output_gives_every_step_the_epochs_and_the_result():
    """The output gives every step, the epochs and the result."""
    parsed = tm.parse_train(_output([3.0, 2.5, 2.0, 1.5]))
    assert [s["step"] for s in parsed["steps"]] == [1, 2, 3, 4]
    assert parsed["steps"][0] == {"epoch": 1, "epochs": 1, "step": 1, "loss": 3.0}
    assert parsed["layout"] == LAYOUT and parsed["epochs"][0]["train_loss"] == 2.0
    start, done = parsed["start"] or {}, parsed["done"] or {}
    assert start["load_ms"] == 50 and done["epochs"] == 1
    summary = tm.summarize(parsed, 1, 64)
    assert summary["first_loss"] == 3.0 and summary["last_loss"] == 1.5
    assert summary["min_loss"] == 1.5 and summary["nan_step"] is None
    assert summary["ms_per_step"] == 100.0 and summary["tokens_per_s"] == 640.0
    assert summary["avg_steps"] == 1 and summary["start_avg_loss"] == 3.0
    assert tm._loss_change(summary) == "3.0000 -> 1.5000"
    # A longer run: the averages of its first and last steps (a fifth each, at most 10).
    longer = tm.summarize(tm.parse_train(_output([4.0] * 4 + [2.0] * 12 + [1.0, 0.5, 1.0, 1.5])),
                          1, 64)
    assert longer["avg_steps"] == 4 and longer["start_avg_loss"] == 4.0
    assert longer["end_avg_loss"] == 1.0 and longer["last_loss"] == 1.5
    assert "(the averages of the first and last 4 steps)" in tm._loss_change(longer)
    nan = tm.summarize(tm.parse_train(_output([3.0, "nan", "-nan"])), 1, 64)
    assert nan["nan_step"] == 2 and nan["last_loss"] == 3.0
    assert tm.parse_step("#1/2 - Training Loss: 2.0") is None
    failed = tm.parse_train("WORKBENCH_TRAIN_DONE {not json")
    assert (failed["done"] or {})["error"].startswith("unreadable result line")


def test_the_adapter_must_have_exactly_the_bytes_of_its_layout():
    """The adapter must have exactly the bytes of its layout."""
    assert tm.check_adapter(LAYOUT, 1024 * 4) == ""
    assert "does not match this graph" in tm.check_adapter(LAYOUT, 1024 * 4 - 4)
    assert "no adapter layout" in tm.check_adapter(None, 0)


QWEN3_06B = {"hidden_size": 1024, "intermediate_size": 3072, "num_hidden_layers": 28,
             "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128,
             "vocab_size": 151936, "tie_word_embeddings": True}


def test_the_memory_estimate_grows_with_the_batch_and_the_sequence():
    """The memory estimate grows with the batch and the sequence."""
    weights = int(2.4e9)                                   # Qwen3-0.6B in FP32
    small = tm.train_memory_needed(QWEN3_06B, weights, 64, 1, True)
    assert 2 * weights < small < 3 * weights + rm.RUN_OVERHEAD   # loading holds two copies
    assert tm.train_memory_needed(QWEN3_06B, weights, 512, 1, True) > small
    assert tm.train_memory_needed(QWEN3_06B, weights, 512, 4, True) > \
        tm.train_memory_needed(QWEN3_06B, weights, 512, 1, True)
    assert tm.train_memory_needed(QWEN3_06B, weights, 512, 4, False) < \
        tm.train_memory_needed(QWEN3_06B, weights, 512, 4, True)
    opts = {"seq_len": 2048, "batch_size": 8}
    with _patched(rm, memory_limit=lambda memory: (4 << 30, "Docker")):
        try:
            tm.check_train_memory("m", QWEN3_06B, weights, opts, True, None)
            raise AssertionError("expected TrainError")
        except tm.TrainError as exc:
            assert "needs about" in str(exc) and "smaller batch" in str(exc)
    lines = []
    with _patched(rm, memory_limit=lambda memory: (6 * 10 ** 9, "Docker")):  # need ~5.2 GB
        tm.check_train_memory("m", QWEN3_06B, weights, {"seq_len": 64, "batch_size": 1}, True,
                              None, lines.append)
    assert lines and lines[0].startswith("Memory is tight")


# ------------------------------------------------------------------- gates
READY = {"status": "ready", "loss": "full_sequence", "lora_targets": ["wq", "wv"]}


def test_training_waits_for_verify_and_readiness():
    """Training waits for verify and readiness."""
    review = {"files": {}, "files_hash": "h1", "verify": {"status": "passed"}}
    review["verify"]["files_hash"] = verify.current_verify_hash(review)
    cases = [
        (dict(review, verify={"status": "not_run"}), "verify the model"),
        (dict(review), "check its training readiness"),
        (dict(review, training_readiness=dict(READY, files_hash="old")), "readiness first"),
        (dict(review, training_readiness={"status": "ready", "files_hash": "h1"}),
         "readiness again"),
        (dict(review, training_readiness={"status": "blocked", "files_hash": "h1",
                                          "summary": "causal_conv1d has no backward"}),
         "causal_conv1d has no backward"),
    ]
    ready = dict(review, training_readiness=dict(READY, files_hash="h1"))
    checked = {"status": "passed", "files_hash": review["verify"]["files_hash"], "runner_hash": ""}
    cases += [
        (ready, "check a training step against PyTorch first"),
        (dict(ready, verify_train=dict(checked, status="mismatch")), "against PyTorch first"),
        (dict(ready, verify_train=dict(checked, runner_hash="old")), "the training runner changed"),
    ]
    for case, why in cases:
        try:
            tm.gates(case)
            raise AssertionError("expected CodegenError")
        except cg.CodegenError as exc:
            assert why in str(exc), (why, str(exc))
    assert tm.gates(ready, training_check=False)["loss"]
    assert tm.gates(dict(ready, verify_train=checked))["loss"]


def test_options_take_the_defaults_and_only_targets_the_graph_adapts():
    """Options take the defaults and only targets the graph adapts."""
    opts = tm.resolve_options(READY, epochs=None, lr=3e-4)
    assert opts["targets"] == ["wq", "wv"] and opts["lr"] == 3e-4 and opts["rank"] == 8
    assert tm.resolve_options(READY, targets=["wv"])["targets"] == ["wv"]
    for ready, kwargs, why in ((READY, {"targets": ["ffn_up"]}, "not in this model's graph"),
                               (dict(READY, lora_targets=[]), {}, "no LoRA targets"),
                               (READY, {"seq_len": 0}, "seq_len must be at least 1"),
                               (READY, {"lr": float("nan")}, "learning rate")):
        try:
            tm.resolve_options(ready, **kwargs)
            raise AssertionError("expected TrainError")
        except tm.TrainError as exc:
            assert why in str(exc)


def test_every_step_reaches_progress_and_some_reach_the_log():
    """Every step reaches progress and some reach the log."""
    lines, steps = [], []
    out = tm.step_log(lines.append, steps.append, 3)
    for line in tm.parse_train(_output([4.0, 3.0, 2.0, 1.0, "nan"]))["steps"]:
        out(f"#1/1 [ {line['step'] - 1} ]  ( Training Loss: {line['loss']} )")
    out("WORKBENCH_LORA_LAYOUT []")
    out("  ")
    out("compiled")
    assert [s["index"] for s in steps] == [1, 2, 3, 4, 5]
    assert [x.split(":")[0] for x in lines] == ["  step 1 (epoch 1/1)", "  step 3 (epoch 1/1)",
                                                "  step 5 (epoch 1/1)", "compiled"]


# -------------------------------------------------------------- whole run
# pylint: disable-next=too-few-public-methods
class _Executor:
    """A Docker executor stand-in: copying into the volume succeeds, and the
    run's adapter (adapter_bytes of it) appears when it is copied back."""

    def __init__(self, root, adapter_bytes=4096):
        self.root = root
        self.adapter_bytes = adapter_bytes
        self.paths = {}
        self.scripts = []
        owner = self

        # pylint: disable-next=too-few-public-methods
        class Host:
            """The stand-in host."""
            volume = "nntr-wb-vol"

            @staticmethod
            def exec(script, *_args, **_kwargs):
                """Record the script; for the adapter copy, write the adapter."""
                owner.scripts.append(script)
                if "lora_adapter.bin" in script and owner.adapter_bytes is not None:
                    for token, path in owner.paths.items():
                        if token in script:
                            path.mkdir(parents=True, exist_ok=True)
                            (path / "lora_adapter.bin").write_bytes(
                                b"\1" * owner.adapter_bytes)
                return 0, ""
        self.host = Host()

    def live(self, path):
        """A token for the host path, so the adapter copy can find it."""
        token = f"/wb/p{len(self.paths)}"
        self.paths[token] = Path(path)
        return token


def _trainable_review(bank):
    review = tcc._olmo_review(bank)
    path = Path(review["review_path"])
    data = json.loads(path.read_text(encoding="utf-8"))
    data["verify"] = {"status": "passed", "files_hash": verify.current_verify_hash(review)}
    data["training_readiness"] = dict(READY, files_hash=data["files_hash"])
    data["verify_train"] = {"status": "passed", "files_hash": verify.current_verify_hash(review),
                            "runner_hash": tm.runner_hash(review)}
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _train(path, output, adapter_bytes=4096, **kwargs):
    weights = _tmp()
    (weights / "config.json").write_text(json.dumps({"vocab_size": 100}), encoding="utf-8")
    seen = {}

    def fake_stream(args, *_args, **_kwargs):
        seen["args"] = args
        log = _args[1] if len(_args) > 1 else _kwargs.get("log")
        for line in output.replace("\r", "\n").splitlines():
            log(line)
        return 0, output

    def fake_convert(_review, _model_dir, run_dir, *_args, **_kwargs):
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir / "nntr.bin"

    def fake_prepare(_review, _model_dir, run_dir, _bin, _tokens):
        (run_dir / "nntr_config.json").write_text(
            json.dumps({"model_file_name": "nntr.bin", "tokenizer_file": "tokenizer.json",
                        "max_seq_len": 32}), encoding="utf-8")

    executor = {}

    def make_executor(root, *_a):
        executor["ex"] = _Executor(root, adapter_bytes)
        return executor["ex"]
    lines = []
    with (
        _patched(dh, daemon_status=lambda: (True, "Docker 29"), stream=fake_stream),
        _patched(verify, DockerExecutor=make_executor),
        _patched(rm, find_model_dir=lambda r, hint=None: weights,
                 convert_weights=fake_convert, prepare_run_dir=fake_prepare,
                 bundle=lambda review, ex, log, t, kind="run", source=None: (Path("d"), "abc"),
                 load_image=lambda review, deploy, digest, log: "nntr-workbench-run:m-train-abc",
                 stage_model=lambda ex, rd, slug, log: "/work/models/m"),
        _patched(tm, load_tokenizer=lambda model_dir: _Tok(),
                 check_train_memory=lambda *a, **k: (0, 0, "")),
    ):
        review = tm.train_generated(path, seq_len=16, log=lines.append, **kwargs)
    return review, seen, executor["ex"], lines


def test_a_whole_training_run_records_the_loss_and_keeps_the_adapter():
    """A whole training run records the loss and keeps the adapter."""
    bank = tc._bank_copy()
    path = _trainable_review(bank)
    steps = []
    with tcc._env(WORKBENCH_CODE_BANK=str(bank.path)):
        review, seen, ex, lines = _train(path, _output([3.0, 2.5, 2.0, 1.5]),
                                         progress=steps.append)
    rec = review["train"]
    assert rec["ok"], rec["error"]
    assert [s[2] for s in rec["steps"]] == [3.0, 2.5, 2.0, 1.5] and len(steps) == 4
    assert rec["summary"]["last_loss"] == 1.5 and rec["config"]["loss"] == "full_sequence"
    assert rec["config"]["targets"] == ["wq", "wv"] and rec["layout_tensors"] == 2
    adapter = Path(rec["adapter"]["path"])
    assert adapter.is_file() and adapter.parent.parent.name == "runs"
    sidecar = json.loads((adapter.parent / "lora_adapter.json").read_text(encoding="utf-8"))
    assert sidecar["tensors"] == LAYOUT and sidecar["bytes"] == 4096 and sidecar["complete"]
    assert (adapter.parent / "report.json").is_file() and (adapter.parent / "output.log").is_file()
    args = seen["args"]
    slug = review.get("slug") or Path(review["out_dir"]).name
    assert args[:4] == ["run", "--rm", "--name", tm.container_name(slug)]
    assert "readonly" not in " ".join(args)                         # the adapter is written
    assert args[-3:] == ["/work/models/m", f"/work/train/{slug}", f"/work/train/{slug}/out"]
    assert any("rm -rf /work/train/" in s for s in ex.scripts)
    data_dir = Path(review["out_dir"]) / "train" / "data"
    train = json.loads((data_dir / "train.json").read_text(encoding="utf-8"))
    assert train["seq_len"] == 16 and train["vocab_size"] == 100 and train["full_seq_loss"]
    assert any(line.startswith("Trained 4 step(s)") for line in lines)
    assert review["trains"][0]["id"] == rec["id"] and "steps" not in review["trains"][0]


def test_a_run_that_diverges_or_saves_the_wrong_adapter_fails():
    """A run that diverges or saves the wrong adapter fails."""
    bank = tc._bank_copy()
    path = _trainable_review(bank)
    with tcc._env(WORKBENCH_CODE_BANK=str(bank.path)):
        rec = _train(path, _output([3.0, "nan"]))[0]["train"]
        assert not rec["ok"] and "NaN at step 2" in rec["error"]
        assert rec["adapter"]["complete"] is False
        rec = _train(path, _output([3.0]), adapter_bytes=100)[0]["train"]
        assert not rec["ok"] and "does not match this graph" in rec["error"]
        rec = _train(path, _output([3.0]), adapter_bytes=None)[0]["train"]
        assert not rec["ok"] and rec["error"] == "the run saved no adapter"
        rec = _train(path, _output([], error="no layer named wq"))[0]["train"]
        assert not rec["ok"] and rec["error"] == "no layer named wq"
        rec = _train(path, _output([], error="std::bad_alloc"))[0]["train"]
        assert rec["error"].startswith("training ran out of memory")
        review = cg.load_review(path)
        assert len(review["trains"]) == 5 and len({t["id"] for t in review["trains"]}) == 5
        runs = Path(review["out_dir"]) / "train" / "runs"
        assert len([p for p in runs.iterdir() if p.is_dir()]) == tm.KEEP_ADAPTER_RUNS


def test_the_train_action_passes_its_options_and_reports_the_result():
    """The train action passes its options and reports the result."""
    bank = tc._bank_copy()
    path = str(_trainable_review(bank))
    got = {}

    def fake_train(review_path, **kwargs):
        got.update(kwargs, review_path=review_path)
        kwargs["progress"]({"epoch": 1, "epochs": 1, "step": 1, "loss": 2.0, "index": 1})
        review = cg.load_review(review_path)
        review["train"] = {"ok": True, "device": "this PC", "summary": {"steps": 1},
                           "epochs": [{"epoch": 1, "train_loss": 2.0, "valid_loss": None}],
                           "adapter": {"path": "a.bin"}}
        return review
    with tcc._env(WORKBENCH_CODE_BANK=str(bank.path)), \
            _patched(cr, docker_ready=lambda kind, step: None), \
            _patched(tm, train_generated=fake_train):
        code, events = tps._events(lambda: cr.main(
            [path, "train", "--epochs", "2", "--targets", "wq, wv", "--seq-len", "32",
             "--steps", "5"]))
    assert code == 0, events
    assert got["epochs"] == 2 and got["targets"] == ["wq", "wv"] and got["seq_len"] == 32
    assert got["max_steps"] == 5 and got["learning_rate"] is None and got["data_path"] is None
    kinds = [e["event"] for e in events]
    assert "train_progress" in kinds and kinds.count("train_status") == 2
    assert [e for e in events if e["event"] == "train_status"][-1]["status"] == "done"

    def failing(_review_path, **_kwargs):
        raise rm.RunError("NO_WEIGHTS: the weights of x are not on this computer yet")
    with tcc._env(WORKBENCH_CODE_BANK=str(bank.path)), \
            _patched(cr, docker_ready=lambda kind, step: None), \
            _patched(tm, train_generated=failing):
        code, events = tps._events(lambda: cr.main([path, "train"]))
    assert code == 1
    assert [e for e in events if e["event"] == "train_status"][-1]["status"] == "no_weights"
