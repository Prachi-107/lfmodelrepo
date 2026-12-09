# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.

##
# @file train_model.py
# @brief LoRA fine-tuning of a verified generated model with its real weights, in Docker.
# @author prachi-t17 <prachi.t@samsung.com>

# This module holds one whole workbench step, kept together on purpose.
# pylint: disable=too-many-lines

"""
LoRA fine-tuning of a verified generated model with its real weights, in
Docker, on a checkout with nntrainer's training API (b-saianirud's
npu-lora-htp-training branch: Transformer::initializeForTraining /
load_weight_lora / train / save_weight_lora).

    gates     Verify passed on the current files, and the Training readiness
              check (knowledge/training_readiness.py) says "ready" for them
    data      tokenized on the host with the model's own Hugging Face
              tokenizer and packed into windows of seq_len tokens
              (train_data.prepare_data): every position is a next-token target with the
              full-sequence loss (tied embeddings, causal_lm_loss), else the
              one token after each window (untied lm_head, cross_softmax,
              which reads the last row: no padding there)
    runner    train_<slug>.cpp (TRAIN_RUNNER), modelled on upstream
              Applications/CausalLM/train_qwen3_lora.cpp but for any generated
              class; built and bundled like Run's runner
              (generated/<slug>/deploy/linux-x86_64-train)
    weights   the base model converted by the generated weight_converter.py,
              shared with Run (generated/<slug>/run/model, staged once in the
              Docker volume)
    run       `docker run` with the volume writable: the base weights from
              /work/models/<slug>, the training files from /work/train/<slug>,
              the adapter written to /work/train/<slug>/out and copied to
              generated/<slug>/train/runs/<id>/
    adapter   lora_adapter.bin is raw FP32 loraA / loraB in graph order with no
              header, so lora_adapter.json records the layout the runner
              printed (WORKBENCH_LORA_LAYOUT) and is checked against the size
    record    review.json "train" (the last run: config, data, per-step loss,
              epochs, adapter) and "trains" (the history)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shlex
import shutil
from datetime import datetime, timezone
from pathlib import Path
from string import Template
from typing import Callable, List, Optional, Sequence, Tuple

from . import docker_host
from . import run_model as rm
from . import verify
from .codegen import CodegenError, config_for_upstream, load_review
# The data preparation lives in train_data.py, which needs nothing from the
# workbench: the training export ships it as prepare_data.py. Its names stay
# reachable here.
from .train_data import (  # pylint: disable=unused-import
    DEFAULTS, MIN_WINDOWS_FOR_VALID, SAMPLE_TEXT, TrainError, encode_records, load_tokenizer,
    pack_windows, prepare_data, read_records, resolve_options, split_valid, text_config,
    write_train_files, write_windows)

Log = Callable[[str], None]
Progress = Callable[[dict], None]

KEEP_TRAINS = 20            # review.json "trains" entries
KEEP_ADAPTER_RUNS = 5       # train/runs/<id> folders (each holds an adapter)
KEEP_STEPS = 20000          # per-step losses kept in a record
TRAIN_TIMEOUT = 6 * 3600


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------- memory
# Training holds the FP32 weights, and during load_weight_lora a second copy
# in the throwaway base graph it reads the checkpoint into; then per decoder
# layer the activations kept for the backward pass (mha_core caches the
# RoPE'd Q, K and the attention weights) and the logits with their gradient.
LOAD_COPIES = 2.0


# pylint: disable-next=too-many-locals  # one per config size
def train_memory_needed(config: dict, weights: int, seq_len: int, batch: int,
                        full_seq: bool) -> int:
    """Estimated peak memory of a training run in bytes (an estimate, calibrated
    on real runs only roughly: the run reports its real peak)."""
    cfg = text_config(config_for_upstream(config)[0])
    hidden = int(cfg.get("hidden_size") or 0)
    inter = int(cfg.get("intermediate_size") or 4 * hidden)
    layers = int(cfg.get("num_hidden_layers") or 0)
    heads = int(cfg.get("num_attention_heads") or 1)
    kv_heads = int(cfg.get("num_key_value_heads") or heads)
    head_dim = int(cfg.get("head_dim") or (hidden // heads if heads else 0))
    vocab = int(cfg.get("vocab_size") or 0)
    tokens = batch * seq_len
    per_layer = (tokens * (16 * hidden + 6 * inter + 3 * heads * head_dim + 2 * kv_heads * head_dim)
                 + 2 * batch * heads * seq_len * seq_len)
    logits = 3 * (tokens if full_seq else batch) * vocab
    activations = 4 * (layers * per_layer + logits)
    return int(max(LOAD_COPIES * weights, rm.WEIGHT_FACTOR * weights + activations)
               + rm.RUN_OVERHEAD)


# pylint: disable-next=too-many-arguments
def check_train_memory(model: str, config: dict, weights: int, opts: dict, full_seq: bool,
                       memory: Optional[str], log: Log = print) -> Tuple[int, int, str]:
    """Will the training run fit? Raises TrainError when the estimate exceeds the limit."""
    need = train_memory_needed(config, weights, int(opts["seq_len"]), int(opts["batch_size"]),
                               full_seq) if weights else 0
    limit, where = rm.memory_limit(memory)
    if need and limit:
        if need > limit:
            raise TrainError(
                f"training {model} needs about {rm.gib(need)} of memory (estimate), but {where}"
                f" allows {rm.gib(limit)}. Use a shorter sequence length or a smaller batch. "
                + rm.memory_advice(memory))
        if need > rm.TIGHT_MEMORY * limit:
            log(f"Memory is tight: training needs about {rm.gib(need)} (estimate) and {where}"
                f" allows {rm.gib(limit)}.")
    return need, limit, where


# ------------------------------------------------------------------- runner
# A raw string: the C++ below is exactly what is compiled.
TRAIN_RUNNER = Template(r"""
// Generated by the Agentic AI Workbench (knowledge/train_model.py) -- do not edit.
// LoRA fine-tuning of $cls ($model) with nntrainer's training API, modelled on
// upstream Applications/CausalLM/train_qwen3_lora.cpp but for any generated
// model: the workbench tokenizes and packs the data on the host (train.json and
// *.tokens next to it), this program only trains. It prints the adapter's
// tensors in file order (WORKBENCH_LORA_LAYOUT), one WORKBENCH_TRAIN_EPOCH line
// per epoch and a last WORKBENCH_TRAIN_DONE line; nntrainer itself prints the
// loss of every step ("#1/2 [ 7 ] ( Training Loss: 2.31 )"). Built against the
// profiling build (-DPROFILE=1) it also prints the time of every layer's
// forward, calcDerivative and calcGradient. With a "verify" object in
// train.json (knowledge/verify_train.py, on the tiny fixture) it also prints
// every fully_connected layer, saves the adapter before training and after
// every epoch, and lists the weights other than LoRA's that got a gradient.
#include "$header"

#include <causal_lm_loss.h>
#include <dataset.h>
#include <layer_context.h>
#ifdef PROFILE
#include <profiler.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

std::string escape(const std::string &s) {
  std::ostringstream os;
  for (unsigned char c : s) {
    switch (c) {
    case '"':
    case '\\':
      os << '\\' << c;
      break;
    case '\n':
      os << "\\n";
      break;
    case '\r':
      os << "\\r";
      break;
    case '\t':
      os << "\\t";
      break;
    default:
      if (c < 0x20)
        os << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c) << std::dec;
      else
        os << c;
    }
  }
  return os.str();
}

// A JSON number, or null for NaN / infinity (JSON has neither).
std::string num(double v) {
  if (!std::isfinite(v))
    return "null";
  std::ostringstream os;
  os << std::setprecision(9) << v;
  return os.str();
}

double msSince(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

// VmRSS (now) or VmHWM (peak) of this process in kB, -1 when unknown.
long statusKb(const char *key) {
  std::ifstream f("/proc/self/status");
  const std::string k = std::string(key) + ":";
  std::string line;
  while (std::getline(f, line))
    if (line.compare(0, k.size(), k) == 0)
      return std::atol(line.c_str() + k.size());
  return -1;
}

#ifdef PROFILE
// Total time of every profiled event (per layer and op: forward, calcDeriv,
// calcGrad; per layer type), over the whole training run.
class TrainListener : public nntrainer::profile::ProfileListener {
public:
  void notify(nntrainer::profile::PROFILE_EVENT event,
              const std::shared_ptr<nntrainer::profile::ProfileEventData> data) override {
    if (event != nntrainer::profile::EVENT_TIME_END)
      return;
    auto it = index.find(data->event_str);
    if (it == index.end()) {
      it = index.emplace(data->event_str, stats.size()).first;
      stats.emplace_back(data->event_str, Stat{});
    }
    Stat &s = stats[it->second].second;
    const long long us = data->duration.count();
    s.n += 1;
    s.sum += us;
    s.mn = s.n == 1 ? us : std::min(s.mn, us);
    s.mx = std::max(s.mx, us);
  }
  void reset(const int, const std::string &) override {}
  const std::chrono::microseconds result(const int) override {
    return std::chrono::microseconds(0);
  }
  void report(std::ostream &out) const override {
    // per key in first-seen order: L <key> <calls> <us> <min us> <max us>
    for (const auto &[key, s] : stats)
      out << "L\t" << key << '\t' << s.n << '\t' << s.sum << '\t' << s.mn << '\t' << s.mx
          << "\n";
  }

private:
  struct Stat {
    long long n = 0, sum = 0, mn = 0, mx = 0;
  };
  std::unordered_map<std::string, size_t> index;
  std::vector<std::pair<std::string, Stat>> stats;
};
#endif

// Pre-packed windows: inputs [count][seq_len] token ids, then the labels --
// [count][seq_len] next-token ids (-1: no loss) for the full-sequence loss, or
// [count] ids of the one token after each window for cross_softmax (expanded
// to a one-hot row here).
struct Windows {
  std::vector<int32_t> inputs, labels;
  unsigned int count = 0, seq_len = 0, vocab = 0;
  bool full_seq = true, shuffle = true;
  std::vector<size_t> order;
  size_t cursor = 0;
  std::mt19937 rng;

  void load(const std::string &path, const causallm::json &spec, unsigned int s,
            unsigned int v, bool full, unsigned int seed, bool shuf) {
    count = spec["count"].get<unsigned int>();
    seq_len = s;
    vocab = v;
    full_seq = full;
    shuffle = shuf;
    rng.seed(seed);
    inputs.resize(static_cast<size_t>(count) * s);
    labels.resize(full ? static_cast<size_t>(count) * s : count);
    std::ifstream f(path, std::ios::binary);
    if (!f)
      throw std::runtime_error("cannot open " + path);
    f.read(reinterpret_cast<char *>(inputs.data()), inputs.size() * sizeof(int32_t));
    f.read(reinterpret_cast<char *>(labels.data()), labels.size() * sizeof(int32_t));
    if (!f)
      throw std::runtime_error(path + " is shorter than train.json says");
    for (int32_t id : inputs)
      if (id < 0 || static_cast<unsigned int>(id) >= vocab)
        throw std::runtime_error(path + ": token id outside the vocabulary");
    for (int32_t id : labels)
      if ((id < 0 && !full) || (id >= 0 && static_cast<unsigned int>(id) >= vocab))
        throw std::runtime_error(path + ": label outside the vocabulary");
    order.resize(count);
    std::iota(order.begin(), order.end(), 0);
    reshuffle();
  }

  void reshuffle() {
    if (shuffle)
      std::shuffle(order.begin(), order.end(), rng);
    cursor = 0;
  }

  // ml::train GENERATOR callback: one window per call; *last after the
  // epoch's last one (then the next epoch starts, reshuffled).
  int next(float **input, float **label, bool *last) {
    const size_t i = order[cursor];
    const int32_t *in = inputs.data() + i * seq_len;
    for (unsigned int k = 0; k < seq_len; ++k)
      input[0][k] = static_cast<float>(in[k]);
    if (full_seq) {
      const int32_t *lab = labels.data() + i * seq_len;
      for (unsigned int k = 0; k < seq_len; ++k)
        label[0][k] = static_cast<float>(lab[k]);
    } else {
      std::fill(label[0], label[0] + vocab, 0.0f);
      label[0][labels[i]] = 1.0f;
    }
    ++cursor;
    *last = cursor >= order.size();
    if (*last)
      reshuffle();
    return 0; // ML_ERROR_NONE
  }
};

int windowsCb(float **input, float **label, bool *last, void *data) {
  return static_cast<Windows *>(data)->next(input, label, last);
}

// The adapter's tensors in the order save_weight_lora() writes them (the
// same visit and filter), with their sizes: the workbench checks the file
// against this before it is ever loaded.
std::string loraLayout(causallm::$cls &model) {
  std::ostringstream os;
  os << "[";
  bool first = true;
  std::function<void(ml::train::Layer &, nntrainer::RunLayerContext &, void *)> visit =
    [&](ml::train::Layer &l, nntrainer::RunLayerContext &context, void *) {
      if (l.getType() != "fully_connected")
        return;
      for (auto &w : context.getWeights()) {
        const std::string &name = w->getName();
        if (name.find(":loraA") == std::string::npos && name.find(":loraB") == std::string::npos)
          continue;
        const auto d = w->getVariableRef().getDim();
        os << (first ? "" : ",") << "{\"name\":\"" << escape(name) << "\",\"dim\":["
           << d.batch() << "," << d.channel() << "," << d.height() << "," << d.width()
           << "],\"len\":" << d.getDataLen() << "}";
        first = false;
      }
    };
  model.forEachLayer(visit, nullptr);
  os << "]";
  return os.str();
}

bool isLora(const std::string &name) {
  return name.find(":loraA") != std::string::npos || name.find(":loraB") != std::string::npos;
}

// Verify mode: every fully_connected layer in graph order with its weight's
// [in, out] and whether it has LoRA (the workbench maps them onto the Hugging
// Face model's Linear layers), loraB drawn from N(0, b_std) when b_std > 0 (it
// loads as zeros, and then the first step could not reach loraA), and the
// adapter as training starts (lora_initial.bin).
void verifyPrepare(causallm::$cls &model, const causallm::json &vf, const std::string &out) {
  const float b_std = vf.value("b_std", 0.0f);
  std::mt19937 rng(vf.value("seed", 7u));
  std::normal_distribution<float> normal(0.0f, b_std > 0.0f ? b_std : 1.0f);
  std::ostringstream os;
  os << "[";
  bool first = true;
  std::function<void(ml::train::Layer &, nntrainer::RunLayerContext &, void *)> visit =
    [&](ml::train::Layer &l, nntrainer::RunLayerContext &context, void *) {
      if (l.getType() != "fully_connected")
        return;
      bool lora = false;
      std::string dim = "null";
      for (auto &w : context.getWeights()) {
        const std::string &name = w->getName();
        if (isLora(name)) {
          lora = true;
          if (b_std > 0.0f && name.find(":loraB") != std::string::npos) {
            nntrainer::Tensor &t = w->getVariableRef();
            float *p = t.getData<float>();
            for (size_t i = 0; i < t.size(); ++i)
              p[i] = normal(rng);
          }
        } else if (name.size() > 7 && name.compare(name.size() - 7, 7, ":weight") == 0) {
          const auto d = w->getVariableRef().getDim();
          dim = "[" + std::to_string(d.height()) + "," + std::to_string(d.width()) + "]";
        }
      }
      os << (first ? "" : ",") << "{\"name\":\"" << escape(l.getName()) << "\",\"weight\":" << dim
         << ",\"lora\":" << (lora ? "true" : "false") << "}";
      first = false;
    };
  model.forEachLayer(visit, nullptr);
  os << "]";
  std::cout << "WORKBENCH_FC_LAYOUT " << os.str() << std::endl;
  model.save_weight_lora(out + "/lora_initial.bin");
}

// The weights other than LoRA's that have a gradient (none, when only the
// adapter trains: save_weight_lora keeps loraA / loraB and nothing else).
std::string trainableOthers(causallm::$cls &model) {
  std::ostringstream os;
  os << "[";
  bool first = true;
  std::function<void(ml::train::Layer &, nntrainer::RunLayerContext &, void *)> visit =
    [&](ml::train::Layer &, nntrainer::RunLayerContext &context, void *) {
      for (auto &w : context.getWeights()) {
        if (!w->hasGradient() || isLora(w->getName()))
          continue;
        os << (first ? "" : ",") << "\"" << escape(w->getName()) << "\"";
        first = false;
      }
    };
  model.forEachLayer(visit, nullptr);
  os << "]";
  return os.str();
}

struct EpochState {
  causallm::$cls *model = nullptr;
  std::string adapter, out_dir;
  bool every_epoch = false; // verify mode: lora_epoch<N>.bin per epoch
  unsigned int epoch = 0;
  std::chrono::steady_clock::time_point start, epoch_start;
};

void onEpoch(void *data) {
  auto *st = static_cast<EpochState *>(data);
  ++st->epoch;
  const auto train = st->model->getTrainingStats();
  const auto valid = st->model->getValidStats();
  auto &ev = causallm::g_causal_lm_eval_stats;
  std::ostringstream os;
  os << "{\"epoch\":" << st->epoch << ",\"train_loss\":" << num(train.loss)
     << ",\"steps\":" << train.num_iterations;
  if (valid.num_iterations > 0)
    os << ",\"valid_loss\":" << num(valid.loss) << ",\"valid_steps\":" << valid.num_iterations;
  if (ev.tokens)
    os << ",\"valid_tokens\":" << ev.tokens << ",\"valid_nll\":" << num(ev.nll / ev.tokens)
       << ",\"valid_top1\":" << num(static_cast<double>(ev.top1) / ev.tokens)
       << ",\"valid_top5\":" << num(static_cast<double>(ev.top5) / ev.tokens);
  ev.reset();
  os << ",\"epoch_ms\":" << num(msSince(st->epoch_start))
     << ",\"total_ms\":" << num(msSince(st->start)) << ",\"rss_kb\":" << statusKb("VmRSS");
  // Saved every epoch: a run stopped later still leaves the last finished one.
  st->model->save_weight_lora(st->every_epoch ? st->out_dir + "/lora_epoch" +
                                                  std::to_string(st->epoch) + ".bin"
                                              : st->adapter);
  os << "}";
  std::cout << "\nWORKBENCH_TRAIN_EPOCH " << os.str() << std::endl;
  st->epoch_start = std::chrono::steady_clock::now();
}

} // namespace

int main(int argc, char *argv[]) {
  if (argc < 4) {
    std::cerr << "usage: " << argv[0] << " <model_dir> <train_dir> <out_dir>\n";
    return 2;
  }
  const std::string dir = argv[1], tdir = argv[2], out = argv[3];
  try {
    const auto t0 = std::chrono::steady_clock::now();
    causallm::json cfg = causallm::LoadJsonFile(dir + "/config.json");
    causallm::json gen = causallm::json::object();
    if (std::filesystem::exists(dir + "/generation_config.json"))
      gen = causallm::LoadJsonFile(dir + "/generation_config.json");
    causallm::json nntr = causallm::LoadJsonFile(tdir + "/nntr_config.json");
    nntr["tokenizer_file"] = dir + "/" + nntr["tokenizer_file"].get<std::string>();
    const std::string weights = dir + "/" + nntr["model_file_name"].get<std::string>();
    const causallm::json tc = causallm::LoadJsonFile(tdir + "/train.json");
    const bool full = tc["full_seq_loss"].get<bool>();
    const unsigned int seq = tc["seq_len"].get<unsigned int>();
    const unsigned int vocab = tc["vocab_size"].get<unsigned int>();
    const unsigned int seed = tc.value("seed", 42u);
    const bool verify_mode = tc.contains("verify") && tc["verify"].is_object();

    auto model = std::make_unique<causallm::$cls>(cfg, gen, nntr);
    model->initializeForTraining(tc["lr"].get<float>(), tc["epochs"].get<unsigned int>(), full,
                                 tc.value("lr_decay_steps", 0u), tc.value("adam_eps", 0.0f));
    std::cout << "WORKBENCH_LORA_LAYOUT " << loraLayout(*model) << std::endl;
    std::string resume = tc.value("resume", std::string());
    if (!resume.empty())
      resume = tdir + "/" + resume;
    model->load_weight_lora(weights, resume);
    std::filesystem::create_directories(out);
    if (verify_mode)
      verifyPrepare(*model, tc["verify"], out);

    Windows train, valid;
    train.load(tdir + "/" + tc["train"]["file"].get<std::string>(), tc["train"], seq, vocab,
               full, seed, true);
    model->setDataset(ml::train::DatasetModeType::MODE_TRAIN,
                      ml::train::createDataset(ml::train::DatasetType::GENERATOR, windowsCb,
                                               &train));
    if (tc.contains("valid") && tc["valid"].is_object()) {
      valid.load(tdir + "/" + tc["valid"]["file"].get<std::string>(), tc["valid"], seq, vocab,
                 full, seed, false);
      model->setDataset(ml::train::DatasetModeType::MODE_VALID,
                        ml::train::createDataset(ml::train::DatasetType::GENERATOR, windowsCb,
                                                 &valid));
    }
    EpochState st;
    st.model = model.get();
    st.adapter = out + "/lora_adapter.bin";
    st.out_dir = out;
    st.every_epoch = verify_mode;
#ifdef PROFILE
    auto listener = std::make_shared<TrainListener>();
    nntrainer::profile::Profiler::Global().subscribe(listener);
#endif
    std::cout << "WORKBENCH_TRAIN_START {\"load_ms\":" << num(msSince(t0))
              << ",\"rss_kb\":" << statusKb("VmRSS") << ",\"train_windows\":" << train.count
              << ",\"valid_windows\":" << valid.count << "}" << std::endl;
    st.start = st.epoch_start = std::chrono::steady_clock::now();
    model->train(onEpoch, &st);
    if (verify_mode)
      std::cout << "\nWORKBENCH_TRAINABLE " << trainableOthers(*model) << std::endl;
    std::cout << "\nWORKBENCH_TRAIN_DONE {\"epochs\":" << st.epoch
              << ",\"train_ms\":" << num(msSince(st.start))
              << ",\"peak_rss_kb\":" << statusKb("VmHWM") << "}" << std::endl;
#ifdef PROFILE
    nntrainer::profile::Profiler::Global().unsubscribe(listener);
    std::cout << "WORKBENCH_TRAIN_PROFILE_BEGIN" << std::endl;
    listener->report(std::cout);
    std::cout << "WORKBENCH_TRAIN_PROFILE_END" << std::endl;
#endif
  } catch (const std::exception &e) {
    std::cout << "\nWORKBENCH_TRAIN_DONE {\"error\":\"" << escape(e.what())
              << "\",\"peak_rss_kb\":" << statusKb("VmHWM") << "}" << std::endl;
    return 1;
  }
  return 0;
}
""".lstrip("\n"))


def train_runner_source(review: dict) -> str:
    """The C++ training runner of the generated model."""
    cls = (review.get("classes") or {}).get("causallm")
    if not cls:
        raise TrainError("review.json names no CausalLM class")
    header = verify.header_for(review, cls)
    if not header:
        raise TrainError(f"no generated header declares class {cls}")
    return TRAIN_RUNNER.substitute(cls=cls, model=review.get("model", ""), header=header.name)


# -------------------------------------------------------------------- parse
_STEP = re.compile(r"#(\d+)/(\d+)\s*\[\s*(\d+)\s*\]\s*\(\s*Training Loss:\s*([^\s)]+)\s*\)")


def _float(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return float("nan")


def parse_step(line: str) -> Optional[dict]:
    """One step of nntrainer's progress line ("#1/2 [ 7 ] ( Training Loss:
    2.31 )", the step counted from 0 within its epoch), or None."""
    match = _STEP.search(line)
    if not match:
        return None
    return {"epoch": int(match.group(1)), "epochs": int(match.group(2)),
            "step": int(match.group(3)) + 1, "loss": _float(match.group(4))}


def _json_after(line: str, tag: str):
    try:
        return json.loads(line[len(tag):].strip())
    except ValueError:
        return None


def parse_train(text: str) -> dict:
    """The runner's output: the adapter layout, every step's loss, the epochs,
    the start and the end (or the error); in verify mode also every
    fully_connected layer and the non-LoRA weights that had a gradient."""
    res: dict = {"layout": None, "steps": [], "epochs": [], "start": None, "done": None,
                 "fc_layout": None, "trainable": None}
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("WORKBENCH_LORA_LAYOUT "):
            res["layout"] = _json_after(line, "WORKBENCH_LORA_LAYOUT")
        elif line.startswith("WORKBENCH_FC_LAYOUT "):         # verify mode
            res["fc_layout"] = _json_after(line, "WORKBENCH_FC_LAYOUT")
        elif line.startswith("WORKBENCH_TRAINABLE "):         # verify mode
            res["trainable"] = _json_after(line, "WORKBENCH_TRAINABLE")
        elif line.startswith("WORKBENCH_TRAIN_EPOCH "):
            epoch = _json_after(line, "WORKBENCH_TRAIN_EPOCH")
            if epoch is not None:
                res["epochs"].append(epoch)
        elif line.startswith("WORKBENCH_TRAIN_START "):
            res["start"] = _json_after(line, "WORKBENCH_TRAIN_START")
        elif line.startswith("WORKBENCH_TRAIN_DONE "):
            res["done"] = _json_after(line, "WORKBENCH_TRAIN_DONE") or {
                "error": "unreadable result line: " + line[:300]}
        else:
            step = parse_step(line)
            if step:
                res["steps"].append(step)
    return res


#: Steps averaged at each end of a run for its "start" and "end" loss: one step's
#: loss depends on its window's text as much as on the training.
END_STEPS = 10


def _loss_change(summary: dict) -> str:
    """The loss from the start of a run to its end: single steps for a short run,
    else the averages of its first and last steps."""
    if summary.get("avg_steps", 1) <= 1:
        return f"{summary['first_loss']:.4f} -> {summary['last_loss']:.4f}"
    return (f"{summary['start_avg_loss']:.4f} -> {summary['end_avg_loss']:.4f} (the averages of"
            f" the first and last {summary['avg_steps']} steps)")


def summarize(parsed: dict, batch: int, seq_len: int) -> dict:
    """First / last / lowest loss, the averages of the first and last steps
    (END_STEPS, at most a fifth of the run each), the first NaN step, time per
    step and tokens/s."""
    losses = [s["loss"] for s in parsed["steps"]]
    finite = [x for x in losses if math.isfinite(x)]
    ends = min(END_STEPS, max(1, len(finite) // 5))
    nan_step = next((i + 1 for i, x in enumerate(losses) if not math.isfinite(x)), None)
    done = parsed.get("done") or {}
    train_ms = done.get("train_ms") or sum(e.get("epoch_ms") or 0 for e in parsed["epochs"])
    steps = len(losses)
    return {
        "steps": steps,
        "first_loss": finite[0] if finite else None,
        "last_loss": finite[-1] if finite else None,
        "min_loss": min(finite) if finite else None,
        "avg_steps": ends if finite else 0,
        "start_avg_loss": sum(finite[:ends]) / ends if finite else None,
        "end_avg_loss": sum(finite[-ends:]) / ends if finite else None,
        "nan_step": nan_step,
        "train_ms": train_ms or None,
        "ms_per_step": round(train_ms / steps, 1) if train_ms and steps else None,
        "tokens_per_s": round(steps * batch * seq_len * 1000.0 / train_ms, 1)
        if train_ms and steps else None,
        "peak_rss_kb": done.get("peak_rss_kb"),
        "load_ms": (parsed.get("start") or {}).get("load_ms"),
    }


_PROFILE = re.compile(r"WORKBENCH_TRAIN_PROFILE_BEGIN[^\n]*\n(.*?)\n?WORKBENCH_TRAIN_PROFILE_END",
                      re.S)
#: nntrainer's per-layer events (layer_node.cpp): "<layer>:<op>(<type>)".
_LAYER_EVENT = re.compile(r"^(?P<name>.+):(?P<op>forward|calcDeriv|calcGrad)\((?P<type>[^()]+)\)$")
_BLOCK = re.compile(r"^layer(?P<block>\d+)_(?P<role>.+)$")
#: forward, the derivative to the layer's input (backward) and its weights' gradient.
OPS = ("forward", "calcDeriv", "calcGrad")
SLOWEST = 10


def _pct(part: float, whole: float) -> float:
    return round(100.0 * part / whole, 2) if whole else 0.0


def _by_type(layers: List[dict], total_us: float) -> List[dict]:
    """The layers' times summed per layer type, the slowest type first."""
    types: dict = {}
    for row in layers:
        kind = types.setdefault(row["type"], {"key": row["type"], "layers": 0,
                                              **{f"{op}_us": 0 for op in OPS}})
        kind["layers"] += 1
        kind.update({f"{op}_us": kind[f"{op}_us"] + row[f"{op}_us"] for op in OPS})
    for kind in types.values():
        kind["total_us"] = sum(kind[f"{op}_us"] for op in OPS)
        kind["pct"] = _pct(kind["total_us"], total_us)
    return sorted(types.values(), key=lambda k: -k["total_us"])


# pylint: disable-next=too-many-locals
def parse_train_profile(stdout: str, steps: int) -> Optional[dict]:
    """The training runner's per-layer report (TrainListener, profiling build):
    one row per layer with the microseconds of its forward, calcDeriv and
    calcGrad over the whole run, their shares, per layer type, the slowest
    layers of the backward pass (calcDeriv + calcGrad) and the decoder blocks x
    layer roles grid. None when the run printed no report."""
    match = _PROFILE.search(stdout or "")
    if not match:
        return None
    layers: List[dict] = []
    index: dict = {}
    for line in match.group(1).splitlines():
        parts = line.rstrip("\r").split("\t")
        if parts[0] != "L" or len(parts) != 6:
            continue
        event = _LAYER_EVENT.match(parts[1])
        if not event:
            continue                                    # per-type events overlap the layers'
        try:
            calls, total = int(parts[2]), int(parts[3])
        except ValueError:
            continue
        name = event.group("name")
        if name not in index:
            block = _BLOCK.match(name)
            index[name] = len(layers)
            layers.append({"name": name, "type": event.group("type"),
                           "block": int(block.group("block")) if block else None,
                           "role": block.group("role") if block else None,
                           **{f"{op}_us": 0 for op in OPS}, **{f"{op}_calls": 0 for op in OPS}})
        row = layers[index[name]]
        row[f"{event.group('op')}_us"] += total
        row[f"{event.group('op')}_calls"] += calls
    totals = {f"{op}_us": sum(r[f"{op}_us"] for r in layers) for op in OPS}
    totals["total_us"] = sum(totals.values())
    for row in layers:
        row["backward_us"] = row["calcDeriv_us"] + row["calcGrad_us"]
        row["total_us"] = row["forward_us"] + row["backward_us"]
        row.update({f"{op}_pct": _pct(row[f"{op}_us"], totals[f"{op}_us"]) for op in OPS})
        row["pct"] = _pct(row["total_us"], totals["total_us"])
    roles: List[str] = []
    cells: dict = {}
    for i, row in enumerate(layers):
        if row["block"] is None or "/" in (row["role"] or ""):
            continue                                    # nntrainer's own helper layers
        if row["role"] not in roles:
            roles.append(row["role"])
        cells[(row["block"], row["role"])] = i
    blocks = sorted({b for b, _ in cells})
    return {
        "steps": steps,
        "totals": totals,
        "per_step_ms": round(totals["total_us"] / steps / 1000.0, 2) if steps else None,
        "layers": layers,
        "types": _by_type(layers, totals["total_us"]),
        "slowest_backward": sorted(range(len(layers)),
                                   key=lambda i: -layers[i]["backward_us"])[:SLOWEST],
        "map": {"blocks": blocks, "roles": roles,
                "grid": [[cells.get((b, role)) for role in roles] for b in blocks]},
        "note": "Timed in the profiling build, which runs slower than the normal build: compare"
                " layers by their shares, not their ms.",
    }


def check_adapter(layout: Optional[list], size: int) -> str:
    """"" when the adapter file has exactly the bytes its layout says, else why not."""
    if not layout:
        return "the runner printed no adapter layout (no LoRA weights in the graph?)"
    expected = sum(int(t.get("len") or 0) for t in layout) * 4
    if size != expected:
        return (f"the adapter has {size} bytes but its {len(layout)} tensors need {expected}"
                " (raw FP32): it does not match this graph")
    return ""


# ---------------------------------------------------------------------- run
def stage_train(ex, data_dir: Path, slug: str) -> str:
    """Copy the training files into the Docker volume (/work/train/<slug>),
    with an empty out/ for the adapter."""
    dest = f"/work/train/{slug}"
    code, out = ex.host.exec(
        f"set -e; rm -rf {dest}; mkdir -p {dest}/out; cp -f {shlex.quote(ex.live(data_dir))}/*"
        f" {dest}/", timeout=1800)
    if code != 0:
        raise TrainError("copying the training data into Docker failed: " + out[-1000:])
    return dest


def fetch_outputs(ex, train_c: str, dest: Path) -> List[str]:
    """Copy every file the run wrote to out/ into dest; their names."""
    live = shlex.quote(ex.live(dest))
    dest.mkdir(parents=True, exist_ok=True)
    code, out = ex.host.exec(f"set -e; mkdir -p {live}; cp -f {train_c}/out/* {live}/ 2>/dev/null"
                             " || true", timeout=1800)
    if code != 0:
        raise TrainError("copying the run's files out of Docker failed: " + out[-1000:])
    return sorted(p.name for p in dest.iterdir() if p.is_file())


def fetch_adapter(ex, train_c: str, dest: Path) -> Optional[Path]:
    """Copy the trained adapter out of the Docker volume into dest; None when
    the run saved none."""
    live = shlex.quote(ex.live(dest))
    code, _out = ex.host.exec(
        f"set -e; test -f {train_c}/out/lora_adapter.bin; mkdir -p {live};"
        f" cp -f {train_c}/out/lora_adapter.bin {live}/", timeout=1800)
    adapter = dest / "lora_adapter.bin"
    return adapter if code == 0 and adapter.is_file() else None


# pylint: disable-next=too-many-arguments
def train_args(ex, tag: str, model_c: str, train_c: str, name: str, cpus: Optional[str],
               memory: Optional[str]) -> List[str]:
    """`docker run` for a training run: the volume writable (the adapter goes to out/)."""
    args = ["run", "--rm", *docker_host.platform_args(), "--name", name,
            "--mount", f"type=volume,source={ex.host.volume},target=/work"]
    if cpus:
        args += ["--cpus", str(cpus)]
    if memory:
        args += ["--memory", str(memory)]
    return args + [tag, model_c, train_c, f"{train_c}/out"]


def container_name(slug: str) -> str:
    """The training container's name (one training per model at a time)."""
    return "nntr-wb-train-" + re.sub(r"[^a-z0-9_.-]", "-", slug.lower())


def step_log(log: Log, progress: Optional[Progress], every: int) -> Log:
    """`log` for the runner's output: every step goes to `progress`, every
    `every`-th (and the first) also to the log; the layout lines and the
    per-layer report are not logged."""
    seen = [0]
    report = [False]

    def out(line: str) -> None:
        if line.startswith("WORKBENCH_TRAIN_PROFILE_BEGIN"):
            report[0] = True
            return
        if report[0]:
            report[0] = not line.startswith("WORKBENCH_TRAIN_PROFILE_END")
            return
        step = parse_step(line)
        if step:
            seen[0] += 1
            step["index"] = seen[0]
            if progress:
                progress(step)
            if seen[0] == 1 or seen[0] % every == 0 or not math.isfinite(step["loss"]):
                log(f"  step {seen[0]} (epoch {step['epoch']}/{step['epochs']}):"
                    f" loss {step['loss']:.4f}")
            return
        if not line.strip() or line.startswith(("WORKBENCH_LORA_LAYOUT", "WORKBENCH_FC_LAYOUT")):
            return
        log(line)
    return out


def gates(review: dict, training_check: bool = True) -> dict:
    """The readiness record once the model may be trained; else CodegenError
    with what to do first. training_check: also the training step checked
    against PyTorch (verify_train.py) for these files and this runner."""
    if not verified(review):
        raise CodegenError(
            "Not trained: verify the model against Hugging Face first (Review tab -> Verify)")
    ready = readiness_gate(review)
    if training_check and not training_checked(review):
        raise CodegenError(
            "Not trained: check a training step against PyTorch first (Review tab -> Verify"
            " training)" + (" again: the generated code or the training runner changed since"
                            if (review.get("verify_train") or {}).get("status") == "passed"
                            else ""))
    return ready


def readiness_gate(review: dict, what: str = "Not trained") -> dict:
    """The Training readiness record when it says "ready" for the current
    files; else CodegenError, starting with `what`, saying what to do first."""
    ready = review.get("training_readiness") or {}
    if ready.get("files_hash") != review.get("files_hash"):
        raise CodegenError(
            f"{what}: check its training readiness first (Review tab -> Training readiness)")
    if ready.get("status") != "ready":
        raise CodegenError(f"{what}: " + str(ready.get("summary") or "it is not ready")
                           + " (Review tab -> Training readiness)")
    if "lora_targets" not in ready:  # checked before the readiness recorded the LoRA targets
        raise CodegenError(f"{what}: check its training readiness again (Review tab ->"
                           " Training readiness)")
    return ready


def verified(review: dict) -> bool:
    """Verify (against Hugging Face) passed on the current files."""
    verify_res = review.get("verify") or {}
    return (verify_res.get("status") == "passed"
            and verify_res.get("files_hash") == verify.current_verify_hash(review))


def training_checked(review: dict) -> bool:
    """Verify training (a step against PyTorch) passed on the current files and
    this training runner."""
    checked = review.get("verify_train") or {}
    return (checked.get("status") == "passed"
            and checked.get("files_hash") == verify.current_verify_hash(review)
            and checked.get("runner_hash") == runner_hash(review))


def runner_hash(review: dict) -> str:
    """What a training check is valid for besides the generated code: the runner's C++."""
    try:
        return hashlib.sha256(train_runner_source(review).encode("utf-8")).hexdigest()[:16]
    except TrainError:
        return ""


def _prune_runs(runs_dir: Path, keep: int) -> None:
    runs = sorted(p for p in runs_dir.iterdir() if p.is_dir()) if runs_dir.is_dir() else []
    for old in runs[:-keep] if keep else runs:
        shutil.rmtree(old, ignore_errors=True)


def _sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


# pylint: disable-next=too-many-arguments,too-many-locals,too-many-statements,too-many-branches
def train_generated(review_path: os.PathLike, data_path: Optional[os.PathLike] = None,
                    epochs: Optional[int] = None, learning_rate: Optional[float] = None,
                    rank: Optional[int] = None, alpha: Optional[int] = None,
                    targets: Optional[Sequence[str]] = None, seq_len: Optional[int] = None,
                    batch_size: Optional[int] = None, max_steps: int = 0,
                    clip_grad: float = 0.0, adam_eps: float = 0.0, lr_decay_steps: int = 0,
                    seed: Optional[int] = None, valid_fraction: float = 0.1,
                    resume: Optional[os.PathLike] = None, cpus: Optional[str] = None,
                    memory: Optional[str] = None, nntrainer_root: Optional[os.PathLike] = None,
                    python: Optional[str] = None, log: Log = print,
                    progress: Optional[Progress] = None, timeout: int = TRAIN_TIMEOUT,
                    model_dir: Optional[os.PathLike] = None, per_layer: bool = False) -> dict:
    """Fine-tune the verified, training-ready generated model with LoRA in
    Docker; the adapter goes to generated/<slug>/train/runs/<id>/ and the
    record to review.json ("train", "trains"). per_layer: train against the
    profiling build, for the time of every layer's forward, calcDerivative
    and calcGradient (record["layer_profile"]; the steps are slower)."""
    review_path = Path(review_path)
    review = load_review(review_path)
    ready = gates(review)
    opts = resolve_options(ready, epochs=epochs, lr=learning_rate, rank=rank, alpha=alpha,
                           targets=targets, seq_len=seq_len, batch_size=batch_size, seed=seed,
                           clip_grad=clip_grad, adam_eps=adam_eps, lr_decay_steps=lr_decay_steps)
    full_seq = ready.get("loss") == "full_sequence"
    if resume and not Path(resume).is_file():
        raise TrainError(f"no adapter to resume from at {resume}")
    passed, detail = docker_host.daemon_status()
    if not passed:
        raise TrainError(detail)
    root = verify.resolve_root(nntrainer_root)
    out_dir = Path(review["out_dir"])
    slug = review.get("slug") or out_dir.name
    run_dir = out_dir / "run" / "model"
    train_root = out_dir / "train"
    data_dir = train_root / "data"

    model_dir = rm.find_model_dir(review, model_dir)
    if model_dir is None:
        raise rm.RunError(f"NO_WEIGHTS: the weights of {review.get('model')} are not on this"
                          " computer yet")
    config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    need, limit, _where = check_train_memory(review.get("model", ""), config,
                                             rm.checkpoint_bytes_fp32(model_dir), opts,
                                             full_seq, memory, log)
    data = prepare_data(load_tokenizer(Path(model_dir)), config, data_dir, data_path,
                        int(opts["seq_len"]), full_seq, int(opts["batch_size"]), int(max_steps),
                        valid_fraction, log)
    ex = rm.profile_executor(root, log) if per_layer else verify.DockerExecutor(root)
    bin_path = rm.convert_weights(review, Path(model_dir), run_dir, python, log)
    rm.prepare_run_dir(review, Path(model_dir), run_dir, bin_path, 1)
    write_train_files(run_dir, data_dir, data, opts, Path(resume) if resume else None)
    deploy, digest = rm.bundle(review, ex, log, timeout, kind="train", source=train_runner_source)
    tag = rm.load_image(review, deploy, digest, log)
    model_c = rm.stage_model(ex, run_dir, slug, log)
    train_c = stage_train(ex, data_dir, slug)
    name = container_name(slug)
    log(f"Training {review.get('model')} with LoRA (rank {opts['rank']}, alpha {opts['alpha']},"
        f" targets {', '.join(opts['targets'])}; {opts['epochs']} epoch(s), lr {opts['lr']},"
        f" batch {opts['batch_size']}, {opts['seq_len']} tokens,"
        f" {'next-token loss at every position' if full_seq else 'last-token loss'}) ...")
    steps_per_epoch = data["train"]["count"] // int(opts["batch_size"])
    code, out = docker_host.stream(
        train_args(ex, tag, model_c, train_c, name, cpus, memory), timeout,
        step_log(log, progress, max(1, steps_per_epoch * int(opts["epochs"]) // 20)))
    parsed = parse_train(out)
    summary = summarize(parsed, int(opts["batch_size"]), int(opts["seq_len"]))
    done = parsed.get("done") or {}
    error = done.get("error") or ""
    if not parsed.get("done"):
        error = "the runner printed no result" + (
            f" (exit {code}):\n" + "\n".join(out.splitlines()[-15:]) if out else "")
    if error and verify.out_of_memory(out, code):
        error = ("training ran out of memory" + (f": the estimate was {rm.gib(need)}" if need
                                                 else "")
                 + (f" and the limit {rm.gib(limit)}" if limit else "")
                 + ". Use a shorter sequence length or a smaller batch. "
                 + rm.memory_advice(memory))
    elif error and verify.illegal_instruction(out, code):
        error = "training stopped: " + verify.ILLEGAL_INSTRUCTION_WHY
    if not error and summary["nan_step"]:
        error = (f"the loss became NaN at step {summary['nan_step']}: the forward or backward"
                 " pass is wrong (or the learning rate far too high)")

    run_id = stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    attempt = 1
    while (train_root / "runs" / run_id).exists():   # two runs in one second
        attempt += 1
        run_id = f"{stamp}-{attempt}"
    run_out = train_root / "runs" / run_id
    run_out.mkdir(parents=True)
    (run_out / "output.log").write_text(out, encoding="utf-8")
    adapter = fetch_adapter(ex, train_c, run_out)
    adapter_rec = None
    if adapter is not None:
        size = adapter.stat().st_size
        mismatch = check_adapter(parsed.get("layout"), size)
        if mismatch:
            error = error or mismatch
        sidecar = {
            "format": "nntrainer LoRA adapter: raw FP32 loraA / loraB per fully_connected,"
                      " in graph order (Transformer::save_weight_lora)",
            "model": review.get("model"), "slug": slug,
            "class": (review.get("classes") or {}).get("causallm"),
            "files_hash": review.get("files_hash"),
            "rank": int(opts["rank"]), "alpha": int(opts["alpha"]),
            "targets": opts["targets"], "base_weights": bin_path.name,
            "tensors": parsed.get("layout") or [], "bytes": size, "sha256": _sha256(adapter),
            "trained_at": _now(), "complete": not error,
        }
        (run_out / "lora_adapter.json").write_text(json.dumps(sidecar, indent=2),
                                                   encoding="utf-8")
        adapter_rec = {"path": str(adapter), "json": str(run_out / "lora_adapter.json"),
                       "bytes": size, "sha256": sidecar["sha256"], "complete": not error}
    elif not error:
        error = "the run saved no adapter"
    if error:
        log("Training failed: " + error)

    steps = [[s["epoch"], s["step"], s["loss"] if math.isfinite(s["loss"]) else None]
             for s in parsed["steps"][:KEEP_STEPS]]
    record = {
        "id": run_id,
        "at": _now(),
        "target": "pc",
        "device": rm.this_pc(),
        "image": tag,
        "cpus": cpus,
        "memory": memory,
        "ok": not error,
        "error": error,
        "exit_code": code,
        "config": dict(opts, loss="full_sequence" if full_seq else "last_token",
                       max_steps=int(max_steps), valid_fraction=valid_fraction,
                       resume=str(resume) if resume else ""),
        "data": data,
        "weights": str(bin_path),
        "memory_estimate_bytes": need,
        "memory_limit_bytes": limit,
        "epochs": parsed["epochs"],
        "steps": steps,
        "summary": summary,
        "adapter": adapter_rec,
        "layout_tensors": len(parsed.get("layout") or []),
        "files_hash": review.get("files_hash"),
        "log": str(run_out / "output.log"),
        "per_layer": bool(per_layer),
    }
    if per_layer:
        record["layer_profile"] = parse_train_profile(out, summary["steps"]) or {
            "error": "the runner printed no per-layer report"}
    (run_out / "report.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    _prune_runs(train_root / "runs", KEEP_ADAPTER_RUNS)
    if not error:
        log(f"Trained {summary['steps']} step(s): loss {_loss_change(summary)} (lowest"
            f" {summary['min_loss']:.4f}),"
            f" {summary['ms_per_step']} ms per step, peak memory"
            f" {round((summary['peak_rss_kb'] or 0) / 1024)} MB. Adapter: {adapter}")
    review = load_review(review_path)
    review["train"] = record
    review["trains"] = ([{k: v for k, v in record.items()
                          if k not in ("steps", "data", "layer_profile")}]
                        + (review.get("trains") or []))[:KEEP_TRAINS]
    review_path.write_text(json.dumps(review, indent=2, default=str), encoding="utf-8")
    return review
