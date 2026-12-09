// SPDX-License-Identifier: Apache-2.0
/**
 * @file   qwen3_workbench_causallm.h
 * @brief  Qwen3 (workbench) causal language model implementation.
 */

#ifndef __QWEN3_WORKBENCH_CAUSAL_LM_H__
#define __QWEN3_WORKBENCH_CAUSAL_LM_H__

#include <causal_lm.h>

namespace causallm {

/**
 * @brief Qwen3WorkbenchTransformer class
 */
class Qwen3WorkbenchTransformer : virtual public Transformer {
public:
  static constexpr const char *architectures = "Qwen3WorkbenchTransformer";

  Qwen3WorkbenchTransformer(json &cfg, json &generation_cfg, json &nntr_cfg) :
    Transformer(cfg, generation_cfg, nntr_cfg) {}

  virtual ~Qwen3WorkbenchTransformer() = default;

  Tensor createAttention(const int layer_id, int seq_len, int n_heads,
                         int head_dim, Tensor query, Tensor key,
                         Tensor value) override;

  void registerCustomLayers() override;

  /** One uniform window for every layer (no full-attention interleave). */
  unsigned int getLayerSlidingWindow(int layer_id) const override {
    (void)layer_id;
    return SLIDING_WINDOW;
  }

  /** qwen3: q/k-norm, SwiGLU, pre-norm, tied lm_head, decode RoPE on device. */
  nntrainer::ModelFeatures getModelFeatures() const override {
    nntrainer::ModelFeatures f;
    f.has_qk_norm = true;
    f.mlp_kind = nntrainer::MlpKind::SWIGLU;
    f.norm_style = nntrainer::NormStyle::PRE;
    f.lmhead_kind = nntrainer::LmHeadKind::TIED;
    f.decode_gpu = true;
    f.decode_rope_gpu = true;
    f.head_dim = 128;
    return f;
  }
};

/**
 * @brief Qwen3WorkbenchCausalLM class
 */
class Qwen3WorkbenchCausalLM : public CausalLM,
                               public Qwen3WorkbenchTransformer {

public:
  static constexpr const char *architectures = "Qwen3WorkbenchCausalLM";

  Qwen3WorkbenchCausalLM(json &cfg, json &generation_cfg, json &nntr_cfg) :
    Transformer(cfg, generation_cfg, nntr_cfg, ModelType::CAUSALLM),
    CausalLM(cfg, generation_cfg, nntr_cfg),
    Qwen3WorkbenchTransformer(cfg, generation_cfg, nntr_cfg) {}

  virtual ~Qwen3WorkbenchCausalLM() = default;

  void registerCustomLayers() override;
};

} // namespace causallm

#endif /* __QWEN3_WORKBENCH_CAUSAL_LM_H__ */
