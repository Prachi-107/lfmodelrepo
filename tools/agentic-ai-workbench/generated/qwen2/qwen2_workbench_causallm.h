// SPDX-License-Identifier: Apache-2.0
/**
 * @file   qwen2_workbench_causallm.h
 * @brief  Qwen2 workbench causal language model implementation.
 */

#ifndef __QWEN2_WORKBENCH_CAUSAL_LM_H__
#define __QWEN2_WORKBENCH_CAUSAL_LM_H__

#include <causal_lm.h>

namespace causallm {

/**
 * @brief Qwen2WorkbenchTransformer class
 */
class Qwen2WorkbenchTransformer : virtual public Transformer {

public:
  static constexpr const char *architectures = "Qwen2WorkbenchTransformer";

  Qwen2WorkbenchTransformer(json &cfg, json &generation_cfg, json &nntr_cfg) :
    Transformer(cfg, generation_cfg, nntr_cfg) {}

  virtual ~Qwen2WorkbenchTransformer() = default;

  Tensor createAttention(const int layer_id, int seq_len, int n_heads,
                         int head_dim, Tensor query, Tensor key,
                         Tensor value) override;
};

/**
 * @brief Qwen2WorkbenchCausalLM class
 */
class Qwen2WorkbenchCausalLM : public CausalLM,
                               public Qwen2WorkbenchTransformer {

public:
  static constexpr const char *architectures = "Qwen2WorkbenchCausalLM";

  Qwen2WorkbenchCausalLM(json &cfg, json &generation_cfg, json &nntr_cfg) :
    Transformer(cfg, generation_cfg, nntr_cfg, ModelType::CAUSALLM),
    CausalLM(cfg, generation_cfg, nntr_cfg),
    Qwen2WorkbenchTransformer(cfg, generation_cfg, nntr_cfg) {}

  virtual ~Qwen2WorkbenchCausalLM() = default;
};

} // namespace causallm

#endif /* __QWEN2_WORKBENCH_CAUSAL_LM_H__ */
