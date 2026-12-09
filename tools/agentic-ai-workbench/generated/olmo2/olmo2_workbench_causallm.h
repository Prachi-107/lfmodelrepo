// SPDX-License-Identifier: Apache-2.0
/**
 * @file   olmo2_workbench_causallm.h
 * @brief  OLMo-2 (Olmo2ForCausalLM) causal language model.
 * @note   OLMo-2 differences from llama:
 *         - q_norm / k_norm are RMSNorms over the full projected width
 *           (num_heads * head_dim), applied before RoPE.
 *         - No pre-attention / pre-FFN norms. Instead the attention and MLP
 *           outputs are normalised (post_attention_layernorm,
 *           post_feedforward_layernorm) before being added to the residual.
 */

#ifndef __OLMO2_WORKBENCH_CAUSAL_LM_H__
#define __OLMO2_WORKBENCH_CAUSAL_LM_H__

#include <causal_lm.h>

namespace causallm {

/**
 * @brief Olmo2WorkbenchTransformer class
 */
class Olmo2WorkbenchTransformer : virtual public Transformer {

public:
  static constexpr const char *architectures = "Olmo2WorkbenchTransformer";

  Olmo2WorkbenchTransformer(json &cfg, json &generation_cfg, json &nntr_cfg);

  virtual ~Olmo2WorkbenchTransformer() = default;

  Tensor createAttention(const int layer_id, int seq_len, int n_heads,
                         int head_dim, Tensor query, Tensor key,
                         Tensor value) override;

  Tensor createTransformerDecoderBlock(const int layer_id,
                                       Tensor input) override;
};

/**
 * @brief Olmo2WorkbenchCausalLM class
 */
class Olmo2WorkbenchCausalLM : public CausalLM,
                               public Olmo2WorkbenchTransformer {

public:
  static constexpr const char *architectures = "Olmo2WorkbenchCausalLM";

  Olmo2WorkbenchCausalLM(json &cfg, json &generation_cfg, json &nntr_cfg);

  virtual ~Olmo2WorkbenchCausalLM() = default;
};

} // namespace causallm

#endif /* __OLMO2_WORKBENCH_CAUSAL_LM_H__ */
