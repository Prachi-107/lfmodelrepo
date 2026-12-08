// SPDX-License-Identifier: Apache-2.0
/**
 * @file   bert_for_masked_lm_workbench_causallm.h
 * @brief  BertForMaskedLM (bert-base-uncased) model for nntrainer CausalLM.
 * @note   Post-LN encoder with bidirectional attention, GELU FFN and a tied
 *         MLM head (dense -> gelu -> norm -> tied decoder).
 *         The catalogue has no LayerNorm layer, so rms_norm (gamma only) is
 *         used for every BERT LayerNorm. Absolute position / token-type
 *         embeddings and the decoder bias are not built.
 */

#ifndef __BERT_FOR_MASKED_LM_WORKBENCH_CAUSAL_LM_H__
#define __BERT_FOR_MASKED_LM_WORKBENCH_CAUSAL_LM_H__

#include <causal_lm.h>

namespace causallm {

/**
 * @brief BertForMaskedLMWorkbenchTransformer class
 */
class BertForMaskedLMWorkbenchTransformer : virtual public Transformer {

public:
  static constexpr const char *architectures =
    "BertForMaskedLMWorkbenchTransformer";

  BertForMaskedLMWorkbenchTransformer(json &cfg, json &generation_cfg,
                                      json &nntr_cfg);

  virtual ~BertForMaskedLMWorkbenchTransformer() = default;

protected:
  std::pair<Tensor, Tensor> constructModel() override;

  Tensor createTransformerDecoderBlock(const int layer_id,
                                       Tensor input) override;

  Tensor createAttention(const int layer_id, int seq_len, int n_heads,
                         int head_dim, Tensor query, Tensor key,
                         Tensor value) override;

  Tensor createMlp(const int layer_id, int dim, int hidden_dim,
                   Tensor input) override;

  float LAYER_NORM_EPS = 1e-12f; /**< cfg.layer_norm_eps */
};

/**
 * @brief BertForMaskedLMWorkbenchCausalLM class
 */
class BertForMaskedLMWorkbenchCausalLM
  : public CausalLM,
    public BertForMaskedLMWorkbenchTransformer {

public:
  static constexpr const char *architectures =
    "BertForMaskedLMWorkbenchCausalLM";

  BertForMaskedLMWorkbenchCausalLM(json &cfg, json &generation_cfg,
                                   json &nntr_cfg);

  virtual ~BertForMaskedLMWorkbenchCausalLM() = default;

protected:
  std::pair<Tensor, Tensor> constructModel() override;
};

} // namespace causallm

#endif /* __BERT_FOR_MASKED_LM_WORKBENCH_CAUSAL_LM_H__ */
