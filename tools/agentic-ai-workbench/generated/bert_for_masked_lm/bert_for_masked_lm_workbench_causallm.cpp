// SPDX-License-Identifier: Apache-2.0
/**
 * @file   bert_for_masked_lm_workbench_causallm.cpp
 * @brief  BertForMaskedLM (bert-base-uncased) model for nntrainer CausalLM.
 */
#include "bert_for_masked_lm_workbench_causallm.h"

#include <string>

namespace causallm {

BertForMaskedLMWorkbenchTransformer::BertForMaskedLMWorkbenchTransformer(
  json &cfg, json &generation_cfg, json &nntr_cfg) :
  Transformer(cfg, generation_cfg, nntr_cfg) {
  LAYER_NORM_EPS = cfg.value("layer_norm_eps", 1e-12f);
  IS_CAUSAL = false;
  TIE_WORD_EMBEDDINGS = true;
}

std::pair<Tensor, Tensor>
BertForMaskedLMWorkbenchTransformer::constructModel() {
  const std::string eps = std::to_string(LAYER_NORM_EPS);

  Tensor x =
    Tensor({1, 1, 1, static_cast<unsigned int>(INIT_SEQ_LEN)}, "input0");

  // word embeddings (shared with the MLM decoder)
  LayerHandle embedding(createLayer(
    "tie_word_embeddings",
    {withKey("name", "embedding0"), withKey("in_dim", NUM_VOCAB),
     withKey("out_dim", DIM), withKey("weight_dtype", EMBEDDING_DTYPE),
     withKey("scale", std::to_string(EMBEDDING_SCALE))}));
  Tensor h = embedding(x);

  // embeddings norm
  LayerHandle emb_norm(
    createLayer("rms_norm", {withKey("name", "embedding_norm"),
                             withKey("epsilon", eps),
                             withKey("packed", "false")}));
  h = emb_norm(h);

  for (int i = 0; i < NUM_LAYERS; ++i) {
    h = createTransformerDecoderBlock(i, h);
  }

  // MLM head transform: dense -> gelu -> norm
  LayerHandle head_dense(createLayer(
    "fully_connected",
    {withKey("name", "output_norm_dense"), withKey("unit", DIM),
     withKey("disable_bias", "false")}));
  h = head_dense(h);

  LayerHandle head_act(createLayer(
    "activation",
    {withKey("name", "output_norm_act"), withKey("activation", "gelu")}));
  h = head_act(h);

  LayerHandle out_norm(
    createLayer("rms_norm", {withKey("name", "output_norm"),
                             withKey("epsilon", eps),
                             withKey("packed", "false")}));
  h = out_norm(h);

  // tied decoder
  LayerHandle lmhead(createLayer(
    "tie_word_embeddings",
    {withKey("name", "output_of_causallm"), withKey("unit", NUM_VOCAB),
     withKey("disable_bias", "true"), withKey("weight_dtype", EMBEDDING_DTYPE),
     withKey("shared_from", "embedding0")}));
  Tensor y = lmhead(h);

  return {x, y};
}

Tensor BertForMaskedLMWorkbenchTransformer::createTransformerDecoderBlock(
  const int layer_id, Tensor input) {
  const std::string prefix = "layer" + std::to_string(layer_id) + "_";
  const std::string eps = std::to_string(LAYER_NORM_EPS);

  // self attention + residual + post-norm
  Tensor attn = createAttention(layer_id, INIT_SEQ_LEN, NUM_HEADS, HEAD_DIM,
                                input, input, input);

  LayerHandle add1(
    createLayer("addition", {withKey("name", prefix + "decoder_add")}));
  Tensor h = add1({input, attn});

  LayerHandle attn_norm(
    createLayer("rms_norm", {withKey("name", prefix + "attention_norm"),
                             withKey("epsilon", eps),
                             withKey("packed", "false")}));
  h = attn_norm(h);

  // FFN + residual + post-norm
  Tensor ffn = createMlp(layer_id, DIM, INTERMEDIATE_SIZE, h);

  LayerHandle add2(
    createLayer("addition", {withKey("name", prefix + "decoder_output")}));
  Tensor out = add2({h, ffn});

  LayerHandle ffn_norm(
    createLayer("rms_norm", {withKey("name", prefix + "ffn_norm"),
                             withKey("epsilon", eps),
                             withKey("packed", "false")}));
  return ffn_norm(out);
}

Tensor BertForMaskedLMWorkbenchTransformer::createAttention(
  const int layer_id, int seq_len, int n_heads, int head_dim, Tensor query,
  Tensor key, Tensor value) {
  const std::string prefix = "layer" + std::to_string(layer_id) + "_";

  LayerHandle wq(createLayer(
    "fully_connected",
    {withKey("name", prefix + "wq"), withKey("unit", head_dim * n_heads),
     withKey("disable_bias", "false"), withKey("weight_initializer", "ones")}));
  Tensor q = wq(query);

  LayerHandle wk(createLayer(
    "fully_connected",
    {withKey("name", prefix + "wk"),
     withKey("unit", head_dim * n_heads / GQA_SIZE),
     withKey("disable_bias", "false"), withKey("weight_initializer", "ones")}));
  Tensor k = wk(key);

  LayerHandle wv(createLayer(
    "fully_connected",
    {withKey("name", prefix + "wv"),
     withKey("unit", head_dim * n_heads / GQA_SIZE),
     withKey("disable_bias", "false"), withKey("weight_initializer", "ones")}));
  Tensor v = wv(value);

  auto [cache_k, cache_v] = createKVCachePlaceholders(layer_id, n_heads);

  // BERT uses absolute position embeddings: no RoPE, bidirectional.
  LayerHandle mha(createLayer(
    "mha_core",
    {withKey("name", prefix + "attention"), withKey("num_heads", n_heads),
     withKey("num_heads_kv", n_heads / GQA_SIZE),
     withKey("max_timestep", std::to_string(MAX_SEQ_LEN)),
     withKey("rope_theta", ROPE_THETA), withKey("use_rope", "false"),
     withKey("max_position_embeddings", MAX_POSITION_EMBEDDINGS),
     withKey("max_new_tokens", std::to_string(NUM_TO_GENERATE)),
     withKey("is_causal", "false")}));
  Tensor a = mha({q, k, v, cache_k, cache_v});

  LayerHandle wo(createLayer(
    "fully_connected",
    {withKey("name", prefix + "attention_out"), withKey("unit", DIM),
     withKey("disable_bias", "false"), withKey("weight_initializer", "ones")}));
  return wo(a);
}

Tensor BertForMaskedLMWorkbenchTransformer::createMlp(const int layer_id,
                                                      int dim, int hidden_dim,
                                                      Tensor input) {
  const std::string prefix = "layer" + std::to_string(layer_id) + "_";

  LayerHandle ffn_up(createLayer(
    "fully_connected",
    {withKey("name", prefix + "ffn_up"), withKey("unit", hidden_dim),
     withKey("disable_bias", "false"), withKey("weight_initializer", "ones")}));
  Tensor h = ffn_up(input);

  LayerHandle act(createLayer(
    "activation",
    {withKey("name", prefix + "ffn_act"), withKey("activation", "gelu")}));
  h = act(h);

  LayerHandle ffn_down(createLayer(
    "fully_connected",
    {withKey("name", prefix + "ffn_down"), withKey("unit", dim),
     withKey("disable_bias", "false"), withKey("weight_initializer", "ones")}));
  return ffn_down(h);
}

BertForMaskedLMWorkbenchCausalLM::BertForMaskedLMWorkbenchCausalLM(
  json &cfg, json &generation_cfg, json &nntr_cfg) :
  Transformer(cfg, generation_cfg, nntr_cfg, ModelType::CAUSALLM),
  CausalLM(cfg, generation_cfg, nntr_cfg),
  BertForMaskedLMWorkbenchTransformer(cfg, generation_cfg, nntr_cfg) {}

std::pair<Tensor, Tensor> BertForMaskedLMWorkbenchCausalLM::constructModel() {
  // The Bert graph already contains the (tied) LM head.
  return BertForMaskedLMWorkbenchTransformer::constructModel();
}

} // namespace causallm
