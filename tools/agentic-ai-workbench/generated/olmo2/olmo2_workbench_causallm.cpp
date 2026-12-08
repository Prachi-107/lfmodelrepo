// SPDX-License-Identifier: Apache-2.0
/**
 * @file   olmo2_workbench_causallm.cpp
 * @brief  OLMo-2 (Olmo2ForCausalLM) causal language model.
 */
#include "olmo2_workbench_causallm.h"
#include <llm_util.hpp>
#include <model.h>
#include <app_context.h>
#include <engine.h>

namespace causallm {

Olmo2WorkbenchTransformer::Olmo2WorkbenchTransformer(json &cfg,
                                                     json &generation_cfg,
                                                     json &nntr_cfg) :
  Transformer(cfg, generation_cfg, nntr_cfg) {}

Olmo2WorkbenchCausalLM::Olmo2WorkbenchCausalLM(json &cfg, json &generation_cfg,
                                               json &nntr_cfg) :
  Transformer(cfg, generation_cfg, nntr_cfg, ModelType::CAUSALLM),
  CausalLM(cfg, generation_cfg, nntr_cfg),
  Olmo2WorkbenchTransformer(cfg, generation_cfg, nntr_cfg) {}

Tensor Olmo2WorkbenchTransformer::createAttention(const int layer_id,
                                                  int seq_len, int n_heads,
                                                  int head_dim, Tensor query,
                                                  Tensor key, Tensor value) {

  const std::string prefix = "layer" + std::to_string(layer_id);

  // Q layer
  LayerHandle wq(createLayer(
    "fully_connected",
    {withKey("name", prefix + "_wq"), withKey("unit", head_dim * n_heads),
     withKey("disable_bias", "true"), withKey("weight_initializer", "ones"),
     withKey("weight_dtype", FC_LAYER_DTYPE)}));
  Tensor q = wq(query);

  // Q norm: RMSNorm over the full projected width (n_heads * head_dim)
  LayerHandle q_norm(
    createLayer("rms_norm", {withKey("name", prefix + "_q_norm"),
                             withKey("epsilon", std::to_string(NORM_EPS)),
                             withKey("packed", "false")}));
  Tensor q_normed = q_norm(q);

  // K layer
  LayerHandle wk(createLayer(
    "fully_connected",
    {withKey("name", prefix + "_wk"),
     withKey("unit", head_dim * n_heads / GQA_SIZE),
     withKey("disable_bias", "true"), withKey("weight_initializer", "ones"),
     withKey("weight_dtype", FC_LAYER_DTYPE)}));
  Tensor k = wk(key);

  // K norm: RMSNorm over the full projected width (n_kv_heads * head_dim)
  LayerHandle k_norm(
    createLayer("rms_norm", {withKey("name", prefix + "_k_norm"),
                             withKey("epsilon", std::to_string(NORM_EPS)),
                             withKey("packed", "false")}));
  Tensor k_normed = k_norm(k);

  // V layer
  LayerHandle wv(createLayer(
    "fully_connected",
    {withKey("name", prefix + "_wv"),
     withKey("unit", head_dim * n_heads / GQA_SIZE),
     withKey("disable_bias", "true"), withKey("weight_initializer", "ones"),
     withKey("weight_dtype", FC_LAYER_DTYPE)}));
  Tensor v = wv(value);

  auto [cache_k, cache_v] = createKVCachePlaceholders(layer_id, n_heads);

  // Attention core layer (RoPE applied internally, after q/k norm)
  LayerHandle mha(createLayer(
    "mha_core",
    {withKey("name", prefix + "_attention"), withKey("num_heads", n_heads),
     withKey("num_heads_kv", n_heads / GQA_SIZE),
     withKey("max_timestep", std::to_string(MAX_SEQ_LEN)),
     withKey("sliding_window", SLIDING_WINDOW),
     withKey("rope_theta", ROPE_THETA),
     withKey("max_position_embeddings", MAX_POSITION_EMBEDDINGS),
     withKey("max_new_tokens", std::to_string(NUM_TO_GENERATE)),
     withKey("is_causal", IS_CAUSAL ? "true" : "false")}));
  Tensor a = mha({q_normed, k_normed, v, cache_k, cache_v});

  // O layer
  LayerHandle wo(createLayer(
    "fully_connected",
    {withKey("name", prefix + "_attention_out"), withKey("unit", DIM),
     withKey("disable_bias", "true"), withKey("weight_initializer", "ones"),
     withKey("weight_dtype", FC_LAYER_DTYPE)}));
  return wo(a);
}

Tensor Olmo2WorkbenchTransformer::createTransformerDecoderBlock(
  const int layer_id, Tensor input) {

  const std::string prefix = "layer" + std::to_string(layer_id);

  // Attention directly on the residual stream (no pre-norm)
  Tensor att_out = createAttention(layer_id, INIT_SEQ_LEN, NUM_HEADS, HEAD_DIM,
                                   input, input, input);

  LayerHandle post_attn_norm(
    createLayer("rms_norm", {withKey("name", prefix + "_post_attention_norm"),
                             withKey("epsilon", std::to_string(NORM_EPS)),
                             withKey("packed", "false")}));
  Tensor post_normed = post_attn_norm(att_out);

  LayerHandle decoder_add(
    createLayer("addition", {withKey("name", prefix + "_decoder_add")}));
  Tensor residual = decoder_add({input, post_normed});

  // MLP directly on the residual stream (no pre-norm)
  Tensor ffn_out = createMlp(layer_id, DIM, INTERMEDIATE_SIZE, residual);

  LayerHandle post_ffn_norm(
    createLayer("rms_norm", {withKey("name", prefix + "_post_ffn_norm"),
                             withKey("epsilon", std::to_string(NORM_EPS)),
                             withKey("packed", "false")}));
  Tensor post_ffn = post_ffn_norm(ffn_out);

  LayerHandle decoder_output(
    createLayer("addition", {withKey("name", prefix + "_decoder_output")}));
  return decoder_output({residual, post_ffn});
}

} // namespace causallm
