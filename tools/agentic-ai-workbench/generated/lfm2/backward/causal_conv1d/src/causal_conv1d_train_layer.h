// SPDX-License-Identifier: Apache-2.0
/**
 * @file   causal_conv1d_train_layer.h
 * @brief  Causal depthwise Conv1D layer with a backward pass (for LoRA)
 */

#ifndef __CAUSAL_LM_CAUSAL_CONV1D_TRAIN_LAYER_H__
#define __CAUSAL_LM_CAUSAL_CONV1D_TRAIN_LAYER_H__

#include <causal_conv1d_layer.h>

#include <string>
#include <vector>

namespace causallm {

/**
 * @brief Training variant of CausalConv1DLayer (adds forwarding/backward)
 */
class CausalConv1DTrainLayer : public causallm::CausalConv1DLayer {
public:
  CausalConv1DTrainLayer();
  ~CausalConv1DTrainLayer() override = default;

  void finalize(nntrainer::InitLayerContext &context) override;

  void forwarding(nntrainer::RunLayerContext &context, bool training) override;

  void calcDerivative(nntrainer::RunLayerContext &context) override;
  void calcGradient(nntrainer::RunLayerContext &context) override;

  const std::string getType() const override { return type; }

  bool supportBackwarding() const override { return true; }

  inline static const std::string type = "causal_conv1d_train";

private:
  static constexpr unsigned int K = 3;
  unsigned int x_cache_idx;
};

} // namespace causallm

#endif // __CAUSAL_LM_CAUSAL_CONV1D_TRAIN_LAYER_H__
