// SPDX-License-Identifier: Apache-2.0
/**
 * @file   custom_multiply_train_layer.h
 * @brief  Trainable wrapper of the CausalLM custom multiply layer
 */

#ifndef __CUSTOM_MULTIPLY_TRAIN_LAYER_H__
#define __CUSTOM_MULTIPLY_TRAIN_LAYER_H__
#ifdef __cplusplus

#include <custom_multiply.h>

#include <string>
#include <vector>

namespace causallm {

/**
 * @brief Training version of CustomMultiplyLayer.
 *
 * Inference paths run the base layer's code. Training caches both inputs so the
 * backward pass never reads the input buffers. This layer never runs in place.
 */
class CustomMultiplyTrainLayer : public nntrainer::Layer {
public:
  CustomMultiplyTrainLayer() : nntrainer::Layer() {}
  ~CustomMultiplyTrainLayer() {}

  void finalize(nntrainer::InitLayerContext &context) override;

  void forwarding(nntrainer::RunLayerContext &context, bool training) override;

  void incremental_forwarding(nntrainer::RunLayerContext &context,
                              unsigned int from, unsigned int to,
                              bool training) override;

  void calcGradient(nntrainer::RunLayerContext &context) override;

  void calcDerivative(nntrainer::RunLayerContext &context) override;

  bool supportBackwarding() const override { return true; }

  void exportTo(nntrainer::Exporter &exporter,
                const ml::train::ExportMethods &method) const override;

  const std::string getType() const override {
    return CustomMultiplyTrainLayer::type;
  }

  void setProperty(const std::vector<std::string> &values) override;

  void setBatch(nntrainer::RunLayerContext &context,
                unsigned int batch) override;

  inline static const std::string type = "custom_multiply_train";

private:
  causallm::CustomMultiplyLayer base_;
  unsigned int in0_cache_idx = 0;
  unsigned int in1_cache_idx = 0;
};

} // namespace causallm

#endif /* __cplusplus */
#endif /* __CUSTOM_MULTIPLY_TRAIN_LAYER_H__ */
