// SPDX-License-Identifier: Apache-2.0
/**
 * @file   custom_multiply_train_layer.cpp
 * @brief  Trainable wrapper of the CausalLM custom multiply layer
 */

#include <custom_multiply_train_layer.h>

#include <nntrainer_error.h>

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace causallm {

namespace {

/**
 * @brief offset in a (possibly broadcast) tensor of dimension @a dim for the
 * output position (b, c, h, w)
 */
size_t broadcastOffset(const nntrainer::TensorDim &dim, unsigned int b,
                       unsigned int c, unsigned int h, unsigned int w) {
  size_t offset = dim.batch() == 1 ? 0 : b;
  offset = offset * dim.channel() + (dim.channel() == 1 ? 0 : c);
  offset = offset * dim.height() + (dim.height() == 1 ? 0 : h);
  offset = offset * dim.width() + (dim.width() == 1 ? 0 : w);
  return offset;
}

size_t numElements(const nntrainer::TensorDim &dim) {
  return static_cast<size_t>(dim.batch()) * dim.channel() * dim.height() *
         dim.width();
}

} // namespace

void CustomMultiplyTrainLayer::finalize(
  nntrainer::InitLayerContext &context) {
  base_.finalize(context);

  const auto &input_dims = context.getInputDimensions();

  nntrainer::TensorDim in0_dim = input_dims[0];
  in0_dim.setTensorType(
    {context.getFormat(), nntrainer::TensorDim::DataType::FP32});
  in0_cache_idx = context.requestTensor(
    in0_dim, "in0_cache", nntrainer::Initializer::NONE, false,
    nntrainer::TensorLifespan::ITERATION_LIFESPAN);

  nntrainer::TensorDim in1_dim = input_dims[1];
  in1_dim.setTensorType(
    {context.getFormat(), nntrainer::TensorDim::DataType::FP32});
  in1_cache_idx = context.requestTensor(
    in1_dim, "in1_cache", nntrainer::Initializer::NONE, false,
    nntrainer::TensorLifespan::ITERATION_LIFESPAN);
}

void CustomMultiplyTrainLayer::forwarding(nntrainer::RunLayerContext &context,
                                          bool training) {
  if (!training) {
    base_.forwarding(context, training);
    return;
  }

  nntrainer::Tensor &out = context.getOutput(0);
  const nntrainer::Tensor &in0 = context.getInput(0);
  const nntrainer::Tensor &in1 = context.getInput(1);

  NNTR_THROW_IF(in0.getDataType() != ml::train::TensorDim::DataType::FP32 ||
                  in1.getDataType() != ml::train::TensorDim::DataType::FP32 ||
                  out.getDataType() != ml::train::TensorDim::DataType::FP32,
                std::invalid_argument)
    << "[custom_multiply_train] training only supports FP32";

  const nntrainer::TensorDim out_dim = out.getDim();
  const nntrainer::TensorDim in0_dim = in0.getDim();
  const nntrainer::TensorDim in1_dim = in1.getDim();

  const float *x0 = in0.getData<float>();
  const float *x1 = in1.getData<float>();
  float *c0 = context.getTensor(in0_cache_idx).getData<float>();
  float *c1 = context.getTensor(in1_cache_idx).getData<float>();

  for (size_t i = 0; i < numElements(in0_dim); ++i)
    c0[i] = x0[i];
  for (size_t i = 0; i < numElements(in1_dim); ++i)
    c1[i] = x1[i];

  float *y = out.getData<float>();
  size_t o = 0;
  for (unsigned int b = 0; b < out_dim.batch(); ++b)
    for (unsigned int c = 0; c < out_dim.channel(); ++c)
      for (unsigned int h = 0; h < out_dim.height(); ++h)
        for (unsigned int w = 0; w < out_dim.width(); ++w, ++o)
          y[o] = c0[broadcastOffset(in0_dim, b, c, h, w)] *
                 c1[broadcastOffset(in1_dim, b, c, h, w)];
}

void CustomMultiplyTrainLayer::incremental_forwarding(
  nntrainer::RunLayerContext &context, unsigned int from, unsigned int to,
  bool training) {
  base_.incremental_forwarding(context, from, to, training);
}

void CustomMultiplyTrainLayer::calcGradient(
  nntrainer::RunLayerContext &context) {
  // This layer has no weights, so there is no gradient to compute.
}

void CustomMultiplyTrainLayer::calcDerivative(
  nntrainer::RunLayerContext &context) {
  const nntrainer::Tensor &dy = context.getIncomingDerivative(0);
  nntrainer::Tensor &d0 = context.getOutgoingDerivative(0);
  nntrainer::Tensor &d1 = context.getOutgoingDerivative(1);

  const nntrainer::TensorDim out_dim = dy.getDim();
  const nntrainer::TensorDim in0_dim = d0.getDim();
  const nntrainer::TensorDim in1_dim = d1.getDim();

  const float *dy_ = dy.getData<float>();
  const float *c0 = context.getTensor(in0_cache_idx).getData<float>();
  const float *c1 = context.getTensor(in1_cache_idx).getData<float>();

  // Sum over broadcast axes in local buffers, then assign the outputs.
  std::vector<float> g0(numElements(in0_dim), 0.0f);
  std::vector<float> g1(numElements(in1_dim), 0.0f);

  size_t o = 0;
  for (unsigned int b = 0; b < out_dim.batch(); ++b)
    for (unsigned int c = 0; c < out_dim.channel(); ++c)
      for (unsigned int h = 0; h < out_dim.height(); ++h)
        for (unsigned int w = 0; w < out_dim.width(); ++w, ++o) {
          const size_t i0 = broadcastOffset(in0_dim, b, c, h, w);
          const size_t i1 = broadcastOffset(in1_dim, b, c, h, w);
          g0[i0] += dy_[o] * c1[i1];
          g1[i1] += dy_[o] * c0[i0];
        }

  float *d0_ = d0.getData<float>();
  float *d1_ = d1.getData<float>();
  for (size_t i = 0; i < g0.size(); ++i)
    d0_[i] = g0[i];
  for (size_t i = 0; i < g1.size(); ++i)
    d1_[i] = g1[i];
}

void CustomMultiplyTrainLayer::exportTo(
  nntrainer::Exporter &exporter,
  const ml::train::ExportMethods &method) const {
  base_.exportTo(exporter, method);
}

void CustomMultiplyTrainLayer::setProperty(
  const std::vector<std::string> &values) {
  // The base's inplace setting has no effect here: this layer does not override
  // initializeInPlace(), so it always runs with inplace=false.
  base_.setProperty(values);
}

void CustomMultiplyTrainLayer::setBatch(nntrainer::RunLayerContext &context,
                                        unsigned int batch) {
  base_.setBatch(context, batch);
  context.updateTensor(in0_cache_idx, batch);
  context.updateTensor(in1_cache_idx, batch);
}

} // namespace causallm
