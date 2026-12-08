// SPDX-License-Identifier: Apache-2.0
/**
 * @file   causal_conv1d_train_layer.cpp
 * @brief  Causal depthwise Conv1D layer with a backward pass (for LoRA)
 */

#include "causal_conv1d_train_layer.h"

#include <limits>
#include <vector>

#include <nntrainer_error.h>

namespace causallm {

CausalConv1DTrainLayer::CausalConv1DTrainLayer() :
  CausalConv1DLayer(), x_cache_idx(std::numeric_limits<unsigned int>::max()) {}

void CausalConv1DTrainLayer::finalize(nntrainer::InitLayerContext &context) {
  // Base requests weight 0 (frozen) and conv_state; ours come after.
  CausalConv1DLayer::finalize(context);

  nntrainer::TensorDim x_dim(context.getInputDimensions()[0]);
  x_dim.setTensorType(
    {context.getFormat(), nntrainer::TensorDim::DataType::FP32});
  x_cache_idx = context.requestTensor(
    x_dim, "x_cache", nntrainer::Initializer::NONE, false,
    nntrainer::TensorLifespan::ITERATION_LIFESPAN);
}

void CausalConv1DTrainLayer::forwarding(nntrainer::RunLayerContext &context,
                                        bool training) {
  nntrainer::Tensor &input = context.getInput(0);
  nntrainer::Tensor &output = context.getOutput(0);
  nntrainer::Tensor &w_tensor = context.getWeight(0);

  const unsigned int B = input.batch();
  const unsigned int H = input.height();
  const unsigned int W = input.width();

  const float *x = input.getData<float>();
  const float *w = w_tensor.getData<float>();
  float *y = output.getData<float>();

  for (unsigned int b = 0; b < B; ++b) {
    const float *xb = x + (size_t)b * H * W;
    float *yb = y + (size_t)b * H * W;
    for (unsigned int t = 0; t < H; ++t) {
      for (unsigned int f = 0; f < W; ++f) {
        float acc = w[f] * xb[(size_t)t * W + f];
        if (t >= 1)
          acc += w[W + f] * xb[(size_t)(t - 1) * W + f];
        if (t >= 2)
          acc += w[2 * W + f] * xb[(size_t)(t - 2) * W + f];
        yb[(size_t)t * W + f] = acc;
      }
    }
  }

  if (training) {
    float *xc = context.getTensor(x_cache_idx).getData<float>();
    const size_t n = (size_t)B * H * W;
    for (size_t i = 0; i < n; ++i)
      xc[i] = x[i];
  }
}

void CausalConv1DTrainLayer::calcDerivative(
  nntrainer::RunLayerContext &context) {
  const nntrainer::Tensor &dy = context.getIncomingDerivative(0);
  nntrainer::Tensor &dx = context.getOutgoingDerivative(0);
  nntrainer::Tensor &w_tensor = context.getWeight(0);

  const unsigned int B = dy.batch();
  const unsigned int H = dy.height();
  const unsigned int W = dy.width();

  const float *w = w_tensor.getData<float>();
  const float *dyp = dy.getData<float>();
  float *dxp = dx.getData<float>();

  // y[t] = w0*x[t] + w1*x[t-1] + w2*x[t-2]
  // dx[t] = w0*dy[t] + w1*dy[t+1] + w2*dy[t+2]
  for (unsigned int b = 0; b < B; ++b) {
    const float *dyb = dyp + (size_t)b * H * W;
    float *dxb = dxp + (size_t)b * H * W;
    for (unsigned int t = 0; t < H; ++t) {
      for (unsigned int f = 0; f < W; ++f) {
        float acc = w[f] * dyb[(size_t)t * W + f];
        if (t + 1 < H)
          acc += w[W + f] * dyb[(size_t)(t + 1) * W + f];
        if (t + 2 < H)
          acc += w[2 * W + f] * dyb[(size_t)(t + 2) * W + f];
        dxb[(size_t)t * W + f] = acc;
      }
    }
  }
}

void CausalConv1DTrainLayer::calcGradient(nntrainer::RunLayerContext &context) {
  // The weight is requested with trainable=false in the base layer (frozen
  // under LoRA): then there is no gradient to write and we do nothing.
  if (!context.weightHasGradient(0))
    return;

  const nntrainer::Tensor &dy = context.getIncomingDerivative(0);
  const unsigned int B = dy.batch();
  const unsigned int H = dy.height();
  const unsigned int W = dy.width();

  const float *dyp = dy.getData<float>();
  const float *x = context.getTensor(x_cache_idx).getData<float>();

  std::vector<float> acc((size_t)K * W, 0.0f);
  for (unsigned int b = 0; b < B; ++b) {
    const float *dyb = dyp + (size_t)b * H * W;
    const float *xb = x + (size_t)b * H * W;
    for (unsigned int t = 0; t < H; ++t) {
      for (unsigned int f = 0; f < W; ++f) {
        const float g = dyb[(size_t)t * W + f];
        acc[f] += g * xb[(size_t)t * W + f];
        if (t >= 1)
          acc[W + f] += g * xb[(size_t)(t - 1) * W + f];
        if (t >= 2)
          acc[2 * W + f] += g * xb[(size_t)(t - 2) * W + f];
      }
    }
  }

  float *gw = context.getWeightGrad(0).getData<float>();
  const bool first = context.isGradientFirstAccess(0);
  for (size_t i = 0; i < (size_t)K * W; ++i) {
    if (first)
      gw[i] = acc[i];
    else
      gw[i] += acc[i];
  }
}

} // namespace causallm
