// SPDX-License-Identifier: Apache-2.0
/**
 * Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.
 *
 * @file   avx2_impl_generic.cpp
 * @date   09 Dec 2026
 * @see    https://github.com/nntrainer/nntrainer
 * @author prachi-t17 <prachi.t@samsung.com>
 * @bug    No known bugs
 * @brief  Plain C++ versions of the nntrainer::avx2 kernels, for x86 CPUs
 *         without AVX2, FMA or F16C (meson -Dx86-simd=none). The x86 backend
 *         calls these in place of avx2_impl.cpp; OpenBLAS still picks its own
 *         kernels for the CPU at run time.
 *
 */

#include "avx2_impl.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fallback_internal.h>
#include <fp16.h>
#include <nntrainer_error.h>
#include <stdexcept>
#include <vector>

namespace nntrainer::avx2 {

void unpack_q4_0x8_transpose16(const void *src, unsigned short *__restrict dT,
                               unsigned short *__restrict qsT, int N, int K,
                               int CT) {
  __fallback_unpack_q4_0x8_transpose16(src, dT, qsT, N, K, CT);
}

void convert_q4_0x8_shuffle_dispatch_avx(const void *src, uint16_t *d_out,
                                         uint8_t *qs_out, int N, int K) {
  throw std::runtime_error(
    "convert_q4_0x8_shuffle_dispatch_avx needs an AVX2 build (x86-simd=avx2)");
}

bool is_valid(const unsigned int N, const float *X) {
  return __fallback_isValid(N, X);
}

void custom_scopy(const unsigned int N, const float *X, const int incX,
                  float *Y, const int incY) {
  // Same as the AVX2 version: a contiguous copy (incX and incY are unused).
  std::memcpy(Y, X, static_cast<size_t>(N) * sizeof(float));
}

void transpose_matrix(const unsigned int M, const unsigned int N,
                      const float *src, unsigned int ld_src, float *dst,
                      unsigned int ld_dst) {
  __fallback_transpose_matrix(M, N, src, ld_src, dst, ld_dst);
}

void swiglu(const unsigned int N, float *X, const float *Y, const float *Z) {
  for (unsigned int i = 0; i < N; ++i)
    X[i] = (Y[i] / (1.f + std::exp(-Y[i]))) * Z[i];
}

void swiglu(const unsigned int N, float *X, const float *Y, const float *Z,
            float alpha) {
  for (unsigned int i = 0; i < N; ++i)
    X[i] = (Y[i] / (1.f + std::exp(-alpha * Y[i]))) * Z[i];
}

void tanh_gelu_v2(const unsigned int N, const float *X, float *Y) {
  for (unsigned int i = 0; i < N; ++i) {
    const float x = X[i];
    Y[i] = 0.5f * x *
           (1.0f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
  }
}

void tanh_gelu_mul(const unsigned int N, float *X, const float *Y,
                   const float *Z) {
  for (unsigned int i = 0; i < N; ++i) {
    const float y = Y[i];
    X[i] = 0.5f * y *
           (1.0f + std::tanh(0.7978845608f * (y + 0.044715f * y * y * y))) *
           Z[i];
  }
}

void gelu_v2(const unsigned int N, const float *X, float *Y) {
  for (unsigned int i = 0; i < N; ++i) {
    const float x = X[i];
    Y[i] = 0.5f * x * (1.0f + std::erf(x / std::sqrt(2.0f)));
  }
}

void ele_mul(const unsigned int N, const float *X, const float *Y, float *Z,
             float alpha, float beta, unsigned int i_stride,
             unsigned int o_stride) {
  __fallback_ele_mul(N, X, Y, Z, alpha, beta, i_stride, o_stride);
}

void ele_add(const unsigned int N, const float *X, const float *Y, float *Z,
             float alpha, float beta, unsigned int i_stride,
             unsigned int o_stride) {
  __fallback_ele_add(N, X, Y, Z, alpha, beta, i_stride, o_stride);
}

/**
 * @brief Softmax over rows [start_row, end_row) for every head (column), in
 * place. With @a sink, each head's sink logit joins the max and the sum.
 */
static void softmax_rows(float *qk_out, size_t start_row, size_t end_row,
                         size_t num_heads, const float *sink) {
  if (start_row >= end_row && sink == nullptr)
    return;
  std::vector<float> max_vals(num_heads);
  std::vector<float> sum_vals(num_heads, 0.0f);

  size_t first = start_row;
  if (sink != nullptr) {
    std::copy(sink, sink + num_heads, max_vals.begin());
  } else {
    std::copy(qk_out + start_row * num_heads,
              qk_out + (start_row + 1) * num_heads, max_vals.begin());
    first = start_row + 1;
  }
  for (size_t r = first; r < end_row; ++r) {
    const float *row = qk_out + num_heads * r;
    for (size_t c = 0; c < num_heads; ++c)
      max_vals[c] = std::max(max_vals[c], row[c]);
  }

  if (sink != nullptr) {
    for (size_t c = 0; c < num_heads; ++c)
      sum_vals[c] = std::exp(sink[c] - max_vals[c]);
  }
  for (size_t r = start_row; r < end_row; ++r) {
    float *row = qk_out + num_heads * r;
    for (size_t c = 0; c < num_heads; ++c) {
      const float e = std::exp(row[c] - max_vals[c]);
      row[c] = e;
      sum_vals[c] += e;
    }
  }

  for (size_t c = 0; c < num_heads; ++c)
    sum_vals[c] = 1.0f / sum_vals[c];
  for (size_t r = start_row; r < end_row; ++r) {
    float *row = qk_out + num_heads * r;
    for (size_t c = 0; c < num_heads; ++c)
      row[c] *= sum_vals[c];
  }
}

template <>
void softmax_row_inplace(float *qk_out, size_t start_row, size_t end_row,
                         size_t num_heads, float *sink) {
  softmax_rows(qk_out, start_row, end_row, num_heads, sink);
}

template <>
void softmax_row(float *qk_out, size_t start_row, size_t end_row,
                 size_t num_heads, float *sink) {
  softmax_rows(qk_out, start_row, end_row, num_heads, sink);
}

void causal_depthwise_conv1d_k3(const float *input, const float *packed_weight,
                                const float *bias, float *output,
                                unsigned int B, unsigned int H,
                                unsigned int W) {
  const float *w0 = packed_weight;
  const float *w1 = packed_weight + W;
  const float *w2 = packed_weight + 2 * W;

  for (unsigned int b = 0; b < B; ++b) {
    const float *x_base = input + static_cast<size_t>(b) * H * W;
    float *y_base = output + static_cast<size_t>(b) * H * W;
    for (unsigned int c = 0; c < W; ++c) {
      float prev2 = 0.0f, prev1 = 0.0f;
      for (unsigned int t = 0; t < H; ++t) {
        const float cur = x_base[static_cast<size_t>(t) * W + c];
        float acc = w0[c] * cur + w1[c] * prev1 + w2[c] * prev2;
        if (bias)
          acc += bias[c];
        y_base[static_cast<size_t>(t) * W + c] = acc;
        prev2 = prev1;
        prev1 = cur;
      }
    }
  }
}

void causal_depthwise_conv1d_k3_decode(const float *x_cur,
                                       const float *packed_weight, float *state,
                                       float *y_cur, unsigned int W) {
  const float *w0 = packed_weight;
  const float *w1 = packed_weight + W;
  const float *w2 = packed_weight + 2 * W;
  for (unsigned int c = 0; c < W; ++c) {
    const float s0 = state[c];     // x_{t-2}
    const float s1 = state[W + c]; // x_{t-1}
    y_cur[c] = w0[c] * x_cur[c] + w1[c] * s1 + w2[c] * s0;
    state[c] = s1;
    state[W + c] = x_cur[c];
  }
}

void compute_fp16vcache_fp32_transposed(int row_num, const float *in,
                                        const uint16_t *vcache, float *output,
                                        int num_cache_head, int gqa_size,
                                        int head_dim, size_t local_window_size,
                                        int head_start, int head_end) {
  const int actual_head_end = (head_end < 0) ? num_cache_head : head_end;
  NNTR_THROW_IF(head_start >= actual_head_end, std::invalid_argument)
    << "head_start (" << head_start << ") must be less than head_end ("
    << actual_head_end << ")";

  const size_t rows = static_cast<size_t>(row_num) + 1;
  const size_t first = rows <= local_window_size ? 0 : rows - local_window_size;
  std::vector<float> v(head_dim);

  for (int n = head_start; n < actual_head_end; ++n) {
    for (int h = 0; h < gqa_size; ++h) {
      float *out = output + (static_cast<size_t>(n) * gqa_size + h) * head_dim;
      std::fill(out, out + head_dim, 0.0f);
    }
    for (size_t j = first; j < rows; ++j) {
      const uint16_t *vptr =
        vcache + (j * num_cache_head + n) * static_cast<size_t>(head_dim);
      for (int d = 0; d < head_dim; ++d)
        v[d] = compute_fp16_to_fp32(vptr[d]);
      for (int h = 0; h < gqa_size; ++h) {
        const float a =
          in[(j - first) * static_cast<size_t>(gqa_size) * num_cache_head +
             static_cast<size_t>(n) * gqa_size + h];
        float *out =
          output + (static_cast<size_t>(n) * gqa_size + h) * head_dim;
        for (int d = 0; d < head_dim; ++d)
          out[d] += a * v[d];
      }
    }
  }
}

template <>
void compute_kcaches(const float *in, const uint16_t *kcache, float *output,
                     int num_rows, int num_cache_head, int head_dim,
                     int gqa_size, int tile_size, size_t local_window_size,
                     int head_start, int head_end) {
  const int actual_head_end = (head_end < 0) ? num_cache_head : head_end;
  NNTR_THROW_IF(head_start >= actual_head_end, std::invalid_argument)
    << "head_start (" << head_start << ") must be less than head_end ("
    << actual_head_end << ")";

  const size_t rows = static_cast<size_t>(num_rows);
  const size_t start_row =
    rows < local_window_size ? 0 : rows - local_window_size;
  const float sqrt_dim = std::sqrt(static_cast<float>(head_dim));
  std::vector<float> k(head_dim);

  for (int n = head_start; n < actual_head_end; ++n) {
    for (size_t row = start_row; row < rows; ++row) {
      const uint16_t *kptr =
        kcache + (row * num_cache_head + n) * static_cast<size_t>(head_dim);
      for (int d = 0; d < head_dim; ++d)
        k[d] = compute_fp16_to_fp32(kptr[d]);
      for (int g = 0; g < gqa_size; ++g) {
        const float *q =
          in + (static_cast<size_t>(n) * gqa_size + g) * head_dim;
        float sum = 0.0f;
        for (int d = 0; d < head_dim; ++d)
          sum += q[d] * k[d];
        output[(row - start_row) * num_cache_head * gqa_size +
               static_cast<size_t>(n) * gqa_size + g] = sum / sqrt_dim;
      }
    }
  }
}

void compute_rotary_emb_value(unsigned int width, unsigned int dim,
                              unsigned int half_, float *inout, void *output,
                              const float *cos_, const float *sin_,
                              bool only_convert_to_fp16) {
  uint16_t *out16 = static_cast<uint16_t *>(output);
  for (unsigned int w = 0; w < width; w += dim) {
    for (unsigned int k = 0; k < half_; ++k) {
      const unsigned int i0 = w + k;
      const unsigned int i1 = i0 + half_;
      const float a = inout[i0];
      const float b = inout[i1];
      if (only_convert_to_fp16) {
        if (out16 != nullptr) {
          out16[i0] = compute_fp32_to_fp16(a);
          out16[i1] = compute_fp32_to_fp16(b);
        }
        continue;
      }
      const float c = cos_[k];
      const float s = sin_[k];
      const float out0 = a * c - b * s;
      const float out1 = a * s + b * c;
      if (out16 != nullptr) {
        out16[i0] = compute_fp32_to_fp16(out0);
        out16[i1] = compute_fp32_to_fp16(out1);
      } else {
        inout[i0] = out0;
        inout[i1] = out1;
      }
    }
  }
}

void rms_norm_wrt_width_fp32_intrinsic(const float *__restrict X,
                                       float *__restrict Y, size_t H, size_t W,
                                       float epsilon) {
  __fallback_rms_norm_wrt_width_fp32_intrinsic(X, Y, H, W, epsilon);
}

template <>
void clamp(const float *input, float *output, size_t length, float lower_bound,
           float upper_bound) {
  for (size_t i = 0; i < length; ++i)
    output[i] = std::clamp(input[i], lower_bound, upper_bound);
}

void copy_f16_f32(unsigned int N, const uint16_t *input, float *output) {
  for (unsigned int i = 0; i < N; ++i)
    output[i] = compute_fp16_to_fp32(input[i]);
}

void copy_f32_f16(unsigned int N, const float *input, uint16_t *output) {
  for (unsigned int i = 0; i < N; ++i)
    output[i] = compute_fp32_to_fp16(input[i]);
}

void create_q4_0_weights(const uint8_t *int4_weight, uint8_t *q4_0_weight) {
  __fallback_create_q4_0_weights(int4_weight, q4_0_weight);
}

void transform_int4_osv32_isv2_to_q4_0x8(size_t N, size_t K,
                                         const uint8_t *osv32_weights,
                                         const uint16_t *osv32_scales,
                                         size_t scale_group_size,
                                         void *dst_q4_0x) {
  __fallback_transform_int4_osv32_isv2_to_q4_0(
    N, K, osv32_weights, osv32_scales, scale_group_size, 8, dst_q4_0x);
}

/**
 * @brief Weight nibble k of a QS4CX row as a signed int4 (stored value - 8).
 */
static inline int32_t qs4cx_weight(const uint8_t *row, size_t k) {
  const uint8_t b = row[k >> 1];
  return static_cast<int32_t>((k & 1) ? (b >> 4) : (b & 0x0F)) - 8;
}

void qs4cx_prepare_lhs_f16(size_t N, const uint16_t *input, float *output) {
  for (size_t i = 0; i < N; ++i)
    output[i] = compute_fp16_to_fp32(input[i]) * QS4CX_LHS_SCALE;
}

void qs4cx_f32acc_rows(size_t M, size_t K, const float *x, size_t ldx,
                       const uint8_t *w, size_t row_bytes, size_t nrows,
                       float *acc) {
  // The int4 is scaled by 2^28 to cancel QS4CX_LHS_SCALE on the activation,
  // as the AVX2 version decodes it.
  constexpr float W_SCALE = 268435456.0f; // 2^28
  for (size_t m = 0; m < M; ++m) {
    const float *xr = x + m * ldx;
    float *out = acc + m * QS4CX_ROWS_PER_BLOCK;
    std::fill(out, out + QS4CX_ROWS_PER_BLOCK, 0.0f);
    for (size_t i = 0; i < nrows; ++i) {
      const uint8_t *row = w + i * row_bytes;
      float sum = 0.0f;
      for (size_t k = 0; k < K; ++k)
        sum += xr[k] * (static_cast<float>(qs4cx_weight(row, k)) * W_SCALE);
      out[i] = sum;
    }
  }
}

void qs4cx_qa8dx_rows(size_t M, size_t K, const int8_t *lhs, size_t lhs_stride,
                      const uint8_t *w, size_t row_bytes, size_t nrows,
                      int32_t *iacc) {
  constexpr size_t LHS_HEAD = sizeof(float) + sizeof(int32_t);
  for (size_t m = 0; m < M; ++m) {
    const int8_t *row_m = lhs + m * lhs_stride;
    int32_t offset;
    std::memcpy(&offset, row_m + sizeof(float), sizeof(int32_t));
    const int8_t *xv = row_m + LHS_HEAD;
    for (size_t i = 0; i < nrows; ++i) {
      const uint8_t *row = w + i * row_bytes;
      int32_t sum = 0;
      for (size_t k = 0; k < K; ++k)
        sum += (static_cast<int32_t>(xv[k]) + offset) * qs4cx_weight(row, k);
      iacc[m * QS4CX_ROWS_PER_BLOCK + i] = sum;
    }
  }
}

} // namespace nntrainer::avx2
