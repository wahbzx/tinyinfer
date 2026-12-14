#pragma once

#include "tensor.hpp"

// Decode BF16 model data into an FP32 CPU tensor. A vector becomes one row.
Tensor<float> bf16_to_float(const Tensor<std::byte>& tensor);

// RMS Norm operation - normalize each input row, then multiply by a weight tensor
Tensor<float> rms_norm(const Tensor<float>& input,
                       const Tensor<float>& weight, float epsilon);

// Apply weights stored as [output_features, input_features].
Tensor<float> linear(const Tensor<float>& input, const Tensor<float>& weight);
Tensor<float> silu(const Tensor<float>& input);
Tensor<float> elementwise_mul(const Tensor<float>& a, const Tensor<float>& b);
