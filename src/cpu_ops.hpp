#pragma once

#include "tensor.hpp"

// Decode BF16 model data into an FP32 CPU tensor. A vector becomes one row.
Tensor<float> bf16_to_float(const Tensor<std::byte>& tensor);

// RMS Norm operation - normalize each input row, then multiply by a weight tensor
Tensor<float> rms_norm(const Tensor<float>& input,
                       const Tensor<float>& weight, float epsilon);
