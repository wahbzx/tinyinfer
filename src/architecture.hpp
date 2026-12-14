#pragma once

#include "tensor.hpp"

#include <functional>
#include <vector>

using Attention = std::function<Tensor<float>(const Tensor<float>&)>;
using Layer = std::function<Tensor<float>(const Tensor<float>&)>;

// Compose decoder blocks in the order defined by a model architecture.
struct Architecture {
    std::vector<Layer> layers;

    Tensor<float> forward(Tensor<float> x) const;
};

// The attention callable owns its projections and any position or cache state.
struct LlamaDecoderLayer {
    Tensor<float> input_norm_weight;
    Tensor<float> post_attention_norm_weight;
    Tensor<float> gate_weight;
    Tensor<float> up_weight;
    Tensor<float> down_weight;
    float norm_epsilon;
    Attention attention;

    Tensor<float> forward(const Tensor<float>& x) const;
};
