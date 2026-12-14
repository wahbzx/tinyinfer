#include "architecture.hpp"
#include "cpu_ops.hpp"

#include <stdexcept>

Tensor<float> Architecture::forward(Tensor<float> x) const {
    for (const auto& layer : layers)
        x = layer(x);
    return x;
}

Tensor<float> LlamaDecoderLayer::forward(const Tensor<float>& x) const {
    if (!attention) throw std::invalid_argument("Decoder layer requires attention");

    const auto a = add(x, attention(rms_norm(x, input_norm_weight, norm_epsilon)));
    const auto n = rms_norm(a, post_attention_norm_weight, norm_epsilon);

    const auto gate = silu(linear(n, gate_weight));
    const auto up = linear(n, up_weight);
    const auto mlp = linear(elementwise_mul(gate, up), down_weight);

    return add(a, mlp);
}
