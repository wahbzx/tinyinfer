#include "architecture.hpp"

#include <cmath>
#include <stdexcept>

int main() {
    // Zero attention isolates the normalization, gated MLP, and residual flow.
    const Tensor<float> norm({1.0f}, 1, 1);
    const Tensor<float> projection({1.0f}, 1, 1);
    LlamaDecoderLayer block{norm, norm, projection, projection, projection, 0.0f,
                            [](const Tensor<float>& x) {
                                return Tensor<float>(static_cast<int>(x.rows()),
                                                     static_cast<int>(x.cols()));
                            }};
    Architecture architecture{{[block](const Tensor<float>& x) { return block.forward(x); }}};
    const auto result = architecture.forward(Tensor<float>({2.0f}, 1, 1));
    const float expected = 2.0f + 1.0f / (1.0f + std::exp(-1.0f));
    if (std::abs(result.at(0, 0) - expected) > 1e-6f)
        throw std::runtime_error("Decoder layer result differs from expected gated MLP output");
}
