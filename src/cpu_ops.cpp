#include "cpu_ops.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

Tensor<float> bf16_to_float(const Tensor<std::byte>& tensor) {
    if (tensor.dtype != "BF16" || tensor.shape.empty() || tensor.shape.size() > 2)
        throw std::invalid_argument("Expected a one or two-dimensional BF16 tensor");

    const auto rows = tensor.shape.size() == 1 ? 1 : tensor.shape[0];
    const auto cols = tensor.shape.back();
    if (rows > std::numeric_limits<int>::max() ||
        cols > std::numeric_limits<int>::max() ||
        rows * cols != tensor.data.size() / 2 || tensor.data.size() % 2 != 0)
        throw std::invalid_argument("Invalid BF16 tensor shape or byte count");

    Tensor<float> result(static_cast<int>(rows), static_cast<int>(cols));
    for (std::size_t i = 0; i < result.data.size(); ++i) {
        const auto low = std::to_integer<std::uint32_t>(tensor.data[2 * i]);
        const auto high = std::to_integer<std::uint32_t>(tensor.data[2 * i + 1]);
        result.data[i] = std::bit_cast<float>((low | (high << 8)) << 16);
    }
    return result;
}

Tensor<float> rms_norm(const Tensor<float>& input,
                       const Tensor<float>& weight, float epsilon) {
    if (input.shape.size() != 2 ||
        (weight.shape.size() != 1 && weight.shape.size() != 2) ||
        input.rows() == 0 || input.cols() == 0 || weight.rows() != 1 ||
        input.cols() != weight.cols() || epsilon < 0.0f)
        throw std::invalid_argument("Invalid RMSNorm dimensions or epsilon");

    Tensor<float> result(Tensor<float>::matrix_dimension(input.rows()),
                         Tensor<float>::matrix_dimension(input.cols()));
    for (std::size_t row = 0; row < input.rows(); ++row) {
        float sum_squares = 0.0f;
        for (std::size_t col = 0; col < input.cols(); ++col) {
            const float value = input.at(row, col);
            sum_squares += value * value;
        }
        const float scale = 1.0f / std::sqrt(sum_squares / input.cols() + epsilon);
        for (std::size_t col = 0; col < input.cols(); ++col)
            result.at(row, col) = input.at(row, col) * scale * weight.at(0, col);
    }
    return result;
}

Tensor<float> linear(const Tensor<float>& input, const Tensor<float>& weight) {
    if (input.shape.size() != 2 || weight.shape.size() != 2 ||
        input.cols() != weight.cols() || input.data.size() != input.rows() * input.cols() ||
        weight.data.size() != weight.rows() * weight.cols())
        throw std::invalid_argument("Invalid linear dimensions");

    Tensor<float> result(Tensor<float>::matrix_dimension(input.rows()),
                         Tensor<float>::matrix_dimension(weight.rows()));
    for (std::size_t row = 0; row < input.rows(); ++row)
        for (std::size_t output = 0; output < weight.rows(); ++output)
            for (std::size_t feature = 0; feature < input.cols(); ++feature)
                result.at(row, output) += input.at(row, feature) * weight.at(output, feature);
    return result;
}

Tensor<float> silu(const Tensor<float>& input) {
    Tensor<float> result(input.shape, input.data);
    for (auto& value : result.data)
        value = value / (1.0f + std::exp(-value));
    return result;
}

Tensor<float> elementwise_mul(const Tensor<float>& a, const Tensor<float>& b) {
    if (a.shape != b.shape || a.data.size() != b.data.size())
        throw std::invalid_argument("Elementwise multiplication requires matching shapes");
    Tensor<float> result(a.shape, a.data);
    for (std::size_t i = 0; i < result.data.size(); ++i)
        result.data[i] *= b.data[i];
    return result;
}
