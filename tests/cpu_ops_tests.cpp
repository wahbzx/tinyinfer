#include "cpu_ops.hpp"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

int main() {
    try {
        const Tensor<std::byte> tensor{"BF16", {4}, {
            std::byte{0x80}, std::byte{0x3f}, // 1.0
            std::byte{0x00}, std::byte{0xc0}, // -2.0
            std::byte{0x80}, std::byte{0x40}, // 4.0
            std::byte{0x00}, std::byte{0x00}  // 0.0
        }};
        const auto decoded = bf16_to_float(tensor);
        require(decoded.rows() == 1 && decoded.cols() == 4 &&
                decoded.data == std::vector<float>({1.0f, -2.0f, 4.0f, 0.0f}),
                "BF16 decoding differs from expected values");
        const Tensor<float> vector{{4}, {1.0f, 2.0f, 3.0f, 4.0f}};
        require(vector.rows() == 1 && vector.cols() == 4 && vector.at(0, 2) == 3.0f,
                "Vector dimensions or indexing differ from expected values");
        const auto vector_sum = add(vector, vector);
        require(vector_sum.shape == std::vector<std::size_t>{4} &&
                vector_sum.data == std::vector<float>({2.0f, 4.0f, 6.0f, 8.0f}),
                "Vector addition should preserve its shape");
        const auto result = rms_norm(Tensor<float>({3.0f, 4.0f, 0.0f, 5.0f}, 2, 2),
                                     Tensor<float>({2.0f, 0.5f}, 1, 2), 0.0f);
        require(result.rows() == 2 && result.cols() == 2 &&
                std::abs(result.at(0, 0) - 6.0f / std::sqrt(12.5f)) < 1e-6f &&
                std::abs(result.at(0, 1) - 2.0f / std::sqrt(12.5f)) < 1e-6f &&
                result.at(1, 0) == 0.0f &&
                std::abs(result.at(1, 1) - 2.5f / std::sqrt(12.5f)) < 1e-6f,
                "RMSNorm result differs from expected values");
        require(rms_norm(Tensor<float>({0.0f}, 1, 1),
                         Tensor<float>({2.0f}, 1, 1), 1e-5f).at(0, 0) == 0.0f,
                "RMSNorm zero input should produce zero");
        try {
            rms_norm(Tensor<float>({1.0f}, 1, 1),
                     Tensor<float>({1.0f, 2.0f}, 1, 2), 1e-5f);
            throw std::runtime_error("RMSNorm accepted mismatched dimensions");
        } catch (const std::invalid_argument&) {
        }
    } catch (const std::exception& error) {
        std::cerr << "cpu_ops_tests: " << error.what() << '\n';
        return 1;
    }
    std::cout << "cpu_ops_tests: passed\n";
}
