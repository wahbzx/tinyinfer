#pragma once

#include <vector>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <cstddef>
#include <string>
#include <utility>

template <typename T>
class Tensor {
    static std::size_t checked_size(int rows, int cols) {
        if (rows < 0 || cols < 0)
            throw std::invalid_argument("Invalid tensor dimensions");
        return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    }

    static int checked_int(std::size_t dimension) {
        if (dimension > std::numeric_limits<int>::max())
            throw std::invalid_argument("Tensor dimension exceeds matrix limit");
        return static_cast<int>(dimension);
    }

  public:
    std::vector<T> data;
    std::vector<std::size_t> shape; // Use shape instead of seperate row and col fields and just extract when
    std::string dtype;

    // We don't want to modify the underlying weights from the model
    Tensor(const std::vector<T>& values, int rows, int cols)
        : data(values), shape{static_cast<std::size_t>(rows), static_cast<std::size_t>(cols)} {
        if (data.size() != checked_size(rows, cols))
            throw std::invalid_argument("Invalid tensor dimensions or data size");
    }

    Tensor(int rows, int cols) 
        : data(checked_size(rows, cols), T{}),
          shape{static_cast<std::size_t>(rows), static_cast<std::size_t>(cols)} {}

    // A loaded tensor keeps its on-disk dtype and shape until decoded i.e. BF16 (for now, but maybe INT4 when introducing quantisation)
    Tensor(std::string dtype, std::vector<std::size_t> shape, std::vector<T> values)
        : data(std::move(values)), shape(std::move(shape)), dtype(std::move(dtype)) {}

    Tensor(std::vector<std::size_t> shape, std::vector<T> values)
        : data(std::move(values)), shape(std::move(shape)) {}

    std::size_t rows() const { return matrix_rows(); }
    std::size_t cols() const { return matrix_cols(); }
    static int matrix_dimension(std::size_t value) { return checked_int(value); }

    std::size_t matrix_rows() const {
        if (shape.size() == 1) return 1; // Vectors are just treated as one row of values
        if (shape.size() == 2) return shape[0];
        throw std::invalid_argument("Expected a vector or matrix");
    }

    std::size_t matrix_cols() const {
        if (shape.size() == 1) return shape[0];
        if (shape.size() == 2) return shape[1];
        throw std::invalid_argument("Expected a vector or matrix");
    }

    void print() const {
        for (std::size_t r=0; r< rows(); r++) {
            std::cout << "|";
            for (std::size_t c=0; c < cols(); c++) {
                std::cout << data[r * cols() + c] << " ";
            }
            std::cout << "|\n";
        }
    }

    T& at(int row, int col) {
        return data[row * cols() + col];
    }

    const T& at(int row, int col) const {
        return data[row * cols() + col];
    }

};


template <typename T>
Tensor<T> add(const Tensor<T> &a, const Tensor<T> &b) {
    if (a.shape != b.shape || (a.shape.size() != 1 && a.shape.size() != 2))
        throw std::invalid_argument("Dimensions of matrices aren't the same");

    Tensor<T> c(a.shape, std::vector<T>(a.data.size()));
    for (std::size_t i = 0; i < a.data.size(); i++)
        c.data[i] = a.data[i] + b.data[i];

    return c;
}

template <typename T>
Tensor<T> sub(const Tensor<T> &a, const Tensor<T> &b) {
    if (a.shape != b.shape || (a.shape.size() != 1 && a.shape.size() != 2))
        throw std::invalid_argument("Dimensions of matrices aren't the same");

    Tensor<T> c(a.shape, std::vector<T>(a.data.size()));
    for (std::size_t i = 0; i < a.data.size(); i++)
        c.data[i] = a.data[i] - b.data[i];

    return c;
}

// Very naive and mat-mul implementation just to establish correctness baseline
template <typename T>
Tensor<T> mat_mul(const Tensor<T> &a, const Tensor<T> &b) {
    if (a.shape.size() != 2 || b.shape.size() != 2 || a.cols() != b.rows())
        throw std::invalid_argument("Dimension of matrices are incompatible");

    Tensor<T> c(Tensor<T>::matrix_dimension(a.rows()), Tensor<T>::matrix_dimension(b.cols()));
    for (std::size_t i = 0; i < c.rows(); i++) {
        for (std::size_t j=0; j < c.cols(); j++) {
            for (std::size_t k=0; k < a.cols(); k++) {
                c.data[i * c.cols() + j] += a.data[i * a.cols() + k] * b.data[k * b.cols() + j];
            }
        }
    }
    return c;
}
