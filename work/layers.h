#pragma once
#include "matrix.h"
#include <random>
#include <stdexcept>

// Fully-connected layer: z = x * W + b, with optional (inverted) dropout.
template<class T>
class Dense {
public:
    Matrix<T> W, b, x, dW, db;   // weights, bias, cached input, gradients
    T dropout = 0;
    Matrix<T> mask;              // dropout mask, set only during training

    Dense(size_t in, size_t out, std::mt19937& rng, T drop = 0)
        : W(in, out), b(1, out), dW(in, out), db(1, out), dropout(drop) {
        // He initialization: N(0, sqrt(2 / fan_in)); biases stay zero.
        std::normal_distribution<T> n(0, std::sqrt(T(2) / T(in)));
        for (auto& q : W.v) {
            q = n(rng);
        }
    }

    Matrix<T> forward(const Matrix<T>& input, bool training, std::mt19937& rng) {
        x = input;                       // cache for backward
        Matrix<T> z = matmul(x, W);
        add_bias(z, b);

        if (training && dropout > 0) {
            mask = Matrix<T>(z.rows, z.cols);
            std::bernoulli_distribution keep(1.0 - dropout);
            for (size_t i = 0; i < z.v.size(); ++i) {
                // Inverted dropout: scale kept units so inference needs no rescale.
                mask.v[i] = keep(rng) ? T(1) / (T(1) - dropout) : T(0);
                z.v[i] *= mask.v[i];
            }
        }
        return z;
    }

    // dz = dL/dz. Fills dW and db, returns dL/dx.
    Matrix<T> backward(const Matrix<T>& dz) {
        Matrix<T> g = dz;

        if (!mask.v.empty()) {
            for (size_t i = 0; i < g.v.size(); ++i) {
                g.v[i] *= mask.v[i];
            }
            mask = Matrix<T>();          // clear so inference-mode calls are unaffected
        }

        dW = matmul_AT_B(x, g);          // x^T * g

        db.fill(T{});                    // column sums of g
        for (size_t i = 0; i < g.rows; ++i) {
            for (size_t j = 0; j < g.cols; ++j) {
                db(0, j) += g(i, j);
            }
        }

        return matmul_A_BT(g, W);        // g * W^T
    }
};

template<class T>
Matrix<T> relu(Matrix<T> z) {
    for (auto& x : z.v) {
        x = std::max(T{}, x);
    }
    return z;
}

// Row-wise softmax, numerically stable (subtract the row max before exp).
template<class T>
Matrix<T> softmax(const Matrix<T>& z) {
    Matrix<T> p(z.rows, z.cols);
    for (size_t i = 0; i < z.rows; ++i) {
        T m = z(i, 0);
        for (size_t j = 1; j < z.cols; ++j) {
            m = std::max(m, z(i, j));
        }

        T s = 0;
        for (size_t j = 0; j < z.cols; ++j) {
            p(i, j) = std::exp(z(i, j) - m);
            s += p(i, j);
        }
        for (size_t j = 0; j < z.cols; ++j) {
            p(i, j) /= s;
        }
    }
    return p;
}