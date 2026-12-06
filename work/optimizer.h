#pragma once
#include "layers.h"
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

// Optimizers: "adam" (coupled L2, not AdamW), "sgd" / "momentum" (SGD with momentum).
// Assumes layer->dW / db are already averaged over the batch.
template<class T> struct Optimizer {
    enum class Kind { SGD, Adam } kind;
    T lr, beta1 = T(.9), beta2 = T(.999), eps = T(1e-8), momentum = T(.9);
    size_t step = 0;
    std::vector<Matrix<T>> mw, vw, mb, vb;   // Adam: m,v   SGD: v only (velocity)

    Optimizer(const std::string& k, T rate, const std::vector<Dense<T>*>& ls) : lr(rate) {
        if (k == "adam") kind = Kind::Adam;
        else if (k == "sgd" || k == "momentum") kind = Kind::SGD;
        else throw std::invalid_argument("unknown optimizer: " + k);
        for (auto l : ls) {
            mw.emplace_back(l->W.rows, l->W.cols); vw.emplace_back(l->W.rows, l->W.cols);
            mb.emplace_back(1, l->b.cols);         vb.emplace_back(1, l->b.cols);
        }
    }

    void update(const std::vector<Dense<T>*>& ls, T decay) {
        ++step;
        // Bias-correction terms depend only on step: compute once, not per parameter.
        const T c1 = 1 - std::pow(beta1, T(step));
        const T c2 = 1 - std::pow(beta2, T(step));
        for (size_t q = 0; q < ls.size(); ++q) {
            apply(ls[q]->W, ls[q]->dW, mw[q], vw[q], decay, c1, c2);   // weights: L2 decay
            apply(ls[q]->b, ls[q]->db, mb[q], vb[q], T(0),  c1, c2);   // biases: no decay
        }
    }

private:
    void apply(Matrix<T>& P, const Matrix<T>& G, Matrix<T>& M, Matrix<T>& V,
               T decay, T c1, T c2) {
        for (size_t i = 0; i < P.v.size(); ++i) {
            T g = G.v[i] + decay * P.v[i];
            if (kind == Kind::Adam) {
                M.v[i] = beta1 * M.v[i] + (1 - beta1) * g;
                V.v[i] = beta2 * V.v[i] + (1 - beta2) * g * g;
                P.v[i] -= lr * (M.v[i] / c1) / (std::sqrt(V.v[i] / c2) + eps);
            } else {
                V.v[i] = momentum * V.v[i] + g;
                P.v[i] -= lr * V.v[i];
            }
        }
    }
};