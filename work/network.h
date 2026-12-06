#pragma once
#include "optimizer.h"
#include "data.h"
#include <memory>
#include <numeric>

struct Network {
    std::vector<std::unique_ptr<Dense<float>>> layers;
    std::mt19937 rng;
    float dropout;

    // sizes = {input, hidden..., output}. Dropout is applied to hidden layers only.
    Network(const std::vector<int>& sizes, uint32_t seed, float drop = 0)
        : rng(seed), dropout(drop) {
        for (size_t i = 1; i < sizes.size(); ++i) {
            bool is_hidden = (i + 1 < sizes.size());
            layers.emplace_back(
                new Dense<float>(sizes[i - 1], sizes[i], rng, is_hidden ? drop : 0.f));
        }
    }

    // Returns softmax probabilities. ReLU after every layer except the last.
    Matrix<float> forward(const Matrix<float>& x, bool training = false) {
        Matrix<float> a = x;
        for (size_t i = 0; i < layers.size(); ++i) {
            a = layers[i]->forward(a, training, rng);
            if (i + 1 < layers.size()) {
                a = relu(std::move(a));
            }
        }
        return softmax(a);
    }

    std::vector<Dense<float>*> ptrs() {
        std::vector<Dense<float>*> p;
        for (auto& l : layers) {
            p.push_back(l.get());
        }
        return p;
    }

    // Backprop through softmax + cross-entropy, then through each layer in reverse.
    void backward(const Matrix<float>& probs, const std::vector<int>& y) {
        // Fused softmax + CE gradient: (probs - one_hot) / batch_size
        Matrix<float> g = probs;
        float batch = float(g.rows);
        for (size_t i = 0; i < g.rows; ++i) {
            g(i, y[i]) -= 1.f;
        }
        for (float& q : g.v) {
            q /= batch;
        }

        for (size_t ri = layers.size(); ri-- > 0;) {
            if (ri + 1 < layers.size()) {
                // d(ReLU)/dz: zero the gradient where the hidden activation was not positive.
                // The hidden activation is recoverable from the next layer's cached input.
                const Matrix<float>& act = layers[ri + 1]->x;
                for (size_t i = 0; i < g.v.size(); ++i) {
                    if (act.v[i] <= 0) g.v[i] = 0;
                }
            }
            g = layers[ri]->backward(g);
        }
    }
};

// Mean cross-entropy loss (probabilities clamped to avoid log(0)).
inline float ce_loss(const Matrix<float>& p, const std::vector<int>& y) {
    float s = 0;
    for (size_t i = 0; i < y.size(); ++i) {
        s -= std::log(std::max(1e-7f, p(i, y[i])));
    }
    return s / y.size();
}

inline float accuracy(const Matrix<float>& p, const std::vector<int>& y) {
    size_t ok = 0;
    for (size_t i = 0; i < y.size(); ++i) {
        size_t q = 0;
        for (size_t j = 1; j < p.cols; ++j) {
            if (p(i, j) > p(i, q)) q = j;
        }
        if (int(q) == y[i]) ++ok;
    }
    return float(ok) / y.size();
}

// One pass over the data in shuffled mini-batches.
inline void train_epoch(Network& net, Optimizer<float>& opt, const Dataset& d,
                        size_t batch, float decay, uint32_t shuffle_seed) {
    std::vector<size_t> ids(d.y.size());
    std::iota(ids.begin(), ids.end(), 0);
    std::mt19937 s(shuffle_seed);
    std::shuffle(ids.begin(), ids.end(), s);

    for (size_t at = 0; at < ids.size(); at += batch) {
        size_t n = std::min(batch, ids.size() - at);

        // Gather the mini-batch.
        Matrix<float> xb(n, d.x.cols);
        std::vector<int> yb(n);
        for (size_t i = 0; i < n; ++i) {
            yb[i] = d.y[ids[at + i]];
            for (size_t j = 0; j < d.x.cols; ++j) {
                xb(i, j) = d.x(ids[at + i], j);
            }
        }

        auto p = net.forward(xb, true);
        net.backward(p, yb);
        opt.update(net.ptrs(), decay);
    }
}

// Rows [from, from + n) of d.
inline Dataset subset(const Dataset& d, size_t from, size_t n) {
    Dataset o{Matrix<float>(n, d.x.cols), std::vector<int>(n)};
    for (size_t i = 0; i < n; ++i) {
        o.y[i] = d.y[from + i];
        for (size_t j = 0; j < d.x.cols; ++j) {
            o.x(i, j) = d.x(from + i, j);
        }
    }
    return o;
}

// Returns {loss, accuracy}.
inline std::pair<float, float> evaluate(Network& net, const Dataset& d) {
    auto p = net.forward(d.x, false);
    return {ce_loss(p, d.y), accuracy(p, d.y)};
}