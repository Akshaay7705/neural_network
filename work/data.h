#pragma once
#include "matrix.h"
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

struct Dataset {
    Matrix<float> x;     // one sample per row
    std::vector<int> y;  // class labels
};

// Read a big-endian uint32 (IDX files store integers big-endian).
inline uint32_t read_be(std::istream& f) {
    unsigned char b[4];
    f.read(reinterpret_cast<char*>(b), 4);
    if (!f) throw std::runtime_error("truncated IDX header");
    return (uint32_t(b[0]) << 24) | (uint32_t(b[1]) << 16) | (uint32_t(b[2]) << 8) | b[3];
}

// Load MNIST from IDX files; pixels are scaled to [0, 1].
inline Dataset load_idx(const std::string& images, const std::string& labels) {
    std::ifstream a(images, std::ios::binary), b(labels, std::ios::binary);
    if (!a || !b) throw std::runtime_error("MNIST IDX files unavailable");

    if (read_be(a) != 2051 || read_be(b) != 2049) {
        throw std::runtime_error("invalid IDX magic");
    }

    uint32_t n = read_be(a), r = read_be(a), c = read_be(a), nl = read_be(b);
    if (n != nl) throw std::runtime_error("IDX count mismatch");
    if (r != 28 || c != 28) throw std::runtime_error("MNIST images must be 28x28");

    Dataset d{Matrix<float>(n, r * c), std::vector<int>(n)};

    for (size_t i = 0; i < d.x.v.size(); ++i) {
        unsigned char p;
        a.read(reinterpret_cast<char*>(&p), 1);
        if (!a) throw std::runtime_error("truncated image data");
        d.x.v[i] = p / 255.f;
    }
    for (size_t i = 0; i < n; ++i) {
        unsigned char y;
        b.read(reinterpret_cast<char*>(&y), 1);
        d.y[i] = y;
    }
    return d;
}

// Fixed-seed 10-class, 784-feature fallback dataset (class prototype + Gaussian noise).
inline Dataset synthetic(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0.f, .16f);

    Dataset d{Matrix<float>(n, 784), std::vector<int>(n)};
    for (size_t i = 0; i < n; ++i) {
        int y = int(i % 10);
        d.y[i] = y;
        for (size_t j = 0; j < 784; ++j) {
            float proto = ((j * 7 + y * 31 + (j / 28) * y * 3) % 97 < 8) ? 0.9f : 0.08f;
            d.x(i, j) = std::max(0.f, std::min(1.f, proto + noise(rng)));
        }
    }

    // Shuffle so classes are not in a repeating 0..9 order.
    std::vector<size_t> ix(n);
    for (size_t i = 0; i < n; ++i) ix[i] = i;
    std::shuffle(ix.begin(), ix.end(), rng);

    Dataset s{Matrix<float>(n, 784), std::vector<int>(n)};
    for (size_t i = 0; i < n; ++i) {
        s.y[i] = d.y[ix[i]];
        for (size_t j = 0; j < 784; ++j) {
            s.x(i, j) = d.x(ix[i], j);
        }
    }
    return s;
}