#include "network.h"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>

struct Config {
    std::vector<int> layers{784, 128, 64, 10};
    float lr = .001f;
    size_t batch = 64;
    int epochs = 15;
    std::string optimizer = "adam";
    uint32_t seed = 123;
    float dropout = 0, decay = 0;
};

static bool tests();
static void report(Network&, const Dataset&, double, const std::vector<double>&);

int main() {
    std::cout << std::fixed << std::setprecision(6);
    if (!tests()) return 2;

    Config cfg;
    Dataset train, val, test;
    bool mnist = false;

    // ---- Load data: MNIST if present, else the synthetic fallback ----
    try {
        Dataset full_train = load_idx("data/train-images-idx3-ubyte",
                                      "data/train-labels-idx1-ubyte");
        test = load_idx("data/t10k-images-idx3-ubyte",
                        "data/t10k-labels-idx1-ubyte");
        if (full_train.y.size() != 60000 || test.y.size() != 10000) {
            throw std::runtime_error("MNIST IDX counts must be 60000 train and 10000 test");
        }
        train = subset(full_train, 0, 54000);
        val = subset(full_train, 54000, 6000);
        mnist = true;
        std::cout << "Loaded MNIST IDX data: 54000 train / 6000 validation / 10000 test.\n";
    } catch (const std::exception& e) {
        std::cout << "MNIST unavailable: " << e.what()
                  << "\nUsing fixed-seed synthetic 10-class 784-feature dataset.\n";
        Dataset all = synthetic(2800, cfg.seed);
        train = subset(all, 0, 2000);
        val = subset(all, 2000, 400);
        test = subset(all, 2400, 400);
    }

    // ---- Main run ----
    std::ofstream csv("training_curves.csv");
    csv << "epoch,train_loss,val_loss,train_acc,val_acc\n";

    Network net(cfg.layers, cfg.seed, cfg.dropout);
    Optimizer<float> opt(cfg.optimizer, cfg.lr, net.ptrs());
    double total = 0;
    std::vector<double> epoch_s;

    std::cout << "\nMain run: 784-128-64-10, Adam, lr=0.001, batch=64, seed=123\n";
    std::cout << "epoch train_loss train_acc val_loss val_acc seconds\n";

    for (int e = 1; e <= cfg.epochs; ++e) {
        auto start = std::chrono::steady_clock::now();

        train_epoch(net, opt, train, cfg.batch, cfg.decay, cfg.seed + e);
        auto tr = evaluate(net, train);
        auto va = evaluate(net, val);

        double sec = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - start).count();
        epoch_s.push_back(sec);
        total += sec;

        csv << e << ',' << tr.first << ',' << va.first << ','
            << tr.second << ',' << va.second << '\n';
        std::cout << e << ' ' << tr.first << ' ' << tr.second << ' '
                  << va.first << ' ' << va.second << ' ' << sec << '\n';
    }

    // ---- Ablations (2 epochs each, one seed) ----
    std::cout << "\nAblations (one seed; 2 epochs each; separate ablation holdout)\n"
                 "config,val_acc,test_acc,time_s\n";
    Dataset ablation_test = synthetic(400, cfg.seed + 999);

    auto ablate = [&](std::string name, Config c) {
        Network n(c.layers, c.seed, c.dropout);
        Optimizer<float> o(c.optimizer, c.lr, n.ptrs());

        auto st = std::chrono::steady_clock::now();
        for (int e = 0; e < 2; ++e) {
            train_epoch(n, o, train, c.batch, c.decay, c.seed + e + 1);
        }
        double tm = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - st).count();

        std::cout << name << ',' << evaluate(n, val).second << ','
                  << evaluate(n, ablation_test).second << ',' << tm << '\n';
    };

    Config c = cfg;
    c.epochs = 2;
    ablate("regularization=none", c);

    c = cfg;
    c.epochs = 2;
    c.optimizer = "sgd";
    ablate("optimizer=sgd_momentum", c);

    c = cfg;
    ablate("optimizer=adam", c);

    for (float lr : {.1f, .01f, .001f, .0001f}) {
        c = cfg;
        c.lr = lr;
        ablate("lr=" + std::to_string(lr), c);
    }

    for (int h : {32, 128, 256}) {
        c = cfg;
        c.layers = {784, h, 10};
        ablate("hidden=" + std::to_string(h), c);
    }

    for (int depth = 1; depth <= 3; ++depth) {
        c = cfg;
        c.layers = {784};
        for (int i = 0; i < depth; ++i) c.layers.push_back(64);
        c.layers.push_back(10);
        ablate("depth=" + std::to_string(depth), c);
    }

    c = cfg;
    c.dropout = .2f;
    ablate("dropout=0.2", c);

    c = cfg;
    c.decay = .0001f;
    ablate("weight_decay=1e-4", c);

    // ---- Final evaluation ----
    std::cout << "\nFinal model test metrics (final epoch weights; main test set evaluated once):\n";
    report(net, test, total, epoch_s);

    std::cout << "\nData note: "
              << (mnist ? "MNIST results; test set evaluated once after training."
                        : "no MNIST test set was present; all reported benchmark results are synthetic data results only.")
              << "\n";
}

// Cross-entropy loss in double precision (used by the gradient check).
static double loss_double(const Matrix<double>& x, const std::vector<int>& y,
                          Dense<double>& a, Dense<double>& b) {
    std::mt19937 rng(1);
    auto h = relu(a.forward(x, false, rng));
    auto p = softmax(b.forward(h, false, rng));

    double s = 0;
    for (size_t i = 0; i < y.size(); ++i) {
        s -= std::log(std::max(1e-12, p(i, y[i])));
    }
    return s / y.size();
}

static bool tests() {
    std::cout << "CORRECTNESS TESTS (run before training)\n";

    // ---- 1. Gradient check: analytic vs central-difference, both layers of a tiny MLP ----
    std::mt19937 rng(7);
    Dense<double> a(2, 3, rng), b(3, 2, rng);

    Matrix<double> x(3, 2);
    x.v = {.2, -.4, .7, .1, -.3, .8};
    std::vector<int> y{0, 1, 0};

    auto h = relu(a.forward(x, false, rng));
    auto p = softmax(b.forward(h, false, rng));

    Matrix<double> g = p;
    for (size_t i = 0; i < 3; ++i) g(i, y[i]) -= 1.;
    for (auto& q : g.v) q /= 3.;

    auto gh = b.backward(g);
    for (size_t i = 0; i < gh.v.size(); ++i) {
        if (b.x.v[i] <= 0) gh.v[i] = 0.;   // ReLU derivative
    }
    a.backward(gh);

    double max1 = 0, max2 = 0, eps = 1e-5;
    auto check = [&](Dense<double>& l, Matrix<double>& grad, double& mx) {
        for (size_t i = 0; i < l.W.v.size(); ++i) {
            double old = l.W.v[i];

            l.W.v[i] = old + eps;
            double lp = loss_double(x, y, a, b);
            l.W.v[i] = old - eps;
            double lm = loss_double(x, y, a, b);
            l.W.v[i] = old;

            double num = (lp - lm) / (2 * eps);
            double rel = std::abs(num - grad.v[i]) /
                         std::max(1e-10, std::abs(num) + std::abs(grad.v[i]));
            mx = std::max(mx, rel);
        }
    };
    check(a, a.dW, max1);
    check(b, b.dW, max2);

    std::cout << std::scientific << std::setprecision(9)
              << "Gradient check double eps=1e-5: layer1 max_rel=" << max1
              << ", layer2 max_rel=" << max2 << " "
              << std::fixed << std::setprecision(6)
              << ((max1 < 1e-5 && max2 < 1e-5) ? "PASS" : "FAIL") << "\n";
    if (max1 >= 1e-5 || max2 >= 1e-5) return false;

    // ---- 2. Softmax stays finite and normalized for huge logits ----
    Matrix<float> logits(2, 3);
    logits.v = {1000, 999, -1000, 1000, 1000, 1000};
    auto sp = softmax(logits);

    bool ok = true;
    for (int i = 0; i < 2; ++i) {
        float s = 0;
        for (int j = 0; j < 3; ++j) {
            s += sp(i, j);
            ok = ok && std::isfinite(sp(i, j));
        }
        ok = ok && std::abs(s - 1) < 1e-6;
    }
    std::cout << "Softmax large-logit normalization/finite check: "
              << (ok ? "PASS" : "FAIL") << "\n";
    if (!ok) return false;

    // ---- 3. XOR: standalone 2-4-1 tanh/sigmoid network, BCE loss, plain SGD ----
    double w1[2][4], w2[4];
    double bb[4] = {}, bo = 0;
    std::normal_distribution<double> nd(0, .8);
    for (auto& row : w1) for (double& v : row) v = nd(rng);
    for (double& v : w2) v = nd(rng);

    double xx[4][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    double yy[4] = {0, 1, 1, 0};

    for (int ep = 0; ep < 12000; ++ep) {
        for (int n = 0; n < 4; ++n) {
            double h0[4], o = bo;
            for (int j = 0; j < 4; ++j) {
                h0[j] = std::tanh(xx[n][0] * w1[0][j] + xx[n][1] * w1[1][j] + bb[j]);
                o += h0[j] * w2[j];
            }
            double q = 1 / (1 + std::exp(-o));
            double go = q - yy[n];

            for (int j = 0; j < 4; ++j) {
                double gw = go * h0[j];
                double gh = go * w2[j] * (1 - h0[j] * h0[j]);
                w2[j] -= .08 * gw;
                bb[j] -= .08 * gh;
                w1[0][j] -= .08 * gh * xx[n][0];
                w1[1][j] -= .08 * gh * xx[n][1];
            }
            bo -= .08 * go;
        }
    }

    int xorok = 0;
    for (int n = 0; n < 4; ++n) {
        double o = bo;
        for (int j = 0; j < 4; ++j) {
            o += std::tanh(xx[n][0] * w1[0][j] + xx[n][1] * w1[1][j] + bb[j]) * w2[j];
        }
        xorok += (1 / (1 + std::exp(-o)) >= .5) == bool(yy[n]);
    }
    std::cout << "XOR 2-4-1 accuracy: " << xorok << "/4 "
              << (xorok == 4 ? "PASS" : "FAIL") << "\n";
    if (xorok != 4) return false;

    // ---- 4. Overfit test: the real Network must memorize 32 samples ----
    Dataset tiny = synthetic(32, 33);
    Network over({784, 64, 10}, 19);
    Optimizer<float> oo("adam", .003f, over.ptrs());
    for (int e = 0; e < 120; ++e) {
        train_epoch(over, oo, tiny, 32, 0, 19 + e);
    }
    float acc = evaluate(over, tiny).second;
    std::cout << "32-sample overfit accuracy after 120 epochs: " << acc << " "
              << (acc >= .99f ? "PASS" : "FAIL") << "\n";
    return acc >= .99f;
}

static void report(Network& net, const Dataset& test, double total,
                   const std::vector<double>& times) {
    // Timed inference over the whole test set.
    auto t0 = std::chrono::steady_clock::now();
    auto p = net.forward(test.x, false);
    double elapsed = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - t0).count();

    // Confusion matrix + list of wrong predictions.
    int cm[10][10] = {};
    struct Wrong { size_t i; int y, p; float c; };
    std::vector<Wrong> w;

    for (size_t i = 0; i < test.y.size(); ++i) {
        int pred = 0;
        for (int k = 1; k < 10; ++k) {
            if (p(i, k) > p(i, pred)) pred = k;
        }
        cm[test.y[i]][pred]++;
        if (pred != test.y[i]) {
            w.push_back({i, test.y[i], pred, p(i, pred)});
        }
    }

    std::cout << "test_loss=" << ce_loss(p, test.y)
              << " test_accuracy=" << accuracy(p, test.y)
              << "\nConfusion matrix (rows=true, columns=predicted):\n";
    for (auto& r : cm) {
        for (int v : r) std::cout << v << ' ';
        std::cout << '\n';
    }

    // Per-class precision / recall / F1 and macro averages.
    double mp = 0, mr = 0, mf = 0;
    std::cout << "class precision recall f1\n";
    for (int k = 0; k < 10; ++k) {
        int tp = cm[k][k], col = 0, row = 0;
        for (int j = 0; j < 10; ++j) {
            col += cm[j][k];
            row += cm[k][j];
        }
        double pr = col ? double(tp) / col : 0;
        double rc = row ? double(tp) / row : 0;
        double f = (pr + rc) ? 2 * pr * rc / (pr + rc) : 0;
        mp += pr;
        mr += rc;
        mf += f;
        std::cout << k << ' ' << pr << ' ' << rc << ' ' << f << '\n';
    }
    std::cout << "macro " << mp / 10 << ' ' << mr / 10 << ' ' << mf / 10 << "\n";

    // Ten most confident mistakes.
    std::sort(w.begin(), w.end(), [](auto& a, auto& b) { return a.c > b.c; });
    std::cout << "Top confident errors (index,true,pred,confidence):\n";
    for (size_t i = 0; i < std::min<size_t>(10, w.size()); ++i) {
        std::cout << w[i].i << ',' << w[i].y << ',' << w[i].p << ',' << w[i].c << '\n';
    }

    std::cout << "total_training_s=" << total
              << " mean_epoch_s=" << (times.empty() ? 0 : total / times.size())
              << " inference_samples_per_s=" << (elapsed ? test.y.size() / elapsed : 0)
              << "\n";
}