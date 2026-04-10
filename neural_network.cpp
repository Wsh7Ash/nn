/*
 * Neural Network from Scratch in C++
 * ====================================
 * Supports : up to 10 inputs, up to 10 hidden layers of up to 10 neurons each
 * Activations : Sigmoid, ReLU, Tanh (per-layer configurable)
 * Loss         : MSE
 * Optimizer    : Mini-batch SGD with backpropagation
 * Demos        : XOR, Parity (4-bit), Majority vote (5-bit)
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <cassert>
#include <iomanip>
#include <algorithm>
#include <numeric>
#include <string>
#include <functional>
#include <stdexcept>
#include <sstream>
#include <windows.h>

// ─────────────────────────────────────────────────────────────────────────────
//  Activation functions
// ─────────────────────────────────────────────────────────────────────────────

enum class Activation { Sigmoid, ReLU, Tanh };

static double apply_act(double x, Activation a) {
    switch (a) {
        case Activation::Sigmoid: return 1.0 / (1.0 + std::exp(-std::max(-60.0, std::min(60.0, x))));
        case Activation::ReLU:    return x > 0.0 ? x : 0.0;
        case Activation::Tanh:    return std::tanh(x);
    }
    return x;
}

static double apply_act_prime(double x, Activation a) {
    switch (a) {
        case Activation::Sigmoid: { double s = apply_act(x, a); return s * (1.0 - s); }
        case Activation::ReLU:    return x > 0.0 ? 1.0 : 0.0;
        case Activation::Tanh:    { double t = std::tanh(x); return 1.0 - t * t; }
    }
    return 1.0;
}

static std::string act_name(Activation a) {
    switch (a) {
        case Activation::Sigmoid: return "sigmoid";
        case Activation::ReLU:    return "relu";
        case Activation::Tanh:    return "tanh";
    }
    return "?";
}

// ─────────────────────────────────────────────────────────────────────────────
//  Layer
// ─────────────────────────────────────────────────────────────────────────────

struct Layer {
    int in_size, out_size;
    Activation act;

    std::vector<std::vector<double>> W;   // W[out][in]
    std::vector<double>              b;
    std::vector<double>              z, a; // cached for backprop
    std::vector<std::vector<double>> dW;  // accumulated gradients
    std::vector<double>              db;

    Layer(int in, int out, Activation activation, std::mt19937& rng)
        : in_size(in), out_size(out), act(activation),
          W(out, std::vector<double>(in)),
          b(out, 0.0),
          z(out), a(out),
          dW(out, std::vector<double>(in, 0.0)),
          db(out, 0.0)
    {
        // Xavier / Glorot uniform
        double limit = std::sqrt(6.0 / (in + out));
        std::uniform_real_distribution<double> dist(-limit, limit);
        for (auto& row : W) for (auto& w : row) w = dist(rng);
    }

    // Forward: a_prev -> fills z, a; returns a
    const std::vector<double>& forward(const std::vector<double>& a_prev) {
        for (int j = 0; j < out_size; ++j) {
            z[j] = b[j];
            for (int i = 0; i < in_size; ++i) z[j] += W[j][i] * a_prev[i];
            a[j] = apply_act(z[j], act);
        }
        return a;
    }

    // Backward: accumulate dW/db; return dL/da_prev
    std::vector<double> backward(const std::vector<double>& delta,
                                 const std::vector<double>& a_prev)
    {
        for (int j = 0; j < out_size; ++j) {
            db[j] += delta[j];
            for (int i = 0; i < in_size; ++i) dW[j][i] += delta[j] * a_prev[i];
        }
        std::vector<double> da_prev(in_size, 0.0);
        for (int i = 0; i < in_size; ++i)
            for (int j = 0; j < out_size; ++j)
                da_prev[i] += W[j][i] * delta[j];
        return da_prev;
    }

    // Apply accumulated gradients scaled by batch size, then zero them
    void update(double lr, int batch_size) {
        double scale = lr / batch_size;
        for (int j = 0; j < out_size; ++j) {
            b[j] -= scale * db[j];  db[j] = 0.0;
            for (int i = 0; i < in_size; ++i) { W[j][i] -= scale * dW[j][i]; dW[j][i] = 0.0; }
        }
    }
};

// ─────────────────────────────────────────────────────────────────────────────
//  NeuralNetwork
// ─────────────────────────────────────────────────────────────────────────────

class NeuralNetwork {
public:
    std::vector<Layer> layers;

    // topology : {input_size, h1, h2, ..., output_size}
    // activations : one entry per layer transition (size = topology.size()-1)
    NeuralNetwork(const std::vector<int>& topology,
                  const std::vector<Activation>& activations,
                  unsigned seed = 42)
    {
        if (topology.size() < 2)
            throw std::invalid_argument("Need at least input + output layer");
        if (activations.size() != topology.size() - 1)
            throw std::invalid_argument("activations.size() must equal topology.size()-1");
        for (int sz : topology)
            if (sz < 1 || sz > 10)
                throw std::invalid_argument("Each layer size must be between 1 and 10");

        std::mt19937 rng(seed);
        for (size_t i = 0; i + 1 < topology.size(); ++i)
            layers.emplace_back(topology[i], topology[i+1], activations[i], rng);
    }

    // ── Accessors ──────────────────────────────────────────────────────────

    int input_size()  const { return layers.front().in_size; }
    int output_size() const { return layers.back().out_size; }
    int num_params()  const {
        int p = 0;
        for (const auto& l : layers) p += l.in_size * l.out_size + l.out_size;
        return p;
    }

    std::string architecture() const {
        std::ostringstream oss;
        oss << layers.front().in_size;
        for (const auto& l : layers) oss << " -> " << l.out_size;
        return oss.str();
    }

    // ── Forward pass ────────────────────────────────────────────────────────

    std::vector<double> predict(const std::vector<double>& x) {
        if ((int)x.size() != input_size())
            throw std::invalid_argument("Input size mismatch");
        std::vector<double> act = x;
        for (auto& layer : layers) act = layer.forward(act);
        return act;
    }

    // ── Loss: Mean Squared Error ────────────────────────────────────────────

    double mse(const std::vector<std::vector<double>>& X,
               const std::vector<std::vector<double>>& Y)
    {
        double loss = 0;
        for (size_t i = 0; i < X.size(); ++i) {
            auto yhat = predict(X[i]);
            for (size_t k = 0; k < yhat.size(); ++k)
                loss += (yhat[k] - Y[i][k]) * (yhat[k] - Y[i][k]);
        }
        return loss / X.size();
    }

    // ── Single-sample backprop ───────────────────────────────────────────────

    void backprop(const std::vector<double>& x, const std::vector<double>& y) {
        predict(x);

        // Output delta: dL/dz = (a - y) * f'(z)
        const Layer& out_layer = layers.back();
        int n_out = out_layer.out_size;
        std::vector<double> delta(n_out);
        for (int i = 0; i < n_out; ++i)
            delta[i] = (out_layer.a[i] - y[i]) * apply_act_prime(out_layer.z[i], out_layer.act);

        // Backpropagate through layers (right to left)
        for (int l = (int)layers.size() - 1; l >= 0; --l) {
            const std::vector<double>& a_prev = (l == 0) ? x : layers[l-1].a;
            std::vector<double> da_prev = layers[l].backward(delta, a_prev);

            if (l > 0) {
                std::vector<double> new_delta(layers[l-1].out_size);
                for (int i = 0; i < layers[l-1].out_size; ++i)
                    new_delta[i] = da_prev[i] * apply_act_prime(layers[l-1].z[i], layers[l-1].act);
                delta = new_delta;
            }
        }
    }

    // ── Mini-batch SGD training loop ─────────────────────────────────────────

    void train(const std::vector<std::vector<double>>& X,
               const std::vector<std::vector<double>>& Y,
               int epochs,
               double lr,
               int batch_size = 1,
               bool verbose = true,
               int print_every = 500)
    {
        assert(X.size() == Y.size());
        int n = (int)X.size();
        batch_size = std::max(1, std::min(batch_size, n));

        std::mt19937 rng(0);
        std::vector<int> idx(n);
        std::iota(idx.begin(), idx.end(), 0);

        for (int ep = 1; ep <= epochs; ++ep) {
            std::shuffle(idx.begin(), idx.end(), rng);

            for (int b = 0; b < n; b += batch_size) {
                int end = std::min(b + batch_size, n);
                int bs  = end - b;
                for (int k = b; k < end; ++k) backprop(X[idx[k]], Y[idx[k]]);
                for (auto& layer : layers) layer.update(lr, bs);
            }

            if (verbose && (ep % print_every == 0 || ep == 1)) {
                std::cout << "  Epoch " << std::setw(6) << ep
                          << "  MSE = " << std::fixed << std::setprecision(6)
                          << mse(X, Y) << "\n";
            }
        }
    }

    // ── Accuracy ─────────────────────────────────────────────────────────────

    double accuracy(const std::vector<std::vector<double>>& X,
                    const std::vector<std::vector<double>>& Y)
    {
        int correct = 0;
        for (size_t i = 0; i < X.size(); ++i) {
            auto yhat = predict(X[i]);
            bool ok = true;
            for (size_t k = 0; k < yhat.size(); ++k)
                if ((int)std::round(yhat[k]) != (int)std::round(Y[i][k])) { ok = false; break; }
            if (ok) ++correct;
        }
        return 100.0 * correct / X.size();
    }

    // ── Print prediction table ────────────────────────────────────────────────

    void print_predictions(const std::vector<std::vector<double>>& X,
                           const std::vector<std::vector<double>>& Y,
                           const std::vector<std::string>& input_names = {})
    {
        std::cout << std::fixed << std::setprecision(4);
        int ni = input_size(), no = output_size();

        // Header
        std::cout << "  ";
        for (int i = 0; i < ni; ++i) {
            std::string name = (i < (int)input_names.size()) ? input_names[i] : ("x" + std::to_string(i+1));
            std::cout << std::setw(5) << name;
        }
        std::cout << " │";
        for (int k = 0; k < no; ++k) std::cout << std::setw(8) << ("y" + std::to_string(k+1));
        std::cout << " │";
        for (int k = 0; k < no; ++k) std::cout << std::setw(9) << ("pred" + std::to_string(k+1));
        std::cout << " │ ok?\n";
        std::cout << "  " << std::string(ni*5 + no*8 + no*9 + 12, '-') << "\n";

        int correct = 0;
        for (size_t i = 0; i < X.size(); ++i) {
            auto yhat = predict(X[i]);
            bool ok = true;
            for (size_t k = 0; k < yhat.size(); ++k)
                if ((int)std::round(yhat[k]) != (int)std::round(Y[i][k])) { ok = false; break; }
            if (ok) ++correct;

            std::cout << "  ";
            for (double xi : X[i]) std::cout << std::setw(5) << (int)xi;
            std::cout << " │";
            for (double yi : Y[i]) std::cout << std::setw(8) << (int)yi;
            std::cout << " │";
            for (double yh : yhat) std::cout << std::setw(9) << yh;
            std::cout << " │ " << (ok ? "✓" : "✗") << "\n";
        }
        std::cout << "\n  Accuracy: " << correct << "/" << X.size()
                  << " (" << std::setprecision(1) << accuracy(X, Y) << "%)\n";
    }

    // ── Print weight summary ──────────────────────────────────────────────────

    void print_weights() const {
        std::cout << std::fixed << std::setprecision(4);
        for (size_t l = 0; l < layers.size(); ++l) {
            const auto& layer = layers[l];
            std::cout << "  Layer " << l+1
                      << " (" << layer.in_size << "->" << layer.out_size
                      << ", " << act_name(layer.act) << "):\n";
            for (int j = 0; j < layer.out_size; ++j) {
                std::cout << "    neuron " << j+1 << ": b=" << std::setw(7) << layer.b[j] << "  W=[";
                for (int i = 0; i < layer.in_size; ++i) {
                    if (i) std::cout << ", ";
                    std::cout << std::setw(7) << layer.W[j][i];
                }
                std::cout << "]\n";
            }
        }
    }
};

// ─────────────────────────────────────────────────────────────────────────────
//  Dataset helpers
// ─────────────────────────────────────────────────────────────────────────────

// Generate all 2^n binary input combinations
std::pair<std::vector<std::vector<double>>, std::vector<std::vector<double>>>
make_dataset(int n_inputs, std::function<int(std::vector<int>)> label_fn)
{
    assert(n_inputs >= 1 && n_inputs <= 10);
    int total = 1 << n_inputs;
    std::vector<std::vector<double>> X, Y;
    for (int mask = 0; mask < total; ++mask) {
        std::vector<int>    xi(n_inputs);
        std::vector<double> xd(n_inputs);
        for (int i = 0; i < n_inputs; ++i) { xi[i] = (mask >> i) & 1; xd[i] = xi[i]; }
        X.push_back(xd);
        Y.push_back({(double)label_fn(xi)});
    }
    return {X, Y};
}

// XOR of first two inputs
int label_xor      (const std::vector<int>& x) { return x[0] ^ x[1]; }
// XNOR of first two inputs
int label_xnor     (const std::vector<int>& x) { return 1 - (x[0] ^ x[1]); }
// Parity: XOR of all inputs
int label_parity   (const std::vector<int>& x) { int p=0; for(int v:x) p^=v; return p; }
// Majority vote
int label_majority (const std::vector<int>& x) { int s=0; for(int v:x) s+=v; return s>(int)x.size()/2?1:0; }

// ─────────────────────────────────────────────────────────────────────────────
//  Demos
// ─────────────────────────────────────────────────────────────────────────────

void banner(const std::string& title) {
    std::string bar(title.size() + 4, '=');
    std::cout << "\n" << bar << "\n  " << title << "\n" << bar << "\n\n";
}

void demo_xor() {
    banner("Demo 1: XOR  (2 inputs, 1 hidden layer x 4, sigmoid)");

    auto [X, Y] = make_dataset(2, label_xor);
    NeuralNetwork nn({2, 4, 1}, {Activation::Sigmoid, Activation::Sigmoid});

    std::cout << "Architecture : " << nn.architecture() << "\n";
    std::cout << "Parameters   : " << nn.num_params() << "\n\n";
    std::cout << "Training:\n";
    nn.train(X, Y, 5000, 0.5, 1, true, 1000);

    std::cout << "\nPredictions:\n";
    nn.print_predictions(X, Y, {"x1", "x2"});
}

void demo_parity4() {
    banner("Demo 2: 4-bit Parity  (4 inputs, 2x8 hidden, sigmoid)");

    auto [X, Y] = make_dataset(4, label_parity);
    // Two hidden layers of 8 neurons each
    NeuralNetwork nn({4, 8, 8, 1},
                     {Activation::Sigmoid, Activation::Sigmoid, Activation::Sigmoid},
                     99);

    std::cout << "Architecture : " << nn.architecture() << "\n";
    std::cout << "Parameters   : " << nn.num_params() << "\n\n";
    std::cout << "Training (mini-batch=4):\n";
    nn.train(X, Y, 8000, 0.3, 4, true, 1000);

    std::cout << "\nPredictions:\n";
    nn.print_predictions(X, Y);
}

void demo_majority5() {
    banner("Demo 3: 5-bit Majority vote  (5 inputs, 3x6 ReLU + sigmoid out)");

    auto [X, Y] = make_dataset(5, label_majority);
    // Three hidden layers of 6 neurons each, ReLU; output sigmoid
    NeuralNetwork nn({5, 6, 6, 6, 1},
                     {Activation::ReLU, Activation::ReLU, Activation::ReLU, Activation::Sigmoid},
                     7);

    std::cout << "Architecture : " << nn.architecture() << "\n";
    std::cout << "Parameters   : " << nn.num_params() << "\n\n";
    std::cout << "Training (mini-batch=8, ReLU hidden):\n";
    nn.train(X, Y, 6000, 0.05, 8, true, 1000);

    std::cout << "\nPredictions:\n";
    nn.print_predictions(X, Y);
}

void demo_deep() {
    banner("Demo 4: XOR with deep 10x10 network  (2 inputs, 10 layers x 10, tanh)");

    auto [X, Y] = make_dataset(2, label_xor);

    // Build topology: 2 -> 10 -> 10 -> ... (10 times) -> 1
    std::vector<int>        topology = {2};
    std::vector<Activation> acts;
    for (int i = 0; i < 10; ++i) { topology.push_back(10); acts.push_back(Activation::Tanh); }
    topology.push_back(1);
    acts.push_back(Activation::Sigmoid);

    NeuralNetwork nn(topology, acts, 13);

    std::cout << "Architecture : " << nn.architecture() << "\n";
    std::cout << "Parameters   : " << nn.num_params() << "\n\n";
    std::cout << "Training (tanh hidden, lr=0.01, mini-batch=2):\n";
    nn.train(X, Y, 10000, 0.01, 2, true, 2000);

    std::cout << "\nPredictions:\n";
    nn.print_predictions(X, Y, {"x1", "x2"});
    std::cout << "\nLearned weights:\n";
    nn.print_weights();
}

void demo_parity10() {
    banner("Demo 5: 10-bit Parity  (10 inputs, 5x10 hidden, tanh)");

    auto [X, Y] = make_dataset(10, label_parity);
    std::cout << "Dataset size : " << X.size() << " samples\n\n";

    std::vector<int>        topology = {10};
    std::vector<Activation> acts;
    for (int i = 0; i < 5; ++i) { topology.push_back(10); acts.push_back(Activation::Tanh); }
    topology.push_back(1); acts.push_back(Activation::Sigmoid);

    NeuralNetwork nn(topology, acts, 42);
    std::cout << "Architecture : " << nn.architecture() << "\n";
    std::cout << "Parameters   : " << nn.num_params() << "\n\n";
    std::cout << "Training (mini-batch=16, lr=0.05):\n";
    nn.train(X, Y, 15000, 0.05, 16, true, 3000);

    std::cout << "\nPredictions (first 16 / 1024):\n";
    auto Xs = std::vector<std::vector<double>>(X.begin(), X.begin()+16);
    auto Ys = std::vector<std::vector<double>>(Y.begin(), Y.begin()+16);
    nn.print_predictions(Xs, Ys);

    std::cout << "\nFull dataset accuracy: "
              << std::fixed << std::setprecision(1) << nn.accuracy(X, Y) << "%\n";
}

// ─────────────────────────────────────────────────────────────────────────────
//  main
// ─────────────────────────────────────────────────────────────────────────────

int main() {
    //fix 
    SetConsoleOutputCP(CP_UTF8);

    std::cout << "Neural Network from Scratch — C++\n";
    std::cout << "Supports: up to 10 inputs, up to 10 hidden layers x 10 neurons\n";

    demo_xor();
    demo_parity4();
    demo_majority5();
    demo_deep();
    demo_parity10();

    return 0;
}
