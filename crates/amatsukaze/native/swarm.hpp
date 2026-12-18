#pragma once
#include "matrix.hpp"

// Frozen Minidora. For each of the three views, the four recurrent blocks
// and four gated linear attention blocks run with completely fresh state.
struct Swarm {
    Weights w;
    static constexpr int d = 256;
    static float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
    static string tail(const string &s, size_t n) { return s.size() > n ? s.substr(s.size() - n) : s; }
    static std::array<string, 3> views(const string &text) {
        constexpr auto punctuation = " \t\n\r.,;:!?()[]{}<>\"'`=+-*/\\|@#$_";
        string context = tail(text, 144), structure;
        for (size_t i = 0; i < context.size(); i++)
            if (!(i % 2) || std::strchr(punctuation, context[i]))
                structure += context[i];
        return {tail(text, 12), tail(text, 96), tail(structure, 96)};
    }
    Mat state(const string &view) const {
        string s = string(96 - view.size(), ' ') + view;
        Mat x(32, d);
        for (int channel = 0; channel < 3; channel++) {
            const auto &embedding = w.at("e" + to_string(channel));
            for (int t = 0; t < 32; t++)
                cblas_saxpy(d, 1, embedding.row(uint8_t(s[t * 3 + channel])), 1, x.row(t), 1);
        }
        for (int block = 0; block < 4; block++) {
            string p = "blks." + to_string(block) + ".";
            Mat u = product(norm(x, w.at(p + "n1")), w.at(p + "wi"));
            const auto &a = w.at(p + "la");
            const auto &left = w.at(p + "U");
            const auto &right = w.at(p + "W");
            Mat steps(32, d);
            std::array<float, d> hidden{}, gain;
            for (int j = 0; j < d; j++)
                gain[j] = sigmoid(a.f.at(j));
            for (int i = 0; i < 32; i++) {
                for (int h = 0; h < 8; h++) {
                    float *sub = hidden.data() + 32 * h;
                    float delta[32] = {};
                    for (int r = 0; r < 4; r++) {
                        auto l = left.row(4 * h + r);
                        float q = cblas_sdot(32, sub, 1, l, 1) * .8f;
                        cblas_saxpy(32, q, right.row(4 * h + r), 1, delta, 1);
                    }
                    for (int j = 0; j < 32; j++) {
                        int k = 32 * h + j;
                        sub[j] = gain[k] * sub[j] + (1 - gain[k]) * std::tanh(u.row(i)[k] + delta[j]);
                    }
                }
                std::copy(hidden.begin(), hidden.end(), steps.row(i));
            }
            x.add(product(steps, w.at(p + "wo")));
            auto gu = product(norm(x, w.at(p + "n2")), w.at(p + "wgu"));
            auto gate = gu.columns(0, 768);
            gate.activation().multiply(gu.columns(768, 768));
            x.add(product(gate, w.at(p + "wd")));
        }
        x = norm(x, w.at("nf"));
        auto mix = w.at("comm_router.layer_logits");
        softmax(mix.row(0), 4);
        Mat routed(1, d);
        for (int block = 0; block < 4; block++) {
            string p = "af_blocks." + to_string(block) + ".";
            auto ln = [&](const string &part) {
                string k = p + "norm_" + part;
                return norm(x, w.at(k + ".weight"), true, &w.at(k + ".bias"));
            };
            auto m = ln("conv");
            auto conv = depthwise(w, m, p + "conv.conv", 6);
            conv.multiply(affine(w, m, p + "conv_gate").activation(false));
            x.add(conv);
            m = ln("mix");
            auto qkvg = affine(w, m, p + "mixer.qkvg");
            auto q = qkvg.columns(0, d), k = qkvg.columns(d, d), v = qkvg.columns(2 * d, d),
                 g = qkvg.columns(3 * d, d);
            q.activation();
            k.activation();
            g.activation();
            auto decay = affine(w, m, p + "mixer.decay_proj");
            Mat result(32, d);
            for (int h = 0; h < 8; h++) {
                std::array<float, 1024> memory{};
                for (int i = 0; i < 32; i++) {
                    float alpha = sigmoid(2 + decay.row(i)[h]);
                    int from = 32 * h;
                    auto vv = v.row(i) + from;
                    auto dst = result.row(i) + from;
                    for (int j = 0; j < 32; j++) {
                        float a = k.row(i)[from + j], b = q.row(i)[from + j];
                        auto row = memory.data() + 32 * j;
                        for (int t = 0; t < 32; t++) {
                            row[t] = alpha * row[t] + a * vv[t];
                            dst[t] += b * row[t];
                        }
                    }
                }
            }
            x.add(affine(w, result.multiply(g), p + "mixer.proj"));
            m = ln("mlp");
            auto f = affine(w, m, p + "w_gate");
            f.activation().multiply(affine(w, m, p + "w_up"));
            x.add(affine(w, f, p + "w_down"));
            cblas_saxpy(d, mix.f.at(block), x.row(31), 1, routed.row(0), 1);
        }
        routed.unit();
        return routed;
    }
    Mat encode(const string &text) const {
        Mat out(4, d);
        int i = 0;
        for (auto &v : views(text)) {
            auto unit = state(v);
            std::copy_n(unit.row(0), d, out.row(i++));
        }
        std::array<float, 3> weights{};
        for (i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                weights[i] += cblas_sdot(d, out.row(i), 1, out.row(j), 1) / 3;
        softmax(weights.data(), 3);
        Mat consensus(1, d);
        for (i = 0; i < 3; i++)
            cblas_saxpy(d, weights[i], out.row(i), 1, consensus.row(0), 1);
        consensus.unit();
        std::copy_n(consensus.row(0), d, out.row(3));
        for (i = 0; i < 3; i++) {
            cblas_sscal(d, .65f, out.row(i), 1);
            cblas_saxpy(d, .35f, consensus.row(0), 1, out.row(i), 1);
        }
        out.unit();
        return out;
    }
};
