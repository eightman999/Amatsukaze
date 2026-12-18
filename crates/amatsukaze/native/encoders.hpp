#pragma once
#include "matrix.hpp"

// Miidu 0.1. Keep the two asymmetric Saguru projections separate. The
// symmetric Kaname path also supplies the features for Tabanu long inputs.
struct Miidu {
    Weights base, query, doc, longer;
    Miidu(Weights kaname, const Weights &saguru, Weights tabanu)
        : base(std::move(kaname)), query(base), doc(base), longer(std::move(tabanu)) {
        for (const string role : {"query", "doc"}) {
            auto &copy = role == "query" ? query : doc;
            int merged = 0;
            for (auto &[key, value] : copy) {
                if (!key.ends_with(".weight"))
                    continue;
                auto prefix = "encoder." + key.substr(0, key.size() - 6);
                auto down = prefix + "down." + role + ".weight", up = prefix + "up." + role + ".weight";
                if (saguru.contains(down)) {
                    value.add(product(saguru.at(up), saguru.at(down), false));
                    ++merged;
                }
            }
            ensure(merged == 35 && saguru.size() == 4 * size_t(merged), "Saguru adapter mismatch");
        }
    }
    static Mat layers(const Weights &w, Mat x, int count, const vector<float> &positions = {}) {
        for (int i = 0; i < count; i++) {
            const auto p = "layers." + to_string(i) + ".";
            auto h = norm(x, w.at(p + "attn_norm.weight"));
            auto attn = attention(affine(w, h, p + "attn.q_proj"), affine(w, h, p + "attn.k_proj"),
                                  affine(w, h, p + "attn.v_proj"), false, positions);
            x.add(affine(w, attn, p + "attn.o_proj"));
            h = norm(x, w.at(p + "ffn_norm.weight"));
            auto gate = affine(w, h, p + "ffn.gate_proj");
            gate.activation().multiply(affine(w, h, p + "ffn.up_proj"));
            x.add(affine(w, gate, p + "ffn.down_proj"));
        }
        return norm(x, w.at("final_norm.weight"));
    }
    static Mat readout(const Mat &x, const Mat &queries, const vector<float> &sizes = {}) {
        auto scores = product(queries, x);
        for (auto &v : scores.f)
            v /= std::sqrt(float(x.d));
        for (int i = 0; i < scores.n; i++)
            softmax(scores.row(i), scores.d);
        auto y = product(scores, x, false);
        Mat joined(1, (queries.n + 1) * x.d);
        std::copy(y.f.begin(), y.f.end(), joined.f.begin());
        float total = 0;
        float *mean = joined.row(0) + queries.n * x.d;
        for (int i = 0; i < x.n; i++) {
            float weight = sizes.empty() ? 1.f : sizes.at(i);
            total += weight;
            cblas_saxpy(x.d, weight, x.row(i), 1, mean, 1);
        }
        cblas_sscal(x.d, 1 / total, mean, 1);
        return joined;
    }
    struct Chunk {
        Mat vector, pooled;
        float magnitude;
    };
    static Chunk chunk(const Weights &w, const string &text) {
        Mat bits(int(text.size()), 8);
        for (int i = 0; i < bits.n; i++)
            for (int j = 0; j < 8; j++)
                bits.row(i)[j] = (uint8_t(text[i]) & (1 << j)) ? 1 : -1;
        auto x = affine(w, bits, "stem.in_proj");
        auto z = concat(depthwise(w, x, "stem.conv3", 1), depthwise(w, x, "stem.conv5", 2));
        x = norm(affine(w, z, "stem.stem_proj"), w.at("stem.stem_norm.weight"));
        x = layers(w, std::move(x), 5);
        auto pooled = affine(w, readout(x, w.at("readout_query")), "pool_proj");
        auto result = affine(w, pooled, "out_proj");
        float magnitude = result.length();
        result.unit();
        return {std::move(result), std::move(pooled), magnitude};
    }
    Mat encode(const string &s, const string &mode) const {
        ensure(!s.empty() && s.size() <= 8192 && (mode == "query" || mode == "doc" || mode == "sym"),
               "Miidu input");
        if (s.size() <= 1024)
            return chunk(mode == "sym" ? base : mode == "query" ? query : doc, s).vector;
        vector<float> pos, sizes, features;
        Mat anchor(1, 768);
        for (size_t start = 0; start < s.size();) {
            size_t end = std::min(start + 1024, s.size());
            while (end < s.size() && (uint8_t(s[end]) & 192) == 128)
                end--;
            ensure(end > start, "UTF8 slice");
            float length = end - start;
            auto c = chunk(base, s.substr(start, end - start));
            anchor.add(c.vector, length);
            for (float v : c.vector.f)
                features.push_back(v * std::sqrt(768.f));
            features.insert(features.end(), c.pooled.f.begin(), c.pooled.f.end());
            float total = s.size();
            features.insert(features.end(), {std::log2(1 + length) / 10, length / total, start / total,
                                             end / total, std::log1p(c.magnitude) / 4});
            pos.push_back(float(start + end) / 2048);
            sizes.push_back(length);
            start = end;
        }
        Mat f(int(pos.size()), 1285);
        ensure(f.f.size() == features.size(), "Tabanu input");
        f.f = std::move(features);
        auto x = norm(affine(longer, f, "in_proj"), longer.at("in_norm.weight"));
        x = layers(longer, std::move(x), 3, pos);
        auto y = readout(x, longer.at("readout_queries"), sizes);
        auto pooled = norm(affine(longer, y, "pool_proj"), longer.at("pool_norm.weight"));
        auto out = affine(longer, pooled, "out_proj");
        anchor.unit();
        out.add(anchor, longer.at("alpha_res").f.at(0));
        out.unit();
        return out;
    }
};

struct Akebono {
    Weights weights;
    Mat block(Mat x, const string &name) const {
        auto key = name + ".";
        auto u = affine(weights, norm(x, weights.at(key + "a.weight"), true), key + "qkv");
        auto y = attention(u.columns(0, 640), u.columns(640, 640), u.columns(1280, 640), true);
        x.add(affine(weights, y, key + "proj"));
        auto gu = affine(weights, norm(x, weights.at(key + "b.weight"), true), key + "up");
        auto g = gu.columns(0, 1920);
        g.activation().multiply(gu.columns(1920, 1920));
        x.add(affine(weights, g, key + "down"));
        return x;
    }
    Mat logits(const vector<int> &ids) const {
        ensure(ids.size() >= 1 && ids.size() <= 512, "Akebono length");
        const auto &vocab = weights.at("embedding.weight");
        Mat x(int(ids.size()), 640);
        for (int i = 0; i < x.n; i++)
            std::copy_n(vocab.row(ids[i]), 640, x.row(i));
        auto h = block(std::move(x), "front");
        x = h;
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < x.n; j++)
                cblas_saxpy(640, 1, weights.at("cycle").row(i), 1, x.row(j), 1);
            if (i)
                x.add(h, .1);
            x = block(block(std::move(x), "shared1"), "shared2");
        }
        x = block(std::move(x), "back");
        Mat last(1, 640);
        std::copy_n(x.row(x.n - 1), 640, last.row(0));
        return product(norm(last, weights.at("norm.weight"), true), vocab);
    }
};
