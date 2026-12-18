#pragma once
#include "matrix.hpp"

// Pinned ModernBERT xsmall-v2. The question and the purported evidence
// share attention. No concatenation of independently trained embeddings.
struct Reranker {
    Weights w;
    static void gelu(Mat &x) {
        for (float &a : x.f)
            a = .5f * a * (1 + std::erf(a * .7071067811865475f));
    }
    float logit(const vector<int> &ids) const {
        ensure(!ids.empty() && ids.size() <= 512, "cross-encoder length");
        Mat x(int(ids.size()), 256);
        const auto &emb = w.at("model.embeddings.tok_embeddings.weight");
        for (int i = 0; i < x.n; i++)
            std::copy_n(emb.row(ids.at(i)), 256, x.row(i));
        x = norm(x, w.at("model.embeddings.norm.weight"), true);
        for (int layer = 0; layer < 10; layer++) {
            string p = "model.layers." + to_string(layer) + ".";
            auto a = layer ? norm(x, w.at(p + "attn_norm.weight"), true) : x;
            Mat fused = affine(w, a, p + "attn.Wqkv");
            bool global = layer % 3 == 0;
            auto y = attention(fused.columns(0, 256), fused.columns(256, 256), fused.columns(512, 256),
                               false, {}, global ? 160000.f : 10000.f, global ? 0 : 64);
            x.add(affine(w, y, p + "attn.Wo"));
            auto m = norm(x, w.at(p + "mlp_norm.weight"), true);
            auto input = affine(w, m, p + "mlp.Wi");
            auto gate = input.columns(0, 1024);
            gelu(gate);
            x.add(affine(w, gate.multiply(input.columns(1024, 1024)), p + "mlp.Wo"));
        }
        Mat cls(1, 256);
        std::copy_n(x.row(0), 256, cls.row(0));
        auto h = affine(w, norm(cls, w.at("model.final_norm.weight"), true), "head.dense");
        gelu(h);
        return affine(w, norm(h, w.at("head.norm.weight"), true), "classifier").f.at(0);
    }
};
