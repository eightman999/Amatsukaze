#pragma once
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
using std::string, std::vector, std::to_string;
inline void ensure(bool condition, const char *why) {
    if (!condition)
        throw std::runtime_error(why);
}

struct Mat {
    int n = 0, d = 0;
    vector<float> f;
    Mat() = default;
    Mat(int rows, int cols) : n(rows), d(cols) {
        ensure(n > 0 && d > 0 && static_cast<uint64_t>(n) * d <= 33554432, "matrix shape");
        f.resize(size_t(n) * d);
    }
    const float *row(int i) const {
        ensure(i >= 0 && i < n, "row");
        return f.data() + size_t(i) * d;
    }
    float *row(int i) { return const_cast<float *>(static_cast<const Mat &>(*this).row(i)); }
    Mat columns(int from, int len) const {
        ensure(from >= 0 && from + len <= d, "column");
        Mat out(n, len);
        for (int i = 0; i < n; i++)
            std::copy_n(row(i) + from, len, out.row(i));
        return out;
    }
    Mat &add(const Mat &b, float scale = 1) {
        ensure(d == b.d && (b.n == 1 || b.n == n), "add");
        if (b.n == n)
            cblas_saxpy(int(f.size()), scale, b.f.data(), 1, f.data(), 1);
        else
            for (int i = 0; i < n; i++)
                cblas_saxpy(d, scale, b.row(0), 1, row(i), 1);
        return *this;
    }
    Mat &multiply(const Mat &b) {
        ensure(d == b.d && n == b.n, "multiply");
        vDSP_vmul(f.data(), 1, b.f.data(), 1, f.data(), 1, f.size());
        return *this;
    }
    Mat &activation(bool silu = true) {
        int size = int(f.size());
        vector<float> e(size);
        vDSP_vneg(f.data(), 1, e.data(), 1, size);
        vvexpf(e.data(), e.data(), &size);
        for (int i = 0; i < size; i++)
            f[i] = (silu ? f[i] : 1.f) / (1.f + e[i]);
        return *this;
    }
    float length() const { return cblas_snrm2(int(f.size()), f.data(), 1); }
    void unit() {
        for (int i = 0; i < n; i++) {
            auto p = row(i);
            float r = cblas_snrm2(d, p, 1);
            ensure(std::isfinite(r) && r > 1.e-12f, "invalid norm");
            cblas_sscal(d, 1.f / r, p, 1);
        }
    }
};
inline Mat concat(const Mat &a, const Mat &b) {
    ensure(a.n == b.n, "concat");
    Mat y(a.n, a.d + b.d);
    for (int i = 0; i < y.n; i++) {
        std::copy_n(a.row(i), a.d, y.row(i));
        std::copy_n(b.row(i), b.d, y.row(i) + a.d);
    }
    return y;
}
inline Mat product(const Mat &a, const Mat &b, bool transpose = true) {
    ensure(a.d == (transpose ? b.d : b.n), "matrix product");
    Mat y(a.n, transpose ? b.n : b.d);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, transpose ? CblasTrans : CblasNoTrans, a.n, y.d, a.d, 1,
                a.f.data(), a.d, b.f.data(), b.d, 0, y.f.data(), y.d);
    return y;
}
inline void softmax(float *x, int len) {
    float max = *std::max_element(x, x + len), sum = 0;
    for (int j = 0; j < len; j++)
        x[j] -= max;
    vvexpf(x, x, &len);
    vDSP_sve(x, 1, &sum, len);
    ensure(sum > 0 && std::isfinite(sum), "nonfinite softmax");
    vDSP_vsdiv(x, 1, &sum, x, 1, len);
}
using Weights = std::map<string, Mat>;
inline Mat affine(const Weights &w, const Mat &x, const string &key) {
    auto y = product(x, w.at(key + ".weight"));
    auto it = w.find(key + ".bias");
    if (it != w.end())
        y.add(it->second);
    return y;
}
inline Mat norm(const Mat &x, const Mat &weight, bool center = false, const Mat *bias = nullptr) {
    ensure(weight.n == 1 && weight.d == x.d && (!bias || (bias->n == 1 && bias->d == x.d)), "norm size");
    Mat y(x.n, x.d);
    for (int i = 0; i < x.n; i++) {
        auto p = x.row(i);
        auto out = y.row(i);
        float mean = 0;
        if (center)
            vDSP_meanv(p, 1, &mean, x.d);
        for (int j = 0; j < x.d; j++)
            out[j] = p[j] - mean;
        float sum = 0;
        vDSP_svesq(out, 1, &sum, x.d);
        float r = 1.f / std::sqrt(sum / x.d + (center ? 1.e-5f : 1.e-6f));
        for (int j = 0; j < x.d; j++)
            out[j] = out[j] * r * weight.f[j] + (bias ? bias->f[j] : 0);
    }
    return y;
}
inline Mat depthwise(const Weights &w, const Mat &x, const string &key, int pad) {
    const auto &weight = w.at(key + ".weight");
    const auto &bias = w.at(key + ".bias");
    ensure(weight.n == x.d && bias.d == x.d, "depthwise");
    Mat y(x.n, x.d);
    for (int t = 0; t < x.n; t++) {
        auto r = y.row(t);
        std::copy_n(bias.row(0), x.d, r);
        for (int b = 0; b < weight.d; b++) {
            int ti = t + b - pad;
            if (ti < 0 || ti >= x.n)
                continue;
            auto s = x.row(ti);
            for (int j = 0; j < x.d; j++)
                r[j] += weight.f[j * weight.d + b] * s[j];
        }
    }
    return y;
}
// Both Akebono and Miidu use split-half 64-dimensional rotary heads.
inline Mat attention(Mat q, Mat k, const Mat &v, bool causal, const vector<float> &positions = {},
                     float theta = 10000.f, int radius = 0) {
    ensure(q.n == k.n && q.n == v.n && q.d == k.d && q.d == v.d && q.d % 64 == 0 &&
               (positions.empty() || positions.size() == size_t(q.n)),
           "attention shape");
    const int d = q.d, n = q.n;
    vector<float> cs(32 * n), sn(32 * n);
    for (int j = 0; j < 32; j++) {
        float step = std::pow(theta, -float(j) / 32);
        for (int i = 0; i < n; i++) {
            float phi = (positions.empty() ? float(i) : positions[i]) * step;
            cs[i * 32 + j] = std::cos(phi);
            sn[i * 32 + j] = std::sin(phi);
        }
    }
    Mat scores(n, n), out(n, d);
    for (int h = 0; h < d; h += 64) {
        for (auto *m : {&q, &k})
            for (int i = 0; i < n; i++) {
                float *p = m->row(i) + h;
                for (int j = 0; j < 32; j++) {
                    float x = p[j], y = p[j + 32], c = cs[32 * i + j], s = sn[32 * i + j];
                    p[j] = x * c - y * s;
                    p[j + 32] = x * s + y * c;
                }
            }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, n, 64, .125f, q.row(0) + h, d,
                    k.row(0) + h, d, 0, scores.row(0), n);
        for (int i = 0; i < n; i++) {
            auto s = scores.row(i);
            if (radius) {
                std::fill(s, s + std::max(0, i - radius), -INFINITY);
                std::fill(s + std::min(n, i + radius + 1), s + n, -INFINITY);
            }
            softmax(s, causal ? i + 1 : n);
            if (causal)
                std::fill(s + i + 1, s + n, 0);
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, 64, n, 1, scores.row(0), n,
                    v.row(0) + h, d, 0, out.row(0) + h, d);
    }
    return out;
}
