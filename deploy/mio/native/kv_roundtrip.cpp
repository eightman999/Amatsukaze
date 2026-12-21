// CPU integration probe for llama.cpp b13171 + Mugen. Only fixed, synthetic token IDs.
// The callback substitutes one page during a fresh decode. No prefill is skipped.
#include "ggml-backend.h"
#include "llama.h"
#include "mugen.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int page = 32;
constexpr int count = 2 * page + 1;
using Vec = std::vector<float>;

void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

double relative_error(const Vec &reference, const Vec &observed) {
    check(reference.size() == observed.size(), "shape mismatch");
    double err = 0, norm = 0;
    for (size_t i = 0; i < observed.size(); ++i) {
        double delta = reference[i] - observed[i];
        err += delta * delta;
        norm += double(reference[i]) * reference[i];
    }
    check(norm > 0 && std::isfinite(norm) && std::isfinite(err), "invalid tensor");
    return std::sqrt(err / norm);
}

struct Layer {
    Vec key, value;
    bool key_seen = false, value_seen = false, unrotated = false;
};

// Mugen's C ABI uses NeoX half-split pairs for every layer. For an exact
// same-position replay keep the already-positioned K as the payload, then
// undo the extra rotation Mugen applies on mount. Never move this page.
void undo_mount_rotation(Vec &v, int heads, int dim, float base) {
    for (size_t i = 0; i < v.size(); i += dim) {
        const int pos = page + int(i / dim / heads);
        for (int j = 0; j < dim/2; ++j) {
            const double angle = -pos * std::pow(double(base), -2.0*j/dim);
            const float x = v[i+j], y = v[i+j+dim/2];
            v[i+j] = x*std::cos(angle) - y*std::sin(angle);
            v[i+j+dim/2] = x*std::sin(angle) + y*std::cos(angle);
        }
    }
}

struct Tap {
    int heads, dim;
    std::vector<Layer> layers;
    bool inject = false, failed = false;

    // Use the last K and reshaped V before attention. In particular,
    // do not use the raw projection also named Kcur.
    static bool visit(ggml_tensor *t, bool ask, void *user) noexcept {
        auto &tap = *static_cast<Tap *>(user);
        try {
            if (t->ne[0] != tap.dim || t->ne[1] != tap.heads || t->ne[2] != count || t->ne[3] != 1)
                return !ask;
            int i = -1, end = 0;
            const bool key = (t->op == GGML_OP_ROPE && std::sscanf(t->name, "Kcur-%d%n", &i, &end) == 1) ||
                             std::sscanf(t->name, "Kcur_rope-%d%n", &i, &end) == 1;
            const bool value = std::sscanf(t->name, "Vcur-%d%n", &i, &end) == 1;
            if ((!key && !value) || t->name[end] != '\0') return !ask;
            if (ask) return true;
            check(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t), "unsupported graph layout");
            Layer &layer = tap.layers.at(i);
            Vec &data = key ? layer.key : layer.value;
            const size_t n = page * tap.heads * tap.dim;
            const size_t bytes = n * sizeof(float);
            if (tap.inject) {
                check(data.size() == n, "missing restored page");
                ggml_backend_tensor_set(t, data.data(), bytes, bytes);
            } else {
                data.resize(n);
                ggml_backend_tensor_get(t, data.data(), bytes, bytes);
                if (key && t->op != GGML_OP_ROPE) {
                    // build_rope returns the input tensor itself for global layers.
                    layer.unrotated = true;
                }
            }
            layer.key_seen |= key;
            layer.value_seen |= value;
            return true;
        } catch (...) {
            tap.failed = true;
            return false;
        }
    }
};

Vec decode(llama_model *model, std::vector<llama_token> ids, Tap *tap) {
    auto params = llama_context_default_params();
    params.type_k = params.type_v = GGML_TYPE_F16;
    params.n_ctx = 512;
    params.n_batch = params.n_ubatch = 128;
    params.n_threads = params.n_threads_batch = 4;
    params.offload_kqv = false;
    params.cb_eval = tap ? Tap::visit : nullptr;
    params.cb_eval_user_data = tap;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model, params), llama_free);
    check(bool(ctx), "context");
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    check(bool(batch), "batch");
    for (llama_pos i = 0; i < count; ++i) {
        const int id = llama_batch_ext_add_token(batch.get(), 0, ids[i]);
        check(id >= 0 && llama_batch_ext_set_pos(batch.get(), id, &i) &&
              llama_batch_ext_set_output_logits(batch.get(), id, i == count-1), "batch input");
    }
    check(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode");
    llama_synchronize(ctx.get());
    if (tap) {
        check(!tap->failed, "tensor callback failed");
        for (const auto &l : tap->layers) {
            check(l.key_seen && l.value_seen, "incomplete graph taps");
        }
    }
    const float *scores = llama_get_logits_ith(ctx.get(), -1);
    check(scores, "logits");
    return {scores, scores + llama_vocab_n_tokens(llama_model_get_vocab(model))};
}

std::string metadata(llama_model *m, const std::string &key) {
    char value[128];
    const int n = llama_model_meta_val_str(m, key.c_str(), value, sizeof(value));
    check(n > 0 && n < int(sizeof(value)), "missing GGUF metadata");
    return value;
}

void run(llama_model *model, const char *path, const std::string &fingerprint) {
    const auto arch = metadata(model, "general.architecture");
    const bool muse = arch == "muse-glimmer";
    check((muse || arch == "qwen3") && llama_model_rope_type(model) ==
          (muse ? LLAMA_ROPE_TYPE_NORM : LLAMA_ROPE_TYPE_NEOX) &&
          llama_model_rope_freq_scale_train(model) == 1.0f, "unsupported RoPE geometry");
    const int layers = llama_model_n_layer(model);
    const int heads = llama_model_n_head_kv(model);
    const int dim = std::stoi(metadata(model, arch + ".attention.key_length"));
    check(layers == (muse ? 52 : 28) && heads == (muse ? 2 : 8) && dim == 128 &&
          dim == std::stoi(metadata(model, arch + ".attention.value_length")), "unsupported model shape");
    check(fingerprint.size() == 64 && fingerprint.find_first_not_of("0123456789abcdef") == std::string::npos,
          "expected SHA-256");
    std::array<uint8_t,16> tag{};
    for (size_t i = 0; i < tag.size(); ++i) tag[i] = std::stoul(fingerprint.substr(i*2,2), nullptr, 16);
    const uint64_t vocab = std::stoull(fingerprint.substr(32,16), nullptr, 16);
    mugen_config_c_t cfg{};
    check(mugen_default_config(&cfg) == MUGEN_OK, "config");
    cfg.w_pin = cfg.w_swap = cfg.w_ring = cfg.page_tokens = page;
    cfg.sink_tokens = 1;
    cfg.evict_batch_pages = 1;
    cfg.n_layer = layers;
    cfg.n_head_kv = heads;
    cfg.head_dim = dim;
    cfg.quant_type = MUGEN_QUANT_FP16;
    cfg.rope_freq_base = std::stof(metadata(model, arch + ".rope.freq_base"));
    cfg.rope_freq_scale = 1;
    auto open = [&] {
        mugen_engine_t *engine = nullptr;
        check(mugen_engine_open_session(&cfg, path, tag.data(), vocab, &engine) == MUGEN_OK, "session");
        return std::unique_ptr<mugen_engine_t, decltype(&mugen_engine_destroy)>(engine, mugen_engine_destroy);
    };
    std::vector<llama_token> ids(count);
    for (int i = 0; i < count; ++i) ids[i] = 350 + i;
    Tap capture{heads, dim, std::vector<Layer>(layers)};
    const auto baseline = decode(model, ids, &capture);
    const auto global = std::count_if(capture.layers.begin(), capture.layers.end(),
                                      [](const Layer &l){ return l.unrotated; });
    check(global == (muse ? layers - llama_model_n_layer_swa(model) : 0), "RoPE layer mismatch");
    // Keep the first page in the prompt. The second page starts at the same
    // absolute position as Mugen's first swap slot, so RoPE must agree.
    std::vector<uint32_t> tail(ids.begin()+page, ids.end());
    check(std::filesystem::create_directory(path), "expected new session path");
    {
        auto e = open();
        for (int i = 0; i < layers; ++i) {
            const auto &l = capture.layers[i];
            check(mugen_tap_pre_rope(e.get(), i, 0, l.key.data(), l.value.data(), l.key.size()) == MUGEN_OK, "tap");
        }
        uint32_t evicted = 0, shifted = 0;
        check(mugen_step_ring(e.get(), tail.data(), tail.size(), &evicted, &shifted) == MUGEN_OK &&
              evicted == 1 && shifted == page, "no page eviction");
        check(mugen_engine_flush_session(e.get()) == MUGEN_OK, "flush");
    }
    Tap replay{heads, dim, std::vector<Layer>(layers), true};
    double worst = 0;
    {
        auto e = open();
        uint64_t pages = 0, start = 0;
        check(mugen_get_restored_session_info(e.get(), &pages, &start) == MUGEN_OK &&
              pages == 1 && start == page, "session restore");
        mugen_turn_plan_t plan{};
        check(mugen_prepare_turn_or_stream(e.get(), tail.data(), page, &plan) == MUGEN_OK &&
              plan.n_dma_pages == 1 && !plan.n_prefill_tokens, "expected KV mount");
        mugen_page_mount_t mount{};
        uint32_t n = 0;
        check(mugen_get_turn_mounts(e.get(), &mount, 1, &n) == MUGEN_OK && n == 1 &&
              mount.page_id == 0 && mount.slot_start == page && mount.n_tokens == page, "mount location");
        for (int i = 0; i < layers; ++i) {
            auto &l = replay.layers[i];
            l.key.resize(page * heads * dim);
            l.value.resize(l.key.size());
            check(mugen_materialize_mounted_page_kv(e.get(), 0, i, l.key.data(), l.value.data(),
                                                    l.key.size()) == MUGEN_OK, "restore K/V");
            undo_mount_rotation(l.key, heads, dim, cfg.rope_freq_base);
            worst = std::max({worst, relative_error(capture.layers[i].key, l.key),
                              relative_error(capture.layers[i].value, l.value)});
        }
    }
    check(worst < 0.005, "excessive K/V error");
    for (int i = page; i < 2*page; ++i) ids[i] += 500;
    const double control = relative_error(baseline, decode(model, ids, nullptr));
    const auto restored = decode(model, ids, &replay);
    const double error = relative_error(baseline, restored);
    const auto winner = [](const Vec &scores) {
        return std::max_element(scores.begin(), scores.end()) - scores.begin();
    };
    const bool match = winner(restored) == winner(baseline);
    std::cout << "layers=" << layers << " unrotated=" << global << " tokens=" << page
              << " kv_max_rel=" << worst << " top1_match=" << match
              << " changed_logits_rel=" << control << " restored_logits_rel=" << error << '\n';
    check(error < 0.02 && error * 10 < control && match, "logit comparison");
}
} // namespace

int main(int argc, char **argv) try {
    check(argc == 4 || argc == 5, "usage: kv-roundtrip MODEL NEW_SESSION MODEL_SHA256 [CPU_BACKEND]");
    if (argc == 5) check(ggml_backend_load(argv[4]), "CPU backend");
    llama_backend_init();
    auto p = llama_model_default_params();
    p.n_gpu_layers = 0;
    p.use_extra_bufts = false;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1], p), llama_model_free);
    check(bool(model), "model load");
    run(model.get(), argv[2], argv[3]);
    model.reset();
    llama_backend_free();
    std::cout << "PASS Mugen disk KV and next-token replay\n";
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
