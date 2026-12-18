// Optional, loopback-free local writer. No model servers or process-global
// conversation history. Each prompt is passed as a separate JSON record.
#include <llama.h>
#include <json-c/json.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
using Clock = chrono::steady_clock;
using Json = unique_ptr<json_object, decltype(&json_object_put)>;
static void check(bool ok) {
    if (!ok)
        throw runtime_error("local draft rejected");
}
static int elapsed(Clock::time_point then) {
    return chrono::duration_cast<chrono::milliseconds>(Clock::now() - then).count();
}

struct Backend {
    Backend() {
        llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
        llama_backend_init();
    }
    ~Backend() { llama_backend_free(); }
};
struct Writer {
    unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    unique_ptr<llama_context, decltype(&llama_free)> context{nullptr, llama_free};
    unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch{nullptr, llama_batch_ext_free};
    const llama_vocab *vocab;
    explicit Writer(const char *file) {
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 999;
        model.reset(llama_model_load_from_file(file, mp));
        check(model != nullptr);
        char arch[128]{};
        check(llama_model_meta_val_str(model.get(), "general.architecture", arch, sizeof(arch)) > 0);
        check(string(arch) == "qwen35");
        auto params = llama_context_default_params();
        params.n_ctx = 8192;
        params.n_batch = 512;
        params.n_ubatch = 512;
        params.n_threads = 6;
        params.n_threads_batch = 6;
        params.n_seq_max = 1;
        context.reset(llama_init_from_model(model.get(), params));
        check(context != nullptr);
        batch.reset(llama_batch_ext_init(context.get()));
        check(batch != nullptr);
        vocab = llama_model_get_vocab(model.get());
        check(vocab != nullptr);
        const char *ct = llama_model_chat_template(model.get(), nullptr);
        check(ct && string(ct).find("<|im_start|>") != string::npos);
    }
    void submit(const llama_token *ids, int offset, int count, bool logits) {
        llama_batch_ext_clear(batch.get());
        for (int i = 0; i < count; i++) {
            int j = llama_batch_ext_add_token(batch.get(), 0, ids[i]);
            check(j >= 0);
            llama_pos pos = offset + i;
            check(llama_batch_ext_set_pos(batch.get(), j, &pos));
            if (i + 1 == count && logits)
                check(llama_batch_ext_set_output_logits(batch.get(), j, true));
        }
        check(llama_process(context.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
    }
    Json run(const string &line) {
        check(line.size() <= 65535);
        Json q(json_tokener_parse(line.c_str()), json_object_put);
        check(q != nullptr);
        auto *p = json_object_object_get(q.get(), "prompt");
        check(p && json_object_is_type(p, json_type_string));
        int limit = json_object_get_int(json_object_object_get(q.get(), "limit"));
        int length = json_object_get_string_len(p);
        check(limit > 0 && limit <= 768 && length > 0 && length < 32000);
        auto began = Clock::now();
        vector<llama_token> ids(8192);
        int n = llama_tokenize(vocab, json_object_get_string(p), length, ids.data(), ids.size(), false,
                               true);
        check(n > 0 && n + limit <= int(ids.size()));
        // A single logical sequence can contain both KV and recurrent state.
        // Clear both buffers, including when a previous request was aborted.
        llama_memory_clear(llama_get_memory(context.get()), true);
        for (int i = 0; i < n; i += 512) {
            int count = min(512, n - i);
            submit(ids.data() + i, i, count, i + count == n);
        }
        int ttft = -1, generated = 0;
        string decoded;
        const char *reason = "length";
        for (int k = 0; k < limit; k++) {
            const float *logits = llama_get_logits_ith(context.get(), -1);
            check(logits != nullptr);
            int best =
                static_cast<int>(max_element(logits, logits + llama_vocab_n_tokens(vocab)) - logits);
            check(isfinite(logits[best]));
            if (ttft < 0)
                ttft = elapsed(began);
            if (llama_vocab_is_eog(vocab, best)) {
                reason = "eos";
                break;
            }
            check(!llama_vocab_is_control(vocab, best));
            array<char, 4096> buf{};
            int nbytes = llama_token_to_piece(vocab, best, buf.data(), buf.size(), 0, false);
            check(nbytes >= 0);
            decoded.append(buf.data(), nbytes);
            ++generated;
            if (elapsed(began) > 65000) {
                reason = "time";
                break;
            }
            if (k + 1 < limit)
                submit(&best, n + k, 1, true);
        }
        llama_memory_clear(llama_get_memory(context.get()), true);
        // One UTF-8 code point may span multiple byte tokens.
        if (!decoded.empty() && string(reason) != "eos") {
            size_t i = decoded.size() - 1;
            while (i > 0 && (uint8_t(decoded[i]) & 0xc0) == 0x80)
                --i;
            auto x = uint8_t(decoded[i]);
            size_t need = x < 128 ? 1 : x < 224 ? 2 : x < 240 ? 3 : 4;
            if (decoded.size() - i < need)
                decoded.resize(i);
        }
        Json reply(json_object_new_object(), json_object_put);
        auto set = [&](const char *name, json_object *value) {
            json_object_object_add(reply.get(), name, value);
        };
        set("answer", json_object_new_string_len(decoded.data(), decoded.size()));
        set("stop", json_object_new_string(reason));
        set("prompt_tokens", json_object_new_int(n));
        set("tokens", json_object_new_int(generated));
        set("ttft_ms", json_object_new_int(ttft));
        set("elapsed_ms", json_object_new_int(elapsed(began)));
        return reply;
    }
};

int main(int argc, char **argv) try {
    check(argc == 2);
    Backend backend;
    Writer writer(argv[1]);
    cout << "{\"ready\":true,\"backend\":\"llama-cxx\"}" << endl;
    array<char, 65537> line{};
    while (cin.getline(line.data(), line.size())) {
        try {
            auto response = writer.run(line.data());
            cout << json_object_to_json_string_ext(response.get(), JSON_C_TO_STRING_PLAIN) << endl;
        } catch (const exception &) {
            cout << "{\"error\":\"draft_failed\"}" << endl;
        }
    }
    return cin.eof() ? 0 : 1;
} catch (const exception &) {
    cerr << "Local writer unavailable" << endl;
    return 1;
}
