// Foundation handles model files and JSON. Numerical kernels are ordinary
// C++ and Accelerate, with Core ML for JevLite, R0 and short chat.
#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#include "encoders.hpp"
#include "swarm.hpp"
#include "reranker.hpp"
#include <filesystem>

static NSString *ns(const string &s) {
    auto value = [[NSString alloc] initWithBytes:s.data() length:s.size() encoding:NSUTF8StringEncoding];
    ensure(value != nil, "invalid UTF8");
    return value;
}
static string str(NSString *s) {
    ensure([s isKindOfClass:NSString.class], "expected string");
    return string(s.UTF8String, [s lengthOfBytesUsingEncoding:NSUTF8StringEncoding]);
}
static NSDictionary *object(const string &record) {
    NSData *data = [NSData dataWithBytes:record.data() length:record.size()];
    id value = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    ensure([value isKindOfClass:NSDictionary.class], "object expected");
    return value;
}
static void send(NSDictionary *row) {
    NSData *data = [NSJSONSerialization dataWithJSONObject:row options:0 error:nil];
    ensure(data != nil, "invalid JSON");
    std::cout.write(static_cast<const char *>(data.bytes), data.length) << '\n' << std::flush;
}
static Weights readWeights(const string &path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    ensure(input.good(), "missing weights");
    const auto size = uint64_t(input.tellg());
    input.seekg(0);
    uint64_t length = 0;
    input.read(reinterpret_cast<char *>(&length), sizeof(length));
    ensure(input.good() && length <= 1 << 22 && length + 8 < size && size <= 200000000, "tensor file");
    string header(length, '\0');
    input.read(header.data(), length);
    auto index = object(header);
    Weights weights;
    for (NSString *key in index) {
        if ([key isEqualToString:@"__metadata__"])
            continue;
        NSDictionary *info = index[key];
        NSArray<NSNumber *> *shape = info[@"shape"];
        NSArray<NSNumber *> *offsets = info[@"data_offsets"];
        ensure(shape.count <= 3 && offsets.count == 2, "tensor rank");
        int n = 1, d = 1;
        for (NSUInteger j = 0; j < shape.count; j++) {
            int dim = shape[j].intValue;
            ensure(dim > 0 && dim <= 102400, "tensor dimension");
            if (j + 1 == shape.count)
                d = dim;
            else {
                ensure(n <= 102400 / dim, "tensor dimensions");
                n *= dim;
            }
        }
        Mat tensor(n, d);
        bool half = [info[@"dtype"] isEqualToString:@"F16"];
        ensure(half || [info[@"dtype"] isEqualToString:@"F32"], "tensor precision");
        uint64_t start = offsets[0].unsignedLongLongValue, end = offsets[1].unsignedLongLongValue;
        auto bytes = tensor.f.size() * (half ? 2 : 4);
        ensure(end <= size - length - 8 && start < end && end - start == bytes, "tensor offsets");
        input.seekg(length + 8 + start);
        if (half) {
            vector<_Float16> buffer(tensor.f.size());
            input.read(reinterpret_cast<char *>(buffer.data()), bytes);
            std::copy(buffer.begin(), buffer.end(), tensor.f.begin());
        } else
            input.read(reinterpret_cast<char *>(tensor.f.data()), bytes);
        ensure(input.good() && std::all_of(tensor.f.begin(), tensor.f.end(),
                                           [](float x) { return std::isfinite(x); }),
               "invalid tensor");
        weights.emplace(str(key), std::move(tensor));
    }
    return weights;
}

static NSURL *compileModel(const string &path) {
    NSError *error = nil;
    NSURL *url = [NSURL fileURLWithPath:ns(std::filesystem::canonical(path).string()) isDirectory:YES];
    NSURL *compiled = [MLModel compileModelAtURL:url error:&error];
    ensure(compiled != nil, "Core ML compile failed");
    return compiled;
}
static void stageCompiled(const string &root, const string &dest) {
    const auto packages = std::array<std::pair<string, string>, 3>{
        {{"/jev/jevlite-512.mlpackage", "/jev.mlmodelc"},
         {"/models/r0/coreml/r0_mlp_s0.mlpackage", "/r0.mlmodelc"},
         {"/akebono-128.mlpackage", "/chat.mlmodelc"}}};
    for (const auto &[src, target] : packages) {
        NSURL *to = [NSURL fileURLWithPath:ns(dest + target) isDirectory:YES];
        NSURL *from = compileModel(root + src);
        if (![[NSFileManager defaultManager] moveItemAtURL:from toURL:to error:nil]) {
            [[NSFileManager defaultManager] removeItemAtURL:from error:nil];
            throw std::runtime_error("Core ML cache write");
        }
    }
}
static MLModel *openModel(const string &path, const string &cache, const string &file) {
    NSError *error = nil;
    NSURL *compiled =
        cache.empty() ? compileModel(path) : [NSURL fileURLWithPath:ns(cache + file) isDirectory:YES];
    MLModelConfiguration *config = [[MLModelConfiguration alloc] init];
    config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    MLModel *model = [MLModel modelWithContentsOfURL:compiled configuration:config error:&error];
    if (cache.empty())
        [[NSFileManager defaultManager] removeItemAtURL:compiled error:nil];
    ensure(model != nil, "Core ML load failed");
    return model;
}
static MLMultiArray *array(NSArray<NSNumber *> *dims, MLMultiArrayDataType kind) {
    auto a = [[MLMultiArray alloc] initWithShape:dims dataType:kind error:nil];
    ensure(a != nil, "Core ML inputs");
    return a;
}
static id<MLFeatureProvider> predict(MLModel *m, NSDictionary *values) {
    auto input = [[MLDictionaryFeatureProvider alloc] initWithDictionary:values error:nil];
    ensure(input != nil, "invalid features");
    auto result = [m predictionFromFeatures:input error:nil];
    ensure(result != nil, "prediction error");
    return result;
}
static MLMultiArray *readArray(id<MLFeatureProvider> provider, NSString *key, NSInteger length) {
    auto a = [provider featureValueForName:key].multiArrayValue;
    ensure(a && a.count == length, "Core ML output shape");
    return a;
}
static int argmax(MLMultiArray *a) {
    int best = 0;
    for (int i = 0; i < a.count; i++) {
        ensure(std::isfinite(a[i].floatValue), "nonfinite output");
        if (a[i].floatValue > a[best].floatValue)
            best = i;
    }
    return best;
}
static NSString *payload(const Mat &m) {
    ensure(std::all_of(m.f.begin(), m.f.end(), [](float v) { return std::isfinite(v); }),
           "nonfinite data");
    NSData *data = [NSData dataWithBytes:m.f.data() length:m.f.size() * sizeof(float)];
    return [data base64EncodedStringWithOptions:0];
}
struct Core {
    MLModel *jev, *r0, *chat;
    Core(const string &root, bool cpu, const string &cache) {
        jev = openModel(root + "/jev/jevlite-512.mlpackage", cache, "/jev.mlmodelc");
        r0 = openModel(root + "/models/r0/coreml/r0_mlp_s0.mlpackage", cache, "/r0.mlmodelc");
        chat = cpu ? nil : openModel(root + "/akebono-128.mlpackage", cache, "/chat.mlmodelc");
    }
    NSArray *decide(NSArray<NSNumber *> *ids, NSArray<NSNumber *> *positions) {
        ensure(ids.count > 0 && ids.count <= 512 && positions.count <= 32, "JevLite input");
        auto x = array(@[ @1, @512 ], MLMultiArrayDataTypeInt32);
        auto mask = array(@[ @1, @512 ], MLMultiArrayDataTypeInt32);
        for (NSUInteger i = 0; i < 512; i++) {
            x[i] = i < ids.count ? ids[i] : @3;
            mask[i] = @(int(i < ids.count));
        }
        auto out = predict(jev, @{@"input_ids" : x, @"attention_mask" : mask});
        auto logits = readArray(out, @"token_logits", 512);
        NSMutableArray *picked = [NSMutableArray array];
        for (NSNumber *key in positions) {
            auto i = key.unsignedIntegerValue;
            ensure(i < ids.count && ids[i].intValue == 102401 && std::isfinite(logits[i].floatValue),
                   "JevLite label position");
            [picked addObject:logits[i]];
        }
        return picked;
    }
    // A read-only R0 episode. Keys index ranks; stored values index a sorted
    // table of up to eight candidates. No user text enters this policy.
    int gate(NSArray<NSNumber *> *ranks, bool erase) {
        ensure(ranks.count > 0 && ranks.count <= 8, "gate candidates");
        struct Item {
            int key = -1, value = -1, clock = 0;
        };
        std::array<Item, 4> mem{}, read{};
        int writes = 0;
        bool recalled = false, present = false;
        auto x = array(@[ @1, @283 ], MLMultiArrayDataTypeFloat32);
        for (int t = 0; t < 28; t++)
            @autoreleasepool {
                if (erase && t == 24) {
                    mem = {};
                    read = {};
                }
                bool item = NSUInteger(t) < ranks.count;
                float data[283] = {};
                auto event = [](float *out, int key, int value) {
                    ensure(key >= 0 && key < 8 && value >= 0 && value < 8, "gate slot");
                    out[1] = out[4 + key] = out[20 + value] = 1;
                };
                if (item)
                    event(data, t, ranks[t].intValue);
                else if (t == 24)
                    data[3] = data[4] = 1;
                else
                    data[0] = 1;
                if (t > 24) {
                    data[36] = data[37] = 1;
                    data[53] = (27 - t) / 4.f;
                }
                for (int i = 0; i < 4; i++) {
                    if (mem[i].key >= 0) {
                        auto block = data + 54 + 18 * i;
                        block[0] = block[1 + mem[i].key] = 1;
                        block[17] = (t - mem[i].clock) / 128.f;
                    }
                    if (read[i].key >= 0) {
                        event(data + 126 + 36 * i, read[i].key, read[i].value);
                        if (t > 24 && read[i].key == 0)
                            data[274 + read[i].value] = data[270 + i] = 1;
                    }
                }
                data[282] = t / 128.f;
                for (int j = 0; j < 283; j++)
                    x[j] = @(data[j]);
                auto output = predict(r0, @{@"obs" : x});
                int action = argmax(readArray(output, @"act_logits", 4));
                if (t == 24) {
                    read = {};
                    present = std::any_of(mem.begin(), mem.end(), [](auto &s) { return s.key == 0; });
                }
                if (action == 1 && item) {
                    int slot = writes % 4;
                    mem[slot] = {t, ranks[t].intValue, ++writes};
                } else if (action == 2) {
                    read = mem;
                    if (t >= 24)
                        recalled = true;
                } else if (action == 3 && t >= 24) {
                    int value = argmax(readArray(output, @"ans_logits", 8));
                    return present && recalled && value == ranks[0].intValue ? value : -1;
                }
            }
        return -1;
    }
    Mat logits(const vector<int> &ids) {
        ensure(chat && !ids.empty() && ids.size() <= 128, "Akebono bucket");
        auto tokens = array(@[ @1, @128 ], MLMultiArrayDataTypeInt32);
        auto select = array(@[ @1, @128, @1 ], MLMultiArrayDataTypeFloat32);
        for (size_t i = 0; i < 128; i++) {
            tokens[i] = @(i < ids.size() ? ids[i] : 0);
            select[i] = @(float(i + 1 == ids.size()));
        }
        auto out = predict(chat, @{@"ids" : tokens, @"select" : select});
        auto logits = readArray(out, @"logits", 8192);
        Mat scores(1, 8192);
        for (int i = 0; i < 8192; i++)
            scores.f[i] = logits[i].floatValue;
        return scores;
    }
};

static string clean(NSString *input) {
    auto normalized = [input precomposedStringWithCompatibilityMapping];
    auto list = [normalized
        componentsSeparatedByCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
    string out;
    for (NSString *part in list)
        if (part.length) {
            if (!out.empty())
                out += ' ';
            out += str(part);
        }
    return out;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            if (argc == 4 && string(argv[1]) == "--compile") {
                stageCompiled(argv[2], argv[3]);
                return 0;
            }
            ensure(argc == 5, "expected home, checkpoint, device and cache");
            string root = argv[1], mode = argv[3];
            string folder = root + "/models/miidu/Miidu-";
            Core core(root, mode == "cpu", argv[4]);
            Miidu miidu(readWeights(folder + "Kaname-v0.1.safetensors"),
                        readWeights(folder + "Saguru-v0.1.safetensors"),
                        readWeights(folder + "Tabanu-v0.1.safetensors"));
            Swarm swarm{readWeights(argv[2])};
            Akebono chat{readWeights(root + "/models/akebono/model.safetensors")};
            Reranker verifier;
            string scoring = root + "/models/reranker/model.safetensors";
            if (std::filesystem::exists(scoring))
                verifier.w = readWeights(scoring);
            send(@{
                @"ready" : @YES,
                @"coreml" : @(core.chat != nil),
                @"reranker" : @(!verifier.w.empty())
            });
            string line;
            while (std::getline(std::cin, line))
                @autoreleasepool {
                    try {
                        ensure(line.size() <= 256 * 1024, "request size");
                        auto r = object(line);
                        string op = str(r[@"op"]);
                        if (op == "gate") {
                            send(@{@"slot" : @(core.gate(r[@"rank"], [r[@"erase"] boolValue]))});
                        } else if (op == "decide") {
                            send(@{@"logits" : core.decide(r[@"ids"], r[@"positions"])});
                        } else if (op == "clean") {
                            send(@{@"text" : ns(clean(r[@"text"]))});
                        } else if (op == "embed") {
                            string text = str(r[@"text"]), shorter = str(r[@"focus"]),
                                   sym = str(r[@"sym"]), role = str(r[@"role"]);
                            auto original = miidu.encode(text, role), a = swarm.encode(text);
                            auto focused = text == shorter ? original : miidu.encode(shorter, role);
                            auto b = text == shorter ? a : swarm.encode(shorter);
                            send(@{
                                @"miidu" : payload(original),
                                @"swarm" : payload(a),
                                @"focused" : payload(focused),
                                @"symmetric" : payload(miidu.encode(sym, "sym")),
                                @"consensus" : payload(b)
                            });
                        } else if (op == "verify") {
                            vector<int> ids;
                            for (NSNumber *token in r[@"ids"])
                                ids.push_back(token.intValue);
                            send(@{@"logit" : @(verifier.logit(ids))});
                        } else if (op == "chat") {
                            vector<int> ids;
                            for (NSNumber *i in r[@"ids"]) {
                                ensure(i.intValue >= 0 && i.intValue < 8192, "token range");
                                ids.push_back(i.intValue);
                            }
                            bool ml = core.chat && ids.size() <= 128 && ![r[@"cpu"] boolValue];
                            send(@{
                                @"scores" : payload(ml ? core.logits(ids) : chat.logits(ids)),
                                @"coreml" : @(ml)
                            });
                        } else
                            throw std::runtime_error("operation");
                    } catch (const std::exception &e) {
                        std::cerr << "model request failed: " << e.what() << "\n";
                        send(@{@"error" : @"inference"});
                    }
                }
            return 0;
        } catch (const std::exception &e) {
            std::cerr << "model initialization failed: " << e.what() << "\n";
            return 1;
        }
    }
}
