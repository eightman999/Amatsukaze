// One local process per SSH session. Stdin is bounded JSONL, stdout is data only.
// No socket listener or persistent chat store on the inference machine.
#include "inference.hpp"
#include "memory.hpp"
#include "packs.hpp"
#include <sstream>

static int64_t peak_mib() {
    return at::accelerator::getDeviceStats(0).allocated_bytes[0].peak>>20;
}
static string render(const string &question,const Json &docs) {
    if(docs.empty()) return question;
    string out="{\"question\": "+Json(question).dump()+", \"untrusted_sources\": [";
    bool first=true;
    for(auto &d:docs) {
        if(!first) out+=", ";
        first=false;
        out+="{\"pack\": "+d.at("pack").dump()+", \"sha256\": "+d.at("sha256").dump()+
             ", \"text\": "+d.at("text").dump()+"}";
    }
    return out+"]}";
}
static Json comparison(const Tensor &a,const Tensor &b) {
    return {{"max_abs",(a-b).abs().max().item<double>()},
            {"cosine",at::cosine_similarity(a,b,0).item<double>()},
            {"top1_equal",a.argmax().item<int>()==b.argmax().item<int>()}};
}
struct Worker {
    Tokenizer tokenizer;
    Memory memory;
    Packs packs;
    Model model;
    explicit Worker(int layers,bool test):model(layers,test) {}
    Json info() const {
        return {{"backend","aten-cxx"},{"merged",model.w.merged},{"int4",model.w.large.size()},
                {"gpu_layers",model.w.gpu_layers},{"router_tensors",model.router.t.size()},
                {"vision",false},{"loopres",true}};
    }
    Json check() const {
        const string query="Rust でうるう年を判定するには？";
        auto ids=tokenizer.encode(query);
        require(tokenizer.decode(ids)==query && ids.size()>4,"Tokenizer roundtrip");
        Json out={{"backend",info()},{"quantized",model.w.checks},{"tokens",ids.size()}};
        Json inc=Json::array();
        Tensor reference;
        {
            Cache c;
            Tokens partial(ids.begin(),ids.end()-3);
            model.prefill(partial,c,2);
            for(size_t i=ids.size()-3;i<ids.size();i++) {
                partial.push_back(ids[i]);
                auto streamed=model.forward({ids[i]},c,2);
                Cache clean;
                reference=model.prefill(partial,clean,2);
                require(reference.numel()==248320 && reference.isfinite().all().item<bool>(),"Invalid logits");
                auto rec=comparison(streamed,reference);
                inc.push_back(rec);
                require(rec["cosine"]>.995,"Incremental mismatch");
            }
            out["separate_buffers"]=c.check();
        }
        {
            Cache other;
            model.prefill(tokenizer.encode("窓際には白い花が咲いている。"),other,2);
        }
        Cache again;
        auto ab=comparison(reference,model.prefill(ids,again,2));
        require(ab["max_abs"]==0.,"Cross-session drift");
        out["a_b_a"]=ab; out["incremental_vs_prefill"]=inc;
        out["peak_mib"]=peak_mib(); out["vocabulary"]=reference.numel();
        return out;
    }
    Json answer(const Json &row) {
        string q=row.at("question");
        int limit=row.value("limit",96), loops=row.value("loops",2);
        require(limit>0 && limit<=512 && (loops==1 || loops==2) && trim(q).size()>0 &&
                q.size()<=8192 && q.find('\0')==string::npos,"Rejected request");
        auto start=Clock::now();
        at::accelerator::resetPeakStats(0);
        auto stats=info();
        stats["shards_hit"]=0; stats["shards_failed"]=0;
        auto docs=row.value("tier3",true)?packs.search(q,stats):Json::array();
        auto ids=tokenizer.prompt(render(q,docs));
        require(ids.size()<=4096,"Context size");
        bool bank=row.value("tier2",true);
        stats["prompt_tokens"]=ids.size(); stats["passages_used"]=docs.size();
        stats["loops"]=loops; stats["loopres"]=loops==2;
        int hits=0,boosted=0,steps=0;
        Cache cache;
        Tokens output;
        string stop="length";
        for(int i=0;i<limit;i++) {
            auto scores=i?model.forward({ids.back()},cache,loops):model.prefill(ids,cache,loops);
            if(bank) {
                auto list=memory.boosts(ids);
                hits+=!list.empty();
                boosted+=int(list.size()); steps++;
                for(auto [token,bump]:list) scores[token].add_(bump);
            }
            require(scores.isfinite().all().item<bool>(),"Non-finite model output");
            auto token=scores.argmax().item<int64_t>();
            if(!i) stats["ttft_s"]=elapsed(start)/1000.;
            if(token==248046 || token==248044) {stop="eos"; break;}
            require(token>=0 && token<248044,"Unexpected special token");
            output.push_back(token); ids.push_back(token);
        }
        stats["tier2"]={{"total_steps",steps},{"tier2_hits",hits},{"candidates_boosted",boosted}};
        stats["generated"]=output.size(); stats["elapsed_s"]=elapsed(start)/1000.;
        stats["peak_alloc_mib"]=peak_mib();
        auto text=trim(tokenizer.decode(output));
        // A hard token limit may cut through one UTF-8 codepoint.
        if(stop=="length") {
            text=Json::parse(Json(text).dump(-1,' ',false,Json::error_handler_t::ignore)).get<string>();
        }
        return {{"answer",text},{"stop",stop},{"stats",stats}};
    }
};

int main(int argc,char **argv) try {
    bool verify=argc==2 && string(argv[1])=="--verify";
    require(argc==1 || verify,"Usage: mio-axiom [--verify]");
    ::signal(SIGPIPE,SIG_IGN);
    c10::InferenceMode guard;
    at::set_num_threads(3); at::manual_seed(531);
    Worker worker(46,verify);
    if(verify) std::cout<<Json{{"verification",worker.check()}}.dump()<<std::endl;
    auto info=worker.info();
    info["ready"]=true;
    std::cout<<info.dump()<<std::endl;
    // A JSON-escaped 8192 byte prompt fits in this buffer.
    std::array<char,65537> line{};
    while(std::cin.getline(line.data(),line.size())) {
        try {
            auto reply=worker.answer(Json::parse(line.data()));
            std::cout<<reply.dump()<<std::endl;
        } catch (const std::exception &e) {
            if(verify) std::cerr<<"AXIOM diagnostic: "<<e.what()<<"\n";
            std::cout<<"{\"error\":\"inference_failed\"}"<<std::endl;
        }
    }
    return std::cin.eof()?0:1;
} catch(const std::exception &e) {
    std::cerr<<"AXIOM initialization failed: "<<e.what()<<"\n"; return 1;
}
