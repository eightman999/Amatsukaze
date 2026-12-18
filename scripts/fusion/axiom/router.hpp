#pragma once
#include "weights.hpp"

// The window for the second pass contains the prelude, all eight first-pass
// superblocks and all completed second-pass superblocks, in chronological order.
struct LoopRouter {
    Tensors t;
    LoopRouter() {
        auto cfg=read_json("axiom/loopres_adapter/adapter_config.json");
        require(cfg.at("loop_start")==16 && cfg.at("loop_end")==48 && cfg.at("num_loops")==2 &&
                cfg.at("loopres_num_heads")==8 && cfg.at("loopres_window")==2 &&
                cfg.at("loopres_query_rank")==128 && cfg.at("loopres_include_prelude")==true &&
                cfg.at("loopres_exit_attn")==true && cfg.at("loopres_granularity")=="superblock" &&
                cfg.at("kv_policy")=="a_full" && cfg.at("per_pass_lora")==false,"Unexpected router");
        Safe file("axiom/loopres_adapter/adapter.safetensors");
        auto load=[&](string name,at::IntArrayRef shape) {
            auto w=file.get("loopres."+name).to(GPU,FP);
            require(w.sizes()==shape && w.isfinite().all().item<bool>(),"Router shape");
            t.emplace(name,w);
        };
        load("norm_query.weight",{5120}); load("norm_key.weight",{5120});
        load("w_pseudo",{2,9,5120}); load("k_loop",{25,5120}); load("rel_bias",{9,8,25});
        for (int i=0;i<=8;i++) {
            load("A_q."+to_string(i),{128,5120}); load("B_q."+to_string(i),{5120,128});
        }
    }
    Tensor norm(const Tensor &x, const string &which) const {
        auto f=x.to(FP);
        // Apply the learned offset in FP32, independent of base quantization.
        return f*at::rsqrt(f.square().mean(-1,true)+1e-6)*(1+t.at("norm_"+which+".weight"));
    }
    Tensor combine(int site,const vector<Tensor> &states,const vector<Tensor> &keys) const {
        int n=int(states.size());
        require(n==9+site && site>=0 && site<9 && keys.size()==states.size(),"Loop history");
        string id=to_string(site);
        auto low=at::silu(at::linear(norm(states.back(),"query"),t.at("A_q."+id)));
        auto q=(t.at("w_pseudo")[0][site]+at::linear(low,t.at("B_q."+id))).view({-1,8,640});
        vector<Tensor> scores;
        for(int i=0;i<n;i++) {
            int rel=i==0?0:(i<=8?i+8:i-8);
            auto key=(keys[i]+t.at("k_loop")[i]).view_as(q);
            scores.push_back((q*key).sum(-1)/std::sqrt(640.)+t.at("rel_bias")[site].select(1,rel));
        }
        auto attention=at::stack(scores,-1).softmax(-1);
        auto y=at::zeros_like(q);
        for(int i=0;i<n;i++) y.addcmul_(states[i].to(FP).view_as(q),attention.narrow(2,i,1));
        return y.view_as(states.back()).to(BF);
    }
};
