#pragma once
#include "common.hpp"
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <c10/core/InferenceMode.h>
#include <ATen/DeviceAccelerator.h>
using at::Tensor;
constexpr auto BF=at::kBFloat16, FP=at::kFloat;
constexpr auto GPU=at::kCUDA;
using Tensors=std::unordered_map<string,Tensor>;

struct Safe {
    Mapping mapping;
    Json header;
    size_t offset;
    explicit Safe(const string &path) : mapping(path) {
        uint64_t n;
        std::memcpy(&n,mapping.bytes,8);
        require(n<=64*1024*1024 && n<=mapping.len-8,"Invalid header length");
        offset=8+n;
        header=Json::parse(mapping.bytes+8,mapping.bytes+offset);
    }
    // Returned views have this mapping's lifetime. Copy persistent weights out.
    Tensor get(const string &key) const {
        const auto &row=header.at(key);
        auto dtype=row.at("dtype").get<string>();
        auto type=dtype=="F32"?FP:(dtype=="BF16"?BF:at::kHalf);
        require(dtype=="F32" || dtype=="BF16" || dtype=="F16","Unexpected tensor type");
        auto shape=row.at("shape").get<vector<int64_t>>();
        auto range=row.at("data_offsets").get<vector<size_t>>();
        size_t size=type==FP?4:2;
        for(auto d:shape) {
            require(d>0 && size<=mapping.len/size_t(d),"Invalid tensor size");
            size*=size_t(d);
        }
        require(range.size()==2 && range[0]<=range[1] && range[1]<=mapping.len-offset &&
                range[1]-range[0]==size,"Invalid tensor range");
        return at::from_blob(const_cast<uint8_t*>(mapping.bytes)+offset+range[0],shape,type);
    }
};

struct Quant {
    Tensor packed, affine;
    int64_t columns, rows;
    Quant(Tensor w, bool resident, Tensor a, Tensor b, double factor) {
        rows=w.size(0); columns=w.size(1);
        require(rows%16==0 && columns%128==0, "Bad INT4 tensor");
        auto opts=at::TensorOptions().device(resident?GPU:at::kCPU).pinned_memory(!resident);
        packed=at::empty({rows/8,columns/128,32,4},opts.dtype(at::kInt));
        affine=at::empty({columns/64,rows,2},opts.dtype(BF));
        if (a.defined()) {
            require(b.size(0)==rows && a.size(1)==columns && b.size(1)==a.size(0),"LoRA size");
            a=a.to(GPU,FP); b=b.to(GPU,FP);
        }
        for(int64_t i=0;i<rows;i+=2048) {
            auto end=std::min(i+2048,rows);
            auto part=w.slice(0,i,end).to(GPU,FP);
            if (a.defined()) part=at::addmm(part,b.slice(0,i,end),a,1.0,factor);
            auto blocks=part.view({-1,64});
            auto [lo,hi]=at::aminmax(blocks,1,true);
            auto scale=((hi-lo)/15).clamp_min_(1e-8);
            auto q=((blocks-lo)/scale).round_().clamp_(0,15).to(at::kByte).view({-1,columns});
            auto data=at::bitwise_or(at::bitwise_left_shift(q.slice(1,0,columns,2),4),
                                     q.slice(1,1,columns,2));
            packed.slice(0,i/8,end/8).copy_(at::_convert_weight_to_int4pack(data,8));
            auto sz=at::cat({scale,lo+8*scale},1).view({-1,columns/64,2});
            affine.slice(1,i,end).copy_(sz.transpose(0,1));
        }
    }
    Tensor operator()(const Tensor &x) const {
        require(x.dim()==2 && x.size(1)==columns,"Bad linear input");
        return at::_weight_int4pack_mm(x.to(BF).contiguous(),packed.to(GPU,at::kInt,true),64,affine.to(GPU,BF,true));
    }
};

struct Weights {
    Tensors small;
    std::unordered_map<string,Quant> large;
    Tensor embedding;
    int merged=0, gpu_layers;
    Json checks=Json::array();
    Weights(int layers,bool verify) : gpu_layers(layers) {
        auto cfg=read_json("base/config.json").at("text_config");
        require(cfg["num_hidden_layers"]==64 && cfg["hidden_size"]==5120 &&
                cfg["num_attention_heads"]==24 && cfg["num_key_value_heads"]==4 &&
                cfg["linear_num_key_heads"]==16 && cfg["linear_num_value_heads"]==48 &&
                cfg["rope_parameters"]["partial_rotary_factor"]==.25 &&
                cfg["rope_parameters"]["rope_theta"]==10000000 && cfg["vocab_size"]==248320,
                "Unexpected base architecture");
        for(int i=0;i<64;i++)
            require(cfg["layer_types"].at(i)==(i%4==3?"full_attention":"linear_attention"),"Layer layout");
        auto index=read_json("base/model.safetensors.index.json").at("weight_map");
        auto lora=read_json("axiom/adapter_config.json");
        auto rank=lora.at("r").get<int>();
        require(rank>0,"Invalid rank");
        auto factor=lora.at("lora_alpha").get<double>()/rank;
        Safe adapter("axiom/adapter_model.safetensors");
        std::set<string> consumed;
        const string root="model.language_model.";
        for(int i=1;i<=12;i++) {
            auto file=string("model-000")+(i<10?"0":"")+to_string(i)+"-of-00012.safetensors";
            Safe base("base/"+file);
            for(auto &[name,value]:base.header.items()) {
                if(name=="__metadata__" || name.starts_with("model.visual.")) continue;
                require(index.at(name)==file && (name.ends_with(".weight") ||
                    name.ends_with(".dt_bias") || name.ends_with(".A_log")),
                    "Weight index mismatch");
                auto w=base.get(name);
                auto key=name.starts_with(root)?name.substr(root.size()):name;
                if(key.ends_with(".weight")) key.resize(key.size()-7);
                if(key=="embed_tokens") {
                    require(w.sizes()==at::IntArrayRef({248320,5120}) && !embedding.defined(),"Token table");
                    embedding=w.clone();
                } else if(w.dim()==2 && w.size(0)>=128) {
                    auto stem="base_model.model."+name.substr(0,name.size()-7)+".lora_";
                    Tensor a,b;
                    if(adapter.header.contains(stem+"A.weight")) {
                        a=adapter.get(stem+"A.weight"); b=adapter.get(stem+"B.weight");
                        require(a.size(0)==rank && b.size(1)==rank,"Bad adapter rank");
                        consumed.insert(stem+"A.weight"); consumed.insert(stem+"B.weight");
                        ++merged;
                    }
                    bool keep=key=="lm_head" || std::stoi(key.substr(7))<layers;
                    auto [it,ok]=large.try_emplace(key,w,keep,a,b,factor);
                    require(ok,"Duplicated layer");
                    if(verify && (key=="layers.0.mlp.up_proj" || key=="layers.19.self_attn.q_proj" ||
                                  key=="layers.63.mlp.down_proj")) {
                        require(a.defined(),"Missing sampled adapter");
                        auto x=at::randn({3,w.size(1)},at::TensorOptions().device(GPU).dtype(BF));
                        auto xf=x.to(FP);
                        auto ref=at::linear(xf,w.to(GPU,FP))+
                            factor*at::linear(at::linear(xf,a.to(GPU,FP)),b.to(GPU,FP));
                        auto pred=it->second(x).to(FP);
                        auto cos=at::cosine_similarity(ref.flatten(),pred.flatten(),0).item<float>();
                        require(cos>.98,"INT4 numerical error");
                        checks.push_back({{"layer",key},{"cosine",cos}});
                    }
                } else require(small.emplace(key,w.to(GPU,BF)).second,"Duplicated weight");
            }
            std::cerr<<"weights "<<i<<"/12, adapters "<<merged<<", packed "<<large.size()<<"\n";
        }
        require(merged==400 && consumed.size()==800 && large.size()==401 && embedding.defined(),
                "Missing language weights");
        for(auto &[key,val]:adapter.header.items())
            require(key=="__metadata__" || consumed.contains(key),"Unused adapter");
        at::accelerator::emptyCache();
    }
    Tensor linear(const Tensor &x,const string &name) const {
        auto it=large.find(name);
        return it==large.end()? at::linear(x,small.at(name)) : it->second(x);
    }
};
