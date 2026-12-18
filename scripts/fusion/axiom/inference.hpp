#pragma once
#include "router.hpp"

struct LayerState { Tensor convolution, recurrent, key, value; };
struct Cache {
    // Physical indices 16..47 occupy distinct storage in the second pass.
    std::array<LayerState,96> slots;
    int64_t position=0;
    int loops=0;
    int check() const {
        int count=0;
        for (int i=16;i<48;i++) {
            auto independent=[&](const Tensor &a,const Tensor &b) {
                require(a.defined() && b.defined() && a.data_ptr()!=b.data_ptr() && a.sizes()==b.sizes(),
                        "Shared or divergent recurrent caches");
                ++count;
            };
            auto &a=slots[i]; auto &b=slots[i+48];
            if(i%4==3) {
                independent(a.key,b.key); independent(a.value,b.value);
                require(a.key.size(2)==position,"Position drift");
            } else {
                independent(a.recurrent,b.recurrent); independent(a.convolution,b.convolution);
            }
        }
        return count;
    }
};

// DeltaNet in FP32. Each 64-token block solves a lower triangular update;
// incremental tokens only touch the previous 48 x 128 x 128 recurrent state.
inline Tensor delta(Tensor q, Tensor k, Tensor v, Tensor beta, Tensor decay, Tensor &state) {
    int64_t length=q.size(0);
    auto normalized=[](const Tensor &x) {
        auto z=x.transpose(0,1).to(FP).contiguous();
        return at::repeat_interleave(z*at::rsqrt(z.square().sum(-1,true)+1e-6),3,0);
    };
    q=normalized(q)/std::sqrt(128.); k=normalized(k);
    v=v.transpose(0,1).to(FP).contiguous();
    beta=beta.transpose(0,1).to(FP).contiguous();
    decay=decay.transpose(0,1).contiguous();
    if(!state.defined()) state=at::zeros({48,128,128},v.options());
    if(length==1) {
        auto kt=k.transpose(1,2);
        state=state*decay.exp().unsqueeze(-1);
        auto update=(v-(state*kt).sum(1,true))*beta.unsqueeze(-1);
        state=state+kt*update;
        return (state*q.transpose(1,2)).sum(1).to(BF);
    }
    constexpr int64_t block=64;
    int64_t padding=(block-length%block)%block;
    auto pad=[&](const Tensor &x) {
        return at::constant_pad_nd(x,{0,0,0,padding},0).view({48,-1,block,128});
    };
    q=pad(q); k=pad(k); v=pad(v);
    beta=at::constant_pad_nd(beta,{0,padding},0).view({48,-1,block,1});
    auto cum=at::constant_pad_nd(decay,{0,padding},0).view({48,-1,block}).cumsum(-1);
    auto upper=at::ones({block,block},q.options().dtype(at::kBool)).triu(1);
    auto factors=(cum.unsqueeze(-1)-cum.unsqueeze(-2)).masked_fill(upper,-INFINITY).exp();
    auto kb=k*beta;
    auto matrix=at::matmul(kb,k.transpose(-1,-2))*factors;
    auto local=at::matmul(q,k.transpose(-1,-2))*factors;
    auto vv=at::linalg_solve_triangular(matrix,v*beta,false,true,true);
    auto kk=at::linalg_solve_triangular(matrix,kb*cum.exp().unsqueeze(-1),false,true,true);
    q=q*cum.exp().unsqueeze(-1);
    auto last=cum.narrow(2,block-1,1);
    k=k*(last-cum).exp().unsqueeze(-1);
    auto forget=last.exp().unsqueeze(-1);
    vector<Tensor> result;
    for(int64_t i=0;i<q.size(1);i++) {
        auto write=vv.select(1,i)-at::bmm(kk.select(1,i),state);
        result.push_back(at::bmm(q.select(1,i),state)+at::bmm(local.select(1,i),write));
        state=state*forget.select(1,i)+at::bmm(k.select(1,i).transpose(1,2),write);
    }
    return at::cat(result,1).narrow(1,0,length).transpose(0,1).contiguous().view({-1,128}).to(BF);
}

struct Model {
    Weights w;
    LoopRouter router;
    Tensor freq;
    Model(int layers,bool test):w(layers,test) {
        auto idx=at::arange(32,at::TensorOptions().dtype(FP).device(GPU));
        freq=1.0/at::pow(1e7,idx/32.);
    }
    Tensor norm(Tensor x,const string &key) const {
        auto z=x.to(FP);
        return (z*at::rsqrt(z.square().mean(-1,true)+1e-6)*(1.+w.small.at(key).to(FP))).to(BF);
    }
    Tensor recurrent(const Tensor &x,const string &p,LayerState &cache) const {
        const auto n=x.size(0);
        auto raw=w.linear(x,p+"in_proj_qkv").t().unsqueeze(0);
        auto z=w.linear(x,p+"in_proj_z").reshape({-1,128});
        auto b=w.linear(x,p+"in_proj_b").sigmoid();
        auto a=w.linear(x,p+"in_proj_a").to(FP);
        auto decay=-w.small.at(p+"A_log").to(FP).exp()*at::softplus(a+w.small.at(p+"dt_bias"));
        auto signal=cache.convolution.defined()?at::cat({cache.convolution,raw},2):
            at::constant_pad_nd(raw,{3,0},0);
        cache.convolution=signal.narrow(2,n,3).clone();
        auto kernel=w.small.at(p+"conv1d");
        Tensor folded;
        if(n==1) folded=(signal*kernel.squeeze(1)).sum(-1,true);
        else folded=at::conv1d(signal,kernel,std::nullopt,1,at::IntArrayRef{0},1,raw.size(1));
        auto fused=at::silu(folded).squeeze(0).transpose(0,1);
        auto q=fused.narrow(1,0,2048).reshape({n,16,128});
        auto k=fused.narrow(1,2048,2048).reshape({n,16,128});
        auto v=fused.narrow(1,4096,6144).reshape({n,48,128});
        auto h=delta(q,k,v,b,decay,cache.recurrent).to(FP);
        auto y=(h*at::rsqrt(h.square().mean(-1,true)+1e-6)).to(BF)*w.small.at(p+"norm");
        return w.linear((y*at::silu(z.to(FP))).to(BF).view({n,6144}),p+"out_proj");
    }
    Tensor attention(const Tensor &x,const string &p,LayerState &cache,const Tensor &cs,
                     const Tensor &sn,const std::optional<Tensor> &mask,bool causal) const {
        auto n=x.size(0);
        auto rotate=[&](const Tensor &input) {
            auto l=input.narrow(2,0,32),r=input.narrow(2,32,32);
            return at::cat({l*cs-r*sn,r*cs+l*sn,input.narrow(2,64,192)},-1)
                    .transpose(0,1).unsqueeze(0);
        };
        auto qg=w.linear(x,p+"q_proj").view({n,24,512});
        auto q=rotate(norm(qg.narrow(2,0,256),p+"q_norm"));
        auto gate=qg.narrow(2,256,256).reshape({n,-1}).sigmoid();
        auto k=rotate(norm(w.linear(x,p+"k_proj").view({n,4,256}),p+"k_norm"));
        auto v=w.linear(x,p+"v_proj").view({n,4,256}).transpose(0,1).unsqueeze(0);
        auto store=[](Tensor &dst,const Tensor &incoming) {
            dst=dst.defined()?at::cat({dst,incoming},2):incoming;
            return at::repeat_interleave(dst,6,1);
        };
        auto keys=store(cache.key,k),values=store(cache.value,v);
        auto y=at::scaled_dot_product_attention(q,keys,values,mask,0,causal);
        return w.linear(y.squeeze(0).transpose(0,1).reshape({n,6144})*gate,p+"o_proj");
    }
    Tensor forward(const Tokens &tokens,Cache &c,int loops) const {
        int64_t count=tokens.size();
        require((loops==1 || loops==2) && (!c.loops || c.loops==loops) &&
                count>0 && count<=256 && c.position+count<=4608,"Input size or cache");
        c.loops=loops;
        auto hidden=w.embedding.index_select(0,at::tensor(tokens,at::kLong)).to(GPU,BF);
        auto positions=at::arange(c.position,c.position+count,freq.options());
        auto angle=(positions.view({-1,1,1})*freq);
        auto cs=angle.cos().to(BF),sn=angle.sin().to(BF);
        std::optional<Tensor> mask;
        if(count>1 && c.position)
            mask=at::arange(c.position+count,freq.options()).unsqueeze(0)<=positions.unsqueeze(-1);
        auto layers=[&](int lo,int hi,int slot=0) {
            for(int i=lo;i<hi;i++) {
                auto prefix="layers."+to_string(i)+".";
                auto &cache=c.slots[i+48*slot];
                auto h=norm(hidden,prefix+"input_layernorm");
                auto y=i%4==3?attention(h,prefix+"self_attn.",cache,cs,sn,mask,count>1 && !c.position):
                               recurrent(h,prefix+"linear_attn.",cache);
                hidden=hidden+y;
                auto z=norm(hidden,prefix+"post_attention_layernorm");
                auto m=at::silu(w.linear(z,prefix+"mlp.gate_proj"))*w.linear(z,prefix+"mlp.up_proj");
                hidden=hidden+w.linear(m,prefix+"mlp.down_proj");
            }
        };
        if(loops==1) layers(0,64);
        else {
            layers(0,16);
            vector<Tensor> states={hidden}, keys={router.norm(hidden,"key")};
            for(int pass=0;pass<2;pass++) {
                for(int block=0;block<8;block++) {
                    if(pass) hidden=router.combine(block,states,keys);
                    layers(16+4*block,20+4*block,pass);
                    states.push_back(hidden); keys.push_back(router.norm(hidden,"key"));
                }
            }
            hidden=router.combine(8,states,keys);
            layers(48,64);
        }
        c.position+=count;
        if(loops==2) c.check();
        return w.linear(norm(hidden.narrow(0,count-1,1),"norm"),"lm_head").to(FP).squeeze(0);
    }
    Tensor prefill(const Tokens &input,Cache &cache,int loops) const {
        Tensor result;
        for(size_t i=0;i<input.size();i+=192) {
            auto end=std::min(input.size(),i+192);
            result=forward(Tokens(input.begin()+i,input.begin()+end),cache,loops);
        }
        return result;
    }
};
