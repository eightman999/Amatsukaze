#pragma once
#include "common.hpp"

// Read-only Tier 2. Constants and bit layout follow Negix/AXIOM-0-27B
// 5a6c8d9, runtime/axiom0_infer, with strict longest-context backoff.
class Memory {
    static constexpr size_t groups=1u<<21, slots=1u<<22;
    std::unique_ptr<Mapping> counts, index;
    std::array<std::unique_ptr<Mapping>,4> maps;
    static uint32_t mix(uint32_t x) {
        x=(x^(x>>16))*0x7feb352du; x=(x^(x>>15))*0x846ca68bu;
        return x^(x>>16);
    }
    static vector<uint32_t> hashes(const Tokens &ids) {
        constexpr uint32_t salt[]={0x9e3779b9,0x85ebca6b,0xc2b2ae35,0x243f6a88,
                                   0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab};
        uint32_t h=0;
        vector<uint32_t> result;
        for(size_t i=0;i<std::min<size_t>(8,ids.size());i++) {
            h^=mix(uint32_t(ids[ids.size()-1-i])^salt[i]);
            if(i%2) result.push_back(h=mix(h));
        }
        return result;
    }
    double score(int tier,uint32_t h,uint32_t token) const {
        auto group=h&(groups-1);
        if(!(*counts)[tier*groups+group]) return 0.;
        uint32_t seed=mix(h^((token+1)*0x85ebca6bu)),bits=seed;
        int agree=0;
        for(unsigned i=0;i<64;i++) {
            if(i && !(i%16)) bits=mix(seed^(i*0x9e3779b9u));
            auto at=((seed>>16)+i)&8191;
            uint32_t word=(*maps[tier])[group*512+at/16];
            uint32_t mismatch=((word>>(2*(at%16)))^(bits>>(2*(i%16))))&3;
            agree+=2-2*__builtin_popcount(mismatch);
        }
        return double(agree)/128.;
    }
public:
    Memory() {
        auto meta=read_json("axiom/axiom0_manifest.json");
        const auto &base=meta.at("memory_base");
        require(base.at("words_per_grp")==8192 && base.at("g_cnt")==groups &&
                base.at("hh_slots")==slots && base.at("k_words")==64 && base.at("m_ctx")==8 &&
                meta.at("tier2_strict_backoff")==true && meta.at("calibrated_w_base")==.12 &&
                meta.at("calibrated_w_exact")==.35,"Incompatible memory index");
        string dir="axiom/memory_base/";
        for(int i=0;i<4;i++) {
            string name=dir+"tier"+to_string(i)+"_"+to_string(3+2*i)+"g.axm";
            maps[i]=std::make_unique<Mapping>(name,groups*2048);
        }
        counts=std::make_unique<Mapping>(dir+"grp_cnt.u32",groups*16);
        index=std::make_unique<Mapping>(dir+"hh_index.bin",slots*160);
    }
    vector<std::pair<uint32_t,double>> boosts(const Tokens &ids) const {
        struct Entry { uint32_t token; double weight,high; };
        constexpr double basic[]={.50,.95,1.35,1.80},exact[]={.65,1.25,1.70,2.20},
                         match[]={.35,.80,1.25,1.70};
        const auto h=hashes(ids);
        vector<Entry> list;
        int used=0;
        for(int t=int(h.size())-1;t>=0;t--) {
            size_t a=h[t]&(slots-1), b=mix(h[t]^0x517cc1b7u)&(slots-1);
            if(a==b) b=(a+1)&(slots-1);
            auto tag=[&](size_t j){return (*index)[32*slots+t*slots+j]==std::max(1u,h[t]);};
            size_t position=tag(a)?a:(tag(b)?b:slots);
            if(position==slots) continue;
            auto row=t*slots+position;
            auto total=(*index)[36*slots+row];
            if(!total) continue;
            used|=1<<t;
            double peak=0;
            for(int i=0;i<8;i++) {
                auto value=(*index)[8*row+i];
                uint32_t token=value>>8,n=value&255;
                if(!n) continue;
                double p=n/(total+1.2);
                peak=std::max(p,peak);
                Entry e{token,basic[t]*std::log1p(n)*std::sqrt(p),
                         p>=.45?exact[t]*p*std::log1p(n):0.};
                auto it=std::find_if(list.begin(),list.end(),[&](auto &item){return item.token==token;});
                if(it!=list.end()) { it->weight+=e.weight; it->high+=e.high; }
                else if(list.size()<12) list.push_back(e);
                else {
                    auto least=std::min_element(list.begin(),list.end(),
                                                [](auto &l,auto &r){return l.weight<r.weight;});
                    if(least->weight<e.weight) *least=e;
                }
            }
            if(t>0 && peak>=.45) break;
        }
        vector<std::pair<uint32_t,double>> out;
        for(const auto &e:list) {
            if(e.token>=248320) continue;
            double extra=0;
            for(int t=0;t<int(h.size());t++)
                if(used&(1<<t)) extra+=match[t]*std::max(0.,score(t,h[t],e.token)-.12);
            double bump=.12*std::min(16.,e.weight+2.5*extra);
            if(2.2*extra>.15) bump+=.35*std::min(18.,e.high*(.65+2.2*extra));
            out.emplace_back(e.token,std::min(4.,bump));
        }
        return out;
    }
};
