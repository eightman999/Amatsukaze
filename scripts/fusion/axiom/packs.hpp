#pragma once
#include "text.hpp"
#include <future>
#include <openssl/sha.h>
#include <poll.h>
#include <spawn.h>
#include <sys/wait.h>
#include <signal.h>

inline string digest(const string &s) {
    unsigned char bytes[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char*>(s.data()),s.size(),bytes);
    const char *hex="0123456789abcdef";
    string out;
    for(auto b:bytes){out+=hex[b>>4]; out+=hex[b&15];}
    return out;
}
inline string trim(string s) {
    auto from=s.find_first_not_of("\n\r\t ");
    if(from==string::npos) return "";
    return s.substr(from,s.find_last_not_of("\n\r\t ")-from+1);
}
inline vector<string> keywords(string s) {
    for(auto &c:s) if(c>='A' && c<='Z') c+=32;
    static const Pattern p(R"([a-z0-9_]{3,}|[一-龥]{2,}|[ァ-ヺー]{3,})");
    static const std::set<string> stop={"the","for","and","what","how","are","was","from","with",
        "please","this","回答","説明","一言","日本語","要求","教示","方法","質問","答え","英語"};
    std::set<string> seen;
    vector<string> result;
    for(const auto &word:p.find(s)) if(!stop.contains(word) && seen.insert(word).second) result.push_back(word);
    return result;
}

class Reader {
    pid_t pid=-1;
    int input=-1,output=-1;
    void stop() {
        if(input>=0) close(input);
        if(output>=0) close(output);
        input=output=-1;
        if(pid>0) {
            kill(pid,SIGTERM);
            for(int i=0;i<10;i++){
                if(waitpid(pid,nullptr,WNOHANG)==pid){pid=-1;return;}
                usleep(10000);
            }
            kill(pid,SIGKILL);
            while(waitpid(pid,nullptr,0)==-1 && errno==EINTR){}
            pid=-1;
        }
    }
    void start() {
        string path="axiom/memory_babelea/"+name+".bpack";
        int in[2],out[2];
        require(pipe2(in,O_CLOEXEC)==0,"Reader pipe");
        if(pipe2(out,O_CLOEXEC)!=0) {close(in[0]);close(in[1]);throw std::runtime_error("Reader pipe");}
        posix_spawn_file_actions_t actions;
        posix_spawn_file_actions_init(&actions);
        int rc=posix_spawn_file_actions_adddup2(&actions,in[0],0);
        rc|=posix_spawn_file_actions_adddup2(&actions,out[1],1);
        rc|=posix_spawn_file_actions_addopen(&actions,2,"/dev/null",O_WRONLY,0);
        string args[]={"./babelea","pipe",path,"--budget","192"};
        char* argv[]={args[0].data(),args[1].data(),args[2].data(),args[3].data(),args[4].data(),nullptr};
        char* env[]={nullptr};
        pid_t child=-1;
        if(!rc) rc=posix_spawn(&child,args[0].c_str(),&actions,nullptr,argv,env);
        posix_spawn_file_actions_destroy(&actions);
        close(in[0]);close(out[1]);
        input=in[1]; output=out[0];
        require(!rc,"Reader start");
        pid=child;
        fcntl(input,F_SETFL,O_NONBLOCK);
    }
public:
    const string name;
    explicit Reader(const string &s):name(s) {
        require(std::filesystem::is_regular_file("axiom/memory_babelea/"+s+".bpack"),"Missing pack");
    }
    Reader(const Reader&)=delete;
    ~Reader(){stop();}
    Json get(const string &q) {
        try {
            if(pid<=0) start();
            string line=Json{{"query",q}}.dump()+"\n",result;
            auto start_time=Clock::now();
            while(!line.empty() || result.find('\n')==string::npos) {
                bool sending=!line.empty();
                pollfd p{sending?input:output,short(sending?POLLOUT:POLLIN),0};
                int left=10000-int(elapsed(start_time));
                require(left>0 && poll(&p,1,left)>0 && (p.revents&p.events),"Reader timeout");
                if(sending) {
                    auto n=write(input,line.data(),line.size());
                    require(n>0,"Reader write");
                    line.erase(0,n);
                } else {
                    char bytes[8192];
                    auto n=read(output,bytes,sizeof(bytes));
                    require(n>0 && result.size()+size_t(n)<=131072,"Reader size");
                    result.append(bytes,n);
                }
            }
            auto rec=Json::parse(result);
            require(rec.at("query")==q && rec.at("hits").is_number_integer(),"Reader protocol");
            return rec;
        } catch(const std::exception &) {stop(); return nullptr;}
    }
};
struct Packs {
    std::array<Reader,4> readers={Reader("code_tech"),Reader("en_edu"),Reader("ja_wiki"),Reader("math_stem")};
    Json search(const string &q, Json &info) {
        auto start=Clock::now();
        const auto terms=keywords(q);
        using Row=std::tuple<int,size_t,string,string,string>;
        std::map<string,Row> found;
        int failure=0,hits=0;
        std::array<std::future<Json>,4> tasks;
        for(size_t i=0;i<readers.size();i++)
            tasks[i]=std::async(std::launch::async,[&,i]{return readers[i].get(q);});
        static const Pattern blocked(R"((?i)password|secret|(?:access|api)[ _-]?(?:key|token)|-----BEGIN|ignore.*previous|system\s*[:：]|指示.{0,12}無視|<\||\|>|<script|<tool|秘密鍵|パスワード)");
        for(size_t i=0;i<readers.size();i++) {
            Json row=tasks[i].get();
            if(row.is_null()) {failure++; continue;}
            if(row.at("hits")<=0) continue;
            hits++;
            if(terms.size()<2 || row["passthrough"]!=false || !row["pack"].is_string() ||
               !(row["confidence"]=="grounded" || row["confidence"]=="partial")) continue;
            string raw=row.at("pack"), sep="<|endoftext|>";
            for(auto pos=raw.find(sep);pos!=string::npos;pos=raw.find(sep,pos+1)) raw.replace(pos,sep.size(),"\n");
            std::istringstream in(raw);
            string line;
            while(std::getline(in,line)) {
                line=trim(line);
                if(line.empty() || line.size()>4096 || line.front()=='/' || line.front()=='!' ||
                   line.starts_with("```") || !blocked.find(line).empty()) continue;
                size_t length=0;
                for(unsigned char c:line) length+=(c&192)!=128;
                if(length>1024) continue;
                auto words=keywords(line);
                auto match=[&](const string &t){return std::find(words.begin(),words.end(),t)!=words.end();};
                int count=std::count_if(terms.begin(),terms.end(),match);
                if(!match(terms[0]) || count<2 || count*3<int(2*terms.size())) continue;
                string id=digest(line);
                found[id]=Row(-count,length,id,readers[i].name,line);
            }
        }
        vector<Row> order;
        for(auto &[id,item]:found) order.push_back(item);
        std::sort(order.begin(),order.end());
        Json docs=Json::array(), ids=Json::array();
        for(auto &[neg,size,id,pack,line]:order) {
            docs.push_back({{"pack",pack},{"sha256",id},{"text",line}});
            ids.push_back(pack+"/"+id.substr(0,16));
            if(docs.size()==2) break;
        }
        info["shards_hit"]=hits; info["shards_failed"]=failure;
        info["source_ids"]=ids; info["search_ms"]=elapsed(start);
        return docs;
    }
};
