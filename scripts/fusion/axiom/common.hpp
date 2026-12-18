#pragma once
#include <nlohmann/json.hpp>
#include <array>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

using Json = nlohmann::json;
using std::string, std::vector, std::to_string;
using Tokens = vector<int64_t>;
using Clock = std::chrono::steady_clock;
inline int64_t elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now()-start).count();
}
inline void require(bool ok, const string &why) {
    if (!ok) throw std::runtime_error(why);
}
inline Json read_json(const string &path) {
    std::ifstream input(path);
    require(input.good(), "Missing model metadata");
    return Json::parse(input);
}

struct Mapping {
    size_t len;
    const uint8_t* bytes;
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    explicit Mapping(const string &path, size_t expected=0) {
        int fd = open(path.c_str(), O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
        require(fd >= 0, "Missing model component");
        struct stat st{};
        if (fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_size < 16 ||
            (expected && size_t(st.st_size) != expected)) {
            close(fd);
            throw std::runtime_error("Invalid model component");
        }
        len = size_t(st.st_size);
        void *p = mmap(nullptr,len,PROT_READ,MAP_PRIVATE,fd,0);
        close(fd);
        require(p != MAP_FAILED,"Mapping failed");
        bytes = static_cast<const uint8_t*>(p);
    }
    ~Mapping() { munmap(const_cast<uint8_t*>(bytes),len); }
    uint32_t operator[](size_t index) const {
        require(index < len/4, "Invalid memory address");
        uint32_t x;
        std::memcpy(&x,bytes+4*index,4);
        return x;
    }
};
