#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

struct Config { int n, m, size, match, mismatch, gap; uint32_t seed; };

inline Config config(int argc, char** argv, int tile) {
    if (argc < 3 || argc > 5) throw std::runtime_error("Usage: PROGRAM N M [ID=6] [tile_or_block]");
    int n = std::stoi(argv[1]), m = std::stoi(argv[2]);
    int id = argc >= 4 ? std::stoi(argv[3]) : 6;
    int size = argc == 5 ? std::stoi(argv[4]) : tile;
    if (n <= 0 || m <= 0 || id < 0 || size <= 0) throw std::runtime_error("Invalid dimensions, ID or tile size");
    const int mismatch[] = {-3,-3,-2,-4,-4,-3,-3,-4};
    const int gap[] = {-4,-5,-4,-5,-3,-6,-5,-6};
    return {n,m,size,2+id%2,mismatch[id%8],gap[id%8],1000u*uint32_t(id)+17u};
}

HD inline uint32_t fmix32(uint32_t x) {
    x ^= x >> 16; x *= 0x85EBCA6Bu;
    x ^= x >> 13; x *= 0xC2B2AE35u;
    x ^= x >> 16; return x;
}
HD inline char seq_char(uint32_t sid, uint32_t k) {
    return "ACGT"[fmix32(sid ^ (k * 0x9E3779B9u)) >> 30];
}
inline std::vector<char> sequence(uint32_t sid, int length, int offset=0) {
    std::vector<char> out(size_t(length)+1);
    for (int k=1; k<=length; ++k) out[k]=seq_char(sid, offset+k);
    return out;
}
HD inline int maximum(int a, int b) { return a>b ? a:b; }

HD inline int cell(int diagonal, int up, int left, char a, char b, Config c) {
    return maximum(0, maximum(diagonal+(a==b ? c.match:c.mismatch),
                              maximum(up+c.gap,left+c.gap)));
}
struct Result {
    int best;
    uint64_t pos;
    uint32_t sum;
    HD void merge(Result other) {
        sum += other.sum;
        if (other.best > best || (other.best == best && other.pos && (!pos || other.pos < pos))) {
            best=other.best; pos=other.pos;
        }
    }
    HD void add(int value, uint64_t index) {
        // Each worker visits positions in increasing order within its own column or tile,
        // but the explicit tie-break also works for any visitation order.
        sum += uint32_t(value);
        if (!pos || value>best || (value==best && index<pos)) {
            best=value; pos=index;
        }
    }
};
inline void print(Result r, Config c, double seconds) {
    std::printf("best=%d i=%llu j=%llu checksum=%u time=%.9f\n",r.best,
      (unsigned long long)((r.pos-1)/c.m+1),(unsigned long long)((r.pos-1)%c.m+1),r.sum,seconds);
}
inline int ceil_div(int n, int size) { return 1+(n-1)/size; }
