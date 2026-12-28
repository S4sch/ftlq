#pragma once
#include "ftlq/types.hpp"

#include <bit>
#include <cstring>
#if defined(__AVX512F__) || defined(__BMI2__)
#include <immintrin.h>
#endif
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef MAP_HUGE_SHIFT
#define MAP_HUGE_SHIFT 26
#endif
#ifndef MAP_HUGE_2MB
#define MAP_HUGE_2MB (21 << MAP_HUGE_SHIFT)
#endif
#ifndef MAP_HUGE_1GB
#define MAP_HUGE_1GB (30 << MAP_HUGE_SHIFT)
#endif

namespace qsim {

template <class R> struct Simd;

#if defined(__AVX512F__)
template <> struct Simd<double> {
    using V = __m512d;
    static constexpr int W = 8;
    static constexpr int LW = 3;
    static inline V zero() { return _mm512_setzero_pd(); }
    static inline V set1(double x) { return _mm512_set1_pd(x); }
    static inline V load(const double* p) { return _mm512_load_pd(p); }
    static inline void store(double* p, V v) { _mm512_store_pd(p, v); }
    static inline void stream(double* p, V v) { _mm512_stream_pd(p, v); }
    static inline V add(V a, V b) { return _mm512_add_pd(a, b); }
    static inline V sub(V a, V b) { return _mm512_sub_pd(a, b); }
    static inline V mul(V a, V b) { return _mm512_mul_pd(a, b); }
    static inline V fmadd(V a, V b, V c) { return _mm512_fmadd_pd(a, b, c); }
    static inline V fmsub(V a, V b, V c) { return _mm512_fmsub_pd(a, b, c); }
    static inline V fnmadd(V a, V b, V c) { return _mm512_fnmadd_pd(a, b, c); }
    template <int X> static inline V xshuf(V v) {
        if constexpr (X == 0) return v;
        else if constexpr (X == 1) return _mm512_permute_pd(v, 0x55);
        else if constexpr (X == 2) return _mm512_permutex_pd(v, 0x4E);
        else if constexpr (X == 3) return _mm512_permutex_pd(v, 0x1B);
        else if constexpr (X == 4) return _mm512_shuffle_f64x2(v, v, 0x4E);
        else {
            const __m512i idx = _mm512_set_epi64(7^X, 6^X, 5^X, 4^X, 3^X, 2^X, 1^X, 0^X);
            return _mm512_permutexvar_pd(idx, v);
        }
    }
};

template <> struct Simd<float> {
    using V = __m512;
    static constexpr int W = 16;
    static constexpr int LW = 4;
    static inline V zero() { return _mm512_setzero_ps(); }
    static inline V set1(float x) { return _mm512_set1_ps(x); }
    static inline V load(const float* p) { return _mm512_load_ps(p); }
    static inline void store(float* p, V v) { _mm512_store_ps(p, v); }
    static inline void stream(float* p, V v) { _mm512_stream_ps(p, v); }
    static inline V add(V a, V b) { return _mm512_add_ps(a, b); }
    static inline V sub(V a, V b) { return _mm512_sub_ps(a, b); }
    static inline V mul(V a, V b) { return _mm512_mul_ps(a, b); }
    static inline V fmadd(V a, V b, V c) { return _mm512_fmadd_ps(a, b, c); }
    static inline V fmsub(V a, V b, V c) { return _mm512_fmsub_ps(a, b, c); }
    static inline V fnmadd(V a, V b, V c) { return _mm512_fnmadd_ps(a, b, c); }
    template <int X> static inline V xshuf(V v) {
        if constexpr (X == 0) return v;
        else if constexpr (X == 1) return _mm512_permute_ps(v, 0xB1);
        else if constexpr (X == 2) return _mm512_permute_ps(v, 0x4E);
        else if constexpr (X == 3) return _mm512_permute_ps(v, 0x1B);
        else {
            const __m512i idx = _mm512_set_epi32(
                15^X, 14^X, 13^X, 12^X, 11^X, 10^X, 9^X, 8^X,
                7^X, 6^X, 5^X, 4^X, 3^X, 2^X, 1^X, 0^X);
            return _mm512_permutexvar_ps(idx, v);
        }
    }
};
#endif

static inline u64 deposit(u64 x, u64 mask) {
#if defined(__BMI2__)
    return _pdep_u64(x, mask);
#else
    u64 r = 0;
    for (u64 m = mask; m && x; m &= m - 1, x >>= 1) if (x & 1) r |= m & (~m + 1);
    return r;
#endif
}

template <class R>
inline void aosoa_gather_run(const R* __restrict g, u64 amp_off, size_t RL, R* __restrict re, R* __restrict im) {
    using S = Simd<R>;
    constexpr int W = S::W;
    const R* src = g + (amp_off << 1);
    for (size_t e = 0; e < RL; e += W) {
        S::store(re + e, S::load(src + 2 * e));
        S::store(im + e, S::load(src + 2 * e + W));
    }
}

template <class R, bool STREAM>
inline void aosoa_scatter_run(R* __restrict g, u64 amp_off, size_t RL, const R* __restrict re, const R* __restrict im) {
    using S = Simd<R>;
    constexpr int W = S::W;
    R* dst = g + (amp_off << 1);
    for (size_t e = 0; e < RL; e += W) {
        auto vr = S::load(re + e);
        auto vi = S::load(im + e);
        if constexpr (STREAM) {
            S::stream(dst + 2 * e, vr);
            S::stream(dst + 2 * e + W, vi);
        } else {
            S::store(dst + 2 * e, vr);
            S::store(dst + 2 * e + W, vi);
        }
    }
}

inline void* alloc_state_numa(size_t bytes, int numa_node, size_t& out_page_bytes, bool& used_hugetlb, size_t& mapped_bytes) {
    used_hugetlb = false;
    mapped_bytes = bytes;
    out_page_bytes = 2 * 1024 * 1024;
    void* p = MAP_FAILED;
    if (numa_node < 0) {
        if (bytes >= (size_t(1) << 30)) {
            size_t sz1g = ((bytes + (size_t(1) << 30) - 1) >> 30) << 30;
            p = mmap(nullptr, sz1g, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_1GB, -1, 0);
            if (p != MAP_FAILED) { out_page_bytes = size_t(1) << 30; used_hugetlb = true; mapped_bytes = sz1g; return p; }
        }
        if (bytes >= (2u << 20)) {
            size_t sz2m = ((bytes + (2u << 20) - 1) >> 21) << 21;
            p = mmap(nullptr, sz2m, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_2MB, -1, 0);
            if (p != MAP_FAILED) { out_page_bytes = 2u << 20; used_hugetlb = true; mapped_bytes = sz2m; return p; }
        }
    }
    p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) die("mmap of state failed");
    if (numa_node >= 0 && numa_node < 64) {
#if defined(SYS_mbind)
        unsigned long nodemask = 1UL << numa_node;
        // MPOL_BIND = 2
        (void)syscall(SYS_mbind, p, bytes, 2, &nodemask, 64, 0);
#endif
    }
    madvise(p, bytes, MADV_HUGEPAGE);
    return p;
}

inline void* alloc_state(size_t bytes, size_t& out_page_bytes, bool& used_hugetlb, size_t& mapped_bytes) {
    return alloc_state_numa(bytes, -1, out_page_bytes, used_hugetlb, mapped_bytes);
}

} // namespace qsim
