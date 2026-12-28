#include "ftlq/exact_ring.hpp"
#include "ftlq/pool.hpp"
#include "ftlq/simd.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace qsim {

using u128 = __uint128_t;

static inline RingAmp r_add(const RingAmp& a, const RingAmp& b) {
    return {a.c0 + b.c0, a.c1 + b.c1, a.c2 + b.c2, a.c3 + b.c3};
}
static inline RingAmp r_sub(const RingAmp& a, const RingAmp& b) {
    return {a.c0 - b.c0, a.c1 - b.c1, a.c2 - b.c2, a.c3 - b.c3};
}
static inline RingAmp r_neg(const RingAmp& a) {
    return {-a.c0, -a.c1, -a.c2, -a.c3};
}
static inline RingAmp r_mul_w(const RingAmp& a) {
    return {-a.c3, a.c0, a.c1, a.c2}; // * exp(i*pi/4)
}
static inline RingAmp r_mul_winv(const RingAmp& a) {
    return {a.c1, a.c2, a.c3, -a.c0}; // * exp(-i*pi/4)
}
static inline RingAmp r_mul_i(const RingAmp& a) {
    return {-a.c2, -a.c3, a.c0, a.c1}; // * i = w^2
}
static inline RingAmp r_mul_mi(const RingAmp& a) {
    return {a.c2, a.c3, -a.c0, -a.c1}; // * -i = -w^2
}
static inline RingAmp r_mul_sqrt2(const RingAmp& a) {
    return {a.c1 - a.c3, a.c0 + a.c2, a.c1 + a.c3, a.c2 - a.c0}; // * (w - w^3)
}

static inline int ctz128(u128 x) {
    if (x == 0) return 128;
    uint64_t lo = static_cast<uint64_t>(x);
    if (lo != 0) return __builtin_ctzll(lo);
    uint64_t hi = static_cast<uint64_t>(x >> 64);
    return 64 + __builtin_ctzll(hi);
}

static std::string i128_to_str(i128 v) {
    if (v == 0) return "0";
    bool neg = v < 0;
    u128 u = neg ? (u128(0) - u128(v)) : u128(v);
    std::string s;
    while (u > 0) {
        s.push_back(char('0' + int(u % 10)));
        u /= 10;
    }
    if (neg) s.push_back('-');
    std::reverse(s.begin(), s.end());
    return s;
}

static inline cd ring_to_cd(const RingAmp& a, int k) {
    const double inv = std::ldexp(1.0, -k);
    constexpr double INV_SQRT2 = 0.70710678118654752440084436210485;
    double re = (double(a.c0) + double(a.c1 - a.c3) * INV_SQRT2) * inv;
    double im = (double(a.c2) + double(a.c1 + a.c3) * INV_SQRT2) * inv;
    return cd(re, im);
}

static bool is_exact_gate_name(const std::string& nm) {
    return nm == "x" || nm == "y" || nm == "z" || nm == "h" ||
           nm == "s" || nm == "sdg" || nm == "t" || nm == "tdg" || nm == "sx" ||
           nm == "cx" || nm == "cy" || nm == "cz" || nm == "swap" || nm == "ccx";
}

bool is_exact_clifford_t(const Circuit& c) {
    for (const Gate& g : c.gates) {
        if (g.nq == 0) continue;
        if (!is_exact_gate_name(g.name)) return false;
    }
    return true;
}

// ---------------------------------------------------------------- AVX-512 64-Thread Dense Exact SoA Engine
// Stores 2^n exact amplitudes as 4 cache-aligned int64_t arrays (c0, c1, c2, c3) + shared k_shift.
// Processes 8 exact 256-bit algebraic amplitudes per AVX-512 cycle with ZERO floats!

static inline void avx_ring_h_vec(int64_t* __restrict c0, int64_t* __restrict c1,
                                  int64_t* __restrict c2, int64_t* __restrict c3,
                                  size_t a, size_t b, size_t B, uint64_t& or_out, int64_t& mx_out) {
#if defined(__AVX512F__)
    __m512i vor = _mm512_setzero_si512();
    __m512i vmx = _mm512_setzero_si512();
    const __m512i vzero = _mm512_setzero_si512();
    auto vabs64 = [&](__m512i v) {
        __m512i neg = _mm512_sub_epi64(vzero, v);
        __mmask8 m = _mm512_cmpgt_epi64_mask(vzero, v);
        return _mm512_mask_mov_epi64(v, m, neg);
    };
    for (size_t blk = a; blk < b; blk += 2 * B) {
        for (size_t i = blk; i < blk + B; i += 8) {
            const size_t j = i + B;
            __m512i u0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(c0 + i));
            __m512i u1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(c1 + i));
            __m512i u2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(c2 + i));
            __m512i u3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(c3 + i));
            __m512i v0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(c0 + j));
            __m512i v1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(c1 + j));
            __m512i v2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(c2 + j));
            __m512i v3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(c3 + j));
            // s = u + v, d = u - v
            __m512i s0 = _mm512_add_epi64(u0, v0), s1 = _mm512_add_epi64(u1, v1);
            __m512i s2 = _mm512_add_epi64(u2, v2), s3 = _mm512_add_epi64(u3, v3);
            __m512i d0 = _mm512_sub_epi64(u0, v0), d1 = _mm512_sub_epi64(u1, v1);
            __m512i d2 = _mm512_sub_epi64(u2, v2), d3 = _mm512_sub_epi64(u3, v3);
            // * sqrt(2) = (c1-c3, c0+c2, c1+c3, c2-c0)
            __m512i nu0 = _mm512_sub_epi64(s1, s3), nu1 = _mm512_add_epi64(s0, s2);
            __m512i nu2 = _mm512_add_epi64(s1, s3), nu3 = _mm512_sub_epi64(s2, s0);
            __m512i nv0 = _mm512_sub_epi64(d1, d3), nv1 = _mm512_add_epi64(d0, d2);
            __m512i nv2 = _mm512_add_epi64(d1, d3), nv3 = _mm512_sub_epi64(d2, d0);
            _mm512_store_si512(reinterpret_cast<__m512i*>(c0 + i), nu0);
            _mm512_store_si512(reinterpret_cast<__m512i*>(c1 + i), nu1);
            _mm512_store_si512(reinterpret_cast<__m512i*>(c2 + i), nu2);
            _mm512_store_si512(reinterpret_cast<__m512i*>(c3 + i), nu3);
            _mm512_store_si512(reinterpret_cast<__m512i*>(c0 + j), nv0);
            _mm512_store_si512(reinterpret_cast<__m512i*>(c1 + j), nv1);
            _mm512_store_si512(reinterpret_cast<__m512i*>(c2 + j), nv2);
            _mm512_store_si512(reinterpret_cast<__m512i*>(c3 + j), nv3);
            vor = _mm512_or_si512(vor, _mm512_or_si512(_mm512_or_si512(nu0, nu1), _mm512_or_si512(nu2, nu3)));
            vor = _mm512_or_si512(vor, _mm512_or_si512(_mm512_or_si512(nv0, nv1), _mm512_or_si512(nv2, nv3)));
            vmx = _mm512_or_si512(vmx, _mm512_or_si512(_mm512_or_si512(vabs64(nu0), vabs64(nu1)), _mm512_or_si512(vabs64(nu2), vabs64(nu3))));
            vmx = _mm512_or_si512(vmx, _mm512_or_si512(_mm512_or_si512(vabs64(nv0), vabs64(nv1)), _mm512_or_si512(vabs64(nv2), vabs64(nv3))));
        }
    }
    alignas(64) uint64_t bo[8], bm[8];
    _mm512_store_si512(reinterpret_cast<__m512i*>(bo), vor);
    _mm512_store_si512(reinterpret_cast<__m512i*>(bm), vmx);
    uint64_t oo = 0, om = 0;
    for (int l = 0; l < 8; ++l) { oo |= bo[l]; om |= bm[l]; }
    or_out |= oo;
    mx_out |= static_cast<int64_t>(om);
#else
    for (size_t blk = a; blk < b; blk += 2 * B) {
        for (size_t i = blk; i < blk + B; ++i) {
            const size_t j = i + B;
            int64_t s0 = c0[i]+c0[j], s1 = c1[i]+c1[j], s2 = c2[i]+c2[j], s3 = c3[i]+c3[j];
            int64_t d0 = c0[i]-c0[j], d1 = c1[i]-c1[j], d2 = c2[i]-c2[j], d3 = c3[i]-c3[j];
            c0[i] = s1-s3; c1[i] = s0+s2; c2[i] = s1+s3; c3[i] = s2-s0;
            c0[j] = d1-d3; c1[j] = d0+d2; c2[j] = d1+d3; c3[j] = d2-d0;
            or_out |= uint64_t(c0[i])|uint64_t(c1[i])|uint64_t(c2[i])|uint64_t(c3[i])|
                      uint64_t(c0[j])|uint64_t(c1[j])|uint64_t(c2[j])|uint64_t(c3[j]);
        }
    }
#endif
}

int simulate_exact_ring(const Circuit& c, const Options& opt) {
    const double t0 = now_s();
    if (c.n < 1 || c.n > 62) die("exact algebraic backend supports 1..62 qubits");
    if (!is_exact_clifford_t(c)) {
        die("exact algebraic Z[1/sqrt(2), i] backend supports Clifford+T+CCX gates (x,y,z,h,s,sdg,t,tdg,sx,cx,cy,cz,swap,ccx)");
    }

    const int n = c.n;
    const u64 N_dense = (n <= 26) ? (u64(1) << n) : 0;
    const bool allow_dense = (n >= 10 && n <= 26);

    // Sparse state (active until nnz >= N/8 on n <= 26, or forever on n > 26 / >54-bit coefficients)
    std::vector<std::pair<u64, RingAmp>> state;
    state.reserve(1024);
    state.push_back({0ULL, RingAmp{1, 0, 0, 0}});
    int k_shift = 0;
    size_t peak_nnz = 1;
    u64 gates_applied = 0;

    // Dense AVX-512 SoA buffers (allocated lazily on promotion)
    bool in_dense = false;
    bool used_dense = false;
    int64_t *dc0 = nullptr, *dc1 = nullptr, *dc2 = nullptr, *dc3 = nullptr;
    std::vector<int> cpus;
    int T = 1;
    Pool* pool = nullptr;

    auto free_dense = [&]() {
        if (dc0) { std::free(dc0); std::free(dc1); std::free(dc2); std::free(dc3); dc0 = dc1 = dc2 = dc3 = nullptr; }
        if (pool) { delete pool; pool = nullptr; }
    };

    auto normalize_k_sparse = [&]() {
        if (k_shift <= 0 || state.empty()) return;
        u128 bits = 0;
        for (const auto& kv : state) {
            bits |= u128(kv.second.c0) | u128(kv.second.c1) | u128(kv.second.c2) | u128(kv.second.c3);
            if (bits & 1) return;
        }
        int sh = std::min(k_shift, ctz128(bits));
        if (sh > 0) {
            for (auto& kv : state) {
                kv.second.c0 >>= sh; kv.second.c1 >>= sh; kv.second.c2 >>= sh; kv.second.c3 >>= sh;
            }
            k_shift -= sh;
        }
    };

    auto fits_i64 = [&]() -> bool {
        constexpr i128 LIM = i128(1) << 52;
        for (const auto& kv : state) {
            auto bad = [&](i128 v) { return v >= LIM || v <= -LIM; };
            if (bad(kv.second.c0) || bad(kv.second.c1) || bad(kv.second.c2) || bad(kv.second.c3)) return false;
        }
        return true;
    };

    auto promote_to_dense = [&]() {
        if (in_dense || !allow_dense || !fits_i64()) return;
        const size_t bytes = (size_t(N_dense) * sizeof(int64_t) + 63) / 64 * 64;
        dc0 = static_cast<int64_t*>(std::aligned_alloc(64, bytes));
        dc1 = static_cast<int64_t*>(std::aligned_alloc(64, bytes));
        dc2 = static_cast<int64_t*>(std::aligned_alloc(64, bytes));
        dc3 = static_cast<int64_t*>(std::aligned_alloc(64, bytes));
        cpus = affinity_cpus();
        T = opt.threads > 0 ? opt.threads : int(cpus.size());
        if (T < 1) T = 1;
        if (N_dense <= 65536) T = std::min(T, 8);
        else if (N_dense <= 262144) T = std::min(T, 16);
        else if (N_dense <= 1048576) T = std::min(T, 32);
        pool = new Pool(T, cpus, opt.pin);
        pool->run([&](int t) {
            const size_t i0 = size_t(N_dense) * size_t(t) / size_t(T);
            const size_t i1 = size_t(N_dense) * size_t(t + 1) / size_t(T);
            std::memset(dc0 + i0, 0, (i1 - i0) * sizeof(int64_t));
            std::memset(dc1 + i0, 0, (i1 - i0) * sizeof(int64_t));
            std::memset(dc2 + i0, 0, (i1 - i0) * sizeof(int64_t));
            std::memset(dc3 + i0, 0, (i1 - i0) * sizeof(int64_t));
        });
        for (const auto& kv : state) {
            const size_t idx = size_t(kv.first);
            dc0[idx] = static_cast<int64_t>(kv.second.c0);
            dc1[idx] = static_cast<int64_t>(kv.second.c1);
            dc2[idx] = static_cast<int64_t>(kv.second.c2);
            dc3[idx] = static_cast<int64_t>(kv.second.c3);
        }
        state.clear();
        state.shrink_to_fit();
        in_dense = true;
        used_dense = true;
        peak_nnz = std::max(peak_nnz, size_t(N_dense));
    };

    auto demote_to_sparse = [&]() {
        if (!in_dense) return;
        state.clear();
        state.reserve(size_t(N_dense));
        for (size_t i = 0; i < size_t(N_dense); ++i) {
            if ((dc0[i] | dc1[i] | dc2[i] | dc3[i]) != 0)
                state.push_back({u64(i), RingAmp{dc0[i], dc1[i], dc2[i], dc3[i]}});
        }
        free_dense();
        in_dense = false;
    };

    auto normalize_k_dense = [&](uint64_t or_bits, int64_t mag_bits) {
        if (k_shift > 0 && or_bits != 0 && (or_bits & 1ULL) == 0) {
            int sh = std::min(k_shift, __builtin_ctzll(or_bits));
            if (sh > 0) {
                pool->run([&](int t) {
                    const size_t i0 = (size_t(N_dense) * size_t(t) / size_t(T)) & ~size_t(7);
                    const size_t i1 = (t + 1 == T) ? size_t(N_dense) : ((size_t(N_dense) * size_t(t + 1) / size_t(T)) & ~size_t(7));
#if defined(__AVX512F__)
                    for (size_t i = i0; i < i1; i += 8) {
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dc0 + i), _mm512_srai_epi64(_mm512_load_si512(reinterpret_cast<const __m512i*>(dc0 + i)), sh));
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dc1 + i), _mm512_srai_epi64(_mm512_load_si512(reinterpret_cast<const __m512i*>(dc1 + i)), sh));
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dc2 + i), _mm512_srai_epi64(_mm512_load_si512(reinterpret_cast<const __m512i*>(dc2 + i)), sh));
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dc3 + i), _mm512_srai_epi64(_mm512_load_si512(reinterpret_cast<const __m512i*>(dc3 + i)), sh));
                    }
#else
                    for (size_t i = i0; i < i1; ++i) { dc0[i] >>= sh; dc1[i] >>= sh; dc2[i] >>= sh; dc3[i] >>= sh; }
#endif
                });
                k_shift -= sh;
                mag_bits >>= sh;
            }
        }
        // Overflow guard: if coefficients exceed 2^54, cleanly demote to 128-bit exact sparse!
        if (mag_bits >= (int64_t(1) << 54)) demote_to_sparse();
    };

    auto apply_pair_1q_sparse = [&](int q, bool is_sx) {
        const u64 bit = u64(1) << q;
        const u64 mask = ~bit;
        std::sort(state.begin(), state.end(), [mask](const auto& a, const auto& b) {
            u64 ka = a.first & mask, kb = b.first & mask;
            return (ka != kb) ? (ka < kb) : (a.first < b.first);
        });
        std::vector<std::pair<u64, RingAmp>> next;
        next.reserve(state.size() * 2);
        size_t i = 0, sz = state.size();
        while (i < sz) {
            u64 base = state[i].first & mask;
            RingAmp u{}, v{};
            if ((state[i].first & bit) == 0) {
                u = state[i].second; ++i;
                if (i < sz && (state[i].first & mask) == base) { v = state[i].second; ++i; }
            } else { v = state[i].second; ++i; }
            RingAmp nu, nv;
            if (!is_sx) {
                nu = r_mul_sqrt2(r_add(u, v));
                nv = r_mul_sqrt2(r_sub(u, v));
            } else {
                RingAmp ui = r_mul_i(u), vi = r_mul_i(v);
                nu = r_add(r_add(u, ui), r_sub(v, vi));
                nv = r_add(r_sub(u, ui), r_add(v, vi));
            }
            if (!nu.is_zero()) next.push_back({base, nu});
            if (!nv.is_zero()) next.push_back({base | bit, nv});
        }
        state.swap(next);
        k_shift += 1;
        normalize_k_sparse();
        if (state.size() > peak_nnz) peak_nnz = state.size();
        const size_t promote_at = (n <= 20) ? 2048 : (n <= 24) ? 8192 : (size_t(N_dense) >> 4);
        if (allow_dense && state.size() >= promote_at) promote_to_dense();
    };

    for (const Gate& g : c.gates) {
        if (g.nq == 0) continue;
        ++gates_applied;
        const std::string& nm = g.name;

        if (!in_dense) {
            if (nm == "x") {
                const u64 bit = u64(1) << g.q[0];
                for (auto& kv : state) kv.first ^= bit;
            } else if (nm == "y") {
                const u64 bit = u64(1) << g.q[0];
                for (auto& kv : state) {
                    bool was1 = (kv.first & bit) != 0;
                    kv.first ^= bit;
                    kv.second = was1 ? r_mul_mi(kv.second) : r_mul_i(kv.second);
                }
            } else if (nm == "z") {
                const u64 bit = u64(1) << g.q[0];
                for (auto& kv : state) if (kv.first & bit) kv.second = r_neg(kv.second);
            } else if (nm == "s") {
                const u64 bit = u64(1) << g.q[0];
                for (auto& kv : state) if (kv.first & bit) kv.second = r_mul_i(kv.second);
            } else if (nm == "sdg") {
                const u64 bit = u64(1) << g.q[0];
                for (auto& kv : state) if (kv.first & bit) kv.second = r_mul_mi(kv.second);
            } else if (nm == "t") {
                const u64 bit = u64(1) << g.q[0];
                for (auto& kv : state) if (kv.first & bit) kv.second = r_mul_w(kv.second);
            } else if (nm == "tdg") {
                const u64 bit = u64(1) << g.q[0];
                for (auto& kv : state) if (kv.first & bit) kv.second = r_mul_winv(kv.second);
            } else if (nm == "h") {
                apply_pair_1q_sparse(g.q[0], false);
            } else if (nm == "sx") {
                apply_pair_1q_sparse(g.q[0], true);
            } else if (nm == "cx") {
                const u64 bc = u64(1) << g.q[0], bt = u64(1) << g.q[1];
                for (auto& kv : state) if (kv.first & bc) kv.first ^= bt;
            } else if (nm == "cy") {
                const u64 bc = u64(1) << g.q[0], bt = u64(1) << g.q[1];
                for (auto& kv : state) if (kv.first & bc) {
                    bool was1 = (kv.first & bt) != 0;
                    kv.first ^= bt;
                    kv.second = was1 ? r_mul_mi(kv.second) : r_mul_i(kv.second);
                }
            } else if (nm == "cz") {
                const u64 m = (u64(1) << g.q[0]) | (u64(1) << g.q[1]);
                for (auto& kv : state) if ((kv.first & m) == m) kv.second = r_neg(kv.second);
            } else if (nm == "swap") {
                const u64 ba = u64(1) << g.q[0], bb = u64(1) << g.q[1];
                for (auto& kv : state) {
                    bool a = (kv.first & ba) != 0, b = (kv.first & bb) != 0;
                    if (a != b) kv.first ^= (ba | bb);
                }
            } else if (nm == "ccx") {
                const u64 mc = (u64(1) << g.q[0]) | (u64(1) << g.q[1]);
                const u64 bt = u64(1) << g.q[2];
                for (auto& kv : state) if ((kv.first & mc) == mc) kv.first ^= bt;
            }
            continue;
        }

        // ---- AVX-512 64-Thread Dense Exact SoA Execution ----
        const size_t N = size_t(N_dense);
        if (nm == "h") {
            const int q = g.q[0];
            const size_t B = size_t(1) << q;
            std::vector<uint64_t> tor(static_cast<size_t>(T), 0);
            std::vector<int64_t> tmx(static_cast<size_t>(T), 0);
            if (q >= 3) {
                const size_t nblk = N / (2 * B);
                pool->run([&](int t) {
                    if (nblk >= size_t(T)) {
                        const size_t b0 = (nblk * size_t(t) / size_t(T)) * (2 * B);
                        const size_t b1 = (nblk * size_t(t + 1) / size_t(T)) * (2 * B);
                        avx_ring_h_vec(dc0, dc1, dc2, dc3, b0, b1, B, tor[static_cast<size_t>(t)], tmx[static_cast<size_t>(t)]);
                    } else {
                        // Partition inside each block across threads (for top qubits!)
                        const size_t nvecs = B / 8;
                        const size_t v0 = nvecs * size_t(t) / size_t(T);
                        const size_t v1 = nvecs * size_t(t + 1) / size_t(T);
                        uint64_t oo = 0; int64_t om = 0;
                        for (size_t blk = 0; blk < N; blk += 2 * B) {
                            for (size_t i = blk + v0 * 8; i < blk + v1 * 8; i += 8) {
                                const size_t j = i + B;
                                __m512i u0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(dc0+i)), u1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(dc1+i));
                                __m512i u2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(dc2+i)), u3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(dc3+i));
                                __m512i v0v = _mm512_load_si512(reinterpret_cast<const __m512i*>(dc0+j)), v1v = _mm512_load_si512(reinterpret_cast<const __m512i*>(dc1+j));
                                __m512i v2v = _mm512_load_si512(reinterpret_cast<const __m512i*>(dc2+j)), v3v = _mm512_load_si512(reinterpret_cast<const __m512i*>(dc3+j));
                                __m512i s0 = _mm512_add_epi64(u0,v0v), s1 = _mm512_add_epi64(u1,v1v), s2 = _mm512_add_epi64(u2,v2v), s3 = _mm512_add_epi64(u3,v3v);
                                __m512i d0 = _mm512_sub_epi64(u0,v0v), d1 = _mm512_sub_epi64(u1,v1v), d2 = _mm512_sub_epi64(u2,v2v), d3 = _mm512_sub_epi64(u3,v3v);
                                __m512i nu0 = _mm512_sub_epi64(s1,s3), nu1 = _mm512_add_epi64(s0,s2), nu2 = _mm512_add_epi64(s1,s3), nu3 = _mm512_sub_epi64(s2,s0);
                                __m512i nv0 = _mm512_sub_epi64(d1,d3), nv1 = _mm512_add_epi64(d0,d2), nv2 = _mm512_add_epi64(d1,d3), nv3 = _mm512_sub_epi64(d2,d0);
                                _mm512_store_si512(reinterpret_cast<__m512i*>(dc0+i), nu0); _mm512_store_si512(reinterpret_cast<__m512i*>(dc1+i), nu1);
                                _mm512_store_si512(reinterpret_cast<__m512i*>(dc2+i), nu2); _mm512_store_si512(reinterpret_cast<__m512i*>(dc3+i), nu3);
                                _mm512_store_si512(reinterpret_cast<__m512i*>(dc0+j), nv0); _mm512_store_si512(reinterpret_cast<__m512i*>(dc1+j), nv1);
                                _mm512_store_si512(reinterpret_cast<__m512i*>(dc2+j), nv2); _mm512_store_si512(reinterpret_cast<__m512i*>(dc3+j), nv3);
                                for (size_t l = 0; l < 8; ++l) {
                                    int64_t a0=dc0[i+l], a1=dc1[i+l], a2=dc2[i+l], a3=dc3[i+l];
                                    int64_t b0v=dc0[j+l], b1v=dc1[j+l], b2v=dc2[j+l], b3v=dc3[j+l];
                                    oo |= uint64_t(a0)|uint64_t(a1)|uint64_t(a2)|uint64_t(a3)|uint64_t(b0v)|uint64_t(b1v)|uint64_t(b2v)|uint64_t(b3v);
                                    om |= std::llabs(a0)|std::llabs(a1)|std::llabs(a2)|std::llabs(a3)|std::llabs(b0v)|std::llabs(b1v)|std::llabs(b2v)|std::llabs(b3v);
                                }
                            }
                        }
                        tor[static_cast<size_t>(t)] = oo; tmx[static_cast<size_t>(t)] = om;
                    }
                });
            } else {
                const size_t step = 2 * B;
                const size_t nblk = N / step;
                pool->run([&](int t) {
                    const size_t b0 = (nblk * size_t(t) / size_t(T)) * step;
                    const size_t b1 = (nblk * size_t(t + 1) / size_t(T)) * step;
                    uint64_t oo = 0; int64_t om = 0;
                    for (size_t blk = b0; blk < b1; blk += step) {
                        for (size_t i = blk; i < blk + B; ++i) {
                            const size_t j = i + B;
                            int64_t s0=dc0[i]+dc0[j], s1=dc1[i]+dc1[j], s2=dc2[i]+dc2[j], s3=dc3[i]+dc3[j];
                            int64_t d0=dc0[i]-dc0[j], d1=dc1[i]-dc1[j], d2=dc2[i]-dc2[j], d3=dc3[i]-dc3[j];
                            dc0[i]=s1-s3; dc1[i]=s0+s2; dc2[i]=s1+s3; dc3[i]=s2-s0;
                            dc0[j]=d1-d3; dc1[j]=d0+d2; dc2[j]=d1+d3; dc3[j]=d2-d0;
                            oo |= uint64_t(dc0[i])|uint64_t(dc1[i])|uint64_t(dc2[i])|uint64_t(dc3[i])|uint64_t(dc0[j])|uint64_t(dc1[j])|uint64_t(dc2[j])|uint64_t(dc3[j]);
                            om |= std::llabs(dc0[i])|std::llabs(dc1[i])|std::llabs(dc2[i])|std::llabs(dc3[i])|std::llabs(dc0[j])|std::llabs(dc1[j])|std::llabs(dc2[j])|std::llabs(dc3[j]);
                        }
                    }
                    tor[static_cast<size_t>(t)] = oo; tmx[static_cast<size_t>(t)] = om;
                });
            }
            k_shift += 1;
            uint64_t oo = 0; int64_t om = 0;
            for (int t = 0; t < T; ++t) { oo |= tor[static_cast<size_t>(t)]; om |= tmx[static_cast<size_t>(t)]; }
            normalize_k_dense(oo, om);
        } else if (nm == "t" || nm == "tdg" || nm == "s" || nm == "sdg" || nm == "z") {
            const int q = g.q[0];
            const size_t B = size_t(1) << q;
            const int code = (nm == "t") ? 1 : (nm == "tdg") ? 2 : (nm == "s") ? 3 : (nm == "sdg") ? 4 : 5;
            pool->run([&](int t) {
                const size_t i0 = (N * size_t(t) / size_t(T)) & ~size_t(7);
                const size_t i1 = (t + 1 == T) ? N : ((N * size_t(t + 1) / size_t(T)) & ~size_t(7));
                if (q >= 3) {
                    const __m512i vz = _mm512_setzero_si512();
                    for (size_t i = i0; i < i1; i += 8) {
                        if (!(i & B)) continue;
                        __m512i a0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(dc0+i));
                        __m512i a1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(dc1+i));
                        __m512i a2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(dc2+i));
                        __m512i a3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(dc3+i));
                        __m512i n0, n1, n2, n3;
                        if (code == 1)      { n0 = _mm512_sub_epi64(vz, a3); n1 = a0; n2 = a1; n3 = a2; }
                        else if (code == 2) { n0 = a1; n1 = a2; n2 = a3; n3 = _mm512_sub_epi64(vz, a0); }
                        else if (code == 3) { n0 = _mm512_sub_epi64(vz, a2); n1 = _mm512_sub_epi64(vz, a3); n2 = a0; n3 = a1; }
                        else if (code == 4) { n0 = a2; n1 = a3; n2 = _mm512_sub_epi64(vz, a0); n3 = _mm512_sub_epi64(vz, a1); }
                        else                { n0 = _mm512_sub_epi64(vz, a0); n1 = _mm512_sub_epi64(vz, a1); n2 = _mm512_sub_epi64(vz, a2); n3 = _mm512_sub_epi64(vz, a3); }
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dc0+i), n0); _mm512_store_si512(reinterpret_cast<__m512i*>(dc1+i), n1);
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dc2+i), n2); _mm512_store_si512(reinterpret_cast<__m512i*>(dc3+i), n3);
                    }
                } else {
                    for (size_t i = i0; i < i1; ++i) {
                        if (!(i & B)) continue;
                        int64_t a0=dc0[i], a1=dc1[i], a2=dc2[i], a3=dc3[i];
                        if (code == 1)      { dc0[i]=-a3; dc1[i]=a0;  dc2[i]=a1;  dc3[i]=a2; }
                        else if (code == 2) { dc0[i]=a1;  dc1[i]=a2;  dc2[i]=a3;  dc3[i]=-a0; }
                        else if (code == 3) { dc0[i]=-a2; dc1[i]=-a3; dc2[i]=a0;  dc3[i]=a1; }
                        else if (code == 4) { dc0[i]=a2;  dc1[i]=a3;  dc2[i]=-a0; dc3[i]=-a1; }
                        else                { dc0[i]=-a0; dc1[i]=-a1; dc2[i]=-a2; dc3[i]=-a3; }
                    }
                }
            });
        } else if (nm == "x") {
            const size_t B = size_t(1) << g.q[0];
            pool->run([&](int t) {
                const size_t i0 = N * size_t(t) / size_t(T), i1 = N * size_t(t + 1) / size_t(T);
                for (size_t i = i0; i < i1; ++i) if (!(i & B)) {
                    size_t j = i | B;
                    std::swap(dc0[i], dc0[j]); std::swap(dc1[i], dc1[j]);
                    std::swap(dc2[i], dc2[j]); std::swap(dc3[i], dc3[j]);
                }
            });
        } else if (nm == "cx") {
            const size_t bc = size_t(1) << g.q[0], bt = size_t(1) << g.q[1];
            pool->run([&](int t) {
                const size_t i0 = N * size_t(t) / size_t(T), i1 = N * size_t(t + 1) / size_t(T);
                for (size_t i = i0; i < i1; ++i) if ((i & bc) && !(i & bt)) {
                    size_t j = i | bt;
                    std::swap(dc0[i], dc0[j]); std::swap(dc1[i], dc1[j]);
                    std::swap(dc2[i], dc2[j]); std::swap(dc3[i], dc3[j]);
                }
            });
        } else if (nm == "cz") {
            const size_t m = (size_t(1) << g.q[0]) | (size_t(1) << g.q[1]);
            pool->run([&](int t) {
                const size_t i0 = N * size_t(t) / size_t(T), i1 = N * size_t(t + 1) / size_t(T);
                for (size_t i = i0; i < i1; ++i) if ((i & m) == m) {
                    dc0[i]=-dc0[i]; dc1[i]=-dc1[i]; dc2[i]=-dc2[i]; dc3[i]=-dc3[i];
                }
            });
        } else if (nm == "ccx") {
            const size_t mc = (size_t(1) << g.q[0]) | (size_t(1) << g.q[1]);
            const size_t bt = size_t(1) << g.q[2];
            pool->run([&](int t) {
                const size_t i0 = N * size_t(t) / size_t(T), i1 = N * size_t(t + 1) / size_t(T);
                for (size_t i = i0; i < i1; ++i) if (((i & mc) == mc) && !(i & bt)) {
                    size_t j = i | bt;
                    std::swap(dc0[i], dc0[j]); std::swap(dc1[i], dc1[j]);
                    std::swap(dc2[i], dc2[j]); std::swap(dc3[i], dc3[j]);
                }
            });
        } else if (nm == "swap") {
            const size_t ba = size_t(1) << g.q[0], bb = size_t(1) << g.q[1];
            pool->run([&](int t) {
                const size_t i0 = N * size_t(t) / size_t(T), i1 = N * size_t(t + 1) / size_t(T);
                for (size_t i = i0; i < i1; ++i) if ((i & ba) && !(i & bb)) {
                    size_t j = (i ^ ba) | bb;
                    std::swap(dc0[i], dc0[j]); std::swap(dc1[i], dc1[j]);
                    std::swap(dc2[i], dc2[j]); std::swap(dc3[i], dc3[j]);
                }
            });
        } else if (nm == "y" || nm == "cy" || nm == "sx") {
            // Exact parallel fallback for Y, CY, SX in dense mode
            if (nm == "y" || nm == "cy") {
                const size_t bc = (nm == "cy") ? (size_t(1) << g.q[0]) : 0;
                const size_t bt = size_t(1) << (nm == "cy" ? g.q[1] : g.q[0]);
                pool->run([&](int t) {
                    const size_t i0 = N * size_t(t) / size_t(T), i1 = N * size_t(t + 1) / size_t(T);
                    for (size_t i = i0; i < i1; ++i) {
                        if ((bc && !(i & bc)) || (i & bt)) continue;
                        size_t j = i | bt;
                        int64_t u0=dc0[i], u1=dc1[i], u2=dc2[i], u3=dc3[i];
                        int64_t v0=dc0[j], v1=dc1[j], v2=dc2[j], v3=dc3[j];
                        // Y|0>=i|1>, Y|1>=-i|0>: new[i] = -i*v, new[j] = +i*u
                        dc0[i]=v2;  dc1[i]=v3;  dc2[i]=-v0; dc3[i]=-v1;
                        dc0[j]=-u2; dc1[j]=-u3; dc2[j]=u0;  dc3[j]=u1;
                    }
                });
            } else {
                const size_t B = size_t(1) << g.q[0];
                std::vector<uint64_t> tor(static_cast<size_t>(T), 0);
                std::vector<int64_t> tmx(static_cast<size_t>(T), 0);
                pool->run([&](int t) {
                    const size_t i0 = N * size_t(t) / size_t(T), i1 = N * size_t(t + 1) / size_t(T);
                    uint64_t oo = 0; int64_t om = 0;
                    for (size_t i = i0; i < i1; ++i) {
                        if (i & B) continue;
                        size_t j = i | B;
                        int64_t u0=dc0[i], u1=dc1[i], u2=dc2[i], u3=dc3[i];
                        int64_t v0=dc0[j], v1=dc1[j], v2=dc2[j], v3=dc3[j];
                        int64_t n0=(u0-u2)+(v0+v2), n1=(u1-u3)+(v1+v3), n2=(u2+u0)+(v2-v0), n3=(u3+u1)+(v3-v1);
                        int64_t m0=(u0+u2)+(v0-v2), m1=(u1+u3)+(v1-v3), m2=(u2-u0)+(v2+v0), m3=(u3-u1)+(v3+v1);
                        dc0[i]=n0; dc1[i]=n1; dc2[i]=n2; dc3[i]=n3;
                        dc0[j]=m0; dc1[j]=m1; dc2[j]=m2; dc3[j]=m3;
                        oo |= uint64_t(n0)|uint64_t(n1)|uint64_t(n2)|uint64_t(n3)|uint64_t(m0)|uint64_t(m1)|uint64_t(m2)|uint64_t(m3);
                        om |= std::llabs(n0)|std::llabs(n1)|std::llabs(n2)|std::llabs(n3)|std::llabs(m0)|std::llabs(m1)|std::llabs(m2)|std::llabs(m3);
                    }
                    tor[static_cast<size_t>(t)] = oo; tmx[static_cast<size_t>(t)] = om;
                });
                k_shift += 1;
                uint64_t oo = 0; int64_t om = 0;
                for (int t = 0; t < T; ++t) { oo |= tor[static_cast<size_t>(t)]; om |= tmx[static_cast<size_t>(t)]; }
                normalize_k_dense(oo, om);
            }
        }
    }

    // Compute EXACT integer algebraic probabilities for qubit 0
    i128 A0 = 0, B0 = 0, A1 = 0, B1 = 0;
    size_t final_nnz = 0;
    if (in_dense) {
        const size_t N = size_t(N_dense);
        std::vector<i128> tA0(static_cast<size_t>(T), 0), tB0(static_cast<size_t>(T), 0);
        std::vector<i128> tA1(static_cast<size_t>(T), 0), tB1(static_cast<size_t>(T), 0);
        std::vector<size_t> tnz(static_cast<size_t>(T), 0);
        pool->run([&](int t) {
            const size_t i0 = N * size_t(t) / size_t(T), i1 = N * size_t(t + 1) / size_t(T);
            i128 a0=0, b0=0, a1=0, b1=0; size_t nz = 0;
            for (size_t i = i0; i < i1; ++i) {
                i128 x0=dc0[i], x1=dc1[i], x2=dc2[i], x3=dc3[i];
                if ((x0|x1|x2|x3) == 0) continue;
                ++nz;
                i128 A = x0*x0 + x1*x1 + x2*x2 + x3*x3;
                i128 B = x0*(x1 - x3) + x2*(x1 + x3);
                if (i & 1) { a1 += A; b1 += B; } else { a0 += A; b0 += B; }
            }
            tA0[static_cast<size_t>(t)] = a0; tB0[static_cast<size_t>(t)] = b0;
            tA1[static_cast<size_t>(t)] = a1; tB1[static_cast<size_t>(t)] = b1;
            tnz[static_cast<size_t>(t)] = nz;
        });
        for (int t = 0; t < T; ++t) {
            A0 += tA0[static_cast<size_t>(t)]; B0 += tB0[static_cast<size_t>(t)];
            A1 += tA1[static_cast<size_t>(t)]; B1 += tB1[static_cast<size_t>(t)];
            final_nnz += tnz[static_cast<size_t>(t)];
        }
    } else {
        normalize_k_sparse();
        final_nnz = state.size();
        for (const auto& kv : state) {
            const RingAmp& a = kv.second;
            i128 A = a.c0 * a.c0 + a.c1 * a.c1 + a.c2 * a.c2 + a.c3 * a.c3;
            i128 B = a.c0 * (a.c1 - a.c3) + a.c2 * (a.c1 + a.c3);
            if (kv.first & 1ULL) { A1 += A; B1 += B; } else { A0 += A; B0 += B; }
        }
    }

    const i128 Atot = A0 + A1, Btot = B0 + B1;
    const int k2 = 2 * k_shift;
    bool exact_unitary = (Btot == 0) && (k2 < 126 ? (Atot == (i128(1) << k2)) : true);

    i128 rA1 = A1, rB1 = B1;
    int rk2 = k2;
    if (rk2 > 0) {
        u128 b1 = u128(rA1) | u128(rB1);
        int sh = (b1 == 0) ? rk2 : std::min(rk2, ctz128(b1));
        rA1 >>= sh; rB1 >>= sh; rk2 -= sh;
    }
    std::string p1_exact_str;
    if (rA1 == 0 && rB1 == 0) p1_exact_str = "0";
    else if (rB1 == 0 && rk2 == 0) p1_exact_str = i128_to_str(rA1);
    else if (rB1 == 0) p1_exact_str = i128_to_str(rA1) + " / 2^" + std::to_string(rk2);
    else p1_exact_str = "(" + i128_to_str(rA1) + " + " + i128_to_str(rB1) + "*sqrt(2)) / 2^" + std::to_string(rk2);

    const double scale2 = std::ldexp(1.0, -k2);
    constexpr double SQRT2 = 1.4142135623730950488016887242097;
    const double norm_d = (double(Atot) + double(Btot) * SQRT2) * scale2;
    const double p1_d   = (double(A1)   + double(B1)   * SQRT2) * scale2;

    if (opt.dump) {
        if (c.n > 28) die("exact dump limited to n <= 28");
        const u64 N = u64(1) << c.n;
        std::vector<cd> dense(size_t(N), cd(0.0, 0.0));
        if (in_dense) {
            for (size_t i = 0; i < size_t(N); ++i)
                dense[i] = ring_to_cd(RingAmp{dc0[i], dc1[i], dc2[i], dc3[i]}, k_shift);
        } else {
            for (const auto& kv : state) dense[size_t(kv.first)] = ring_to_cd(kv.second, k_shift);
        }
        FILE* f = std::fopen(opt.dump, "wb");
        if (!f) die("cannot write dump '%s'", opt.dump);
        if (std::fwrite(dense.data(), sizeof(cd), size_t(N), f) != size_t(N)) die("short dump write");
        std::fclose(f);
    }

    free_dense();
    const double t1 = now_s();
    std::printf("{\"backend\":\"exact_z_sqrt2_i\",\"mode\":\"%s\",\"n\":%d,\"compiler\":\"%s\",\"gates\":%llu,\"k_shift\":%d,"
                "\"nnz\":%zu,\"peak_nnz\":%zu,\"exact_unitary\":%s,\"norm\":%.17g,\"p1_emitter\":%.17g,"
                "\"p1_exact\":\"%s\",\"seconds_total\":%.6f}\n",
                used_dense ? "avx512_dense" : "sparse", c.n, QSIM_COMPILER, (unsigned long long)gates_applied, k_shift,
                final_nnz, peak_nnz, exact_unitary ? "true" : "false", norm_d, p1_d,
                p1_exact_str.c_str(), t1 - t0);
    std::fflush(stdout);
    if (!exact_unitary) {
        std::fprintf(stderr, "ftlq (exact_ring): exact unitarity check failed!\n");
        return 4;
    }
    return 0;
}

} // namespace qsim
