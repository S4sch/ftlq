#include "ftlq/exact_ring.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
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
    // sqrt(2) = w - w^3
    return {a.c1 - a.c3, a.c0 + a.c2, a.c1 + a.c3, a.c2 - a.c0};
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
        if (g.nq == 0) continue; // observe
        if (!is_exact_gate_name(g.name)) return false;
    }
    return true;
}

int simulate_exact_ring(const Circuit& c, const Options& opt) {
    const double t0 = now_s();
    if (c.n < 1 || c.n > 62) die("exact algebraic backend supports 1..62 qubits");
    if (!is_exact_clifford_t(c)) {
        die("exact algebraic Z[1/sqrt(2), i] backend supports Clifford+T+CCX gates (x,y,z,h,s,sdg,t,tdg,sx,cx,cy,cz,swap,ccx)");
    }

    // Sparse sorted state: (basis_index, RingAmp), shared dyadic exponent k (alpha = RingAmp / 2^k)
    std::vector<std::pair<u64, RingAmp>> state;
    state.reserve(1024);
    state.push_back({0ULL, RingAmp{1, 0, 0, 0}});
    int k_shift = 0;
    size_t peak_nnz = 1;
    u64 gates_applied = 0;

    auto normalize_k = [&]() {
        if (k_shift <= 0 || state.empty()) return;
        u128 bits = 0;
        for (const auto& kv : state) {
            bits |= u128(kv.second.c0) | u128(kv.second.c1) | u128(kv.second.c2) | u128(kv.second.c3);
            if (bits & 1) return; // odd coefficient found early -> cannot reduce k
        }
        int tz = ctz128(bits);
        int sh = std::min(k_shift, tz);
        if (sh > 0) {
            for (auto& kv : state) {
                kv.second.c0 >>= sh;
                kv.second.c1 >>= sh;
                kv.second.c2 >>= sh;
                kv.second.c3 >>= sh;
            }
            k_shift -= sh;
        }
    };

    // Helper for 1-qubit mixing gates (H, SX): pairs (idx & ~bit) with (idx | bit) in linear time after sorting
    auto apply_pair_1q = [&](int q, bool is_sx) {
        const u64 bit = u64(1) << q;
        const u64 mask = ~bit;
        std::sort(state.begin(), state.end(), [mask](const auto& a, const auto& b) {
            u64 ka = a.first & mask, kb = b.first & mask;
            if (ka != kb) return ka < kb;
            return a.first < b.first;
        });
        std::vector<std::pair<u64, RingAmp>> next;
        next.reserve(state.size() * 2);
        size_t i = 0, sz = state.size();
        while (i < sz) {
            u64 base = state[i].first & mask;
            RingAmp u{}, v{};
            if ((state[i].first & bit) == 0) {
                u = state[i].second;
                ++i;
                if (i < sz && (state[i].first & mask) == base) {
                    v = state[i].second;
                    ++i;
                }
            } else {
                v = state[i].second;
                ++i;
            }
            RingAmp nu, nv;
            if (!is_sx) {
                // H: u' = (u + v) * sqrt(2) / 2,  v' = (u - v) * sqrt(2) / 2
                nu = r_mul_sqrt2(r_add(u, v));
                nv = r_mul_sqrt2(r_sub(u, v));
            } else {
                // SX: u' = (u*(1+i) + v*(1-i)) / 2,  v' = (u*(1-i) + v*(1+i)) / 2
                RingAmp ui = r_mul_i(u), vi = r_mul_i(v);
                RingAmp u1pi = r_add(u, ui), u1mi = r_sub(u, ui);
                RingAmp v1pi = r_add(v, vi), v1mi = r_sub(v, vi);
                nu = r_add(u1pi, v1mi);
                nv = r_add(u1mi, v1pi);
            }
            if (!nu.is_zero()) next.push_back({base, nu});
            if (!nv.is_zero()) next.push_back({base | bit, nv});
        }
        state.swap(next);
        k_shift += 1;
        normalize_k();
        if (state.size() > peak_nnz) peak_nnz = state.size();
    };

    for (const Gate& g : c.gates) {
        if (g.nq == 0) continue;
        ++gates_applied;
        const std::string& nm = g.name;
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
            apply_pair_1q(g.q[0], false);
        } else if (nm == "sx") {
            apply_pair_1q(g.q[0], true);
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
    }

    normalize_k();
    std::sort(state.begin(), state.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

    // Compute EXACT integer algebraic probabilities for qubit 0:
    // |z|^2 * 2^(2k) = (c0^2 + c1^2 + c2^2 + c3^2) + (c0*(c1-c3) + c2*(c1+c3))*sqrt(2) = A + B*sqrt(2)
    i128 A0 = 0, B0 = 0, A1 = 0, B1 = 0;
    for (const auto& kv : state) {
        const RingAmp& a = kv.second;
        i128 A = a.c0 * a.c0 + a.c1 * a.c1 + a.c2 * a.c2 + a.c3 * a.c3;
        i128 B = a.c0 * (a.c1 - a.c3) + a.c2 * (a.c1 + a.c3);
        if (kv.first & 1ULL) { A1 += A; B1 += B; }
        else                 { A0 += A; B0 += B; }
    }
    const i128 Atot = A0 + A1;
    const i128 Btot = B0 + B1;
    const int k2 = 2 * k_shift;
    bool exact_unitary = (Btot == 0) && (k2 < 126 ? (Atot == (i128(1) << k2)) : true);

    // Reduce (A1, B1) / 2^k2 by common trailing powers of 2 for clean exact display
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

    // Optional full complex128 statevector dump (for n <= 28 verification vs Aer)
    if (opt.dump) {
        if (c.n > 28) die("exact dump limited to n <= 28");
        const u64 N = u64(1) << c.n;
        std::vector<cd> dense(size_t(N), cd(0.0, 0.0));
        for (const auto& kv : state) dense[size_t(kv.first)] = ring_to_cd(kv.second, k_shift);
        FILE* f = std::fopen(opt.dump, "wb");
        if (!f) die("cannot write dump '%s'", opt.dump);
        if (std::fwrite(dense.data(), sizeof(cd), size_t(N), f) != size_t(N)) die("short dump write");
        std::fclose(f);
    }

    const double t1 = now_s();
    std::printf("{\"backend\":\"exact_z_sqrt2_i\",\"n\":%d,\"compiler\":\"%s\",\"gates\":%llu,\"k_shift\":%d,"
                "\"nnz\":%zu,\"peak_nnz\":%zu,\"exact_unitary\":%s,\"norm\":%.17g,\"p1_emitter\":%.17g,"
                "\"p1_exact\":\"%s\",\"seconds_total\":%.6f}\n",
                c.n, QSIM_COMPILER, (unsigned long long)gates_applied, k_shift,
                state.size(), peak_nnz, exact_unitary ? "true" : "false", norm_d, p1_d,
                p1_exact_str.c_str(), t1 - t0);
    std::fflush(stdout);
    if (!exact_unitary) {
        std::fprintf(stderr, "ftlq (exact_ring): exact unitarity check failed!\n");
        return 4;
    }
    return 0;
}

} // namespace qsim
