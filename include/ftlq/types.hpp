#pragma once
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <string>
#include <vector>

#ifndef QSIM_COMPILER
#if defined(__FTLC__)
#define QSIM_COMPILER "ftlc"
#elif defined(__clang__)
#define QSIM_COMPILER "clang"
#elif defined(__GNUC__)
#define QSIM_COMPILER "gcc"
#else
#define QSIM_COMPILER "unknown"
#endif
#endif

namespace qsim {

using u64 = std::uint64_t;
using cd = std::complex<double>;

inline constexpr cd I1(0.0, 1.0);

[[noreturn]] inline void die(const char* fmt, const char* a = "", const char* b = "") {
    std::fprintf(stderr, "qsim: ");
    std::fprintf(stderr, fmt, a, b);
    std::fprintf(stderr, "\n");
    std::exit(2);
}

inline long parse_int(const char* s, long lo, long hi, const char* what) {
    char* e = nullptr;
    errno = 0;
    long v = std::strtol(s, &e, 10);
    if (!*s || *e || errno || v < lo || v > hi)
        die("%s must be an integer in range, got '%s'", what, s);
    return v;
}

inline double parse_real(const char* s, const char* what) {
    char* e = nullptr;
    double v = std::strtod(s, &e);
    if (!*s || *e || !std::isfinite(v))
        die("%s must be a finite number, got '%s'", what, s);
    return v;
}

inline double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

enum class Kind : int { D1, G1, D2, SUB2, CTL2, G2, OBS };

inline bool is_diag(Kind k) { return k == Kind::D1 || k == Kind::D2; }

inline const char* kind_name(Kind k) {
    switch (k) {
    case Kind::D1: return "diag1";
    case Kind::G1: return "gen1";
    case Kind::D2: return "diag2";
    case Kind::SUB2: return "sub2";
    case Kind::CTL2: return "ctl2";
    case Kind::G2: return "gen2";
    case Kind::OBS: return "observe";
    }
    return "?";
}

struct Gate {
    int nq = 0;
    int q[3] = {-1, -1, -1};
    cd m[16] = {};
    int obs_n = 0;
    int obs_q[2] = {-1, -1};
    std::string name;
};

struct Op {
    Kind k = Kind::D1;
    int q[2] = {-1, -1};
    cd m[16] = {};
    int obs_id = -1;
    int obs_n = 0;
    int obs_q[2] = {-1, -1};
    int gq[2] = {-1, -1};
    int bq[2] = {-1, -1};
};

struct Circuit {
    int n = 0;
    std::vector<Gate> gates;
};

struct ProductInit {
    std::vector<std::array<cd, 2>> amp;
    bool is_sparse = true;
    u64 fixed_mask = 0;
    u64 fixed_val = 0;
};

struct Pass {
    std::vector<int> local;
    std::vector<int> bufbit;
    int r0 = 0;
    std::vector<u64> runoff;
    u64 lmask = 0;
    std::vector<Op> ops;
    std::vector<int> obs_ids;
};

struct Options {
    int threads = 0;
    bool single = false;
    bool fuse = true;
    bool prefix = true;
    bool sparse = true;
    bool nonlocal_diag = true;
    bool pin = true;
    bool reorder = true;
    bool stream = false;   // default off on AoSoA-W + --low 6 where aligned stores beat RFO
    int block = 15;
    int lowb = 6;
    const char* dump = nullptr;
    bool steps = false;
    bool check_emitter = false;
    double theta = M_PI / 8.0;
    int sweeps = 1;
    double coupling = 0.8;
    int layers = 3;
    u64 seed = 19;
    double min_free_gib = 150.0;
    const char* specialize_out = nullptr;
    int repeats = 1;
    int storage_mode = 0; // 0=fp64, 1=fp32, 2=bfp32, 3=bfp24, 4=bfp16, 5=adp, 6=exact_ring
    double adp_budget = 0.25; // fraction of tiles allowed to dynamically escalate to full 32-bit BFP-32
    double adp_thresh = 0.45; // dynamic-range escalation threshold (rms / max_abs < thresh)
    bool rho01 = false;       // compute zero-copy 2-qubit reduced density matrix rho(0,1) on final pass!
    bool numa_split = false;  // dual-socket top-qubit NUMA sharding (Node 0 = q_{n-1}=0, Node 1 = q_{n-1}=1, 128T!)
};

} // namespace qsim
