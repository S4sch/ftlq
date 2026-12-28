#pragma once
#include "ftlq/types.hpp"
#include "ftlq/simd.hpp"

namespace qsim {

// --- circuit.cpp ---
bool make_gate(const std::string& name, const std::vector<int>& qs, const std::vector<double>& ps, Gate& out);
Circuit read_circuit(const char* path);
Circuit emitter_circuit(int n, double theta, int sweeps, bool steps);
Circuit driven_circuit(int n, double coupling, int layers, u64 seed);

// --- planner.cpp ---
std::vector<Op> extract_prefix_and_fuse(const Circuit& c, bool enable_fuse, bool enable_prefix, ProductInit& pinit);
std::vector<Pass> plan_passes(int n, const std::vector<Op>& ops, int K, int lowb_req, bool reorder, bool nonlocal_diag);

// --- kernels.cpp ---
template <class R> struct VOp2;
template <class R> using VFn2 = void (*)(R*, R*, size_t, const VOp2<R>&);

template <class R> struct VOp2 {
    static constexpr int W = Simd<R>::W;
    size_t vL = 0, vH = 0;
    int bL = -1, bH = -1;
    R p0 = R(0), p1 = R(0);
    bool term[4] = {};
    alignas(64) R cr[4][4][W];
    alignas(64) R ci[4][4][W];
    VFn2<R> fn = nullptr;
};

template <class R> VOp2<R> make_vop2(const Op& o);
template <class R> void vk_scale(R* __restrict re, R* __restrict im, size_t M, cd phase);
template <class R> void vk_materialize(R* __restrict re, R* __restrict im, size_t M, const R* __restrict lre, const R* __restrict lim, cd base_amp);
template <class R> void vk_apply_factored_phase(R* __restrict re, R* __restrict im, size_t M, const R* __restrict lor, const R* __restrict loi, const cd* ph_hi, size_t n_lo, size_t n_hi);
template <class R> void vk_d1(R* __restrict re, R* __restrict im, size_t M, int b, cd d0, cd d1);
template <class R> void vk_d2_local(R* __restrict re, R* __restrict im, size_t M, int bh, int bl, const cd* d);
template <class R> void vk_g1(R* __restrict re, R* __restrict im, size_t M, int b, const cd* m);
template <class R> void vk_g1_pair(R* __restrict re, R* __restrict im, size_t M, int b1, const cd* m1, int b2, const cd* m2);
template <class R> void vk_g1_lanes_fused(R* __restrict re, R* __restrict im, size_t M, int lane_mask, const cd m_lane[4][4]);
template <class R> void reduce_block_q0(const R* __restrict re, const R* __restrict im, size_t M, double out4[4]);
template <class R> void observe_block(const R* __restrict re, const R* __restrict im, size_t M, const Op& o, double* acc);
double entropy_bits(const double* rho, int dim);

// --- engine.cpp ---
template <class R> int simulate(const Circuit& c, const Options& opt);

// --- codegen.cpp ---
// Emits a specialized, constant-baked C++23 AVX-512 runner for circuit `c` and compiles it via FTLC in ~0.15s!
int specialize_and_run(const Circuit& c, const Options& opt, const char* out_exe, bool run_now);

} // namespace qsim
