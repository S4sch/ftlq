#include "ftlq/modules.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <utility>

namespace qsim {

template <class R>
static inline void cmul_vec(typename Simd<R>::V ar, typename Simd<R>::V ai,
                            typename Simd<R>::V br, typename Simd<R>::V bi,
                            typename Simd<R>::V& or_, typename Simd<R>::V& oi) {
    using S = Simd<R>;
    or_ = S::fmsub(ar, br, S::mul(ai, bi));
    oi = S::fmadd(ar, bi, S::mul(ai, br));
}

template <class R>
void vk_apply_factored_phase(R* __restrict re, R* __restrict im, size_t M,
                             const R* __restrict lor, const R* __restrict loi,
                             const cd* ph_hi, size_t n_lo, size_t n_hi) {
    (void)M;
    using S = Simd<R>;
    constexpr int W = S::W;
    for (size_t hi = 0; hi < n_hi; ++hi) {
        const cd h = ph_hi[hi];
        const auto hr = S::set1(R(h.real())), hi_ = S::set1(R(h.imag()));
        R* __restrict pr = re + hi * n_lo;
        R* __restrict pi = im + hi * n_lo;
        for (size_t lo = 0; lo < n_lo; lo += W) {
            auto lr = S::load(lor + lo), li = S::load(loi + lo);
            typename S::V cr, ci;
            cmul_vec<R>(hr, hi_, lr, li, cr, ci);
            auto r = S::load(pr + lo), x = S::load(pi + lo);
            typename S::V nr, ni;
            cmul_vec<R>(cr, ci, r, x, nr, ni);
            S::store(pr + lo, nr);
            S::store(pi + lo, ni);
        }
    }
}

template <class R>
void vk_scale(R* __restrict re, R* __restrict im, size_t M, cd phase) {
    if (phase.real() == 1.0 && phase.imag() == 0.0) return;
    using S = Simd<R>;
    constexpr int W = S::W;
    const auto cr = S::set1(R(phase.real()));
    const auto ci = S::set1(R(phase.imag()));
    for (size_t i = 0; i < M; i += W) {
        auto r = S::load(re + i), x = S::load(im + i);
        typename S::V nr, ni;
        cmul_vec<R>(cr, ci, r, x, nr, ni);
        S::store(re + i, nr);
        S::store(im + i, ni);
    }
}

template <class R>
void vk_materialize(R* __restrict re, R* __restrict im, size_t M,
                    const R* __restrict lre, const R* __restrict lim, cd base_amp) {
    using S = Simd<R>;
    constexpr int W = S::W;
    const auto br = S::set1(R(base_amp.real()));
    const auto bi = S::set1(R(base_amp.imag()));
    for (size_t i = 0; i < M; i += W) {
        auto r = S::load(lre + i), x = S::load(lim + i);
        typename S::V nr, ni;
        cmul_vec<R>(br, bi, r, x, nr, ni);
        S::store(re + i, nr);
        S::store(im + i, ni);
    }
}

template <class R>
void vk_d1(R* __restrict re, R* __restrict im, size_t M, int b, cd d0, cd d1) {
    using S = Simd<R>;
    constexpr int W = S::W;
    constexpr int LW = S::LW;
    if (b < LW) {
        alignas(64) R cr_a[W], ci_a[W];
        const int mask = 1 << b;
        for (int l = 0; l < W; ++l) {
            cd c = (l & mask) ? d1 : d0;
            cr_a[l] = R(c.real()); ci_a[l] = R(c.imag());
        }
        const auto cr = S::load(cr_a), ci = S::load(ci_a);
        for (size_t i = 0; i < M; i += W) {
            auto r = S::load(re + i), x = S::load(im + i);
            typename S::V nr, ni;
            cmul_vec<R>(cr, ci, r, x, nr, ni);
            S::store(re + i, nr); S::store(im + i, ni);
        }
        return;
    }
    const size_t B = size_t(1) << b;
    const bool skip0 = (d0.real() == 1.0 && d0.imag() == 0.0);
    const bool skip1 = (d1.real() == 1.0 && d1.imag() == 0.0);
    const auto c0r = S::set1(R(d0.real())), c0i = S::set1(R(d0.imag()));
    const auto c1r = S::set1(R(d1.real())), c1i = S::set1(R(d1.imag()));
    for (size_t a = 0; a < M; a += 2 * B) {
        if (!skip0) {
            for (size_t i = a; i < a + B; i += W) {
                auto r = S::load(re + i), x = S::load(im + i);
                typename S::V nr, ni;
                cmul_vec<R>(c0r, c0i, r, x, nr, ni);
                S::store(re + i, nr); S::store(im + i, ni);
            }
        }
        if (!skip1) {
            for (size_t i = a + B; i < a + 2 * B; i += W) {
                auto r = S::load(re + i), x = S::load(im + i);
                typename S::V nr, ni;
                cmul_vec<R>(c1r, c1i, r, x, nr, ni);
                S::store(re + i, nr); S::store(im + i, ni);
            }
        }
    }
}

template <class R>
void vk_d2_local(R* __restrict re, R* __restrict im, size_t M, int bh, int bl, const cd* d) {
    using S = Simd<R>;
    constexpr int W = S::W;
    constexpr int LW = S::LW;
    if (bh < LW && bl < LW) {
        alignas(64) R cr_a[W], ci_a[W];
        const int mh = 1 << bh, ml = 1 << bl;
        for (int l = 0; l < W; ++l) {
            int k = ((l & mh) ? 2 : 0) | ((l & ml) ? 1 : 0);
            cr_a[l] = R(d[k].real()); ci_a[l] = R(d[k].imag());
        }
        const auto cr = S::load(cr_a), ci = S::load(ci_a);
        for (size_t i = 0; i < M; i += W) {
            auto r = S::load(re + i), x = S::load(im + i);
            typename S::V nr, ni;
            cmul_vec<R>(cr, ci, r, x, nr, ni);
            S::store(re + i, nr); S::store(im + i, ni);
        }
        return;
    }
    if (bh < LW || bl < LW) {
        const int lb = (bh < LW) ? bh : bl;
        const int vb = (bh < LW) ? bl : bh;
        const bool l_is_h = (bh < LW);
        alignas(64) R cr0[W], ci0[W], cr1[W], ci1[W];
        const int ml = 1 << lb;
        for (int l = 0; l < W; ++l) {
            int blv = (l & ml) ? 1 : 0;
            int k0 = l_is_h ? (2 * blv) : blv;
            int k1 = l_is_h ? (2 * blv + 1) : (2 + blv);
            cr0[l] = R(d[k0].real()); ci0[l] = R(d[k0].imag());
            cr1[l] = R(d[k1].real()); ci1[l] = R(d[k1].imag());
        }
        const auto vcr0 = S::load(cr0), vci0 = S::load(ci0);
        const auto vcr1 = S::load(cr1), vci1 = S::load(ci1);
        const size_t B = size_t(1) << vb;
        for (size_t a = 0; a < M; a += 2 * B) {
            for (size_t i = a; i < a + B; i += W) {
                auto r = S::load(re + i), x = S::load(im + i);
                typename S::V nr, ni;
                cmul_vec<R>(vcr0, vci0, r, x, nr, ni);
                S::store(re + i, nr); S::store(im + i, ni);
            }
            for (size_t i = a + B; i < a + 2 * B; i += W) {
                auto r = S::load(re + i), x = S::load(im + i);
                typename S::V nr, ni;
                cmul_vec<R>(vcr1, vci1, r, x, nr, ni);
                S::store(re + i, nr); S::store(im + i, ni);
            }
        }
        return;
    }
    const int lo = std::min(bh, bl), hi = std::max(bh, bl);
    const size_t LO = size_t(1) << lo, HI = size_t(1) << hi;
    const size_t H = size_t(1) << bh, L = size_t(1) << bl;
    const size_t off[4] = {0, L, H, H | L};
    for (int k = 0; k < 4; ++k) {
        if (d[k].real() == 1.0 && d[k].imag() == 0.0) continue;
        const auto cr = S::set1(R(d[k].real())), ci = S::set1(R(d[k].imag()));
        R* __restrict pr = re + off[k];
        R* __restrict pi = im + off[k];
        for (size_t a = 0; a < M; a += 2 * HI)
            for (size_t b = a; b < a + HI; b += 2 * LO)
                for (size_t i = b; i < b + LO; i += W) {
                    auto r = S::load(pr + i), x = S::load(pi + i);
                    typename S::V nr, ni;
                    cmul_vec<R>(cr, ci, r, x, nr, ni);
                    S::store(pr + i, nr); S::store(pi + i, ni);
                }
    }
}

template <class R>
static void vk_g1_vec(R* __restrict re, R* __restrict im, size_t M, int b, const cd* m) {
    using S = Simd<R>;
    constexpr int W = S::W;
    const size_t B = size_t(1) << b;
    // Fast path for real-valued 1q gates (RY, H, X, Z): 2x fewer FMAs!
    if (m[0].imag() == 0.0 && m[1].imag() == 0.0 && m[2].imag() == 0.0 && m[3].imag() == 0.0) {
        const auto m0 = S::set1(R(m[0].real())), m1 = S::set1(R(m[1].real()));
        const auto m2 = S::set1(R(m[2].real())), m3 = S::set1(R(m[3].real()));
        for (size_t a = 0; a < M; a += 2 * B) {
            for (size_t i = a; i < a + B; i += W) {
                const size_t j = i + B;
                auto r0 = S::load(re + i), x0 = S::load(im + i);
                auto r1 = S::load(re + j), x1 = S::load(im + j);
                S::store(re + i, S::fmadd(m1, r1, S::mul(m0, r0)));
                S::store(im + i, S::fmadd(m1, x1, S::mul(m0, x0)));
                S::store(re + j, S::fmadd(m3, r1, S::mul(m2, r0)));
                S::store(im + j, S::fmadd(m3, x1, S::mul(m2, x0)));
            }
        }
        return;
    }
    const auto m0r = S::set1(R(m[0].real())), m0i = S::set1(R(m[0].imag()));
    const auto m1r = S::set1(R(m[1].real())), m1i = S::set1(R(m[1].imag()));
    const auto m2r = S::set1(R(m[2].real())), m2i = S::set1(R(m[2].imag()));
    const auto m3r = S::set1(R(m[3].real())), m3i = S::set1(R(m[3].imag()));
    for (size_t a = 0; a < M; a += 2 * B) {
        for (size_t i = a; i < a + B; i += W) {
            const size_t j = i + B;
            auto r0 = S::load(re + i), x0 = S::load(im + i);
            auto r1 = S::load(re + j), x1 = S::load(im + j);
            auto nr0 = S::fnmadd(m1i, x1, S::fmadd(m1r, r1, S::fmsub(m0r, r0, S::mul(m0i, x0))));
            auto ni0 = S::fmadd(m1i, r1, S::fmadd(m1r, x1, S::fmadd(m0r, x0, S::mul(m0i, r0))));
            auto nr1 = S::fnmadd(m3i, x1, S::fmadd(m3r, r1, S::fmsub(m2r, r0, S::mul(m2i, x0))));
            auto ni1 = S::fmadd(m3i, r1, S::fmadd(m3r, x1, S::fmadd(m2r, x0, S::mul(m2i, r0))));
            S::store(re + i, nr0); S::store(im + i, ni0);
            S::store(re + j, nr1); S::store(im + j, ni1);
        }
    }
}

template <class R, int X>
static void vk_g1_lane(R* __restrict re, R* __restrict im, size_t M, const cd* m) {
    using S = Simd<R>;
    constexpr int W = S::W;
    alignas(64) R d0r[W], d0i[W], d1r[W], d1i[W];
    for (int l = 0; l < W; ++l) {
        int k = (l & X) ? 1 : 0;
        cd c0 = m[k * 2 + k], c1 = m[k * 2 + (k ^ 1)];
        d0r[l] = R(c0.real()); d0i[l] = R(c0.imag());
        d1r[l] = R(c1.real()); d1i[l] = R(c1.imag());
    }
    const auto c0r = S::load(d0r), c0i = S::load(d0i);
    const auto c1r = S::load(d1r), c1i = S::load(d1i);
    for (size_t i = 0; i < M; i += W) {
        auto r0 = S::load(re + i), x0 = S::load(im + i);
        auto r1 = S::template xshuf<X>(r0), x1 = S::template xshuf<X>(x0);
        auto nr = S::fnmadd(c1i, x1, S::fmadd(c1r, r1, S::fmsub(c0r, r0, S::mul(c0i, x0))));
        auto ni = S::fmadd(c1i, r1, S::fmadd(c1r, x1, S::fmadd(c0r, x0, S::mul(c0i, r0))));
        S::store(re + i, nr); S::store(im + i, ni);
    }
}

template <class R>
void vk_g1(R* __restrict re, R* __restrict im, size_t M, int b, const cd* m) {
    constexpr int LW = Simd<R>::LW;
    if (b >= LW) vk_g1_vec<R>(re, im, M, b, m);
    else if (b == 0) vk_g1_lane<R, 1>(re, im, M, m);
    else if (b == 1) vk_g1_lane<R, 2>(re, im, M, m);
    else if (b == 2) vk_g1_lane<R, 4>(re, im, M, m);
    else if constexpr (LW > 3) vk_g1_lane<R, 8>(re, im, M, m);
}

// Apply up to LW lane-bit 1-qubit gates (bits 0..LW-1) in ONE single ZMM register pass!
template <class R>
void vk_g1_lanes_fused(R* __restrict re, R* __restrict im, size_t M, int lane_mask, const cd m_lane[4][4]) {
    using S = Simd<R>;
    constexpr int W = S::W;
    constexpr int LW = S::LW;
    alignas(64) R c0r[4][W], c0i[4][W], c1r[4][W], c1i[4][W];
    for (int b = 0; b < LW; ++b) {
        if (!((lane_mask >> b) & 1)) continue;
        const int X = 1 << b;
        for (int l = 0; l < W; ++l) {
            int k = (l & X) ? 1 : 0;
            cd a0 = m_lane[b][k * 2 + k], a1 = m_lane[b][k * 2 + (k ^ 1)];
            c0r[b][l] = R(a0.real()); c0i[b][l] = R(a0.imag());
            c1r[b][l] = R(a1.real()); c1i[b][l] = R(a1.imag());
        }
    }
    const bool has0 = (lane_mask & 1) != 0, has1 = (lane_mask & 2) != 0, has2 = (lane_mask & 4) != 0;
    const bool has3 = (LW > 3) && ((lane_mask & 8) != 0);
    const auto a0r = has0 ? S::load(c0r[0]) : S::zero(), a0i = has0 ? S::load(c0i[0]) : S::zero();
    const auto b0r = has0 ? S::load(c1r[0]) : S::zero(), b0i = has0 ? S::load(c1i[0]) : S::zero();
    const auto a1r = has1 ? S::load(c0r[1]) : S::zero(), a1i = has1 ? S::load(c0i[1]) : S::zero();
    const auto b1r = has1 ? S::load(c1r[1]) : S::zero(), b1i = has1 ? S::load(c1i[1]) : S::zero();
    const auto a2r = has2 ? S::load(c0r[2]) : S::zero(), a2i = has2 ? S::load(c0i[2]) : S::zero();
    const auto b2r = has2 ? S::load(c1r[2]) : S::zero(), b2i = has2 ? S::load(c1i[2]) : S::zero();
    const auto a3r = has3 ? S::load(c0r[3]) : S::zero(), a3i = has3 ? S::load(c0i[3]) : S::zero();
    const auto b3r = has3 ? S::load(c1r[3]) : S::zero(), b3i = has3 ? S::load(c1i[3]) : S::zero();

    for (size_t i = 0; i < M; i += W) {
        auto r = S::load(re + i), x = S::load(im + i);
        if (has0) {
            auto rs = S::template xshuf<1>(r), xs = S::template xshuf<1>(x);
            auto nr = S::fnmadd(b0i, xs, S::fmadd(b0r, rs, S::fmsub(a0r, r, S::mul(a0i, x))));
            auto ni = S::fmadd(b0i, rs, S::fmadd(b0r, xs, S::fmadd(a0r, x, S::mul(a0i, r))));
            r = nr; x = ni;
        }
        if (has1) {
            auto rs = S::template xshuf<2>(r), xs = S::template xshuf<2>(x);
            auto nr = S::fnmadd(b1i, xs, S::fmadd(b1r, rs, S::fmsub(a1r, r, S::mul(a1i, x))));
            auto ni = S::fmadd(b1i, rs, S::fmadd(b1r, xs, S::fmadd(a1r, x, S::mul(a1i, r))));
            r = nr; x = ni;
        }
        if (has2) {
            auto rs = S::template xshuf<4>(r), xs = S::template xshuf<4>(x);
            auto nr = S::fnmadd(b2i, xs, S::fmadd(b2r, rs, S::fmsub(a2r, r, S::mul(a2i, x))));
            auto ni = S::fmadd(b2i, rs, S::fmadd(b2r, xs, S::fmadd(a2r, x, S::mul(a2i, r))));
            r = nr; x = ni;
        }
        if constexpr (LW > 3) {
            if (has3) {
                auto rs = S::template xshuf<8>(r), xs = S::template xshuf<8>(x);
                auto nr = S::fnmadd(b3i, xs, S::fmadd(b3r, rs, S::fmsub(a3r, r, S::mul(a3i, x))));
                auto ni = S::fmadd(b3i, rs, S::fmadd(b3r, xs, S::fmadd(a3r, x, S::mul(a3i, r))));
                r = nr; x = ni;
            }
        }
        S::store(re + i, r);
        S::store(im + i, x);
    }
}

// Pair-fused 1-qubit gates on two vector bits (LW <= b1 < b2):
// Loads 4 vectors ONCE from L2, applies gate b1 then gate b2 completely in ZMM registers, stores ONCE (2x less L2 traffic!).
template <class R>
void vk_g1_pair(R* __restrict re, R* __restrict im, size_t M, int b1, const cd* m1, int b2, const cd* m2) {
    if (b1 > b2) { std::swap(b1, b2); std::swap(m1, m2); }
    using S = Simd<R>;
    constexpr int W = S::W;
    const auto a0r = S::set1(R(m1[0].real())), a0i = S::set1(R(m1[0].imag()));
    const auto a1r = S::set1(R(m1[1].real())), a1i = S::set1(R(m1[1].imag()));
    const auto a2r = S::set1(R(m1[2].real())), a2i = S::set1(R(m1[2].imag()));
    const auto a3r = S::set1(R(m1[3].real())), a3i = S::set1(R(m1[3].imag()));
    const auto c0r = S::set1(R(m2[0].real())), c0i = S::set1(R(m2[0].imag()));
    const auto c1r = S::set1(R(m2[1].real())), c1i = S::set1(R(m2[1].imag()));
    const auto c2r = S::set1(R(m2[2].real())), c2i = S::set1(R(m2[2].imag()));
    const auto c3r = S::set1(R(m2[3].real())), c3i = S::set1(R(m2[3].imag()));
    const size_t B1 = size_t(1) << b1;
    const size_t B2 = size_t(1) << b2;
    const size_t B12 = B1 | B2;
    for (size_t h = 0; h < M; h += 2 * B2) {
        for (size_t l = h; l < h + B2; l += 2 * B1) {
            for (size_t i = l; i < l + B1; i += W) {
                auto r00 = S::load(re + i),       x00 = S::load(im + i);
                auto r01 = S::load(re + i + B1),  x01 = S::load(im + i + B1);
                auto r10 = S::load(re + i + B2),  x10 = S::load(im + i + B2);
                auto r11 = S::load(re + i + B12), x11 = S::load(im + i + B12);
                // Apply gate 1 (bit b1): pairs (00,01) and (10,11)
                auto t00r = S::fnmadd(a1i, x01, S::fmadd(a1r, r01, S::fmsub(a0r, r00, S::mul(a0i, x00))));
                auto t00i = S::fmadd(a1i, r01, S::fmadd(a1r, x01, S::fmadd(a0r, x00, S::mul(a0i, r00))));
                auto t01r = S::fnmadd(a3i, x01, S::fmadd(a3r, r01, S::fmsub(a2r, r00, S::mul(a2i, x00))));
                auto t01i = S::fmadd(a3i, r01, S::fmadd(a3r, x01, S::fmadd(a2r, x00, S::mul(a2i, r00))));
                auto t10r = S::fnmadd(a1i, x11, S::fmadd(a1r, r11, S::fmsub(a0r, r10, S::mul(a0i, x10))));
                auto t10i = S::fmadd(a1i, r11, S::fmadd(a1r, x11, S::fmadd(a0r, x10, S::mul(a0i, r10))));
                auto t11r = S::fnmadd(a3i, x11, S::fmadd(a3r, r11, S::fmsub(a2r, r10, S::mul(a2i, x10))));
                auto t11i = S::fmadd(a3i, r11, S::fmadd(a3r, x11, S::fmadd(a2r, x10, S::mul(a2i, r10))));
                // Apply gate 2 (bit b2): pairs (00,10) and (01,11)
                auto n00r = S::fnmadd(c1i, t10i, S::fmadd(c1r, t10r, S::fmsub(c0r, t00r, S::mul(c0i, t00i))));
                auto n00i = S::fmadd(c1i, t10r, S::fmadd(c1r, t10i, S::fmadd(c0r, t00i, S::mul(c0i, t00r))));
                auto n10r = S::fnmadd(c3i, t10i, S::fmadd(c3r, t10r, S::fmsub(c2r, t00r, S::mul(c2i, t00i))));
                auto n10i = S::fmadd(c3i, t10r, S::fmadd(c3r, t10i, S::fmadd(c2r, t00i, S::mul(c2i, t00r))));
                auto n01r = S::fnmadd(c1i, t11i, S::fmadd(c1r, t11r, S::fmsub(c0r, t01r, S::mul(c0i, t01i))));
                auto n01i = S::fmadd(c1i, t11r, S::fmadd(c1r, t11i, S::fmadd(c0r, t01i, S::mul(c0i, t01r))));
                auto n11r = S::fnmadd(c3i, t11i, S::fmadd(c3r, t11r, S::fmsub(c2r, t01r, S::mul(c2i, t01i))));
                auto n11i = S::fmadd(c3i, t11r, S::fmadd(c3r, t11i, S::fmadd(c2r, t01i, S::mul(c2i, t01r))));
                S::store(re + i, n00r);       S::store(im + i, n00i);
                S::store(re + i + B1, n01r);  S::store(im + i + B1, n01i);
                S::store(re + i + B2, n10r);  S::store(im + i + B2, n10i);
                S::store(re + i + B12, n11r); S::store(im + i + B12, n11i);
            }
        }
    }
}

// Specialized zero-FLOP CX (CNOT) kernels: pure register swaps on ctl=1 half only!
template <class R>
static void vk_cx_vec_vec(R* __restrict re, R* __restrict im, size_t M, const VOp2<R>& o) {
    using S = Simd<R>;
    constexpr int W = S::W;
    const size_t BH = size_t(1) << o.bH;
    const size_t BL = size_t(1) << o.bL;
    if (o.bH > o.bL) {
        for (size_t h = BH; h < M; h += 2 * BH)
            for (size_t l = h; l < h + BH; l += 2 * BL)
                for (size_t i = l; i < l + BL; i += W) {
                    auto r0 = S::load(re + i), x0 = S::load(im + i);
                    auto r1 = S::load(re + i + BL), x1 = S::load(im + i + BL);
                    S::store(re + i, r1); S::store(im + i, x1);
                    S::store(re + i + BL, r0); S::store(im + i + BL, x0);
                }
    } else {
        for (size_t l = 0; l < M; l += 2 * BL)
            for (size_t h = l + BH; h < l + BL; h += 2 * BH)
                for (size_t i = h; i < h + BH; i += W) {
                    auto r0 = S::load(re + i), x0 = S::load(im + i);
                    auto r1 = S::load(re + i + BL), x1 = S::load(im + i + BL);
                    S::store(re + i, r1); S::store(im + i, x1);
                    S::store(re + i + BL, r0); S::store(im + i + BL, x0);
                }
    }
}

template <class R, int XL>
static void vk_cx_vec_lane(R* __restrict re, R* __restrict im, size_t M, const VOp2<R>& o) {
    using S = Simd<R>;
    constexpr int W = S::W;
    const size_t BH = size_t(1) << o.bH;
    for (size_t h = BH; h < M; h += 2 * BH)
        for (size_t i = h; i < h + BH; i += W) {
            S::store(re + i, S::template xshuf<XL>(S::load(re + i)));
            S::store(im + i, S::template xshuf<XL>(S::load(im + i)));
        }
}

// Specialized Pauli RXX(theta) kernels: 4x fewer FLOPs & zero inner-loop matrix loads!
template <class R, int X>
static void vk_rxx_lanes(R* __restrict re, R* __restrict im, size_t M, const VOp2<R>& o) {
    using S = Simd<R>;
    constexpr int W = S::W;
    const auto vc = S::set1(o.p0), vs = S::set1(o.p1);
    for (size_t i = 0; i < M; i += W) {
        auto r = S::load(re + i), x = S::load(im + i);
        auto rs = S::template xshuf<X>(r), xs = S::template xshuf<X>(x);
        S::store(re + i, S::fmadd(vc, r, S::mul(vs, xs)));
        S::store(im + i, S::fnmadd(vs, rs, S::mul(vc, x)));
    }
}

template <class R>
static void vk_rxx_vec_vec(R* __restrict re, R* __restrict im, size_t M, const VOp2<R>& o) {
    using S = Simd<R>;
    constexpr int W = S::W;
    const auto vc = S::set1(o.p0), vs = S::set1(o.p1);
    const int lo = std::min(o.bL, o.bH), hi = std::max(o.bL, o.bH);
    const size_t LO = size_t(1) << lo, HI = size_t(1) << hi, HL = LO | HI;
    for (size_t h = 0; h < M; h += 2 * HI)
        for (size_t l = h; l < h + HI; l += 2 * LO)
            for (size_t i = l; i < l + LO; i += W) {
                auto r0 = S::load(re + i),      x0 = S::load(im + i);
                auto r3 = S::load(re + i + HL), x3 = S::load(im + i + HL);
                auto r1 = S::load(re + i + LO), x1 = S::load(im + i + LO);
                auto r2 = S::load(re + i + HI), x2 = S::load(im + i + HI);
                S::store(re + i,      S::fmadd(vc, r0, S::mul(vs, x3)));
                S::store(im + i,      S::fnmadd(vs, r3, S::mul(vc, x0)));
                S::store(re + i + HL, S::fmadd(vc, r3, S::mul(vs, x0)));
                S::store(im + i + HL, S::fnmadd(vs, r0, S::mul(vc, x3)));
                S::store(re + i + LO, S::fmadd(vc, r1, S::mul(vs, x2)));
                S::store(im + i + LO, S::fnmadd(vs, r2, S::mul(vc, x1)));
                S::store(re + i + HI, S::fmadd(vc, r2, S::mul(vs, x1)));
                S::store(im + i + HI, S::fnmadd(vs, r1, S::mul(vc, x2)));
            }
}

static inline size_t insert0(size_t x, int p) { return ((x >> p) << (p + 1)) | (x & ((size_t(1) << p) - 1)); }
template <bool LV, bool HV> static constexpr int kv_of(int g) { return (LV ? (g & 1) : 0) | (HV ? ((LV ? g >> 1 : g) & 1) << 1 : 0); }
template <bool LV, bool HV> static constexpr int g_of(int kv) { return (LV ? (kv & 1) : 0) | (HV ? ((kv >> 1) & 1) << (LV ? 1 : 0) : 0); }
template <int I, class V> static inline V vsel(V a, V b, V c, V d) {
    if constexpr (I == 0) return a; else if constexpr (I == 1) return b; else if constexpr (I == 2) return c; else return d;
}

template <class R, int LL, int HL>
static void vkernel2(R* __restrict re, R* __restrict im, size_t M, const VOp2<R>& o) {
    using S = Simd<R>;
    using V = typename S::V;
    constexpr int W = S::W;
    constexpr bool LV = (LL == 0), HV = (HL == 0);
    constexpr int G = (LV ? 2 : 1) * (HV ? 2 : 1);
    const size_t NV = M / size_t(W);
    int pa = LV ? std::countr_zero(o.vL) : -1, pbb = HV ? std::countr_zero(o.vH) : -1;
    if (pa > pbb) std::swap(pa, pbb);
    const bool t0 = o.term[0], t1 = o.term[1], t2 = o.term[2], t3 = o.term[3];
    size_t off[4] = {0, 0, 0, 0};
    for (int g = 0; g < G; ++g) {
        const int kv = kv_of<LV, HV>(g);
        off[g] = (((kv & 1) ? o.vL : 0) | ((kv & 2) ? o.vH : 0)) * size_t(W);
    }
    const size_t o1 = off[1], o2 = off[2], o3 = off[3];
    const size_t NJ = NV / size_t(G);
    const V zero = S::zero();
    for (size_t j = 0; j < NJ; ++j) {
        size_t v0 = j;
        if (pa >= 0) v0 = insert0(v0, pa);
        if (pbb >= 0) v0 = insert0(v0, pbb);
        R* const pr = re + v0 * size_t(W);
        R* const pi = im + v0 * size_t(W);
        const V ar0 = S::load(pr), ai0 = S::load(pi);
        const V ar1 = G > 1 ? S::load(pr + o1) : zero, ai1 = G > 1 ? S::load(pi + o1) : zero;
        const V ar2 = G > 2 ? S::load(pr + o2) : zero, ai2 = G > 2 ? S::load(pi + o2) : zero;
        const V ar3 = G > 3 ? S::load(pr + o3) : zero, ai3 = G > 3 ? S::load(pi + o3) : zero;
#define Q2_TERM(g, D, on) \
        if (on) { \
            constexpr int kv_ = kv_of<LV, HV>(g); \
            constexpr int src_ = g_of<LV, HV>(kv_ ^ ((((D) & 1) && LV) ? 1 : 0) ^ ((((D) & 2) && HV) ? 2 : 0)); \
            constexpr int X_ = (((D) & 1) ? LL : 0) | (((D) & 2) ? HL : 0); \
            const V xr = S::template xshuf<X_>(vsel<src_>(ar0, ar1, ar2, ar3)); \
            const V xi = S::template xshuf<X_>(vsel<src_>(ai0, ai1, ai2, ai3)); \
            const V cr = S::load(o.cr[kv_][D]), ci = S::load(o.ci[kv_][D]); \
            sr = S::fnmadd(ci, xi, S::fmadd(cr, xr, sr)); \
            si = S::fmadd(ci, xr, S::fmadd(cr, xi, si)); \
        }
#define Q2_MEMBER(g) \
        if constexpr ((g) < G) { \
            V sr = zero, si = zero; \
            Q2_TERM(g, 0, t0) Q2_TERM(g, 1, t1) Q2_TERM(g, 2, t2) Q2_TERM(g, 3, t3) \
            nr##g = sr; ni##g = si; \
        }
        V nr0, ni0, nr1, ni1, nr2, ni2, nr3, ni3;
        Q2_MEMBER(0) Q2_MEMBER(1) Q2_MEMBER(2) Q2_MEMBER(3)
        S::store(pr, nr0); S::store(pi, ni0);
        if constexpr (G > 1) { S::store(pr + o1, nr1); S::store(pi + o1, ni1); }
        if constexpr (G > 2) { S::store(pr + o2, nr2); S::store(pi + o2, ni2); }
        if constexpr (G > 3) { S::store(pr + o3, nr3); S::store(pi + o3, ni3); }
#undef Q2_TERM
#undef Q2_MEMBER
    }
}

template <class R, int LL>
static VFn2<R> pick_h2(int HL) {
    switch (HL) {
    case 0: return vkernel2<R, LL, 0>;
    case 1: return LL == 1 ? nullptr : vkernel2<R, LL, 1>;
    case 2: return LL == 2 ? nullptr : vkernel2<R, LL, 2>;
    case 4: return LL == 4 ? nullptr : vkernel2<R, LL, 4>;
    default: if constexpr (Simd<R>::W > 8) return LL == 8 ? nullptr : vkernel2<R, LL, 8>; else return nullptr;
    }
}
template <class R>
static VFn2<R> pick_k2(int LL, int HL) {
    switch (LL) {
    case 0: return pick_h2<R, 0>(HL);
    case 1: return pick_h2<R, 1>(HL);
    case 2: return pick_h2<R, 2>(HL);
    case 4: return pick_h2<R, 4>(HL);
    default: if constexpr (Simd<R>::W > 8) return pick_h2<R, 8>(HL); else return nullptr;
    }
}

template <class R>
VOp2<R> make_vop2(const Op& o) {
    constexpr int W = Simd<R>::W;
    constexpr int LW = Simd<R>::LW;
    cd M[16] = {};
    int bL = -1, bH = -1;
    switch (o.k) {
    case Kind::SUB2:
        bL = o.q[1]; bH = o.q[0]; M[0] = 1; M[15] = 1;
        M[5] = o.m[0]; M[6] = o.m[1]; M[9] = o.m[2]; M[10] = o.m[3]; break;
    case Kind::CTL2:
        bL = o.q[1]; bH = o.q[0]; M[0] = 1; M[5] = 1;
        M[10] = o.m[0]; M[11] = o.m[1]; M[14] = o.m[2]; M[15] = o.m[3]; break;
    case Kind::G2:
        bL = o.q[1]; bH = o.q[0]; for (int i = 0; i < 16; ++i) M[i] = o.m[i]; break;
    default: break;
    }
    VOp2<R> v;
    v.bL = bL; v.bH = bH;
    const int LL = bL < LW ? (1 << bL) : 0;
    const int HL = bH < LW ? (1 << bH) : 0;
    v.vL = bL >= LW ? (size_t(1) << (bL - LW)) : 0;
    v.vH = bH >= LW ? (size_t(1) << (bH - LW)) : 0;
    for (int kv = 0; kv < 4; ++kv)
        for (int d = 0; d < 4; ++d)
            for (int l = 0; l < W; ++l) {
                const int k0 = v.vL ? (kv & 1) : ((l & LL) ? 1 : 0);
                const int k1 = v.vH ? ((kv >> 1) & 1) : ((l & HL) ? 1 : 0);
                const int k = k0 + 2 * k1;
                const bool valid = !(((kv & 1) && !v.vL) || ((kv & 2) && !v.vH));
                const cd c = valid ? M[k * 4 + (k ^ d)] : cd(0);
                v.cr[kv][d][l] = R(c.real());
                v.ci[kv][d][l] = R(c.imag());
                if (c != cd(0)) v.term[d] = true;
            }

    // Detect specialized ultra-fast 2q kernels (CX, RXX)
    auto near = [](cd a, cd b) { return std::abs(a - b) < 1e-14; };
    if (o.k == Kind::CTL2 && near(o.m[0], 0) && near(o.m[1], 1) && near(o.m[2], 1) && near(o.m[3], 0)) {
        if (bH >= LW && bL >= LW) { v.fn = vk_cx_vec_vec<R>; return v; }
        if (bH >= LW && bL < LW) {
            if (LL == 1) { v.fn = vk_cx_vec_lane<R, 1>; return v; }
            if (LL == 2) { v.fn = vk_cx_vec_lane<R, 2>; return v; }
            if (LL == 4) { v.fn = vk_cx_vec_lane<R, 4>; return v; }
            if constexpr (W > 8) if (LL == 8) { v.fn = vk_cx_vec_lane<R, 8>; return v; }
        }
    }
    if (o.k == Kind::G2 && std::abs(M[0].imag()) < 1e-14 && std::abs(M[3].real()) < 1e-14) {
        const double c = M[0].real(), s = -M[3].imag();
        bool is_rxx = true;
        for (int r = 0; r < 4; ++r)
            for (int cc = 0; cc < 4; ++cc) {
                cd want = (r == cc) ? cd(c, 0) : (r + cc == 3) ? cd(0, -s) : cd(0, 0);
                if (!near(M[r * 4 + cc], want)) is_rxx = false;
            }
        if (is_rxx) {
            v.p0 = R(c); v.p1 = R(s);
            if (bL >= LW && bH >= LW) { v.fn = vk_rxx_vec_vec<R>; return v; }
            if (bL < LW && bH < LW) {
                const int X = LL | HL;
                if (X == 3) { v.fn = vk_rxx_lanes<R, 3>; return v; }
                if (X == 5) { v.fn = vk_rxx_lanes<R, 5>; return v; }
                if (X == 6) { v.fn = vk_rxx_lanes<R, 6>; return v; }
                if constexpr (W > 8) {
                    if (X == 9)  { v.fn = vk_rxx_lanes<R, 9>;  return v; }
                    if (X == 10) { v.fn = vk_rxx_lanes<R, 10>; return v; }
                    if (X == 12) { v.fn = vk_rxx_lanes<R, 12>; return v; }
                }
            }
        }
    }

    v.fn = pick_k2<R>(LL, HL);
    if (!v.fn) die("internal: no 2q vector kernel");
    return v;
}

// Compensated fp64 reduction of norm & qubit-0 density matrix (zero fp32 accumulation bias even at 36q! — fixes Aer #2535)
template <class R>
void reduce_block_q0(const R* __restrict re, const R* __restrict im, size_t M, double out4[4]) {
    if constexpr (sizeof(R) == 8) {
        using S = Simd<double>;
        constexpr int W = 8;
        alignas(64) double acc_p0[W] = {}, acc_re[W] = {}, acc_im[W] = {};
        auto vp0 = S::zero(), vre = S::zero(), vim = S::zero();
        for (size_t i = 0; i < M; i += W) {
            auto r = S::load(re + i), x = S::load(im + i);
            vp0 = S::add(vp0, S::fmadd(r, r, S::mul(x, x)));
            auto rs = S::template xshuf<1>(r);
            auto xs = S::template xshuf<1>(x);
            vre = S::fmadd(r, rs, S::fmadd(x, xs, vre));
            vim = S::fnmadd(r, xs, S::fmadd(x, rs, vim));
        }
        S::store(acc_p0, vp0); S::store(acc_re, vre); S::store(acc_im, vim);
        double s0 = 0, s1 = 0, sr = 0, si = 0;
        for (int l = 0; l < W; l += 2) {
            s0 += acc_p0[l]; s1 += acc_p0[l + 1]; sr += acc_re[l]; si += acc_im[l];
        }
        out4[0] += s0; out4[1] += s1; out4[2] += sr; out4[3] += si;
    } else {
        // Float compute -> promote each 8-element half to AVX-512 double accumulators (zero fp32 drift!)
        using SD = Simd<double>;
        __m512d vp0 = SD::zero(), vre = SD::zero(), vim = SD::zero();
        for (size_t i = 0; i < M; i += 8) {
            __m512d r = _mm512_cvtps_pd(_mm256_load_ps(re + i));
            __m512d x = _mm512_cvtps_pd(_mm256_load_ps(im + i));
            vp0 = SD::add(vp0, SD::fmadd(r, r, SD::mul(x, x)));
            __m512d rs = SD::template xshuf<1>(r);
            __m512d xs = SD::template xshuf<1>(x);
            vre = SD::fmadd(r, rs, SD::fmadd(x, xs, vre));
            vim = SD::fnmadd(r, xs, SD::fmadd(x, rs, vim));
        }
        alignas(64) double acc_p0[8], acc_re[8], acc_im[8];
        SD::store(acc_p0, vp0); SD::store(acc_re, vre); SD::store(acc_im, vim);
        double s0 = 0, s1 = 0, sr = 0, si = 0;
        for (int l = 0; l < 8; l += 2) {
            s0 += acc_p0[l]; s1 += acc_p0[l + 1]; sr += acc_re[l]; si += acc_im[l];
        }
        out4[0] += s0; out4[1] += s1; out4[2] += sr; out4[3] += si;
    }
}

template <class R>
void observe_block(const R* __restrict re, const R* __restrict im, size_t M, const Op& o, double* acc) {
    const int dim = o.obs_n == 1 ? 2 : 4;
    size_t off[4];
    if (o.obs_n == 1) { off[0] = 0; off[1] = size_t(1) << o.obs_q[0]; }
    else { size_t a = size_t(1) << o.obs_q[0], b = size_t(1) << o.obs_q[1]; off[0] = 0; off[1] = a; off[2] = b; off[3] = a | b; }
    u64 omask = 0;
    for (int i = 0; i < o.obs_n; ++i) omask |= u64(1) << o.obs_q[i];
    constexpr int LN = 8;
    double lane[LN][32] = {};
    size_t cnt = 0;
    for (u64 base = 0; base < M; base = ((base | omask) + 1) & ~omask) {
        double ar[4], ai[4];
        for (int x = 0; x < dim; ++x) { ar[x] = double(re[base + off[x]]); ai[x] = double(im[base + off[x]]); }
        double* L = lane[cnt & (LN - 1)];
        for (int x = 0; x < dim; ++x)
            for (int y = 0; y < dim; ++y) {
                L[2 * (x * dim + y)] += ar[x] * ar[y] + ai[x] * ai[y];
                L[2 * (x * dim + y) + 1] += ai[x] * ar[y] - ar[x] * ai[y];
            }
        ++cnt;
    }
    for (int l = 0; l < LN; ++l)
        for (int k = 0; k < 2 * dim * dim; ++k) acc[k] += lane[l][k];
}

double entropy_bits(const double* rho, int dim) {
    const int D = 2 * dim;
    double a[8][8];
    for (int i = 0; i < dim; ++i)
        for (int j = 0; j < dim; ++j) {
            double re = rho[2 * (i * dim + j)], im = rho[2 * (i * dim + j) + 1];
            a[i][j] = re; a[i + dim][j + dim] = re; a[i][j + dim] = -im; a[i + dim][j] = im;
        }
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0;
        for (int i = 0; i < D; ++i) for (int j = i + 1; j < D; ++j) off += a[i][j] * a[i][j];
        if (off < 1e-30) break;
        for (int p = 0; p < D; ++p)
            for (int q = p + 1; q < D; ++q) {
                if (std::fabs(a[p][q]) < 1e-300) continue;
                double th = (a[q][q] - a[p][p]) / (2 * a[p][q]);
                double t = (th >= 0 ? 1.0 : -1.0) / (std::fabs(th) + std::sqrt(th * th + 1));
                double c = 1 / std::sqrt(t * t + 1), s = t * c;
                for (int k = 0; k < D; ++k) {
                    double akp = a[k][p], akq = a[k][q];
                    a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq;
                }
                for (int k = 0; k < D; ++k) {
                    double apk = a[p][k], aqk = a[q][k];
                    a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk;
                }
            }
    }
    double S = 0;
    for (int i = 0; i < D; ++i) { double l = a[i][i]; if (l > 1e-300) S -= l * std::log2(l); }
    return S / 2;
}

// Explicit template instantiations for clean multi-TU compilation (GCC/Clang/FTLC)
#define INST_KERNELS(R) \
    template VOp2<R> make_vop2<R>(const Op&); \
    template void vk_scale<R>(R* __restrict, R* __restrict, size_t, cd); \
    template void vk_materialize<R>(R* __restrict, R* __restrict, size_t, const R* __restrict, const R* __restrict, cd); \
    template void vk_apply_factored_phase<R>(R* __restrict, R* __restrict, size_t, const R* __restrict, const R* __restrict, const cd*, size_t, size_t); \
    template void vk_d1<R>(R* __restrict, R* __restrict, size_t, int, cd, cd); \
    template void vk_d2_local<R>(R* __restrict, R* __restrict, size_t, int, int, const cd*); \
    template void vk_g1<R>(R* __restrict, R* __restrict, size_t, int, const cd*); \
    template void vk_g1_pair<R>(R* __restrict, R* __restrict, size_t, int, const cd*, int, const cd*); \
    template void vk_g1_lanes_fused<R>(R* __restrict, R* __restrict, size_t, int, const cd[4][4]); \
    template void reduce_block_q0<R>(const R* __restrict, const R* __restrict, size_t, double[4]); \
    template void observe_block<R>(const R* __restrict, const R* __restrict, size_t, const Op&, double*);

INST_KERNELS(double)
INST_KERNELS(float)

} // namespace qsim
