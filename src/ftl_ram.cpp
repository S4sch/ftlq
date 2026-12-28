#include "ftlq/ftl_ram.hpp"
#include "ftlq/modules.hpp"
#include "ftlq/pool.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <sys/resource.h>

namespace qsim {

static inline __m512d vabs_pd(__m512d v) {
    const __m512i mask = _mm512_set1_epi64(0x7fffffffffffffffLL);
    return _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(v), mask));
}

static inline __m512 vabs_ps(__m512 v) {
    const __m512i mask = _mm512_set1_epi32(0x7fffffff);
    return _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), mask));
}

static inline double tile_max_abs_64(const double* __restrict sr, const double* __restrict si) {
    __m512d m0 = _mm512_setzero_pd(), m1 = _mm512_setzero_pd();
    __m512d m2 = _mm512_setzero_pd(), m3 = _mm512_setzero_pd();
    for (size_t e = 0; e < 64; e += 16) {
        m0 = _mm512_max_pd(m0, vabs_pd(_mm512_load_pd(sr + e)));
        m1 = _mm512_max_pd(m1, vabs_pd(_mm512_load_pd(si + e)));
        m2 = _mm512_max_pd(m2, vabs_pd(_mm512_load_pd(sr + e + 8)));
        m3 = _mm512_max_pd(m3, vabs_pd(_mm512_load_pd(si + e + 8)));
    }
    __m512d vmax = _mm512_max_pd(_mm512_max_pd(m0, m1), _mm512_max_pd(m2, m3));
    alignas(64) double t[8];
    _mm512_store_pd(t, vmax);
    double mx = t[0];
    for (int i = 1; i < 8; ++i) if (t[i] > mx) mx = t[i];
    return mx;
}

static inline float tile_max_abs_64_f(const float* __restrict sr, const float* __restrict si) {
    __m512 m0 = _mm512_max_ps(vabs_ps(_mm512_load_ps(sr + 0)),  vabs_ps(_mm512_load_ps(si + 0)));
    __m512 m1 = _mm512_max_ps(vabs_ps(_mm512_load_ps(sr + 16)), vabs_ps(_mm512_load_ps(si + 16)));
    __m512 m2 = _mm512_max_ps(vabs_ps(_mm512_load_ps(sr + 32)), vabs_ps(_mm512_load_ps(si + 32)));
    __m512 m3 = _mm512_max_ps(vabs_ps(_mm512_load_ps(sr + 48)), vabs_ps(_mm512_load_ps(si + 48)));
    __m512 vmax = _mm512_max_ps(_mm512_max_ps(m0, m1), _mm512_max_ps(m2, m3));
    alignas(64) float t[16];
    _mm512_store_ps(t, vmax);
    float mx = t[0];
    for (int i = 1; i < 16; ++i) if (t[i] > mx) mx = t[i];
    return mx;
}

// ---------------------------------------------------------------- Shared L1-Fused Pass Executor
// Fuses factored diagonals (ph_lo * ph_hi) + low-bit G1s (b < lo_bits) inside 4 KiB L1d-resident tiles,
// fuses lane-bit G1s (b < LW) in ZMM registers, and pair-fuses high-bit G1s (vk_g1_pair)!

template <class R>
void exec_pass_fused(R* __restrict re, R* __restrict im, size_t M, int lo_bits, u64 base, u64 ch,
                     const Pass& p, const std::vector<VOp2<R>>& pv2,
                     std::vector<std::vector<double>>& obs_acc, const std::vector<int>& obs_dim) {
    constexpr int LW = Simd<R>::LW;
    const size_t n_lo = size_t(1) << lo_bits;
    const size_t n_hi = M >> lo_bits;

    alignas(64) R lor[512], loi[512];
    cd ph_lo[512], ph_hi[256];
    bool phase_dirty = false, lo_dirty = false, hi_dirty = false;
    cd blk_phase(1.0, 0.0);

    // Queued batch of commuting 1-qubit G1 gates on distinct local buffer bits
    u64 g1_mask = 0;
    int g1_count = 0;
    int g1_bits[24];
    cd g1_mats[24][4];

    auto ensure_t = [&]() {
        if (!lo_dirty) { for (size_t i = 0; i < n_lo; ++i) ph_lo[i] = cd(1, 0); lo_dirty = true; }
        if (!hi_dirty) { for (size_t i = 0; i < n_hi; ++i) ph_hi[i] = cd(1, 0); hi_dirty = true; }
    };

    auto flush_all = [&]() {
        const bool has_phase = phase_dirty || (blk_phase.real() != 1.0 || blk_phase.imag() != 0.0);
        if (!has_phase && g1_count == 0) return;

        // Partition queued G1s into: lane bits (< LW), low vector bits (LW..lo_bits-1), high bits (>= lo_bits)
        int lane_mask = 0;
        cd lane_mats[4][4] = {};
        int low_vec_n = 0, low_vec_b[16];
        const cd* low_vec_m[16];
        int hi_vec_n = 0, hi_vec_b[24];
        const cd* hi_vec_m[24];

        for (int k = 0; k < g1_count; ++k) {
            const int b = g1_bits[k];
            if (b < LW) {
                lane_mask |= (1 << b);
                for (int j = 0; j < 4; ++j) lane_mats[b][j] = g1_mats[k][j];
            } else if (b < lo_bits) {
                low_vec_b[low_vec_n] = b;
                low_vec_m[low_vec_n] = g1_mats[k];
                ++low_vec_n;
            } else {
                hi_vec_b[hi_vec_n] = b;
                hi_vec_m[hi_vec_n] = g1_mats[k];
                ++hi_vec_n;
            }
        }

        // Phase + low-bit G1s fused per 4 KiB L1d tile!
        const bool any_low = (lane_mask != 0) || (low_vec_n > 0);
        if (has_phase || any_low) {
            if (phase_dirty) {
                if (blk_phase.real() != 1.0 || blk_phase.imag() != 0.0) {
                    for (size_t i = 0; i < n_hi; ++i) ph_hi[i] *= blk_phase;
                    blk_phase = cd(1, 0);
                }
                for (size_t i = 0; i < n_lo; ++i) { lor[i] = R(ph_lo[i].real()); loi[i] = R(ph_lo[i].imag()); }
            }
            for (size_t hi = 0; hi < n_hi; ++hi) {
                R* __restrict tr = re + hi * n_lo;
                R* __restrict ti = im + hi * n_lo;
                if (phase_dirty) {
                    vk_apply_factored_phase<R>(tr, ti, n_lo, lor, loi, &ph_hi[hi], n_lo, 1);
                } else if (blk_phase.real() != 1.0 || blk_phase.imag() != 0.0) {
                    vk_scale<R>(tr, ti, n_lo, blk_phase);
                }
                if (lane_mask) vk_g1_lanes_fused<R>(tr, ti, n_lo, lane_mask, lane_mats);
                int idx = 0;
                for (; idx + 1 < low_vec_n; idx += 2) {
                    vk_g1_pair<R>(tr, ti, n_lo, low_vec_b[idx], low_vec_m[idx], low_vec_b[idx + 1], low_vec_m[idx + 1]);
                }
                if (idx < low_vec_n) vk_g1<R>(tr, ti, n_lo, low_vec_b[idx], low_vec_m[idx]);
            }
            blk_phase = cd(1, 0);
            phase_dirty = lo_dirty = hi_dirty = false;
        }

        // High-bit G1s: pair-fused across L2 (2x fewer L2 passes, zero register spills!)
        int idx = 0;
        for (; idx + 1 < hi_vec_n; idx += 2) {
            vk_g1_pair<R>(re, im, M, hi_vec_b[idx], hi_vec_m[idx], hi_vec_b[idx + 1], hi_vec_m[idx + 1]);
        }
        if (idx < hi_vec_n) vk_g1<R>(re, im, M, hi_vec_b[idx], hi_vec_m[idx]);

        g1_mask = 0;
        g1_count = 0;
    };

    auto apply_d1_f = [&](int b, cd d0, cd d1) {
        ensure_t(); phase_dirty = true;
        if (b < lo_bits) { size_t msk = size_t(1) << b; for (size_t i = 0; i < n_lo; ++i) ph_lo[i] *= (i & msk) ? d1 : d0; }
        else { size_t msk = size_t(1) << (b - lo_bits); for (size_t i = 0; i < n_hi; ++i) ph_hi[i] *= (i & msk) ? d1 : d0; }
    };

    for (size_t oi = 0; oi < p.ops.size(); ++oi) {
        const Op& o = p.ops[oi];
        if (o.k == Kind::D1) {
            if (g1_count > 0) flush_all();
            if (o.bq[0] < 0) blk_phase *= o.m[(base >> o.gq[0]) & 1ULL];
            else if (n_hi <= 256) apply_d1_f(o.bq[0], o.m[0], o.m[1]);
            else { flush_all(); vk_d1<R>(re, im, M, o.bq[0], o.m[0], o.m[1]); }
        } else if (o.k == Kind::D2) {
            if (g1_count > 0) flush_all();
            if (o.bq[0] < 0 && o.bq[1] < 0)
                blk_phase *= o.m[(((base >> o.gq[0]) & 1ULL) << 1) | ((base >> o.gq[1]) & 1ULL)];
            else if (o.bq[0] < 0 && o.bq[1] >= 0) {
                int hv = int((base >> o.gq[0]) & 1ULL);
                if (n_hi <= 256) apply_d1_f(o.bq[1], o.m[hv * 2], o.m[hv * 2 + 1]);
                else { flush_all(); vk_d1<R>(re, im, M, o.bq[1], o.m[hv * 2], o.m[hv * 2 + 1]); }
            } else if (o.bq[0] >= 0 && o.bq[1] < 0) {
                int lv = int((base >> o.gq[1]) & 1ULL);
                if (n_hi <= 256) apply_d1_f(o.bq[0], o.m[lv], o.m[2 + lv]);
                else { flush_all(); vk_d1<R>(re, im, M, o.bq[0], o.m[lv], o.m[2 + lv]); }
            } else {
                int bh = o.bq[0], bl = o.bq[1];
                if (n_hi <= 256 && bh < lo_bits && bl < lo_bits) {
                    ensure_t(); phase_dirty = true;
                    size_t mh = size_t(1) << bh, ml = size_t(1) << bl;
                    for (size_t i = 0; i < n_lo; ++i) ph_lo[i] *= o.m[((i & mh) ? 2 : 0) | ((i & ml) ? 1 : 0)];
                } else if (n_hi <= 256 && bh >= lo_bits && bl >= lo_bits) {
                    ensure_t(); phase_dirty = true;
                    size_t mh = size_t(1) << (bh - lo_bits), ml = size_t(1) << (bl - lo_bits);
                    for (size_t i = 0; i < n_hi; ++i) ph_hi[i] *= o.m[((i & mh) ? 2 : 0) | ((i & ml) ? 1 : 0)];
                } else {
                    flush_all(); vk_d2_local<R>(re, im, M, bh, bl, o.m);
                }
            }
        } else if (o.k == Kind::G1) {
            const int b = o.q[0];
            if ((g1_mask & (u64(1) << b)) || g1_count >= 24) flush_all();
            g1_mask |= (u64(1) << b);
            g1_bits[g1_count] = b;
            for (int j = 0; j < 4; ++j) g1_mats[g1_count][j] = o.m[j];
            ++g1_count;
        } else if (o.k == Kind::OBS) {
            flush_all();
            double* acc = &obs_acc[static_cast<size_t>(o.obs_id)][ch * 2 * size_t(obs_dim[static_cast<size_t>(o.obs_id)] * obs_dim[static_cast<size_t>(o.obs_id)])];
            observe_block<R>(re, im, M, o, acc);
        } else {
            flush_all();
            pv2[oi].fn(re, im, M, pv2[oi]);
        }
    }
    flush_all();
}

template void exec_pass_fused<double>(double* __restrict, double* __restrict, size_t, int, u64, u64, const Pass&, const std::vector<VOp2<double>>&, std::vector<std::vector<double>>&, const std::vector<int>&);
template void exec_pass_fused<float>(float* __restrict, float* __restrict, size_t, int, u64, u64, const Pass&, const std::vector<VOp2<float>>&, std::vector<std::vector<double>>&, const std::vector<int>&);

// ---------------------------------------------------------------- BFP-32 codec (8.125 B/amp, ~9.3 decimal digits)

void bfp32_gather_run(const int32_t* __restrict data, const double* __restrict scales,
                      u64 amp_off, size_t RL, double* __restrict re, double* __restrict im) {
    for (size_t base = 0; base < RL; base += BFP_TILE) {
        const u64 tile = (amp_off + base) >> BFP_TILE_SHIFT;
        const __m512d vsc = _mm512_set1_pd(scales[tile]);
        const int32_t* src = data + ((amp_off + base) << 1);
        double* dr = re + base;
        double* di = im + base;
        for (size_t e = 0; e < BFP_TILE; e += 8) {
            __m256i ir = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + 2 * e));
            __m256i ii = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + 2 * e + 8));
            _mm512_store_pd(dr + e, _mm512_mul_pd(_mm512_cvtepi32_pd(ir), vsc));
            _mm512_store_pd(di + e, _mm512_mul_pd(_mm512_cvtepi32_pd(ii), vsc));
        }
    }
}

void bfp32_scatter_run(int32_t* __restrict data, double* __restrict scales,
                       u64 amp_off, size_t RL, const double* __restrict re, const double* __restrict im, bool stream) {
    constexpr double QMAX = 2147483000.0;
    for (size_t base = 0; base < RL; base += BFP_TILE) {
        const double* sr = re + base;
        const double* si = im + base;
        const double mx = tile_max_abs_64(sr, si);
        const u64 tile = (amp_off + base) >> BFP_TILE_SHIFT;
        scales[tile] = mx / QMAX;
        const __m512d vinv = _mm512_set1_pd((mx > 0.0) ? (QMAX / mx) : 0.0);
        int32_t* dst = data + ((amp_off + base) << 1);
        for (size_t e = 0; e < BFP_TILE; e += 8) {
            __m256i qr = _mm512_cvtpd_epi32(_mm512_mul_pd(_mm512_load_pd(sr + e), vinv));
            __m256i qi = _mm512_cvtpd_epi32(_mm512_mul_pd(_mm512_load_pd(si + e), vinv));
            __m512i z = _mm512_inserti64x4(_mm512_castsi256_si512(qr), qi, 1);
            if (stream) _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + 2 * e), z);
            else        _mm512_store_si512(reinterpret_cast<__m512i*>(dst + 2 * e), z);
        }
    }
}

// ---------------------------------------------------------------- BFP-24 codec (6.125 B/amp, ~7.2-10 digits, 36q on Socket 1!)
// Each AoSoA-8 chunk (8 amplitudes) = 24 bytes signed int24 re + 24 bytes signed int24 im = 48 bytes (6.0 B/amp).

static inline __m256i unpack8_i24(const uint8_t* p) {
    const __m128i shuf = _mm_setr_epi8(-1, 0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11);
    __m128i lo = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)), shuf);
    __m128i hi = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 12)), shuf);
    __m256i v = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
    return _mm256_srai_epi32(v, 8);
}

// Pure SIMD pack (writes 28 bytes: 24 payload + 4 zero pad overwritten by next chunk inside same tile)
static inline void pack8_i24_fast(uint8_t* p, __m256i v) {
    const __m128i shuf = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
    __m128i lo = _mm_shuffle_epi8(_mm256_castsi256_si128(v), shuf);
    __m128i hi = _mm_shuffle_epi8(_mm256_extracti128_si256(v, 1), shuf);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p), lo);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p + 12), hi);
}

// Exact 24-byte pack for the final chunk of each 64-amp tile (zero cross-tile overlap -> 100% thread-safe!)
static inline void pack8_i24_exact(uint8_t* p, __m256i v) {
    const __m128i shuf = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
    __m128i lo = _mm_shuffle_epi8(_mm256_castsi256_si128(v), shuf);
    __m128i hi = _mm_shuffle_epi8(_mm256_extracti128_si256(v, 1), shuf);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p), lo);
    uint64_t b0 = static_cast<uint64_t>(_mm_cvtsi128_si64(hi));
    uint32_t b1 = static_cast<uint32_t>(_mm_extract_epi32(hi, 2));
    std::memcpy(p + 12, &b0, 8);
    std::memcpy(p + 20, &b1, 4);
}

void bfp24_gather_run(const uint8_t* __restrict data, const double* __restrict scales,
                      u64 amp_off, size_t RL, double* __restrict re, double* __restrict im) {
    for (size_t base = 0; base < RL; base += BFP_TILE) {
        const u64 tile = (amp_off + base) >> BFP_TILE_SHIFT;
        const __m512d vsc = _mm512_set1_pd(scales[tile]);
        const uint8_t* src = data + (amp_off + base) * 6;
        double* dr = re + base;
        double* di = im + base;
        for (size_t e = 0; e < BFP_TILE; e += 8) {
            __m256i ir = unpack8_i24(src + e * 6);
            __m256i ii = unpack8_i24(src + e * 6 + 24);
            _mm512_store_pd(dr + e, _mm512_mul_pd(_mm512_cvtepi32_pd(ir), vsc));
            _mm512_store_pd(di + e, _mm512_mul_pd(_mm512_cvtepi32_pd(ii), vsc));
        }
    }
}

void bfp24_scatter_run(uint8_t* __restrict data, double* __restrict scales,
                       u64 amp_off, size_t RL, const double* __restrict re, const double* __restrict im) {
    constexpr double QMAX = 8388600.0;  // signed 24-bit max (2^23 - 8)
    for (size_t base = 0; base < RL; base += BFP_TILE) {
        const double* sr = re + base;
        const double* si = im + base;
        const double mx = tile_max_abs_64(sr, si);
        const u64 tile = (amp_off + base) >> BFP_TILE_SHIFT;
        scales[tile] = mx / QMAX;
        const __m512d vinv = _mm512_set1_pd((mx > 0.0) ? (QMAX / mx) : 0.0);
        uint8_t* dst = data + (amp_off + base) * 6;
        for (size_t e = 0; e < BFP_TILE - 8; e += 8) {
            __m256i qr = _mm512_cvtpd_epi32(_mm512_mul_pd(_mm512_load_pd(sr + e), vinv));
            __m256i qi = _mm512_cvtpd_epi32(_mm512_mul_pd(_mm512_load_pd(si + e), vinv));
            pack8_i24_fast(dst + e * 6, qr);
            pack8_i24_fast(dst + e * 6 + 24, qi);
        }
        {
            constexpr size_t e = BFP_TILE - 8;
            __m256i qr = _mm512_cvtpd_epi32(_mm512_mul_pd(_mm512_load_pd(sr + e), vinv));
            __m256i qi = _mm512_cvtpd_epi32(_mm512_mul_pd(_mm512_load_pd(si + e), vinv));
            pack8_i24_fast(dst + e * 6, qr);
            pack8_i24_exact(dst + e * 6 + 24, qi);
        }
    }
}

// ---------------------------------------------------------------- BFP-16 codec (4.125 B/amp, 16-wide fp32 AVX-512 L2 + vmovntdq!)
// Each AoSoA-16 chunk (16 amplitudes) = 32B int16 re + 32B int16 im = 64B = 1 ZMM cache line!

void bfp16_gather_run_f(const int16_t* __restrict data, const double* __restrict scales,
                        u64 amp_off, size_t RL, float* __restrict re, float* __restrict im) {
    for (size_t base = 0; base < RL; base += BFP_TILE) {
        const u64 tile = (amp_off + base) >> BFP_TILE_SHIFT;
        const __m512 vsc = _mm512_set1_ps(static_cast<float>(scales[tile]));
        const int16_t* src = data + ((amp_off + base) << 1);
        float* dr = re + base;
        float* di = im + base;
        for (size_t e = 0; e < BFP_TILE; e += 16) {
            __m256i h16r = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + 2 * e));
            __m256i h16i = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + 2 * e + 16));
            _mm512_store_ps(dr + e, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(h16r)), vsc));
            _mm512_store_ps(di + e, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(h16i)), vsc));
        }
    }
}

void bfp16_scatter_run_f(int16_t* __restrict data, double* __restrict scales,
                         u64 amp_off, size_t RL, const float* __restrict re, const float* __restrict im, bool stream) {
    constexpr float QMAX = 32766.0f;
    for (size_t base = 0; base < RL; base += BFP_TILE) {
        const float* sr = re + base;
        const float* si = im + base;
        const float mx = tile_max_abs_64_f(sr, si);
        const u64 tile = (amp_off + base) >> BFP_TILE_SHIFT;
        scales[tile] = double(mx) / double(QMAX);
        const __m512 vinv = _mm512_set1_ps((mx > 0.0f) ? (QMAX / mx) : 0.0f);
        int16_t* dst = data + ((amp_off + base) << 1);
        for (size_t e = 0; e < BFP_TILE; e += 16) {
            __m256i qr = _mm512_cvtsepi32_epi16(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_load_ps(sr + e), vinv)));
            __m256i qi = _mm512_cvtsepi32_epi16(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_load_ps(si + e), vinv)));
            __m512i z = _mm512_inserti64x4(_mm512_castsi256_si512(qr), qi, 1);
            if (stream) _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + 2 * e), z);
            else        _mm512_store_si512(reinterpret_cast<__m512i*>(dst + 2 * e), z);
        }
    }
}

// ---------------------------------------------------------------- FTL-RAM BFP simulation engine

static double mem_available_gib_bfp() {
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256]; double v = -1;
    while (std::fgets(line, sizeof line, f))
        if (std::strncmp(line, "MemAvailable:", 13) == 0) { v = std::atof(line + 13) / (1024.0 * 1024.0); break; }
    std::fclose(f);
    return v;
}

template <int MODE, class R>
static int simulate_bfp_impl(const Circuit& c, const Options& opt, StorageMode mode) {
    const double t0 = now_s();
    const int n = c.n;
    if (n < BFP_TILE_SHIFT || n > 40) die("BFP mode requires qubit count in 6..40");

    const u64 N = u64(1) << n;
    const u64 ntiles = N >> BFP_TILE_SHIFT;
    constexpr size_t BYTES_PER_AMP = (MODE == 2) ? 8 : (MODE == 3) ? 6 : 4;
    const size_t data_bytes = size_t(N) * BYTES_PER_AMP + 64;  // +64B safe SIMD load padding
    const size_t scale_bytes = size_t(ntiles) * sizeof(double);
    const size_t total_bytes = data_bytes + scale_bytes;
    const double gib = double(total_bytes) / double(u64(1) << 30);

    ProductInit pinit;
    std::vector<Op> ops = extract_prefix_and_fuse(c, opt.fuse, opt.prefix, pinit);
    const int K = std::min(std::max(opt.block, BFP_TILE_SHIFT + 2), n);
    const int lowb_eff = std::max(BFP_TILE_SHIFT, std::min(opt.lowb, std::max(BFP_TILE_SHIFT, K - 2)));
    std::vector<Pass> passes = plan_passes(n, ops, K, lowb_eff, opt.reorder, opt.nonlocal_diag);

    std::vector<std::vector<VOp2<R>>> vops2(passes.size());
    for (size_t i = 0; i < passes.size(); ++i) {
        vops2[i].resize(passes[i].ops.size());
        for (size_t j = 0; j < passes[i].ops.size(); ++j) {
            const Op& o = passes[i].ops[j];
            if (o.k == Kind::SUB2 || o.k == Kind::CTL2 || o.k == Kind::G2) vops2[i][j] = make_vop2<R>(o);
        }
    }

    int nobs = 0;
    for (const Op& o : ops) if (o.k == Kind::OBS) ++nobs;
    std::vector<int> obs_dim(static_cast<size_t>(nobs), 2);
    for (const Op& o : ops) if (o.k == Kind::OBS) obs_dim[static_cast<size_t>(o.obs_id)] = o.obs_n == 1 ? 2 : 4;

    const bool do_numa = opt.numa_split && n >= 16;
    std::vector<int> cpus = do_numa ? dual_socket_cpus() : affinity_cpus();
    int T = opt.threads > 0 ? opt.threads : int(cpus.size());
    if (do_numa && T > 1) T &= ~1;
    if (T < 1) T = 1;
    constexpr u64 CHUNKS = 1024;
    const size_t bufN = size_t(1) << K;
    const size_t buf_bytes = (bufN * sizeof(R) + 63) / 64 * 64;

    {
        const double need = (double(total_bytes) + 2.0 * T * double(buf_bytes)) / double(u64(1) << 30);
        if (need > 8.0) {
            const double avail = mem_available_gib_bfp();
            if (avail < 0 || avail - need < opt.min_free_gib) {
                std::fprintf(stderr, "qsim (%s): refused: needs %.1f GiB, MemAvailable %.1f GiB (min_free %.0f GiB)\n",
                             storage_mode_name(mode), need, avail, opt.min_free_gib);
                return 3;
            }
        }
    }

    size_t page_b1 = 0, map_b1 = 0, page_b2 = 0, map_b2 = 0;
    size_t page_b1_hi = 0, map_b1_hi = 0, page_b2_hi = 0, map_b2_hi = 0;
    bool htlb1 = false, htlb2 = false, htlb1_hi = false, htlb2_hi = false;
    void* g_raw = nullptr;
    void* g_raw1 = nullptr;
    double* g_scales = nullptr;
    double* g_scales1 = nullptr;
    const u64 half_N = N >> 1;
    if (do_numa) {
        const size_t half_data = size_t(half_N) * BYTES_PER_AMP + 64;
        const size_t half_scale = size_t(ntiles >> 1) * sizeof(double);
        g_raw     = alloc_state_numa(half_data,  0, page_b1,    htlb1,    map_b1);
        g_scales  = static_cast<double*>(alloc_state_numa(half_scale, 0, page_b2,    htlb2,    map_b2));
        g_raw1    = alloc_state_numa(half_data,  1, page_b1_hi, htlb1_hi, map_b1_hi);
        g_scales1 = static_cast<double*>(alloc_state_numa(half_scale, 1, page_b2_hi, htlb2_hi, map_b2_hi));
    } else {
        g_raw    = alloc_state(data_bytes,  page_b1, htlb1, map_b1);
        g_scales = static_cast<double*>(alloc_state(scale_bytes, page_b2, htlb2, map_b2));
    }
    Pool pool(T, cpus, opt.pin);

    const Pass& p0 = passes[0];
    const size_t M0 = size_t(1) << p0.local.size();
    R* linit_re = static_cast<R*>(std::aligned_alloc(64, (M0 * sizeof(R) + 63) / 64 * 64));
    R* linit_im = static_cast<R*>(std::aligned_alloc(64, (M0 * sizeof(R) + 63) / 64 * 64));
    std::vector<int> p0_gq(p0.local.size(), -1);
    for (int q : p0.local) p0_gq[static_cast<size_t>(p0.bufbit[static_cast<size_t>(q)])] = q;
    {
        linit_re[0] = R(1.0); linit_im[0] = R(0.0);
        for (size_t b = 0; b < p0.local.size(); ++b) {
            const int gq = p0_gq[b];
            const cd a0 = pinit.amp[static_cast<size_t>(gq)][0], a1 = pinit.amp[static_cast<size_t>(gq)][1];
            const size_t half = size_t(1) << b;
            for (size_t i = 0; i < half; ++i) {
                cd v{double(linit_re[i]), double(linit_im[i])};
                cd v0 = v * a0, v1 = v * a1;
                linit_re[i] = R(v0.real()); linit_im[i] = R(v0.imag());
                linit_re[i + half] = R(v1.real()); linit_im[i + half] = R(v1.imag());
            }
        }
    }
    std::vector<int> p0_ext;
    for (int q = 0; q < n; ++q) if (p0.bufbit[static_cast<size_t>(q)] < 0) p0_ext.push_back(q);

    std::vector<R*> bre(static_cast<size_t>(T)), bim(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) {
        bre[static_cast<size_t>(t)] = static_cast<R*>(std::aligned_alloc(64, buf_bytes));
        bim[static_cast<size_t>(t)] = static_cast<R*>(std::aligned_alloc(64, buf_bytes));
    }
    std::vector<std::vector<double>> obs_acc(static_cast<size_t>(nobs));
    for (int i = 0; i < nobs; ++i) obs_acc[static_cast<size_t>(i)].assign(CHUNKS * 2 * size_t(obs_dim[static_cast<size_t>(i)] * obs_dim[static_cast<size_t>(i)]), 0.0);

    const bool need_state_after = (opt.dump != nullptr);
    const int reps = std::max(1, opt.repeats);
    double final_norm = 1.0;

    for (int rep = 0; rep < reps; ++rep) {
        const double tr0 = now_s();
        std::vector<double> fin(CHUNKS * 4, 0.0);
        for (int i = 0; i < nobs; ++i) std::fill(obs_acc[static_cast<size_t>(i)].begin(), obs_acc[static_cast<size_t>(i)].end(), 0.0);
        std::vector<double> pass_s;

        for (size_t pi = 0; pi < passes.size(); ++pi) {
            const Pass& p = passes[pi];
            const auto& pv2 = vops2[pi];
            const bool is_first = (pi == 0);
            const bool is_last = (pi + 1 == passes.size());
            const bool skip_scatter = is_last && !need_state_after;
            const bool use_nt = is_first && (MODE == 2 || MODE == 4);
            const double tp = now_s();
            const int m = int(p.local.size());
            const size_t M = size_t(1) << m;
            const u64 rest = (N - 1) & ~p.lmask;
            const u64 nb = u64(1) << (n - m);
            const u64 C = std::min<u64>(nb, CHUNKS);
            const int lo_bits = std::min(m, (sizeof(R) == 4) ? 9 : 8);
            const size_t RL = size_t(1) << p.r0;
            const size_t runs = p.runoff.size();

            pool.run([&](int t) {
                R* re = bre[static_cast<size_t>(t)];
                R* im = bim[static_cast<size_t>(t)];
                const u64 c0 = C * u64(t) / u64(T), c1 = C * u64(t + 1) / u64(T);
                for (u64 ch = c0; ch < c1; ++ch) {
                    const u64 b0 = nb * ch / C, b1 = nb * (ch + 1) / C;
                    double fin_ch[4] = {};
                    for (u64 blk = b0; blk < b1; ++blk) {
                        const u64 base = deposit(blk, rest);
                        if (is_first) {
                            cd ba(1.0, 0.0);
                            for (int q : p0_ext) ba *= pinit.amp[static_cast<size_t>(q)][(base >> q) & 1ULL];
                            vk_materialize<R>(re, im, M, linit_re, linit_im, ba);
                        } else {
                            for (size_t u = 0; u < runs; ++u) {
                                const u64 off = base + p.runoff[u];
                                const bool hi = do_numa && (off >= half_N);
                                const void* rp = hi ? g_raw1 : g_raw;
                                const double* sp = hi ? g_scales1 : g_scales;
                                const u64 lo = do_numa ? (off & (half_N - 1)) : off;
                                if constexpr (MODE == 2)
                                    bfp32_gather_run(static_cast<const int32_t*>(rp), sp, lo, RL, re + (u << p.r0), im + (u << p.r0));
                                else if constexpr (MODE == 3)
                                    bfp24_gather_run(static_cast<const uint8_t*>(rp), sp, lo, RL, re + (u << p.r0), im + (u << p.r0));
                                else
                                    bfp16_gather_run_f(static_cast<const int16_t*>(rp), sp, lo, RL, re + (u << p.r0), im + (u << p.r0));
                            }
                        }

                        exec_pass_fused<R>(re, im, M, lo_bits, base, ch, p, pv2, obs_acc, obs_dim);

                        if (is_last) reduce_block_q0<R>(re, im, M, fin_ch);
                        if (!skip_scatter) {
                            for (size_t u = 0; u < runs; ++u) {
                                const u64 off = base + p.runoff[u];
                                const bool hi = do_numa && (off >= half_N);
                                void* rp = hi ? g_raw1 : g_raw;
                                double* sp = hi ? g_scales1 : g_scales;
                                const u64 lo = do_numa ? (off & (half_N - 1)) : off;
                                if constexpr (MODE == 2)
                                    bfp32_scatter_run(static_cast<int32_t*>(rp), sp, lo, RL, re + (u << p.r0), im + (u << p.r0), use_nt);
                                else if constexpr (MODE == 3)
                                    bfp24_scatter_run(static_cast<uint8_t*>(rp), sp, lo, RL, re + (u << p.r0), im + (u << p.r0));
                                else
                                    bfp16_scatter_run_f(static_cast<int16_t*>(rp), sp, lo, RL, re + (u << p.r0), im + (u << p.r0), use_nt);
                            }
                        }
                    }
                    if (is_last) for (int k = 0; k < 4; ++k) fin[ch * 4 + size_t(k)] = fin_ch[k];
                }
                if (use_nt) _mm_sfence();
            });
            pass_s.push_back(now_s() - tp);
        }

        double rho[4] = {};
        for (u64 ch = 0; ch < CHUNKS; ++ch) for (int k = 0; k < 4; ++k) rho[k] += fin[ch * 4 + size_t(k)];
        const double norm = rho[0] + rho[1];
        final_norm = norm;
        double rho_e[8] = {rho[0]/norm, 0, rho[2]/norm, rho[3]/norm, rho[2]/norm, -rho[3]/norm, rho[1]/norm, 0};
        const double tr1 = now_s();

        if (rep == reps - 1) {
            for (int i = 0; i < nobs; ++i) {
                const int dim = obs_dim[static_cast<size_t>(i)];
                double r[32] = {};
                for (u64 ch = 0; ch < CHUNKS; ++ch)
                    for (int k = 0; k < 2 * dim * dim; ++k) r[k] += obs_acc[static_cast<size_t>(i)][ch * 2 * size_t(dim * dim) + size_t(k)];
                double tr = 0; for (int x = 0; x < dim; ++x) tr += r[2 * (x * dim + x)];
                for (int k = 0; k < 2 * dim * dim; ++k) r[k] /= tr;
                std::printf("{\"step\":%d,\"dim\":%d,\"trace\":%.17g,\"p1\":%.17g,\"entropy_bits\":%.17g,\"rho\":[", i + 1, dim, tr,
                            dim == 2 ? r[6] : r[2 * 5] + r[2 * 15], entropy_bits(r, dim));
                for (int k = 0; k < 2 * dim * dim; ++k) std::printf("%s%.17g", k ? "," : "", r[k]);
                std::printf("]}\n");
            }
        }

        if (rep == reps - 1 && opt.dump) {
            FILE* f = std::fopen(opt.dump, "wb");
            if (!f) die("cannot write dump '%s'", opt.dump);
            constexpr size_t B = 1 << 16;
            std::vector<R> tmp_re(B), tmp_im(B);
            std::vector<double> stage(2 * B);
            for (u64 i = 0; i < N; i += B) {
                const size_t cnt = size_t(std::min<u64>(B, N - i));
                const bool hi = do_numa && (i >= half_N);
                const void* rp = hi ? g_raw1 : g_raw;
                const double* sp = hi ? g_scales1 : g_scales;
                const u64 lo = do_numa ? (i & (half_N - 1)) : i;
                if constexpr (MODE == 2) bfp32_gather_run(static_cast<const int32_t*>(rp), sp, lo, cnt, tmp_re.data(), tmp_im.data());
                else if constexpr (MODE == 3) bfp24_gather_run(static_cast<const uint8_t*>(rp), sp, lo, cnt, tmp_re.data(), tmp_im.data());
                else bfp16_gather_run_f(static_cast<const int16_t*>(rp), sp, lo, cnt, tmp_re.data(), tmp_im.data());
                for (size_t k = 0; k < cnt; ++k) { stage[2 * k] = double(tmp_re[k]); stage[2 * k + 1] = double(tmp_im[k]); }
                if (std::fwrite(stage.data(), sizeof(double), 2 * cnt, f) != 2 * cnt) die("short dump write");
            }
            std::fclose(f);
        }

        std::printf("{\"run\":%d,\"warm\":%s,\"n\":%d,\"storage\":\"%s\",\"compute\":\"%s\",\"compiler\":\"%s\",\"threads\":%d,\"numa_split\":%s,\"passes\":%zu,\"block_qubits\":%d,\"hugetlb\":%s,\"state_gib\":%.3f,\"seconds_run\":%.6f,\"seconds_total\":%.6f,\"norm\":%.17g,\"p1_emitter\":%.17g,\"s_emitter_bits\":%.17g,\"pass_seconds\":[",
                    rep + 1, rep > 0 ? "true" : "false", n, storage_mode_name(mode), (sizeof(R) == 8 ? "fp64" : "fp32"), QSIM_COMPILER, T, do_numa ? "true" : "false", passes.size(), K,
                    htlb1 ? "true" : "false", gib, tr1 - tr0, now_s() - t0, norm, rho_e[6], entropy_bits(rho_e, 2));
        for (size_t k = 0; k < pass_s.size(); ++k) std::printf("%s%.4f", k ? "," : "", pass_s[k]);
        std::printf("]}\n");
        std::fflush(stdout);
    }

    std::free(linit_re); std::free(linit_im);
    for (int t = 0; t < T; ++t) { std::free(bre[static_cast<size_t>(t)]); std::free(bim[static_cast<size_t>(t)]); }
    munmap(g_raw, map_b1);
    munmap(g_scales, map_b2);
    if (g_raw1) munmap(g_raw1, map_b1_hi);
    if (g_scales1) munmap(g_scales1, map_b2_hi);
    const double tol = (MODE == 2) ? 1e-6 : (MODE == 3) ? 1e-4 : 5e-3;
    if (!(std::fabs(final_norm - 1.0) < tol)) {
        std::fprintf(stderr, "qsim (%s): FAILED norm %.17g\n", storage_mode_name(mode), final_norm);
        return 4;
    }
    return 0;
}

int simulate_bfp(const Circuit& c, const Options& opt, StorageMode mode) {
    if (mode == StorageMode::BFP32) return simulate_bfp_impl<2, double>(c, opt, mode);
    if (mode == StorageMode::BFP24) return simulate_bfp_impl<3, double>(c, opt, mode);
    if (mode == StorageMode::BFP16) return simulate_bfp_impl<4, float>(c, opt, mode);
    die("simulate_bfp called with non-BFP mode");
}

// ---------------------------------------------------------------- FTL-ADP: Tile-Adaptive Dynamic Precision
// Per 64-amplitude tile, automatically activates ONLY the precision actually needed:
//   TAG_ZERO  (0): All 64 amps == 0.0        -> 0 bytes DRAM touched, 100% exact!
//   TAG_CONST (1): All 64 amps identical     -> 16 bytes exact fp64 (16x less DRAM), 100% exact!
//   TAG_BFP16 (2): Smooth bulk tile          -> 4.0 B/amp compact int16 + double scale
//   TAG_HI32  (3): High dynamic-range / high-energy tile -> dynamically escalates to FULL 32-bit BFP-32!
//                  (hi16 in base_data + lo16 residual in lock-free hi_pool -> bit-exact int32 reconstruction!)

enum : uint8_t { ADP_ZERO = 0, ADP_CONST = 1, ADP_BFP16 = 2, ADP_HI32 = 3 };
static constexpr uint32_t ADP_NO_SLOT = 0xFFFFFFFFU;

struct AdpPoolAlloc {
    std::atomic<u64>* global_next = nullptr;
    u64 cap = 0;
    u64 cur = 0;
    u64 end = 0;

    inline uint32_t claim() {
        if (cur >= end) {
            u64 g = global_next->fetch_add(64, std::memory_order_relaxed);
            if (g >= cap) return ADP_NO_SLOT;
            cur = g;
            end = std::min(g + 64, cap);
        }
        return static_cast<uint32_t>(cur++);
    }
};

struct AdpCounts {
    u64 n_zero = 0, n_const = 0, n_bfp16 = 0, n_hi32 = 0;
};

static inline void adp_tile_stats_64(const double* __restrict sr, const double* __restrict si,
                                     double& out_mx, double& out_energy, bool& out_const) {
    const __m512d r0 = _mm512_set1_pd(sr[0]);
    const __m512d i0 = _mm512_set1_pd(si[0]);
    __m512d vmax0 = _mm512_setzero_pd(), vmax1 = _mm512_setzero_pd();
    __m512d vsum0 = _mm512_setzero_pd(), vsum1 = _mm512_setzero_pd();
    __m512d vdif = _mm512_setzero_pd();
    for (size_t e = 0; e < 64; e += 8) {
        __m512d r = _mm512_load_pd(sr + e);
        __m512d x = _mm512_load_pd(si + e);
        vmax0 = _mm512_max_pd(vmax0, vabs_pd(r));
        vmax1 = _mm512_max_pd(vmax1, vabs_pd(x));
        vsum0 = _mm512_fmadd_pd(r, r, vsum0);
        vsum1 = _mm512_fmadd_pd(x, x, vsum1);
        vdif = _mm512_max_pd(vdif, vabs_pd(_mm512_sub_pd(r, r0)));
        vdif = _mm512_max_pd(vdif, vabs_pd(_mm512_sub_pd(x, i0)));
    }
    __m512d vmax = _mm512_max_pd(vmax0, vmax1);
    __m512d vsum = _mm512_add_pd(vsum0, vsum1);
    alignas(64) double tm[8], ts[8], td[8];
    _mm512_store_pd(tm, vmax);
    _mm512_store_pd(ts, vsum);
    _mm512_store_pd(td, vdif);
    double mx = tm[0], en = 0.0, df = td[0];
    for (int i = 0; i < 8; ++i) {
        if (tm[i] > mx) mx = tm[i];
        en += ts[i];
        if (td[i] > df) df = td[i];
    }
    out_mx = mx;
    out_energy = en;
    out_const = (df == 0.0);
}

static void adp_gather_run(const int16_t* __restrict base_data, const double* __restrict scales,
                           const uint8_t* __restrict tags, const uint32_t* __restrict hi_idx,
                           const int16_t* __restrict hi_pool,
                           u64 amp_off, size_t RL, double* __restrict re, double* __restrict im) {
    for (size_t base = 0; base < RL; base += BFP_TILE) {
        const u64 tile = (amp_off + base) >> BFP_TILE_SHIFT;
        const uint8_t tag = tags[tile];
        double* dr = re + base;
        double* di = im + base;
        if (tag == ADP_ZERO) {
            const __m512d z = _mm512_setzero_pd();
            for (size_t e = 0; e < BFP_TILE; e += 8) {
                _mm512_store_pd(dr + e, z);
                _mm512_store_pd(di + e, z);
            }
        } else if (tag == ADP_CONST) {
            const int16_t* src = base_data + ((amp_off + base) << 1);
            double c_re, c_im;
            std::memcpy(&c_re, src, 8);
            std::memcpy(&c_im, src + 4, 8);
            const __m512d vr = _mm512_set1_pd(c_re), vi = _mm512_set1_pd(c_im);
            for (size_t e = 0; e < BFP_TILE; e += 8) {
                _mm512_store_pd(dr + e, vr);
                _mm512_store_pd(di + e, vi);
            }
        } else if (tag == ADP_HI32) {
            const __m512d vsc = _mm512_set1_pd(scales[tile]);
            const int16_t* hsrc = base_data + ((amp_off + base) << 1);
            const int16_t* lsrc = hi_pool + (u64(hi_idx[tile]) << (BFP_TILE_SHIFT + 1));
            for (size_t e = 0; e < BFP_TILE; e += 8) {
                __m128i hr16 = _mm_load_si128(reinterpret_cast<const __m128i*>(hsrc + 2 * e));
                __m128i hi16 = _mm_load_si128(reinterpret_cast<const __m128i*>(hsrc + 2 * e + 8));
                __m128i lr16 = _mm_load_si128(reinterpret_cast<const __m128i*>(lsrc + 2 * e));
                __m128i li16 = _mm_load_si128(reinterpret_cast<const __m128i*>(lsrc + 2 * e + 8));
                __m256i qr = _mm256_or_si256(_mm256_slli_epi32(_mm256_cvtepi16_epi32(hr16), 16), _mm256_cvtepu16_epi32(lr16));
                __m256i qi = _mm256_or_si256(_mm256_slli_epi32(_mm256_cvtepi16_epi32(hi16), 16), _mm256_cvtepu16_epi32(li16));
                _mm512_store_pd(dr + e, _mm512_mul_pd(_mm512_cvtepi32_pd(qr), vsc));
                _mm512_store_pd(di + e, _mm512_mul_pd(_mm512_cvtepi32_pd(qi), vsc));
            }
        } else {
            const __m512d vsc = _mm512_set1_pd(scales[tile]);
            const int16_t* src = base_data + ((amp_off + base) << 1);
            for (size_t e = 0; e < BFP_TILE; e += 8) {
                __m128i h16r = _mm_load_si128(reinterpret_cast<const __m128i*>(src + 2 * e));
                __m128i h16i = _mm_load_si128(reinterpret_cast<const __m128i*>(src + 2 * e + 8));
                _mm512_store_pd(dr + e, _mm512_mul_pd(_mm512_cvtepi32_pd(_mm256_cvtepi16_epi32(h16r)), vsc));
                _mm512_store_pd(di + e, _mm512_mul_pd(_mm512_cvtepi32_pd(_mm256_cvtepi16_epi32(h16i)), vsc));
            }
        }
    }
}

static void adp_scatter_run(int16_t* __restrict base_data, double* __restrict scales,
                            uint8_t* __restrict tags, uint32_t* __restrict hi_idx,
                            int16_t* __restrict hi_pool, AdpPoolAlloc& alloc,
                            double dr_thresh_sq, double hi_energy_thresh,
                            u64 amp_off, size_t RL, const double* __restrict re, const double* __restrict im,
                            AdpCounts& cnt) {
    constexpr double QMAX16 = 32766.0;
    constexpr double QMAX32 = 2147483000.0;
    for (size_t base = 0; base < RL; base += BFP_TILE) {
        const u64 tile = (amp_off + base) >> BFP_TILE_SHIFT;
        const double* sr = re + base;
        const double* si = im + base;
        double mx = 0.0, en = 0.0;
        bool is_const = false;
        adp_tile_stats_64(sr, si, mx, en, is_const);

        if (mx == 0.0) {
            tags[tile] = ADP_ZERO;
            scales[tile] = 0.0;
            ++cnt.n_zero;
            continue;
        }
        if (is_const) {
            int16_t* dst = base_data + ((amp_off + base) << 1);
            std::memcpy(dst, &sr[0], 8);
            std::memcpy(dst + 4, &si[0], 8);
            tags[tile] = ADP_CONST;
            scales[tile] = 0.0;
            ++cnt.n_const;
            continue;
        }

        // Dynamic precision trigger: activate full 32-bit BFP-32 ONLY when tile has
        // high dynamic range (rms^2 < dr_thresh_sq * mx^2) OR high probability weight (en > hi_energy_thresh)!
        const double rms_sq = en * (1.0 / 64.0);
        const bool want_hi = (rms_sq < dr_thresh_sq * (mx * mx)) || (en > hi_energy_thresh);
        uint32_t slot = ADP_NO_SLOT;
        if (want_hi) {
            slot = hi_idx[tile];
            if (slot == ADP_NO_SLOT) {
                slot = alloc.claim();
                if (slot != ADP_NO_SLOT) hi_idx[tile] = slot;
            }
        }

        if (slot != ADP_NO_SLOT) {
            tags[tile] = ADP_HI32;
            scales[tile] = mx / QMAX32;
            const __m512d vinv = _mm512_set1_pd(QMAX32 / mx);
            int16_t* hdst = base_data + ((amp_off + base) << 1);
            int16_t* ldst = hi_pool + (u64(slot) << (BFP_TILE_SHIFT + 1));
            for (size_t e = 0; e < BFP_TILE; e += 8) {
                __m256i qr = _mm512_cvtpd_epi32(_mm512_mul_pd(_mm512_load_pd(sr + e), vinv));
                __m256i qi = _mm512_cvtpd_epi32(_mm512_mul_pd(_mm512_load_pd(si + e), vinv));
                _mm_store_si128(reinterpret_cast<__m128i*>(hdst + 2 * e),     _mm256_cvtepi32_epi16(_mm256_srai_epi32(qr, 16)));
                _mm_store_si128(reinterpret_cast<__m128i*>(hdst + 2 * e + 8), _mm256_cvtepi32_epi16(_mm256_srai_epi32(qi, 16)));
                _mm_store_si128(reinterpret_cast<__m128i*>(ldst + 2 * e),     _mm256_cvtepi32_epi16(qr));
                _mm_store_si128(reinterpret_cast<__m128i*>(ldst + 2 * e + 8), _mm256_cvtepi32_epi16(qi));
            }
            ++cnt.n_hi32;
        } else {
            tags[tile] = ADP_BFP16;
            scales[tile] = mx / QMAX16;
            const __m512d vinv = _mm512_set1_pd(QMAX16 / mx);
            int16_t* dst = base_data + ((amp_off + base) << 1);
            for (size_t e = 0; e < BFP_TILE; e += 8) {
                __m256i qr = _mm512_cvtpd_epi32(_mm512_mul_pd(_mm512_load_pd(sr + e), vinv));
                __m256i qi = _mm512_cvtpd_epi32(_mm512_mul_pd(_mm512_load_pd(si + e), vinv));
                _mm_store_si128(reinterpret_cast<__m128i*>(dst + 2 * e),     _mm256_cvtepi32_epi16(qr));
                _mm_store_si128(reinterpret_cast<__m128i*>(dst + 2 * e + 8), _mm256_cvtepi32_epi16(qi));
            }
            ++cnt.n_bfp16;
        }
    }
}

int simulate_adp(const Circuit& c, const Options& opt) {
    const double t0 = now_s();
    const int n = c.n;
    if (n < BFP_TILE_SHIFT || n > 40) die("ADP mode requires qubit count in 6..40");

    const u64 N = u64(1) << n;
    const u64 ntiles = N >> BFP_TILE_SHIFT;
    const double budget = std::max(0.0, std::min(1.0, opt.adp_budget));
    const u64 hi_cap = std::max<u64>(64, u64(double(ntiles) * budget));
    const size_t base_bytes  = size_t(N) * 4 + 64;
    const size_t scale_bytes = size_t(ntiles) * sizeof(double);
    const size_t tag_bytes   = size_t(ntiles) * sizeof(uint8_t);
    const size_t idx_bytes   = size_t(ntiles) * sizeof(uint32_t);
    const size_t pool_bytes  = size_t(hi_cap) * (BFP_TILE * 4) + 64;
    const size_t total_bytes = base_bytes + scale_bytes + tag_bytes + idx_bytes + pool_bytes;
    const double gib = double(total_bytes) / double(u64(1) << 30);

    ProductInit pinit;
    std::vector<Op> ops = extract_prefix_and_fuse(c, opt.fuse, opt.prefix, pinit);
    const int K = std::min(std::max(opt.block, BFP_TILE_SHIFT + 2), n);
    const int lowb_eff = std::max(BFP_TILE_SHIFT, std::min(opt.lowb, std::max(BFP_TILE_SHIFT, K - 2)));
    std::vector<Pass> passes = plan_passes(n, ops, K, lowb_eff, opt.reorder, opt.nonlocal_diag);

    std::vector<std::vector<VOp2<double>>> vops2(passes.size());
    for (size_t i = 0; i < passes.size(); ++i) {
        vops2[i].resize(passes[i].ops.size());
        for (size_t j = 0; j < passes[i].ops.size(); ++j) {
            const Op& o = passes[i].ops[j];
            if (o.k == Kind::SUB2 || o.k == Kind::CTL2 || o.k == Kind::G2) vops2[i][j] = make_vop2<double>(o);
        }
    }

    int nobs = 0;
    for (const Op& o : ops) if (o.k == Kind::OBS) ++nobs;
    std::vector<int> obs_dim(static_cast<size_t>(nobs), 2);
    for (const Op& o : ops) if (o.k == Kind::OBS) obs_dim[static_cast<size_t>(o.obs_id)] = o.obs_n == 1 ? 2 : 4;

    std::vector<int> cpus = affinity_cpus();
    int T = opt.threads > 0 ? opt.threads : int(cpus.size());
    if (T < 1) T = 1;
    constexpr u64 CHUNKS = 1024;
    const size_t bufN = size_t(1) << K;
    const size_t buf_bytes = (bufN * sizeof(double) + 63) / 64 * 64;

    {
        const double need = (double(total_bytes) + 2.0 * T * double(buf_bytes)) / double(u64(1) << 30);
        if (need > 8.0) {
            const double avail = mem_available_gib_bfp();
            if (avail < 0 || avail - need < opt.min_free_gib) {
                std::fprintf(stderr, "qsim (adp): refused: needs %.1f GiB, MemAvailable %.1f GiB (min_free %.0f GiB)\n",
                             need, avail, opt.min_free_gib);
                return 3;
            }
        }
    }

    size_t pb[5] = {}, mb[5] = {};
    bool ht[5] = {};
    int16_t* g_base  = static_cast<int16_t*>(alloc_state(base_bytes,  pb[0], ht[0], mb[0]));
    double*  g_scale = static_cast<double*>(alloc_state(scale_bytes,  pb[1], ht[1], mb[1]));
    uint8_t* g_tag   = static_cast<uint8_t*>(alloc_state(tag_bytes,   pb[2], ht[2], mb[2]));
    uint32_t* g_idx  = static_cast<uint32_t*>(alloc_state(idx_bytes,  pb[3], ht[3], mb[3]));
    int16_t* g_pool  = static_cast<int16_t*>(alloc_state(pool_bytes,  pb[4], ht[4], mb[4]));
    Pool pool(T, cpus, opt.pin);

    const Pass& p0 = passes[0];
    const size_t M0 = size_t(1) << p0.local.size();
    double* linit_re = static_cast<double*>(std::aligned_alloc(64, (M0 * sizeof(double) + 63) / 64 * 64));
    double* linit_im = static_cast<double*>(std::aligned_alloc(64, (M0 * sizeof(double) + 63) / 64 * 64));
    std::vector<int> p0_gq(p0.local.size(), -1);
    for (int q : p0.local) p0_gq[static_cast<size_t>(p0.bufbit[static_cast<size_t>(q)])] = q;
    {
        linit_re[0] = 1.0; linit_im[0] = 0.0;
        for (size_t b = 0; b < p0.local.size(); ++b) {
            const int gq = p0_gq[b];
            const cd a0 = pinit.amp[static_cast<size_t>(gq)][0], a1 = pinit.amp[static_cast<size_t>(gq)][1];
            const size_t half = size_t(1) << b;
            for (size_t i = 0; i < half; ++i) {
                cd v{linit_re[i], linit_im[i]};
                cd v0 = v * a0, v1 = v * a1;
                linit_re[i] = v0.real(); linit_im[i] = v0.imag();
                linit_re[i + half] = v1.real(); linit_im[i + half] = v1.imag();
            }
        }
    }
    std::vector<int> p0_ext;
    for (int q = 0; q < n; ++q) if (p0.bufbit[static_cast<size_t>(q)] < 0) p0_ext.push_back(q);

    std::vector<double*> bre(static_cast<size_t>(T)), bim(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) {
        bre[static_cast<size_t>(t)] = static_cast<double*>(std::aligned_alloc(64, buf_bytes));
        bim[static_cast<size_t>(t)] = static_cast<double*>(std::aligned_alloc(64, buf_bytes));
    }
    std::vector<std::vector<double>> obs_acc(static_cast<size_t>(nobs));
    for (int i = 0; i < nobs; ++i) obs_acc[static_cast<size_t>(i)].assign(CHUNKS * 2 * size_t(obs_dim[static_cast<size_t>(i)] * obs_dim[static_cast<size_t>(i)]), 0.0);

    const bool need_state_after = (opt.dump != nullptr);
    const int reps = std::max(1, opt.repeats);
    const double dr_thresh_sq = opt.adp_thresh * opt.adp_thresh;
    const double hi_energy_thresh = 1.6 * (double(BFP_TILE) / double(N));
    double final_norm = 1.0;

    for (int rep = 0; rep < reps; ++rep) {
        const double tr0 = now_s();
        // Reset hi_idx to ADP_NO_SLOT in parallel (fast)
        pool.run([&](int t) {
            const u64 i0 = ntiles * u64(t) / u64(T), i1 = ntiles * u64(t + 1) / u64(T);
            std::memset(g_idx + i0, 0xFF, size_t(i1 - i0) * sizeof(uint32_t));
        });
        std::atomic<u64> hi_next{0};

        std::vector<double> fin(CHUNKS * 4, 0.0);
        for (int i = 0; i < nobs; ++i) std::fill(obs_acc[static_cast<size_t>(i)].begin(), obs_acc[static_cast<size_t>(i)].end(), 0.0);
        std::vector<double> pass_s;
        AdpCounts last_cnt{};

        for (size_t pi = 0; pi < passes.size(); ++pi) {
            const Pass& p = passes[pi];
            const auto& pv2 = vops2[pi];
            const bool is_first = (pi == 0);
            const bool is_last = (pi + 1 == passes.size());
            const bool skip_scatter = is_last && !need_state_after;
            const double tp = now_s();
            const int m = int(p.local.size());
            const size_t M = size_t(1) << m;
            const u64 rest = (N - 1) & ~p.lmask;
            const u64 nb = u64(1) << (n - m);
            const u64 C = std::min<u64>(nb, CHUNKS);
            const int lo_bits = std::min(m, 8);
            const size_t RL = size_t(1) << p.r0;
            const size_t runs = p.runoff.size();

            std::vector<AdpCounts> tcnt(static_cast<size_t>(T));
            pool.run([&](int t) {
                double* re = bre[static_cast<size_t>(t)];
                double* im = bim[static_cast<size_t>(t)];
                AdpPoolAlloc alloc{&hi_next, hi_cap, 0, 0};
                AdpCounts lc{};
                const u64 c0 = C * u64(t) / u64(T), c1 = C * u64(t + 1) / u64(T);
                for (u64 ch = c0; ch < c1; ++ch) {
                    const u64 b0 = nb * ch / C, b1 = nb * (ch + 1) / C;
                    double fin_ch[4] = {};
                    for (u64 blk = b0; blk < b1; ++blk) {
                        const u64 base = deposit(blk, rest);
                        if (is_first) {
                            cd ba(1.0, 0.0);
                            for (int q : p0_ext) ba *= pinit.amp[static_cast<size_t>(q)][(base >> q) & 1ULL];
                            vk_materialize<double>(re, im, M, linit_re, linit_im, ba);
                        } else {
                            for (size_t u = 0; u < runs; ++u)
                                adp_gather_run(g_base, g_scale, g_tag, g_idx, g_pool, base + p.runoff[u], RL, re + (u << p.r0), im + (u << p.r0));
                        }

                        exec_pass_fused<double>(re, im, M, lo_bits, base, ch, p, pv2, obs_acc, obs_dim);

                        if (is_last) reduce_block_q0<double>(re, im, M, fin_ch);
                        if (!skip_scatter) {
                            for (size_t u = 0; u < runs; ++u)
                                adp_scatter_run(g_base, g_scale, g_tag, g_idx, g_pool, alloc, dr_thresh_sq, hi_energy_thresh,
                                                base + p.runoff[u], RL, re + (u << p.r0), im + (u << p.r0), lc);
                        }
                    }
                    if (is_last) for (int k = 0; k < 4; ++k) fin[ch * 4 + size_t(k)] = fin_ch[k];
                }
                tcnt[static_cast<size_t>(t)] = lc;
            });
            pass_s.push_back(now_s() - tp);
            if (!skip_scatter) {
                last_cnt = {};
                for (int t = 0; t < T; ++t) {
                    last_cnt.n_zero  += tcnt[static_cast<size_t>(t)].n_zero;
                    last_cnt.n_const += tcnt[static_cast<size_t>(t)].n_const;
                    last_cnt.n_bfp16 += tcnt[static_cast<size_t>(t)].n_bfp16;
                    last_cnt.n_hi32  += tcnt[static_cast<size_t>(t)].n_hi32;
                }
            }
        }

        double rho[4] = {};
        for (u64 ch = 0; ch < CHUNKS; ++ch) for (int k = 0; k < 4; ++k) rho[k] += fin[ch * 4 + size_t(k)];
        const double norm = rho[0] + rho[1];
        final_norm = norm;
        double rho_e[8] = {rho[0]/norm, 0, rho[2]/norm, rho[3]/norm, rho[2]/norm, -rho[3]/norm, rho[1]/norm, 0};
        const double tr1 = now_s();

        if (rep == reps - 1) {
            for (int i = 0; i < nobs; ++i) {
                const int dim = obs_dim[static_cast<size_t>(i)];
                double r[32] = {};
                for (u64 ch = 0; ch < CHUNKS; ++ch)
                    for (int k = 0; k < 2 * dim * dim; ++k) r[k] += obs_acc[static_cast<size_t>(i)][ch * 2 * size_t(dim * dim) + size_t(k)];
                double tr = 0; for (int x = 0; x < dim; ++x) tr += r[2 * (x * dim + x)];
                for (int k = 0; k < 2 * dim * dim; ++k) r[k] /= tr;
                std::printf("{\"step\":%d,\"dim\":%d,\"trace\":%.17g,\"p1\":%.17g,\"entropy_bits\":%.17g,\"rho\":[", i + 1, dim, tr,
                            dim == 2 ? r[6] : r[2 * 5] + r[2 * 15], entropy_bits(r, dim));
                for (int k = 0; k < 2 * dim * dim; ++k) std::printf("%s%.17g", k ? "," : "", r[k]);
                std::printf("]}\n");
            }
        }

        if (rep == reps - 1 && opt.dump) {
            FILE* f = std::fopen(opt.dump, "wb");
            if (!f) die("cannot write dump '%s'", opt.dump);
            constexpr size_t B = 1 << 16;
            std::vector<double> tmp_re(B), tmp_im(B), stage(2 * B);
            for (u64 i = 0; i < N; i += B) {
                const size_t cnt = size_t(std::min<u64>(B, N - i));
                adp_gather_run(g_base, g_scale, g_tag, g_idx, g_pool, i, cnt, tmp_re.data(), tmp_im.data());
                for (size_t k = 0; k < cnt; ++k) { stage[2 * k] = tmp_re[k]; stage[2 * k + 1] = tmp_im[k]; }
                if (std::fwrite(stage.data(), sizeof(double), 2 * cnt, f) != 2 * cnt) die("short dump write");
            }
            std::fclose(f);
        }

        const double hi_pct = (ntiles > 0) ? (100.0 * double(last_cnt.n_hi32) / double(ntiles)) : 0.0;
        std::printf("{\"run\":%d,\"warm\":%s,\"n\":%d,\"storage\":\"adp\",\"compute\":\"fp64\",\"compiler\":\"%s\",\"threads\":%d,\"passes\":%zu,\"block_qubits\":%d,\"hugetlb\":%s,\"state_gib\":%.3f,\"seconds_run\":%.6f,\"seconds_total\":%.6f,\"norm\":%.17g,\"p1_emitter\":%.17g,\"s_emitter_bits\":%.17g,\"tiles_zero\":%llu,\"tiles_const\":%llu,\"tiles_bfp16\":%llu,\"tiles_hi32\":%llu,\"hi32_pct\":%.2f,\"pass_seconds\":[",
                    rep + 1, rep > 0 ? "true" : "false", n, QSIM_COMPILER, T, passes.size(), K,
                    ht[0] ? "true" : "false", gib, tr1 - tr0, now_s() - t0, norm, rho_e[6], entropy_bits(rho_e, 2),
                    (unsigned long long)last_cnt.n_zero, (unsigned long long)last_cnt.n_const,
                    (unsigned long long)last_cnt.n_bfp16, (unsigned long long)last_cnt.n_hi32, hi_pct);
        for (size_t k = 0; k < pass_s.size(); ++k) std::printf("%s%.4f", k ? "," : "", pass_s[k]);
        std::printf("]}\n");
        std::fflush(stdout);
    }

    std::free(linit_re); std::free(linit_im);
    for (int t = 0; t < T; ++t) { std::free(bre[static_cast<size_t>(t)]); std::free(bim[static_cast<size_t>(t)]); }
    munmap(g_base, mb[0]); munmap(g_scale, mb[1]); munmap(g_tag, mb[2]); munmap(g_idx, mb[3]); munmap(g_pool, mb[4]);
    if (!(std::fabs(final_norm - 1.0) < 5e-3)) {
        std::fprintf(stderr, "qsim (adp): FAILED norm %.17g\n", final_norm);
        return 4;
    }
    return 0;
}

} // namespace qsim
