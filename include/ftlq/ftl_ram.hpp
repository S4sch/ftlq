#pragma once
#include "ftlq/types.hpp"
#include "ftlq/simd.hpp"

#include <cstdint>

namespace qsim {

// FTL-RAM (Faster-Than-Light Memory) Storage Formats:
// All gate computation happens in full 64-bit IEEE double inside L2 cache & AVX-512 ZMM registers.
// At the L2 <-> DRAM boundary, FTL-RAM codecs compress/decompress each 64-amplitude tile on the fly
// in 1-2 AVX-512 cycles (completely hidden behind DRAM bandwidth):
//
//   StorageMode::FP64  : 16.000 B/amp  (~15.9 digits) -> 34q=256 GiB, 35q=512 GiB (needs 2 sockets)
//   StorageMode::FP32  :  8.000 B/amp  (~7.2 digits)  -> 35q=256 GiB (fits Socket 1)
//   StorageMode::BFP32 :  8.125 B/amp  (~9.3 digits!) -> 35q=260 GiB (fits Socket 1! 10,000x more accurate than fp32!)
//   StorageMode::BFP24 :  6.125 B/amp  (~7.2 digits!) -> 35q=196 GiB, 36q=392 GiB (fits 36q on Socket 1 alone!)
//   StorageMode::BFP16 :  4.125 B/amp  (~4.5 digits!) -> 35q=132 GiB, 36q=264 GiB (fits Socket 1 at ~4x less RAM!)

enum class StorageMode : int { FP64 = 0, FP32 = 1, BFP32 = 2, BFP24 = 3, BFP16 = 4, ADP = 5 };

inline const char* storage_mode_name(StorageMode m) {
    switch (m) {
    case StorageMode::FP64:  return "fp64";
    case StorageMode::FP32:  return "fp32";
    case StorageMode::BFP32: return "bfp32";
    case StorageMode::BFP24: return "bfp24";
    case StorageMode::BFP16: return "bfp16";
    case StorageMode::ADP:   return "adp";
    }
    return "?";
}

// 64 amplitudes per shared-exponent BFP tile (8 AoSoA-8 chunks)
inline constexpr int BFP_TILE_SHIFT = 6;
inline constexpr size_t BFP_TILE = size_t(1) << BFP_TILE_SHIFT;

// AVX-512 hardware encode/decode of contiguous runs (RL must be a multiple of BFP_TILE = 64)
void bfp32_gather_run(const int32_t* __restrict data, const double* __restrict scales,
                      u64 amp_off, size_t RL, double* __restrict re, double* __restrict im);
void bfp32_scatter_run(int32_t* __restrict data, double* __restrict scales,
                       u64 amp_off, size_t RL, const double* __restrict re, const double* __restrict im, bool stream = false);

void bfp24_gather_run(const uint8_t* __restrict data, const double* __restrict scales,
                      u64 amp_off, size_t RL, double* __restrict re, double* __restrict im);
void bfp24_scatter_run(uint8_t* __restrict data, double* __restrict scales,
                       u64 amp_off, size_t RL, const double* __restrict re, const double* __restrict im);

void bfp16_gather_run_f(const int16_t* __restrict data, const double* __restrict scales,
                        u64 amp_off, size_t RL, float* __restrict re, float* __restrict im);
void bfp16_scatter_run_f(int16_t* __restrict data, double* __restrict scales,
                         u64 amp_off, size_t RL, const float* __restrict re, const float* __restrict im, bool stream = false);

// Shared L1-fused pass executor (fuses factored diagonals + L1 sub-block G1s + pair-fused high-bit G1s!)
template <class R> struct VOp2;
template <class R>
void exec_pass_fused(R* __restrict re, R* __restrict im, size_t M, int lo_bits, u64 base, u64 ch,
                     const Pass& p, const std::vector<VOp2<R>>& pv2,
                     std::vector<std::vector<double>>& obs_acc, const std::vector<int>& obs_dim);

// Simulator entrypoint for BFP-32 / BFP-24 / BFP-16 compressed DRAM & FTL-ADP dynamic precision
int simulate_bfp(const Circuit& c, const Options& opt, StorageMode mode);
int simulate_adp(const Circuit& c, const Options& opt);

} // namespace qsim
