#pragma once
#include "ftlq/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace qsim {

// ============================================================================
// FTLQ Exact Algebraic Clifford+T Backend over Z[1/sqrt(2), i] = Z[w8, 1/2]
// ============================================================================
// Every amplitude is stored with ZERO floating-point rounding error as:
//     alpha = (c0 + c1*w + c2*w^2 + c3*w^3) / 2^k
// where w = exp(i*pi/4) = (1 + i)/sqrt(2), w^2 = i, w^3 = (-1 + i)/sqrt(2), w^4 = -1,
// and c0, c1, c2, c3 are exact 128-bit signed integers (__int128) with a shared dyadic shift k.
//
// Exact gate algebra (ZERO floats, ZERO rounding drift, forever):
//   X, CX, SWAP, CCX : pure index bit-flips/swaps (0 arithmetic!)
//   Z, CZ            : negate (c0, c1, c2, c3)
//   S  (* i = w^2)   : (-c2, -c3,  c0,  c1)
//   Sdg(*-i =-w^2)   : ( c2,  c3, -c0, -c1)
//   T  (* w)         : (-c3,  c0,  c1,  c2)  <-- cyclic shift, ZERO bit growth!
//   Tdg(* -w^3)      : ( c1,  c2,  c3, -c0)  <-- cyclic shift, ZERO bit growth!
//   Y  (* i*X)       : bit-flip + S / Sdg
//   H  (* 1/sqrt(2)) : since sqrt(2) = w - w^3, z * sqrt(2) = (c1-c3, c0+c2, c1+c3, c2-c0), k += 1
//                      followed by automatic trailing-zero normalization (so H*H = exact Identity!).

using i128 = __int128_t;

struct RingAmp {
    i128 c0 = 0, c1 = 0, c2 = 0, c3 = 0;

    inline bool is_zero() const { return (c0 | c1 | c2 | c3) == 0; }
};

// Check whether a circuit consists purely of exact Clifford+T (+CCX) gates.
bool is_exact_clifford_t(const Circuit& c);

// Run the exact algebraic engine (automatically sparse for huge qubit counts up to 50q+,
// switches to dense if needed, prints exact algebraic probabilities + full double values!).
int simulate_exact_ring(const Circuit& c, const Options& opt);

} // namespace qsim
