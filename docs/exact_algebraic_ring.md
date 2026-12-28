# Exact Algebraic Clifford+T Backend (`Z[1/sqrt(2), i]`)

## Why Standard Floating-Point Drifts on Quantum Circuits

In everyday binary floating-point (`fp32`/`fp64`), even `0.1` cannot be stored finitely (`0.10000000149...`).
In quantum computing, the single most common number is **`1 / sqrt(2)`** (`0.70710678118654757...`) from the Hadamard gate `H`, and **`exp(i * pi / 4) = (1 + i) / sqrt(2)`** from the `T` gate.

- **Why `1 / sqrt(2)`?** By the Born rule, probabilities equal `|amplitude|^2`. For an equal 50%/50% split of `|0>` and `|1>`, we need `|a|^2 + |a|^2 = 1`, so `|a| = sqrt(1/2) = 1 / sqrt(2)`.
- Because `1 / sqrt(2)` is irrational, IEEE `fp64` rounds it at bit 53: `(0.70710678118654757)^2 = 0.50000000000000011`. Over hundreds or thousands of `H` and `T` gates, floating-point rounding drift accumulates.

## How FTLQ's Exact Algebraic Ring Eliminates Drift Completely

Every amplitude reachable by any universal **Clifford + T + Toffoli** circuit (`X, Y, Z, H, S, Sdg, T, Tdg, SX, CX, CY, CZ, SWAP, CCX`) lives in the dyadic cyclotomic ring `Z[w8, 1/2]`, where `w = exp(i * pi / 4) = (1 + i) / sqrt(2)` and `w^4 = -1`.

Every amplitude is stored **with zero approximation** as 4 exact 128-bit signed integers `(c0, c1, c2, c3)` and a shared power-of-2 shift `k`:

```
alpha = (c0 + c1*w + c2*w^2 + c3*w^3) / 2^k
```

### Exact Gate Rules (Zero Floats!)
| Gate | Exact Action on `(c0, c1, c2, c3)` | Shift `k` |
|---|---|---|
| `X, CX, SWAP, CCX` | Pure index bit-flip / swap | unchanged |
| `Z, CZ` | `(-c0, -c1, -c2, -c3)` | unchanged |
| `S` (`* i = w^2`) | `(-c2, -c3, c0, c1)` | unchanged |
| `Sdg` (`* -i`) | `(c2, c3, -c0, -c1)` | unchanged |
| `T` (`* w`) | `(-c3, c0, c1, c2)` (1-element cyclic shift!) | unchanged |
| `Tdg` (`* -w^3`) | `(c1, c2, c3, -c0)` | unchanged |
| `H` (`* 1/sqrt(2)`) | Since `sqrt(2) = w - w^3`, `z*sqrt(2) = (c1-c3, c0+c2, c1+c3, c2-c0)` | `k += 1`, then auto-normalize! |

After every `H` or `SX`, FTLQ computes the bitwise OR of all active coefficients and right-shifts away common powers of 2, decrementing `k`. As a result, `H * H` returns bit-exact `1` (`k = 0`), `T^8` returns bit-exact `1`, and even `H^1000` + `T^800` has **0.00000000000000000000 error** and exact algebraic probabilities like `"1 / 2^1"` or `"(11 + 2*sqrt(2)) / 2^4"`.

## Hybrid Sparse + AVX-512 64-Thread Dense Execution

- **Sparse regime (up to 62 qubits):** tracks only nonzero `(idx, RingAmp)` entries in 128-bit integer arithmetic (`40q GHZ + CCX + T` completes in **`7 µs`**!).
- **Dense regime (`n <= 26`, automatic promotion):** promotes to 4 cache-aligned SoA `int64_t` arrays (`c0, c1, c2, c3`) and executes `H`, `T`, `S`, `Z`, `CX`, `CZ`, `CCX` across 64 threads using explicit **AVX-512 8×`int64` (`__m512i`)** instructions (`16q` dense in **`2.40 ms`**, `20q` dense = 1,048,576 exact amplitudes in **`34.96 ms`**!), with automatic overflow detection that cleanly promotes back to 128-bit exact integers if any coefficient approaches 2^54.
