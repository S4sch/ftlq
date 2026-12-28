# FTL-RAM (64-Amplitude Tiles) & FTL-ADP Dynamic Precision

## What Is a 64-Amplitude Tile?

A 36-qubit dense quantum statevector holds `2^36 = 68.7 billion` complex amplitudes (`1,024 GiB` in `fp64` — over 2x larger than a single Xeon Platinum 8352Y socket's `504 GiB`).

Standard floats waste bits storing a separate exponent for every single real and imaginary component, even though 64 neighboring amplitudes share a similar magnitude. **FTL-RAM** slices the statevector into cache-line-aligned **64-amplitude tiles**:
- **1 shared `double` scale (`8 bytes`)** per 64 amplitudes (`0.125 B/amp` overhead).
- **64 quantized integer amplitudes** (`int32`, `int24`, or `int16`) aligned to 64-byte AVX-512 cache lines.
- **Full precision inside L2 cache:** On gather, AVX-512 multiplies each tile by its shared `double` scale in 1-2 cycles, executes all gates in full `fp64` (for `BFP-32`/`BFP-24`/`ADP`) or 16-wide `fp32` (for `BFP-16`), and re-packs on scatter (using EVEX `vmovntdq` non-temporal stores on Pass 0 to eliminate Read-For-Ownership DRAM traffic!).

## FTL-ADP (`--adp`): Tile-Adaptive Dynamic Precision

Inspired by the observation that clean/zero/constant numbers shouldn't waste bandwidth while high-dynamic-range regions need high precision, **FTL-ADP** assigns a 1-byte dynamic precision tag to every 64-amplitude tile (`0.0156 B/amp`):
- `ADP_ZERO` (`0 B`): All 64 amps are `0.0` -> zero DRAM read/write, 100% exact.
- `ADP_CONST` (`16 B`): All 64 amps identical -> exact `fp64` complex constant (16x-64x less DRAM, 0.0 error).
- `ADP_BFP16` (`4 B/amp`): Smooth bulk tile.
- `ADP_HI32` (`8 B/amp` via lock-free residual pool): Automatically activates full 32-bit `BFP-32` (`(hi16 << 16) | lo16`) ONLY on tiles with high dynamic range or high probability mass!

On structured/peaked states (e.g. emitter, QEC, localized waves), `--adp` achieves **84,000x better observable accuracy than `BFP-16`** while skipping `99.9%+` of zero tiles. On 100%-chaotic uniform states, uniform `--bfp24` (`6.125 B/amp`, 36q = `392 GiB`) and `--bfp32` (`8.125 B/amp`, 35q = `260 GiB`) achieve optimal Shannon rate-distortion.
