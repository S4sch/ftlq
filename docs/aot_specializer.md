# FTLC AOT Circuit Specializer (`ftlq specialize`)

## Plain-English Overview

A 32-qubit simulation sweeps through **131,072 L2-cache blocks per pass**.
- A conventional simulator re-reads the circuit's gate list, branches on gate types, queues commuting gates, and fetches gate matrices from memory on every single block.
- **FTLQ's AOT Circuit Specializer** reads your circuit once (`~0.4 ms`), solves the pass schedule and L1 tile fusion statically, emits a bespoke C++23 AVX-512 program hardcoded for your exact circuit (supporting `fp64`, `fp32`, `bfp32`, `bfp24`, and `bfp16`), and compiles it via **FTLC 0.5.3 (+ EVEX `vmovntdq` fix)** in **`~0.11 seconds`**.

Because FTLC compiles 140x faster than GCC/Clang (`0.11 s` vs `15-19 s`), ahead-of-time specialization works interactively — turning a 32-qubit dense driven spin bath on a single Xeon socket into a **`4.03 s`** (`--bfp16`) or **`7.46 s`** (`--bfp24`, 10-digit `P1`) run (**12.3x faster than Qiskit Aer**).
