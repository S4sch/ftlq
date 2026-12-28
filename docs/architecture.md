# FTLQ Architecture Overview

FTLQ is structured as **9 clean, zero-dependency C++23 modules** under `include/ftlq/` and `src/`, compiled as a single whole-program unit by **FTLC 0.5.3** in **~0.16 seconds** (and 100% compatible with GCC 14 and Clang 20).

## Module Map

| File | Responsibility |
|---|---|
| `include/ftlq/types.hpp` | Core IR (`Gate`, `Op`, `Circuit`, `ProductInit`, `Pass`, `Options`) |
| `include/ftlq/simd.hpp` | Explicit AVX-512 FMA `Simd<double/float>`, hardware BMI2 `_pdep_u64`, AoSoA-W gather/scatter, 1 GiB / 2 MiB hugepage allocator |
| `include/ftlq/pool.hpp` | Cache-line-aligned lock-free atomic spin-barrier thread pool + Linux CPU affinity pinning |
| `include/ftlq/exact_ring.hpp` + `src/exact_ring.cpp` | Exact Algebraic Clifford+T+Toffoli backend over `Z[w8, 1/2]` (`__int128` 4-tuples, auto-normalized `k`, zero floating-point drift) |
| `include/ftlq/qasm.hpp` + `src/qasm.cpp` | Native zero-dependency OpenQASM 2.0 / 3.0 lexer, arithmetic expression evaluator, and parser |
| `src/circuit.cpp` | Gate factory (`x,y,z,h,s,sdg,t,tdg,sx,rx,ry,rz,p,u,cx,cy,cz,swap,crx,cry,crz,cp,rxx,ryy,rzz,ccx`), text loader, and built-in benchmarks |
| `src/planner.cpp` | Product-state prefix absorption, gate fusion, `ccx` Clifford+T expansion for dense mode, commutation DAG scheduler with non-local diagonals |
| `src/kernels.cpp` | AVX-512 FMA kernels: zero-FLOP `CX`, 4x-fewer-FLOP `RXX`, 2x-fewer-FLOP real-`G1`, L1 lane/pair `G1` fusion, `fp64`-promoted reductions, Jacobi entropy |
| `include/ftlq/ftl_ram.hpp` + `src/ftl_ram.cpp` | FTL-RAM 64-amplitude tiles (`BFP-32`, `BFP-24`, `BFP-16` with EVEX `vmovntdq` Pass-0 stores), FTL-ADP dynamic precision (`ZERO/CONST/BFP16/HI32`), L1-fused executor |
| `src/codegen.cpp` | FTLC AOT Circuit Specializer (compile-time L1 fusion + FTL-RAM C++23 codegen, ~0.11 s FTLC compile) |
| `src/engine.cpp` | Multi-threaded AoSoA-W simulator (`fp64`/`fp32`), exact active-vector sparse engine, zero-copy reduced density matrices (`--rho01`) |
| `src/main.cpp` | Unified CLI (`run`, `qasm`, `exact`, `emitter`, `driven`, `specialize`, `spec-driven`) |

## Execution Flow

```
  OpenQASM 2/3  ──┐
  Python / Qiskit ├──► Circuit IR ──► Exact Clifford+T? ──► exact_ring.cpp (Z[w8, 1/2], 0.0 error!)
  CLI Built-ins ──┘         │
                            ▼ (continuous rotations)
                 extract_prefix_and_fuse + plan_passes
                            │
          ┌─────────────────┼────────────────────┐
          ▼                 ▼                    ▼
     --specialize      --bfp32/24/16/--adp     fp64 / fp32
    (FTLC 0.11 s     (FTL-RAM 64-amp tiles    (Exact sparse
     AOT binary)      35q-36q on 1 socket)     or AoSoA-W)
```
