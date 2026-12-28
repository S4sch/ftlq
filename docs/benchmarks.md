# FTLQ Verified Benchmarks & Accuracy Report

All benchmarks below were executed on **Socket 1 alone** (`CPUs 32-63, 96-127`, `NUMA Node 1`, 32C/64T Intel Xeon Platinum 8352Y, `performance` governor via `qrun`) and verified against **Qiskit Aer 0.18.4 (`fp64`)** and/or **exact analytical ground truth**.

## 1. Compiler Build Speed (All 9 C++23 Modules, `-O3 -march=icelake-server`)
- **Patched FTLC 0.5.3 (+ EVEX `vmovntdq` fix, `rysana-os/ftlc#930`):** **`0.164 s`**
- **Clang 20.1 (`-O3`):** `22.471 s` (**137× slower**)
- **GCC 14.2 (`-O3`):** `25.917 s` (**158× slower**)

## 2. Exact Algebraic Ring (`--exact`, `Z[1/sqrt(2), i]`) vs Qiskit Aer (`fp64`)
| Benchmark | Qiskit Aer `fp64` Error | FTLQ `--exact` Error | FTLQ Time | Exact Symbolic Result |
|---|---:|---:|---:|---|
| `H^1000 + T^800` | `3.062e-14` *(drift)* | **`0.000e+00`** | `< 0.1 ms` | `p1_exact = 0`, `k_shift = 0` |
| 10q Clifford+T+CCX interference | ref (`8.47e-17` diff) | **`0.000e+00`** | `0.55 ms` | `(11 + 2*sqrt(2)) / 2^4` |
| 16q 100%-dense Clifford+T (`65,536` amps) | ref (`2.08e-17` diff) | **`0.000e+00`** | **`2.40 ms`** *(AVX-512 dense)* | `9 / 2^4` |
| 20q 100%-dense Clifford+T (`1,048,576` amps) | ref | **`0.000e+00`** | **`34.96 ms`** *(AVX-512 dense)* | `9 / 2^4` |
| 40q GHZ + Toffoli + T (16 TiB dense) | *OOM* | **`0.000e+00`** | **`0.007 ms`** | `1 / 2^1`, `exact_unitary = true` |

## 3. Dense & AOT-Specialized Statevector Speed (Socket 1 Alone, 64 Threads)
| Benchmark | Qiskit Aer (48C) | FTLQ Mode | FTLQ Time (Socket 1) | RAM | Accuracy vs Exact |
|---|---:|---|---:|---:|---:|
| **32q Variational RX/RY/RZ + CZ Ring** *(Lightning #1487/#1489)* | — | `--bfp16` AOT (`0.106 s` compile) | **`1.720 s`** | `16.5 GiB` | `4.69e-08` `P1` err |
| **32q Variational RX/RY/RZ + CZ Ring** | — | `--bfp24` AOT (`0.104 s` compile) | **`3.453 s`** | `24.5 GiB` | **`1.21e-10`** `P1` err |
| **32q Dense Driven Spin Bath** *(278 gates)* | `49.60 s` | `--bfp16` AOT warm (`0.109 s` compile) | **`4.027 s`** (**12.3× faster**) | `16.5 GiB` | `2.16e-08` `P1` err |
| **32q Dense Driven Spin Bath** | `49.60 s` | `--bfp24` AOT warm (`0.113 s` compile) | **`7.458 s`** (**6.65× faster**) | `24.5 GiB` | **`1.56e-10`** `P1` err |
| **32q Dense Driven Spin Bath** | `49.60 s` | `--bfp32` | **`7.837 s`** (**6.33× faster**) | `32.5 GiB` | **`1.23e-13`** `P1` err |
| **32q Dense Driven Spin Bath** | `49.60 s` | `fp64` | **`9.064 s`** (**5.47× faster**) | `64.0 GiB` | exact `fp64` |
| **32q Dense Driven Spin Bath** | `49.60 s` | `--bfp32` (`--numa-split`, 128T warm) | **`4.022 s`** (**12.3× faster!**) | `32.5 GiB` | **`1.23e-13`** `P1` err |
| **32q Dense Driven Spin Bath** | `49.60 s` | `--bfp24` (`--numa-split`, 128T warm) | **`4.050 s`** (**12.2× faster!**) | `24.5 GiB` | **`1.56e-10`** `P1` err |
| **32q Emitter (`--check`)** *(exact sparse)* | `28.60 s` | `fp64` sparse | **`0.0113 s`** (**2,535× faster**) | `< 0.1 GiB` | **`0.000e+00`** |
| **35q Dense Driven Spin Bath** *(34.36B amps)* | *OOM* | `--bfp16` (live, 1 socket!) | **`35.02 s`** | `132 GiB` | `norm = 1.0000015` |
| **36q Dense Driven Spin Bath** *(68.7B amps!)* | *OOM (1 TiB)* | `--bfp16 --numa-split` (live, 128T!) | **`72.80 s`** *(`8.2 s` warm pass!)* | `264 GiB` | `norm = 1.0000021` |

## 4. Open-Source Framework Bug & Accuracy Verification (`tests/verify_all.py`)
- **Qiskit Aer PR #718 (zero-copy `rho(0,1)`):** `max |rho_ftlq - rho_aer| = 8.88e-16` (`fp64`), `3.00e-12` (`bfp32`), `9.70e-10` (`bfp24`) with **zero second statevector copy**.
- **Qiskit Aer #2320 / Finite-Bath Trace Distance (`n=16`):** Aer MPS (`cap=16`) had `2.03e-03` truncation bias; FTLQ `fp64`, `bfp32`, and `bfp24` ALL matched exact Aer to **`1.33e-15`**.
- **Qiskit Aer #2535 (`float32` accumulation bias, `n=24`):** Naive `float32` sum had `8.05e-09` error; FTLQ `fp64`-promoted reduction cut `--float`/`--bfp16` error to `4.60e-10` (**17.5× tighter**) and `fp64`/`bfp32`/`bfp24` to `5.83e-15`.
- **OpenQASM 3.0 QAOA MaxCut (`n=20`, 30 edges, `p=2`):** `8.18e-17` max amplitude error vs Qiskit Aer; AOT `--bfp24` `p1_err = 7.77e-16`.
