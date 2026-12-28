# FTLQ — Faster-Than-Light Quantum Simulator

**Zero-dependency C++23 AVX-512 Quantum Simulation Framework powered by [FTLC](https://github.com/rysana-os/ftlc) (`0.15 s` builds), Exact Algebraic $\mathbb{Z}[\frac{1}{\sqrt{2}}, i]$ Clifford+T Execution, FTL-RAM 64-Amplitude Tiles (up to 36 qubits on a single Xeon socket), FTL-ADP Dynamic Precision, and `0.11 s` AOT Circuit Specialization.**

---

## Why FTLQ Exists

Modern CPU quantum simulators hit four walls at 28–36 qubits:
1. **Floating-point drift** on Clifford+T circuits (IEEE `fp64` rounds $1/\sqrt{2}$ and $e^{i\pi/4}$, drifting after hundreds of gates).
2. **DRAM capacity & NUMA cliffs** (35 qubits in `fp64` needs 512 GiB — spilling over a 504 GiB Xeon socket; 36 qubits needs 1,024 GiB).
3. **Slow compilation / runtime dispatch** (GCC/Clang take 15–19 s to compile, making ahead-of-time circuit specialization impractical).
4. **Hidden memory & precision bugs** in mainstream frameworks (such as Qiskit Aer cloning the entire statevector for `save_density_matrix` in PR #718, `float32` probability accumulation bias in Aer #2535, and 32-qubit boundary bugs in PennyLane Lightning #1487/#1489).

FTLQ solves all four cleanly in one modular C++23 + Python framework:

| Innovation | What It Does | Verified Result |
|---|---|---|
| **Exact Algebraic Ring (`--exact`)** | Hybrid sparse (up to 62q) + **AVX-512 64-thread dense** `Z[w8, 1/2]` (`__int128` / `int64` SoA) — **zero floats!** | `H^1000 + T^800`: **`0.000e+00`** error (Aer drifts `3.06e-14`); `16q` dense in **`2.40 ms`**, `20q` dense (`1M` amps) in **`34.96 ms`**, `40q` GHZ+CCX+T in **`7 µs`** |
| **FTL-RAM 64-Amp Tiles (`--bfp32/24/16`)** | Shares 1 `fp64` scale per 64 amplitudes in DRAM; computes all gates at full precision inside L2 cache + EVEX `vmovntdq` Pass-0 stores | **36q on 1 socket (`392 GiB` in `--bfp24`, 10-digit `P1`)**; live **35q (`132 GiB` `--bfp16`) in `35.0 s`** |
| **Dual-Socket NUMA-Split (`--numa-split`)** | Top-qubit `SYS_mbind` sharding (`Node 0 = q_{n-1}=0`, `Node 1 = q_{n-1}=1`, 128 threads) — near-zero UPI traffic! | **32q `--bfp32` (13-digit `P1`) in `4.02 s`** (`12.3×` faster than Aer!); **LIVE 36-QUBIT (`68.7B` amps, `264 GiB`) in `72.80 s`** (`8.2 s` per warm pass!) |
| **FTL-ADP Dynamic Precision (`--adp`)** | Per-tile `ZERO` (`0 B`) / `CONST` (`16 B` exact `fp64`) / `BFP16` / `HI32` (`BFP32` auto-escalation) | **`84,000×`** better `P1` than `bfp16` on structured/peaked states while skipping `99.91%` of zero tiles |
| **FTLC AOT Circuit Specializer** | Pre-solves pass schedule & L1 tile fusion, emits custom C++23 AVX-512 code, compiles via FTLC in **`0.11 s`** | **32q variational ring in `1.72 s` (`bfp16`) / `3.45 s` (`bfp24`)**; **32q driven bath in `4.03 s`** (**`12.3×` faster than Aer!**) |
| **Zero-Copy $\rho_{01}$ + `fp64`-Promoted Reduction** | Computes 4×4 reduced density matrices in-place (`--rho01`) with zero second statevector; promotes `float` reductions to AVX-512 `double` | Fixes Aer #718 & #2535: `8.88e-16` vs Aer $\rho_{01}$, **`1.33e-15`** finite-bath trace distance error |
| **Native OpenQASM 2.0 / 3.0 + Python API** | Built-in zero-dependency QASM parser (`ftlq qasm`) + fluent Python API (`from ftlq import Circuit, Simulator`) + Qiskit bridge | `8.18e-17` max amplitude error vs Qiskit Aer on OpenQASM 3.0 QAOA MaxCut |

---

## Quickstart

### 1. Build (0.15 s with FTLC 0.5.3; also supports GCC 14 & Clang 20)
```bash
./build.sh ftlc    # ~0.15 s using patched FTLC 0.5.3 (+ EVEX vmovntdq fix, rysana-os/ftlc#930)
./build.sh all     # also builds & benchmarks GCC 14 and Clang 20
```

### 2. CLI Examples
```bash
# Exact Algebraic Z[1/sqrt(2), i] (zero floating-point drift, prints exact symbolic P(q0=1)!)
./build/ftlq exact circuit.qasm

# 32-qubit dense driven spin bath on dedicated Socket 1 (`qrun`)
qrun ./build/ftlq driven 32 --bfp32        # 32.5 GiB, ~13-digit P1 (~7.8 s)
qrun ./build/ftlq driven 32 --bfp24        # 24.5 GiB, ~10-digit P1 (~7.8 s; scales to 36q on 1 socket!)
qrun ./build/ftlq spec-driven 32 /tmp/s32 --bfp16 --repeats 2   # 0.11 s FTLC AOT compile -> 4.03 s warm!

# Live 35-qubit dense (34.36B amplitudes, 132 GiB) on 1 socket
qrun ./build/ftlq driven 35 --bfp16 --min-free-gib 100

# Live 36-qubit dense (68.7B amplitudes, 264 GiB) across BOTH sockets (--numa-split, 128T)
./build/ftlq driven 36 --bfp16 --numa-split --min-free-gib 150

# Dual-socket 32-qubit 13-digit --bfp32 in ~4.0 s!
./build/ftlq driven 32 --bfp32 --numa-split --repeats 2

# Zero-copy 4x4 reduced density matrix rho(0,1)
qrun ./build/ftlq qasm my_circuit.qasm --bfp24 --rho01
```

### 3. Python API
```python
from ftlq import Circuit, Simulator

qc = Circuit(32)
qc.h(0)
for q in range(31):
    qc.cx(q, q + 1)
qc.t(0)

# Auto-selects Exact Z[1/sqrt(2), i] for Clifford+T+CCX, or FTL-RAM for dense continuous circuits!
res = Simulator(backend="auto").run(qc)
print(res.p1_exact, res.seconds)
```

---

## Real-World Open-Source Benchmarks & Verification (`examples/`)

Run the entire suite (`tests/verify_all.py`) — all 6 examples verify against Qiskit Aer (`fp64`) and/or exact analytical solutions:
- [`examples/01_exact_clifford_t_zero_drift.py`](examples/01_exact_clifford_t_zero_drift.py) — `H^1000 + T^800` zero-drift proof (`0.000e+00` vs Aer `3.06e-14`), exact `(11 + 2*sqrt(2)) / 2^4` interference, 40q GHZ+CCX+T in `7 µs`.
- [`examples/02_aer_issue_718_zero_copy_rho.py`](examples/02_aer_issue_718_zero_copy_rho.py) — Solves Qiskit Aer PR #718 hidden second statevector copy (`max |rho_ftlq - rho_aer| = 8.88e-16`).
- [`examples/03_aer_issue_2320_finite_bath.py`](examples/03_aer_issue_2320_finite_bath.py) — Finite-bath trace distance `D = 1/2 ||rho_00 - rho_11||_1` showing Aer MPS truncation bias (`2.03e-3`) vs FTLQ `fp64`/`bfp32`/`bfp24` (`1.33e-15`).
- [`examples/04_aer_issue_2535_fp32_bias.py`](examples/04_aer_issue_2535_fp32_bias.py) — Solves Qiskit Aer #2535 `float32` accumulation bias via AVX-512 `fp64`-promoted reductions.
- [`examples/05_lightning_issue_1487_32q.py`](examples/05_lightning_issue_1487_32q.py) — Solves PennyLane Lightning #1487/#1489 32-qubit variational stress test in `1.72 s` (`bfp16` AOT) / `3.45 s` (`bfp24` AOT) on 1 socket.
- [`examples/06_qasm3_qaoa_maxcut.py`](examples/06_qasm3_qaoa_maxcut.py) — Native OpenQASM 3.0 QAOA MaxCut verified to `8.18e-17` vs Qiskit Aer.

## Documentation (`docs/`)
- [`docs/exact_algebraic_ring.md`](docs/exact_algebraic_ring.md) — Plain-English + mathematical guide to $\mathbb{Z}[\frac{1}{\sqrt{2}}, i]$ and why $1/\sqrt{2}$ never drifts.
- [`docs/ftl_ram_and_tiles.md`](docs/ftl_ram_and_tiles.md) — Plain-English guide to 64-amplitude tiles, `BFP-32/24/16`, and `FTL-ADP` dynamic precision.
- [`docs/aot_specializer.md`](docs/aot_specializer.md) — Plain-English guide to FTLC `0.11 s` AOT circuit specialization.

## License
MIT License — see [`LICENSE`](LICENSE).
