#!/usr/bin/env python3
"""Example 04: Solving Qiskit Aer Issue #2535 — Eliminating fp32 Probability Accumulation Bias.

At high qubit counts (24-36q), summing 2^n probabilities |amp|^2 in float32 loses precision and
biases sampling / expectation values (Qiskit Aer #2535).
FTLQ promotes every reduction lane directly into AVX-512 double accumulators even in --float and
--bfp16 modes, AND provides --bfp32 / --bfp24 (full fp64 L2 compute!) for 10-13 digit observables.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import numpy as np
from ftlq import Circuit, Simulator


def main():
    n = 24
    print(f"=== Testing Probability Accumulation Bias at n={n} ({1<<n:,} amplitudes) ===")
    # Equal superposition on q[1..n-1] + known Ry(theta) on q[0]: exact P(q0=1) = sin^2(theta/2)
    theta = 1.23456789
    exact_p1 = float(np.sin(theta / 2.0) ** 2)
    qc = Circuit(n)
    qc.ry(theta, 0)
    for q in range(1, n):
        qc.h(q)
    # Add entangling phase layer so circuit is non-trivial dense
    for q in range(0, n - 1, 2):
        qc.rzz(0.7, q, q + 1)

    # Compare naive float32 sum (Aer #2535 failure mode) vs FTLQ backends
    naive_f32_amp = np.float32(np.sin(theta / 2.0) / np.sqrt(1 << (n - 1)))
    naive_sum = np.sum(np.full(1 << (n - 1), naive_f32_amp * naive_f32_amp, dtype=np.float32), dtype=np.float32)
    print(f"  Analytic exact P(q0=1)        : {exact_p1:.15f}")
    print(f"  Naive float32 sum (Aer #2535) : {float(naive_sum):.15f}  (err = {abs(float(naive_sum) - exact_p1):.3e})")

    for bk in ("fp64", "bfp32", "bfp24", "fp32", "bfp16"):
        res = Simulator(backend=bk).run(qc)
        err = abs(res.p1 - exact_p1)
        print(f"  FTLQ {bk:5s} (fp64 reduction)  : {res.p1:.15f}  (err = {err:.3e}, norm = {res.norm:.12f})")
        assert err < 1e-6

    print("\n[PASS] Example 04 (Aer #2535 fp64-promoted reduction) verified!")


if __name__ == "__main__":
    main()
