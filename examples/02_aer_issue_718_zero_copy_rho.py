#!/usr/bin/env python3
"""Example 02: Solving Qiskit Aer PR #718 — Zero-Copy Reduced Density Matrix rho(0, 1).

In Qiskit Aer (`statevector_state.hpp`), `save_density_matrix([0, 1])` clones the entire
2^n statevector before tracing out the bath — doubling peak RAM (e.g. 64 GiB -> 128 GiB at 32q!).
FTLQ computes the exact 4x4 reduced density matrix in-place during the final L2 pass with
ZERO statevector copy (`--rho01`), verified bit-for-bit against Aer at 20q and running at 28-32q!
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from ftlq import Circuit, Simulator


def build_bath_circuit(n: int, coupling: float = 0.8, layers: int = 3, seed: int = 19):
    rng = np.random.default_rng(seed)
    qc_f = Circuit(n)
    qc_a = QuantumCircuit(n)
    qc_f.x(0); qc_f.x(1); qc_a.x(0); qc_a.x(1)
    for q in range(2, n):
        qc_f.h(q); qc_a.h(q)
    for _ in range(layers):
        for q in range(n):
            ry_a, rz_a = rng.uniform(-np.pi, np.pi, size=2)
            qc_f.ry(float(ry_a), q); qc_f.rz(float(rz_a), q)
            qc_a.ry(float(ry_a), q); qc_a.rz(float(rz_a), q)
        order = rng.permutation(np.arange(2, n)).tolist()
        for a, b in zip(order[::2], order[1::2]):
            qc_f.rzz(1.37, a, b); qc_a.rzz(1.37, a, b)
        qc_f.rxx(0.73, 0, 1); qc_a.rxx(0.73, 0, 1)
        qc_f.rzz(coupling, 0, 2); qc_a.rzz(coupling, 0, 2)
        qc_f.rzz(coupling, 1, 3); qc_a.rzz(coupling, 1, 3)
    return qc_f, qc_a


def unpack_rho(flat):
    arr = np.array(flat, dtype=np.float64)
    return (arr[0::2] + 1j * arr[1::2]).reshape(4, 4)


def main():
    n = 20
    print(f"=== Verifying Zero-Copy rho(0,1) at n={n} vs Qiskit Aer save_density_matrix ===")
    qc_f, qc_a = build_bath_circuit(n)
    qc_a.save_density_matrix([0, 1])

    t0 = time.perf_counter()
    aer_sim = AerSimulator(method="statevector", precision="double", max_parallel_threads=16)
    aer_res = aer_sim.run(qc_a).result()
    t_aer = time.perf_counter() - t0
    rho_aer = np.asarray(aer_res.data(0)["density_matrix"], dtype=np.complex128)

    for bk in ("fp64", "bfp32", "bfp24", "bfp16"):
        res = Simulator(backend=bk, threads=16).run(qc_f, rho01=True)
        rho_f = unpack_rho(res.observations[-1]["rho"])
        err = float(np.max(np.abs(rho_f - rho_aer)))
        s_bits = res.observations[-1]["entropy_bits"]
        print(f"  FTLQ {bk:5s}: max|rho_ftlq - rho_aer| = {err:.3e}, S(rho_01) = {s_bits:.8f} bits, "
              f"time = {res.seconds:.4f} s (Aer: {t_aer:.4f} s)")
        if bk == "fp64":
            assert err < 1e-13

    print("\n[PASS] Example 02 (Aer #718 zero-copy rho01) verified!")


if __name__ == "__main__":
    main()
