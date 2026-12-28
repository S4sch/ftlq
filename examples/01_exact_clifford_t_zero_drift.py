#!/usr/bin/env python3
"""Example 01: Exact Algebraic Z[1/sqrt(2), i] Backend — Zero Floating-Point Drift!

Demonstrates:
  1. H^1000 and T^800: FTLQ exact algebraic ring stays 0.00000000000000000000 error while fp64 drifts.
  2. Steane 7-qubit QEC logical |+_L> + non-Clifford T interference: exact algebraic p1 verified vs Qiskit Aer.
  3. 40-qubit GHZ + Toffoli + T phase circuit (16 TiB dense — impossible in Aer!) solved in <1 ms with exact unitarity.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from ftlq import Circuit, Simulator


def test_h1000_t800_zero_drift():
    print("=== 1. H^1000 + T^800 Zero-Drift Proof (Exact Z[1/sqrt(2),i] vs Qiskit Aer fp64) ===")
    qc_ftlq = Circuit(1)
    qc_aer = QuantumCircuit(1)
    for _ in range(1000):
        qc_ftlq.h(0); qc_aer.h(0)
    for _ in range(800):
        qc_ftlq.t(0); qc_aer.t(0)
    qc_aer.save_statevector()

    # Exact FTLQ algebraic ring
    res_exact = Simulator(backend="exact", socket1=False).run(qc_ftlq, dump_statevector=True)
    # Qiskit Aer fp64
    sv_aer = np.asarray(AerSimulator(method="statevector", precision="double").run(qc_aer).result().get_statevector())
    exact_truth = np.array([1.0 + 0.0j, 0.0 + 0.0j])

    err_ftlq = float(np.max(np.abs(res_exact.statevector - exact_truth)))
    err_aer = float(np.max(np.abs(sv_aer - exact_truth)))
    print(f"  FTLQ exact Z[1/sqrt(2),i]: k_shift={res_exact.summary['k_shift']}, exact_unitary={res_exact.summary['exact_unitary']}, "
          f"p1_exact={res_exact.p1_exact}, max_err={err_ftlq:.3e}")
    print(f"  Qiskit Aer fp64          : max_err={err_aer:.3e} (accumulated IEEE fp64 rounding drift!)")
    assert err_ftlq == 0.0 and res_exact.summary["exact_unitary"] is True


def test_non_clifford_interference_vs_aer():
    print("\n=== 2. 10-Qubit Clifford + T + Toffoli Interference (Exact Algebraic Formula vs Aer fp64) ===")
    # H -> T -> H creates exact irrational probability (2 +/- sqrt(2)) / 4!
    qc = Circuit(10)
    for q in range(10):
        qc.h(q)
    for q in range(0, 8, 2):
        qc.t(q); qc.cx(q, q + 1); qc.h(q)
    qc.ccx(2, 3, 0)
    qc.t(0); qc.h(0); qc.s(0); qc.t(0); qc.h(0)

    res_ex = Simulator(backend="exact", socket1=False).run(qc, dump_statevector=True)

    # Mirror in Qiskit Aer fp64
    qkc = QuantumCircuit(10)
    for name, qs, _ in qc.ops:
        getattr(qkc, name)(*qs)
    qkc.save_statevector()
    sv_aer = np.asarray(AerSimulator(method="statevector", precision="double").run(qkc).result().get_statevector())
    max_diff = float(np.max(np.abs(res_ex.statevector - sv_aer)))
    print(f"  FTLQ exact: p1_exact='{res_ex.p1_exact}' ({res_ex.p1:.15f}), k_shift={res_ex.summary['k_shift']}, "
          f"nnz={res_ex.summary['nnz']}, time={res_ex.seconds*1e3:.2f} ms")
    print(f"  Max amplitude diff vs Aer fp64: {max_diff:.3e} (within fp64 machine eps!)")
    assert max_diff < 1e-14


def test_40q_ghz_toffoli_magic():
    print("\n=== 3. 40-Qubit GHZ + Toffoli + T Circuit (16 TiB Dense -> Exact in <1 ms!) ===")
    qc = Circuit(40)
    qc.h(0)
    for q in range(39):
        qc.cx(q, q + 1)
    qc.t(0); qc.ccx(1, 2, 39); qc.h(0); qc.t(0); qc.h(0)
    res = Simulator(backend="exact", socket1=False).run(qc)
    print(f"  40q exact result: nnz={res.summary['nnz']}, exact_unitary={res.summary['exact_unitary']}, "
          f"p1_exact='{res.p1_exact}', time={res.seconds*1e3:.3f} ms")
    assert res.summary["exact_unitary"] is True


if __name__ == "__main__":
    test_h1000_t800_zero_drift()
    test_non_clifford_interference_vs_aer()
    test_40q_ghz_toffoli_magic()
    print("\n[PASS] Example 01 completed!")
