#!/usr/bin/env python3
"""Example 06: Native OpenQASM 3.0 QAOA MaxCut Circuit — Verified vs Qiskit Aer + FTLC AOT."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from ftlq import Simulator


def build_qaoa_qasm3(n: int, p: int = 2, gamma: float = 0.65, beta: float = 0.42):
    lines = ["OPENQASM 3.0;", f"qubit[{n}] q;"]
    for q in range(n):
        lines.append(f"h q[{q}];")
    # 3-regular-like ring + chords graph
    edges = [(i, (i + 1) % n) for i in range(n)] + [(i, (i + n // 2) % n) for i in range(n // 2)]
    for layer in range(p):
        g = gamma * (1.0 + 0.15 * layer)
        b = beta * (1.0 - 0.10 * layer)
        for u, v in edges:
            lines.append(f"rzz({2.0 * g:.12g}) q[{u}], q[{v}];")
        for q in range(n):
            lines.append(f"rx({2.0 * b:.12g}) q[{q}];")
    return "\n".join(lines) + "\n", edges


def main():
    n = 20
    qasm_src, edges = build_qaoa_qasm3(n, p=2)
    print(f"=== OpenQASM 3.0 QAOA MaxCut (n={n}, {len(edges)} edges, p=2 layers) ===")

    # Reference in Qiskit Aer
    qc_aer = QuantumCircuit(n)
    for q in range(n): qc_aer.h(q)
    for layer in range(2):
        g = 0.65 * (1.0 + 0.15 * layer)
        b = 0.42 * (1.0 - 0.10 * layer)
        for u, v in edges: qc_aer.rzz(2.0 * g, u, v)
        for q in range(n): qc_aer.rx(2.0 * b, q)
    qc_aer.save_statevector()
    sv_aer = np.asarray(AerSimulator(method="statevector", precision="double").run(qc_aer).result().get_statevector())
    p1_aer = float(np.sum(np.abs(sv_aer[1::2]) ** 2))

    res_fp64 = Simulator(backend="fp64").run(qasm_src, dump_statevector=True)
    max_err = float(np.max(np.abs(res_fp64.statevector - sv_aer)))
    print(f"  FTLQ OpenQASM 3.0 fp64    : max_amp_err vs Aer = {max_err:.3e}, p1_err = {abs(res_fp64.p1 - p1_aer):.3e}")
    assert max_err < 1e-13

    res_aot = Simulator(backend="bfp24", aot=True).run(qasm_src)
    print(f"  FTLQ AOT-Specialized bfp24: p1_err vs Aer = {abs(res_aot.p1 - p1_aer):.3e}  [{res_aot.stderr}]")
    assert abs(res_aot.p1 - p1_aer) < 1e-8

    print("\n[PASS] Example 06 (OpenQASM 3.0 QAOA MaxCut) verified!")


if __name__ == "__main__":
    main()
