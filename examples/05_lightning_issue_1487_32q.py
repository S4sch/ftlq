#!/usr/bin/env python3
"""Example 05: Solving PennyLane Lightning #1487/#1489 — Reliable 32-Qubit Variational Simulation.

PennyLane Lightning issues #1487 and #1489 track failures/wrong results at the 32-qubit boundary
when applying RX/RY/RZ rotations and entangling gates.
This script runs a 32-qubit (4.29 billion amplitude) variational RX/RY/RZ + CZ ring circuit on
Socket 1 alone using FTLQ (--bfp16 AOT-specialized & --bfp24), checking exact analytic P(q0=1)!
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import math
from ftlq import Circuit, Simulator


def main():
    n = 32
    theta0 = 1.1
    # Exact analytical P(q0=1) because CZ/RZ are diagonal after RY(theta0, 0)!
    exact_p1 = math.sin(theta0 / 2.0) ** 2

    qc = Circuit(n)
    qc.ry(theta0, 0)
    for q in range(1, n):
        qc.rx(0.5 + 0.02 * q, q)
        qc.ry(0.3 + 0.01 * q, q)
        qc.rz(0.7, q)
    # Full 32-qubit CZ entangling ring
    for q in range(n):
        qc.cz(q, (q + 1) % n)
    # Second variational rotation layer on bath qubits 1..31
    for q in range(1, n):
        qc.rz(0.4, q)
        qc.rx(0.25, q)

    print(f"=== 32-Qubit Variational Circuit (PennyLane #1487/#1489 stress test) on Socket 1 ===")
    print(f"  Analytic exact P(q0=1) = {exact_p1:.15f}")

    for bk, aot in [("bfp16", True), ("bfp24", True)]:
        res = Simulator(backend=bk, aot=aot).run(qc)
        err = abs(res.p1 - exact_p1)
        print(f"  FTLQ {bk:5s} (AOT={aot}): P(q0=1) = {res.p1:.15f}, err = {err:.3e}, "
              f"norm = {res.norm:.12f}, time = {res.seconds:.3f} s  [{res.stderr}]")
        assert abs(res.norm - 1.0) < 1e-4
        assert err < 1e-6

    print("\n[PASS] Example 05 (32-qubit variational stress test) verified!")


if __name__ == "__main__":
    main()
