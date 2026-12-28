#!/usr/bin/env python3
"""FTLQ Master End-to-End Verification & Real-World Examples Test Suite."""
import os, subprocess, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PY = sys.executable

EXAMPLES = [
    "examples/01_exact_clifford_t_zero_drift.py",
    "examples/02_aer_issue_718_zero_copy_rho.py",
    "examples/03_aer_issue_2320_finite_bath.py",
    "examples/04_aer_issue_2535_fp32_bias.py",
    "examples/05_lightning_issue_1487_32q.py",
    "examples/06_qasm3_qaoa_maxcut.py",
]

def main():
    print("============================================================")
    print("FTLQ MASTER VERIFICATION SUITE")
    print("============================================================")
    for ex in EXAMPLES:
        path = os.path.join(ROOT, ex)
        print(f"\n>>> Running {ex} ...")
        subprocess.run([PY, path], check=True)
    print("\n============================================================")
    print("ALL 6 VERIFICATION SUITES PASSED!")
    print("============================================================")

if __name__ == "__main__":
    main()
