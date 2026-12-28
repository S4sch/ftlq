"""High-performance Python runner for the FTLQ C++23 AVX-512 / FTLC engine."""

from __future__ import annotations
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

from .circuit import Circuit


DEFAULT_FTLQ_BIN = os.environ.get(
    "FTLQ_BIN",
    "/home/deck/.gemini/antigravity/scratch/ftlq/build/ftlq",
)
DEFAULT_QRUN = os.environ.get("FTLQ_QRUN", "/home/deck/bin/qrun")


@dataclass
class RunResult:
    summary: Dict[str, Any]
    observations: List[Dict[str, Any]] = field(default_factory=list)
    statevector: Any = None
    stderr: str = ""

    @property
    def p1(self) -> float:
        return float(self.summary.get("p1_emitter", 0.0))

    @property
    def p1_exact(self) -> Optional[str]:
        return self.summary.get("p1_exact")

    @property
    def norm(self) -> float:
        return float(self.summary.get("norm", 0.0))

    @property
    def seconds(self) -> float:
        return float(
            self.summary.get(
                "seconds_run",
                self.summary.get("seconds_apply", self.summary.get("seconds_total", 0.0)),
            )
        )


class Simulator:
    """Unified FTLQ Simulator supporting Exact Z[1/sqrt(2),i], FTL-RAM, FTL-ADP, and FTLC AOT."""

    def __init__(
        self,
        backend: str = "auto",
        *,
        aot: bool = False,
        threads: Optional[int] = None,
        socket1: bool = True,
        ftlq_bin: str = DEFAULT_FTLQ_BIN,
    ):
        self.backend = backend
        self.aot = aot
        self.threads = threads
        self.socket1 = socket1
        self.ftlq_bin = ftlq_bin if os.path.exists(ftlq_bin) else (shutil.which("ftlq") or ftlq_bin)

    def _resolve_backend(self, circuit: Circuit) -> str:
        if self.backend != "auto":
            return self.backend
        if circuit.is_exact_clifford_t and not self.aot:
            return "exact"
        if circuit.num_qubits <= 34:
            return "fp64"
        if circuit.num_qubits == 35:
            return "bfp32"
        return "bfp24"

    def run(
        self,
        circuit_or_qasm: Union[Circuit, str],
        *,
        rho01: bool = False,
        numa_split: bool = False,
        dump_statevector: bool = False,
        repeats: int = 1,
        adp_budget: Optional[float] = None,
        adp_thresh: Optional[float] = None,
        min_free_gib: Optional[float] = None,
        extra_args: Optional[List[str]] = None,
    ) -> RunResult:
        is_qasm_file = isinstance(circuit_or_qasm, str) and os.path.isfile(circuit_or_qasm)
        is_qasm_str = isinstance(circuit_or_qasm, str) and not is_qasm_file

        if isinstance(circuit_or_qasm, Circuit):
            backend = self._resolve_backend(circuit_or_qasm)
        else:
            backend = "fp64" if self.backend == "auto" else self.backend

        tmp_paths: List[str] = []
        try:
            if is_qasm_file:
                in_path = circuit_or_qasm
                subcmd = "exact" if backend == "exact" else ("specialize" if self.aot else "qasm")
            elif is_qasm_str:
                tf = tempfile.NamedTemporaryFile("w", suffix=".qasm", delete=False)
                tf.write(circuit_or_qasm)
                tf.close()
                in_path = tf.name
                tmp_paths.append(in_path)
                subcmd = "exact" if backend == "exact" else ("specialize" if self.aot else "qasm")
            else:
                tf = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
                tf.write(circuit_or_qasm.to_ftlq_text())
                tf.close()
                in_path = tf.name
                tmp_paths.append(in_path)
                subcmd = "exact" if backend == "exact" else ("specialize" if self.aot else "run")

            cmd: List[str] = []
            if self.socket1 and not numa_split and os.path.exists(DEFAULT_QRUN):
                cmd.append(DEFAULT_QRUN)
            cmd.extend([self.ftlq_bin, subcmd, in_path])

            if subcmd == "specialize":
                spec_out = in_path + ".spec"
                cmd.append(spec_out)
                tmp_paths.extend([spec_out, spec_out + ".gen.cpp"])

            flag_map = {
                "fp64": None,
                "fp32": "--float",
                "bfp32": "--bfp32",
                "bfp24": "--bfp24",
                "bfp16": "--bfp16",
                "adp": "--adp",
                "exact": "--exact",
            }
            if backend not in flag_map:
                raise ValueError(f"unknown backend '{backend}', choose from {list(flag_map)}")
            if flag_map[backend] and subcmd != "exact":
                cmd.append(flag_map[backend])

            if self.threads is not None:
                cmd.extend(["--threads", str(self.threads)])
            if rho01:
                cmd.append("--rho01")
            if numa_split:
                cmd.append("--numa-split")
            if repeats > 1:
                cmd.extend(["--repeats", str(repeats)])
            if adp_budget is not None:
                cmd.extend(["--adp-budget", str(adp_budget)])
            if adp_thresh is not None:
                cmd.extend(["--adp-thresh", str(adp_thresh)])
            if min_free_gib is not None:
                cmd.extend(["--min-free-gib", str(min_free_gib)])

            dump_path = None
            if dump_statevector:
                dump_path = in_path + ".sv.bin"
                tmp_paths.append(dump_path)
                cmd.extend(["--dump", dump_path])

            if extra_args:
                cmd.extend(extra_args)

            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
            obs: List[Dict[str, Any]] = []
            summary: Dict[str, Any] = {}
            for ln in lines:
                obj = json.loads(ln)
                if "rho" in obj and "step" in obj:
                    obs.append(obj)
                else:
                    summary = obj

            sv = None
            if dump_path and os.path.exists(dump_path):
                import numpy as np
                dt = np.complex64 if backend == "fp32" else np.complex128
                sv = np.fromfile(dump_path, dtype=dt).astype(np.complex128)

            return RunResult(summary=summary, observations=obs, statevector=sv, stderr=proc.stderr.strip())
        finally:
            for p in tmp_paths:
                if os.path.exists(p):
                    try:
                        os.unlink(p)
                    except OSError:
                        pass
