"""Fluent Python circuit builder, OpenQASM 2/3 bridge, and Qiskit adapter for FTLQ."""

from __future__ import annotations
from typing import List, Tuple, Sequence, Optional


EXACT_CLIFFORD_T_GATES = frozenset({
    "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx",
    "cx", "cy", "cz", "swap", "ccx",
})


class Circuit:
    """Lightweight quantum circuit that compiles directly to FTLQ native IR or OpenQASM 3.0."""

    def __init__(self, num_qubits: int):
        if num_qubits < 1 or num_qubits > 62:
            raise ValueError(f"num_qubits must be in 1..62, got {num_qubits}")
        self.num_qubits = int(num_qubits)
        # Each entry: (gate_name, tuple_of_qubits, tuple_of_float_params)
        self.ops: List[Tuple[str, Tuple[int, ...], Tuple[float, ...]]] = []

    def _add(self, name: str, qubits: Sequence[int], params: Sequence[float] = ()) -> "Circuit":
        qs = tuple(int(q) for q in qubits)
        for q in qs:
            if q < 0 or q >= self.num_qubits:
                raise ValueError(f"qubit {q} out of range [0, {self.num_qubits})")
        if len(set(qs)) != len(qs):
            raise ValueError(f"gate '{name}' requires distinct qubits, got {qs}")
        self.ops.append((name, qs, tuple(float(p) for p in params)))
        return self

    # --- Clifford + T + Toffoli (100% exact on the Z[1/sqrt(2), i] backend!) ---
    def x(self, q: int) -> "Circuit": return self._add("x", (q,))
    def y(self, q: int) -> "Circuit": return self._add("y", (q,))
    def z(self, q: int) -> "Circuit": return self._add("z", (q,))
    def h(self, q: int) -> "Circuit": return self._add("h", (q,))
    def s(self, q: int) -> "Circuit": return self._add("s", (q,))
    def sdg(self, q: int) -> "Circuit": return self._add("sdg", (q,))
    def t(self, q: int) -> "Circuit": return self._add("t", (q,))
    def tdg(self, q: int) -> "Circuit": return self._add("tdg", (q,))
    def sx(self, q: int) -> "Circuit": return self._add("sx", (q,))
    def cx(self, ctrl: int, tgt: int) -> "Circuit": return self._add("cx", (ctrl, tgt))
    def cy(self, ctrl: int, tgt: int) -> "Circuit": return self._add("cy", (ctrl, tgt))
    def cz(self, ctrl: int, tgt: int) -> "Circuit": return self._add("cz", (ctrl, tgt))
    def swap(self, a: int, b: int) -> "Circuit": return self._add("swap", (a, b))
    def ccx(self, c1: int, c2: int, tgt: int) -> "Circuit": return self._add("ccx", (c1, c2, tgt))

    # --- Continuous Rotation & Entangling Gates ---
    def rx(self, theta: float, q: int) -> "Circuit": return self._add("rx", (q,), (theta,))
    def ry(self, theta: float, q: int) -> "Circuit": return self._add("ry", (q,), (theta,))
    def rz(self, theta: float, q: int) -> "Circuit": return self._add("rz", (q,), (theta,))
    def p(self, phi: float, q: int) -> "Circuit": return self._add("p", (q,), (phi,))
    def u(self, theta: float, phi: float, lam: float, q: int) -> "Circuit":
        return self._add("u", (q,), (theta, phi, lam))
    def crx(self, theta: float, ctrl: int, tgt: int) -> "Circuit": return self._add("crx", (ctrl, tgt), (theta,))
    def cry(self, theta: float, ctrl: int, tgt: int) -> "Circuit": return self._add("cry", (ctrl, tgt), (theta,))
    def crz(self, theta: float, ctrl: int, tgt: int) -> "Circuit": return self._add("crz", (ctrl, tgt), (theta,))
    def cp(self, phi: float, ctrl: int, tgt: int) -> "Circuit": return self._add("cp", (ctrl, tgt), (phi,))
    def rxx(self, theta: float, a: int, b: int) -> "Circuit": return self._add("rxx", (a, b), (theta,))
    def ryy(self, theta: float, a: int, b: int) -> "Circuit": return self._add("ryy", (a, b), (theta,))
    def rzz(self, theta: float, a: int, b: int) -> "Circuit": return self._add("rzz", (a, b), (theta,))

    # --- In-Place Zero-Copy Reduced Density Matrix Observation ---
    def observe(self, *qubits: int) -> "Circuit":
        if len(qubits) not in (1, 2):
            raise ValueError("observe supports 1 or 2 qubits")
        return self._add("observe", qubits)

    @property
    def is_exact_clifford_t(self) -> bool:
        return all(nm == "observe" or nm in EXACT_CLIFFORD_T_GATES for nm, _, _ in self.ops)

    def to_ftlq_text(self) -> str:
        lines = [f"qubits {self.num_qubits}"]
        for name, qs, ps in self.ops:
            q_part = " ".join(str(q) for q in qs)
            if ps:
                p_part = " ".join(f"{p:.17g}" for p in ps)
                lines.append(f"{name} {q_part} {p_part}")
            else:
                lines.append(f"{name} {q_part}")
        return "\n".join(lines) + "\n"

    def to_qasm(self) -> str:
        lines = ["OPENQASM 3.0;", f"qubit[{self.num_qubits}] q;"]
        for name, qs, ps in self.ops:
            if name == "observe":
                continue
            q_part = ", ".join(f"q[{q}]" for q in qs)
            if ps:
                p_part = ", ".join(f"{p:.17g}" for p in ps)
                lines.append(f"{name}({p_part}) {q_part};")
            else:
                lines.append(f"{name} {q_part};")
        return "\n".join(lines) + "\n"

    @classmethod
    def from_qiskit(cls, qc) -> "Circuit":
        """Convert a Qiskit QuantumCircuit directly into an FTLQ Circuit (zero intermediate overhead)."""
        out = cls(qc.num_qubits)
        q_index = {q: i for i, q in enumerate(qc.qubits)}
        for inst in qc.data:
            op = inst.operation
            name = op.name.lower()
            if name in ("barrier", "measure", "id", "save_statevector", "save_density_matrix"):
                continue
            qs = [q_index[q] for q in inst.qubits]
            ps = [float(p) for p in op.params]
            if name == "u1":
                name = "p"
            elif name == "u3":
                name = "u"
            elif name == "u2":
                import math
                ps = [math.pi / 2.0, ps[0], ps[1]]
                name = "u"
            elif name == "toffoli":
                name = "ccx"
            out._add(name, qs, ps)
        return out
