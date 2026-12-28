"""FTLQ — Faster-Than-Light Quantum Simulator Python API."""

from .circuit import Circuit
from .simulator import Simulator, RunResult

__all__ = ["Circuit", "Simulator", "RunResult"]
__version__ = "0.1.0"
