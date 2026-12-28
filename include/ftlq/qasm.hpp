#pragma once
#include "ftlq/types.hpp"

#include <string>

namespace qsim {

// Native zero-dependency OpenQASM 2.0 / 3.0 parser.
// Supports: OPENQASM 2.0/3.0, include "qelib1.inc"/"stdgates.inc", qreg q[N], qubit[N] q,
// creg/bit, barrier, measure (ignored for statevector), arithmetic angle expressions (+,-,*,/,pi),
// and all standard 1q/2q/3q gates (x,y,z,h,s,sdg,t,tdg,sx,rx,ry,rz,p,u,u1,u2,u3,cx,cy,cz,swap,
// crx,cry,crz,cp,rxx,ryy,rzz,ccx/toffoli).
Circuit read_qasm(const char* path);
Circuit parse_qasm_string(const std::string& src, const char* label = "<qasm>");

} // namespace qsim
