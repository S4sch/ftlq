#include "ftlq/modules.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace qsim {

static Gate g1(int q, cd a, cd b, cd c, cd d) {
    Gate g; g.nq = 1; g.q[0] = q; g.m[0] = a; g.m[1] = b; g.m[2] = c; g.m[3] = d; return g;
}
static Gate g2(int qh, int ql, const cd* m) {
    Gate g; g.nq = 2; g.q[0] = qh; g.q[1] = ql; for (int i = 0; i < 16; ++i) g.m[i] = m[i]; return g;
}
static Gate g2_controlled(int c, int t, cd a, cd b, cd cc, cd d) {
    cd m[16] = {};
    m[0] = 1; m[5] = 1; m[10] = a; m[11] = b; m[14] = cc; m[15] = d;
    return g2(c, t, m);
}

bool make_gate(const std::string& name, const std::vector<int>& qs, const std::vector<double>& ps, Gate& out) {
    auto need = [&](size_t nq, size_t np) {
        if (qs.size() != nq || ps.size() != np)
            die("gate '%s' needs a different number of qubits / parameters", name.c_str());
    };
    const double h = 1.0 / std::sqrt(2.0);
    if (name == "x") { need(1, 0); out = g1(qs[0], 0, 1, 1, 0); }
    else if (name == "y") { need(1, 0); out = g1(qs[0], 0, -I1, I1, 0); }
    else if (name == "z") { need(1, 0); out = g1(qs[0], 1, 0, 0, -1); }
    else if (name == "h") { need(1, 0); out = g1(qs[0], h, h, h, -h); }
    else if (name == "s") { need(1, 0); out = g1(qs[0], 1, 0, 0, I1); }
    else if (name == "sdg") { need(1, 0); out = g1(qs[0], 1, 0, 0, -I1); }
    else if (name == "t") { need(1, 0); out = g1(qs[0], 1, 0, 0, std::polar(1.0, M_PI / 4)); }
    else if (name == "tdg") { need(1, 0); out = g1(qs[0], 1, 0, 0, std::polar(1.0, -M_PI / 4)); }
    else if (name == "sx") { need(1, 0); out = g1(qs[0], cd(0.5, 0.5), cd(0.5, -0.5), cd(0.5, -0.5), cd(0.5, 0.5)); }
    else if (name == "rx") { need(1, 1); double c = std::cos(ps[0] / 2), s = std::sin(ps[0] / 2); out = g1(qs[0], c, -I1 * s, -I1 * s, c); }
    else if (name == "ry") { need(1, 1); double c = std::cos(ps[0] / 2), s = std::sin(ps[0] / 2); out = g1(qs[0], c, -s, s, c); }
    else if (name == "rz") { need(1, 1); out = g1(qs[0], std::polar(1.0, -ps[0] / 2), 0, 0, std::polar(1.0, ps[0] / 2)); }
    else if (name == "p") { need(1, 1); out = g1(qs[0], 1, 0, 0, std::polar(1.0, ps[0])); }
    else if (name == "u") {
        need(1, 3);
        double c = std::cos(ps[0] / 2), s = std::sin(ps[0] / 2);
        out = g1(qs[0], c, -std::polar(1.0, ps[2]) * s, std::polar(1.0, ps[1]) * s, std::polar(1.0, ps[1] + ps[2]) * c);
    }
    else if (name == "m1") {
        need(1, 8);
        out = g1(qs[0], cd(ps[0], ps[1]), cd(ps[2], ps[3]), cd(ps[4], ps[5]), cd(ps[6], ps[7]));
    }
    else if (name == "cx") { need(2, 0); out = g2_controlled(qs[0], qs[1], 0, 1, 1, 0); }
    else if (name == "cy") { need(2, 0); out = g2_controlled(qs[0], qs[1], 0, -I1, I1, 0); }
    else if (name == "cz") { need(2, 0); out = g2_controlled(qs[0], qs[1], 1, 0, 0, -1); }
    else if (name == "crx") { need(2, 1); double c = std::cos(ps[0] / 2), s = std::sin(ps[0] / 2); out = g2_controlled(qs[0], qs[1], c, -I1 * s, -I1 * s, c); }
    else if (name == "cry") { need(2, 1); double c = std::cos(ps[0] / 2), s = std::sin(ps[0] / 2); out = g2_controlled(qs[0], qs[1], c, -s, s, c); }
    else if (name == "crz") { need(2, 1); out = g2_controlled(qs[0], qs[1], std::polar(1.0, -ps[0] / 2), 0, 0, std::polar(1.0, ps[0] / 2)); }
    else if (name == "cp") { need(2, 1); out = g2_controlled(qs[0], qs[1], 1, 0, 0, std::polar(1.0, ps[0])); }
    else if (name == "swap") {
        need(2, 0); cd m[16] = {}; m[0] = 1; m[6] = 1; m[9] = 1; m[15] = 1; out = g2(qs[0], qs[1], m);
    }
    else if (name == "rzz") {
        need(2, 1); cd m[16] = {}; cd a = std::polar(1.0, -ps[0] / 2), b = std::polar(1.0, ps[0] / 2);
        m[0] = a; m[5] = b; m[10] = b; m[15] = a; out = g2(qs[0], qs[1], m);
    }
    else if (name == "rxx" || name == "ryy") {
        need(2, 1); cd m[16] = {}; double c = std::cos(ps[0] / 2), s = std::sin(ps[0] / 2);
        for (int i = 0; i < 4; ++i) m[i * 5] = c;
        double yy[4] = {-1, 1, 1, -1};
        for (int i = 0; i < 4; ++i) m[i * 4 + (3 - i)] = -I1 * s * (name == "rxx" ? 1.0 : yy[i]);
        out = g2(qs[0], qs[1], m);
    }
    else if (name == "m2") {
        need(2, 32); cd m[16];
        for (int i = 0; i < 16; ++i) m[i] = cd(ps[2 * i], ps[2 * i + 1]);
        out = g2(qs[0], qs[1], m);
    }
    else if (name == "ccx") {
        need(3, 0);
        out = Gate{}; out.nq = 3; out.q[0] = qs[0]; out.q[1] = qs[1]; out.q[2] = qs[2];
    }
    else return false;
    out.name = name;
    return true;
}

Circuit read_circuit(const char* path) {
    FILE* f = std::fopen(path, "r");
    if (!f) die("cannot open circuit file '%s'", path);
    Circuit c;
    std::vector<char> line(1 << 16);
    int lineno = 0;
    while (std::fgets(line.data(), int(line.size()), f)) {
        ++lineno;
        char* p = line.data();
        std::vector<std::string> tok;
        while (*p) {
            while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p;
            if (!*p || *p == '#') break;
            char* s = p;
            while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') ++p;
            tok.emplace_back(s, p);
        }
        if (tok.empty()) continue;
        if (tok[0] == "qubits") {
            if (tok.size() != 2) die("line %s: 'qubits N' expected", std::to_string(lineno).c_str());
            if (c.n > 0) die("line %s: a second 'qubits' line", std::to_string(lineno).c_str());
            c.n = int(parse_int(tok[1].c_str(), 1, 40, "qubits N (1..40)"));
            continue;
        }
        if (c.n <= 0) die("first statement must be 'qubits N' (%s)", path);
        if (tok[0] == "observe") {
            Gate g; g.nq = 0; g.obs_n = int(tok.size()) - 1;
            if (g.obs_n < 1 || g.obs_n > 2) die("line %s: observe takes 1 or 2 qubits", std::to_string(lineno).c_str());
            for (int i = 0; i < g.obs_n; ++i) g.obs_q[i] = int(parse_int(tok[1 + i].c_str(), 0, c.n - 1, "observed qubit"));
            if (g.obs_n == 2 && g.obs_q[0] == g.obs_q[1]) die("line %s: observe needs two different qubits", std::to_string(lineno).c_str());
            c.gates.push_back(g);
            continue;
        }
        int nq = 1;
        static const char* two[] = {"cx", "cy", "cz", "crx", "cry", "crz", "cp", "swap", "rzz", "rxx", "ryy", "m2"};
        for (const char* t : two) if (tok[0] == t) nq = 2;
        if (tok[0] == "ccx" || tok[0] == "toffoli") { tok[0] = "ccx"; nq = 3; }
        if (int(tok.size()) < 1 + nq) die("line %s: too few qubits for '%s'", std::to_string(lineno).c_str(), tok[0].c_str());
        std::vector<int> qs;
        std::vector<double> ps;
        for (int i = 0; i < nq; ++i) {
            char* e = nullptr;
            long v = std::strtol(tok[1 + i].c_str(), &e, 10);
            if (*e || v < 0 || v >= c.n) die("line %s: bad qubit '%s'", std::to_string(lineno).c_str(), tok[1 + i].c_str());
            qs.push_back(int(v));
        }
        for (size_t i = 1 + nq; i < tok.size(); ++i) {
            char* e = nullptr;
            double v = std::strtod(tok[i].c_str(), &e);
            if (tok[i].empty() || *e || !std::isfinite(v)) die("line %s: bad number '%s'", std::to_string(lineno).c_str(), tok[i].c_str());
            ps.push_back(v);
        }
        if (nq == 2 && qs[0] == qs[1]) die("line %s: two-qubit gate needs two different qubits", std::to_string(lineno).c_str());
        Gate g;
        if (!make_gate(tok[0], qs, ps, g)) die("line %s: unknown gate '%s'", std::to_string(lineno).c_str(), tok[0].c_str());
        c.gates.push_back(g);
    }
    std::fclose(f);
    if (c.n <= 0) die("no 'qubits N' line in '%s'", path);
    return c;
}

Circuit emitter_circuit(int n, double theta, int sweeps, bool steps) {
    Circuit c; c.n = n;
    std::vector<double> none, th{theta};
    Gate g;
    make_gate("x", {0}, none, g); c.gates.push_back(g);
    for (int sw = 0; sw < sweeps; ++sw)
        for (int q = 1; q < n; ++q) {
            make_gate("cx", {0, q}, none, g); c.gates.push_back(g);
            make_gate("cry", {q, 0}, th, g); c.gates.push_back(g);
            make_gate("cx", {0, q}, none, g); c.gates.push_back(g);
            if (steps) { Gate o; o.nq = 0; o.obs_n = 1; o.obs_q[0] = 0; c.gates.push_back(o); }
        }
    return c;
}

// Deterministic SplitMix64 generator for built-in driven spin-bath benchmark (zero Python dependency).
Circuit driven_circuit(int n, double coupling, int layers, u64 seed) {
    Circuit c; c.n = n;
    u64 st = seed + 0x9e3779b97f4a7c15ULL;
    auto next_u64 = [&]() -> u64 {
        u64 z = (st += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    auto next_angle = [&]() -> double {
        double u = double(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return (2.0 * u - 1.0) * M_PI;
    };
    Gate g;
    std::vector<double> none;
    make_gate("x", {0}, none, g); c.gates.push_back(g);
    make_gate("x", {1}, none, g); c.gates.push_back(g);
    for (int q = 2; q < n; ++q) { make_gate("h", {q}, none, g); c.gates.push_back(g); }
    std::vector<int> bath(static_cast<size_t>(std::max(0, n - 2)));
    std::iota(bath.begin(), bath.end(), 2);
    for (int l = 0; l < layers; ++l) {
        for (int q = 0; q < n; ++q) {
            make_gate("ry", {q}, {next_angle()}, g); c.gates.push_back(g);
            make_gate("rz", {q}, {next_angle()}, g); c.gates.push_back(g);
        }
        for (size_t i = bath.size(); i > 1; --i) {
            size_t j = size_t(next_u64() % i);
            std::swap(bath[i - 1], bath[j]);
        }
        for (size_t i = 0; i + 1 < bath.size(); i += 2) {
            make_gate("rzz", {bath[i], bath[i + 1]}, {1.37}, g); c.gates.push_back(g);
        }
        make_gate("rxx", {0, 1}, {0.73}, g); c.gates.push_back(g);
        if (n > 2) { make_gate("rzz", {0, 2}, {coupling}, g); c.gates.push_back(g); }
        if (n > 3) { make_gate("rzz", {1, 3}, {coupling}, g); c.gates.push_back(g); }
    }
    return c;
}

} // namespace qsim
