#include "ftlq/qasm.hpp"
#include "ftlq/modules.hpp"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace qsim {

// Recursive-descent evaluator for OpenQASM angle expressions (+, -, *, /, unary -, parentheses, pi, numbers)
struct ExprParser {
    const std::string& s;
    size_t pos = 0;
    void skip() { while (pos < s.size() && std::isspace((unsigned char)s[pos])) ++pos; }
    double parse_expr() {
        double v = parse_term();
        while (true) {
            skip();
            if (pos < s.size() && s[pos] == '+') { ++pos; v += parse_term(); }
            else if (pos < s.size() && s[pos] == '-') { ++pos; v -= parse_term(); }
            else break;
        }
        return v;
    }
    double parse_term() {
        double v = parse_factor();
        while (true) {
            skip();
            if (pos < s.size() && s[pos] == '*') { ++pos; v *= parse_factor(); }
            else if (pos < s.size() && s[pos] == '/') { ++pos; v /= parse_factor(); }
            else break;
        }
        return v;
    }
    double parse_factor() {
        skip();
        if (pos < s.size() && s[pos] == '+') { ++pos; return parse_factor(); }
        if (pos < s.size() && s[pos] == '-') { ++pos; return -parse_factor(); }
        if (pos < s.size() && s[pos] == '(') {
            ++pos;
            double v = parse_expr();
            skip();
            if (pos < s.size() && s[pos] == ')') ++pos;
            return v;
        }
        if (pos + 2 <= s.size() && s.compare(pos, 2, "pi") == 0 &&
            (pos + 2 == s.size() || !std::isalnum((unsigned char)s[pos + 2]))) {
            pos += 2;
            return M_PI;
        }
        char* end = nullptr;
        double v = std::strtod(s.c_str() + pos, &end);
        if (end == s.c_str() + pos) die("bad QASM expression near '%s'", s.c_str() + pos);
        pos = size_t(end - s.c_str());
        return v;
    }
};

static double eval_qasm_expr(const std::string& e) {
    ExprParser p{e, 0};
    return p.parse_expr();
}

static std::string trim(const std::string& x) {
    size_t a = 0, b = x.size();
    while (a < b && std::isspace((unsigned char)x[a])) ++a;
    while (b > a && std::isspace((unsigned char)x[b - 1])) --b;
    return x.substr(a, b - a);
}

static std::vector<std::string> split_top_level(const std::string& s, char sep) {
    std::vector<std::string> out;
    int depth = 0;
    size_t start = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '(' || s[i] == '[') ++depth;
        else if (s[i] == ')' || s[i] == ']') --depth;
        else if (s[i] == sep && depth == 0) {
            out.push_back(trim(s.substr(start, i - start)));
            start = i + 1;
        }
    }
    std::string tail = trim(s.substr(start));
    if (!tail.empty()) out.push_back(tail);
    return out;
}

Circuit parse_qasm_string(const std::string& src, const char* label) {
    // Strip // and /* */ comments
    std::string clean;
    clean.reserve(src.size());
    for (size_t i = 0; i < src.size(); ) {
        if (i + 1 < src.size() && src[i] == '/' && src[i + 1] == '/') {
            while (i < src.size() && src[i] != '\n') ++i;
        } else if (i + 1 < src.size() && src[i] == '/' && src[i + 1] == '*') {
            i += 2;
            while (i + 1 < src.size() && !(src[i] == '*' && src[i + 1] == '/')) ++i;
            if (i + 1 < src.size()) i += 2;
        } else {
            clean.push_back(src[i++]);
        }
    }

    Circuit c;
    std::map<std::string, std::pair<int, int>> qregs; // name -> (offset, size)
    int total_q = 0;

    auto resolve_q = [&](const std::string& tok) -> int {
        auto lb = tok.find('['), rb = tok.find(']');
        if (lb == std::string::npos || rb == std::string::npos || rb <= lb + 1)
            die("QASM (%s): expected indexed qubit like q[0], got '%s'", label, tok.c_str());
        std::string rname = trim(tok.substr(0, lb));
        int idx = int(parse_int(trim(tok.substr(lb + 1, rb - lb - 1)).c_str(), 0, 10000, "qubit index"));
        auto it = qregs.find(rname);
        if (it == qregs.end() || idx >= it->second.second)
            die("QASM (%s): unknown qubit register or index '%s'", label, tok.c_str());
        return it->second.first + idx;
    };

    // Split by ';' statements
    auto stmts = split_top_level(clean, ';');
    for (std::string st : stmts) {
        st = trim(st);
        if (st.empty()) continue;
        // Skip directives / classical declarations / barrier / measure
        auto starts = [&](const char* kw) {
            size_t len = std::strlen(kw);
            return st.size() >= len && st.compare(0, len, kw) == 0 &&
                   (st.size() == len || std::isspace((unsigned char)st[len]) || st[len] == '[');
        };
        if (starts("OPENQASM") || starts("include") || starts("creg") || starts("bit") ||
            starts("barrier") || starts("measure") || starts("reset") || starts("output")) continue;

        // OpenQASM 2.0: qreg q[N]
        if (starts("qreg")) {
            std::string rest = trim(st.substr(4));
            auto lb = rest.find('['), rb = rest.find(']');
            if (lb == std::string::npos || rb == std::string::npos) die("QASM (%s): bad qreg '%s'", label, st.c_str());
            std::string rname = trim(rest.substr(0, lb));
            int sz = int(parse_int(trim(rest.substr(lb + 1, rb - lb - 1)).c_str(), 1, 62, "qreg size"));
            qregs[rname] = {total_q, sz};
            total_q += sz;
            continue;
        }
        // OpenQASM 3.0: qubit[N] q
        if (starts("qubit")) {
            std::string rest = trim(st.substr(5));
            if (!rest.empty() && rest[0] == '[') {
                auto rb = rest.find(']');
                if (rb == std::string::npos) die("QASM (%s): bad qubit decl '%s'", label, st.c_str());
                int sz = int(parse_int(trim(rest.substr(1, rb - 1)).c_str(), 1, 62, "qubit size"));
                std::string rname = trim(rest.substr(rb + 1));
                qregs[rname] = {total_q, sz};
                total_q += sz;
            } else {
                qregs[rest] = {total_q, 1};
                total_q += 1;
            }
            continue;
        }
        // Ignore classical assignment `c[0] = measure q[0]`
        if (st.find("measure") != std::string::npos && st.find('=') != std::string::npos) continue;

        // Parse gate call: name[(p0, p1, ...)] q0, q1, ...
        size_t i = 0;
        while (i < st.size() && (std::isalnum((unsigned char)st[i]) || st[i] == '_')) ++i;
        std::string gname = st.substr(0, i);
        for (char& ch : gname) ch = char(std::tolower((unsigned char)ch));
        while (i < st.size() && std::isspace((unsigned char)st[i])) ++i;

        std::vector<double> params;
        if (i < st.size() && st[i] == '(') {
            int depth = 0;
            size_t pstart = i + 1;
            while (i < st.size()) {
                if (st[i] == '(') ++depth;
                else if (st[i] == ')') { --depth; if (depth == 0) break; }
                ++i;
            }
            std::string pstr = st.substr(pstart, i - pstart);
            if (i < st.size() && st[i] == ')') ++i;
            for (const std::string& pe : split_top_level(pstr, ',')) params.push_back(eval_qasm_expr(pe));
        }

        std::string qstr = trim(st.substr(i));
        std::vector<int> qs;
        for (const std::string& qt : split_top_level(qstr, ',')) qs.push_back(resolve_q(qt));

        // Map OpenQASM aliases (u1 -> p, u2 -> u(pi/2, phi, lam), u3 -> u, toffoli -> ccx, id -> skip)
        if (gname == "id") continue;
        if (gname == "u1") gname = "p";
        else if (gname == "u3") gname = "u";
        else if (gname == "u2") {
            if (params.size() != 2) die("QASM (%s): u2 needs 2 params", label);
            params = {M_PI / 2.0, params[0], params[1]};
            gname = "u";
        } else if (gname == "toffoli") gname = "ccx";

        Gate g;
        if (!make_gate(gname, qs, params, g)) {
            die("QASM (%s): unsupported gate '%s'", label, gname.c_str());
        }
        c.gates.push_back(g);
    }

    if (total_q <= 0) die("QASM (%s): no qubit register declared", label);
    c.n = total_q;
    return c;
}

Circuit read_qasm(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) die("cannot open QASM file '%s'", path);
    std::string buf;
    char tmp[8192];
    size_t nread;
    while ((nread = std::fread(tmp, 1, sizeof tmp, f)) > 0) buf.append(tmp, nread);
    std::fclose(f);
    return parse_qasm_string(buf, path);
}

} // namespace qsim
