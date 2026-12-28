#include "ftlq/modules.hpp"

#include <algorithm>

namespace qsim {

static void matmul4(const cd* a, const cd* b, cd* out) {
    cd t[16];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            cd s = 0;
            for (int k = 0; k < 4; ++k) s += a[i * 4 + k] * b[k * 4 + j];
            t[i * 4 + j] = s;
        }
    for (int i = 0; i < 16; ++i) out[i] = t[i];
}

static void matmul2(const cd* a, const cd* b, cd* out) {
    cd t[4] = {a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3],
               a[2] * b[0] + a[3] * b[2], a[2] * b[1] + a[3] * b[3]};
    for (int i = 0; i < 4; ++i) out[i] = t[i];
}

static void kron_1q(const cd* u, int which, cd* out) {
    for (int i = 0; i < 16; ++i) out[i] = 0;
    for (int o = 0; o < 2; ++o)
        for (int r = 0; r < 2; ++r)
            for (int c = 0; c < 2; ++c) {
                int row = which == 0 ? 2 * r + o : 2 * o + r;
                int col = which == 0 ? 2 * c + o : 2 * o + c;
                out[row * 4 + col] = u[r * 2 + c];
            }
}

static void swap_roles(const cd* m, cd* out) {
    auto sw = [](int i) { return ((i & 1) << 1) | (i >> 1); };
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) out[sw(r) * 4 + sw(c)] = m[r * 4 + c];
}

struct Pending {
    int nq = 0;
    int q[2] = {-1, -1};
    cd m[16] = {};
};

static Op classify(const Pending& p) {
    Op op;
    auto z = [](cd v) { return v.real() == 0.0 && v.imag() == 0.0; };
    auto one = [](cd v) { return v.real() == 1.0 && v.imag() == 0.0; };
    if (p.nq == 1) {
        op.q[0] = p.q[0]; op.gq[0] = p.q[0];
        if (z(p.m[1]) && z(p.m[2])) { op.k = Kind::D1; op.m[0] = p.m[0]; op.m[1] = p.m[3]; }
        else { op.k = Kind::G1; for (int i = 0; i < 4; ++i) op.m[i] = p.m[i]; }
        return op;
    }
    const cd* m = p.m;
    op.q[0] = p.q[0]; op.q[1] = p.q[1];
    op.gq[0] = p.q[0]; op.gq[1] = p.q[1];
    bool diag = true;
    for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) if (r != c && !z(m[r * 4 + c])) diag = false;
    if (diag) { op.k = Kind::D2; for (int i = 0; i < 4; ++i) op.m[i] = m[i * 5]; return op; }
    auto row_unit = [&](int r) {
        for (int c = 0; c < 4; ++c) if (c == r ? !one(m[r * 4 + c]) : !z(m[r * 4 + c])) return false;
        for (int rr = 0; rr < 4; ++rr) if (rr != r && !z(m[rr * 4 + r])) return false;
        return true;
    };
    if (row_unit(0) && row_unit(3)) {
        op.k = Kind::SUB2; op.m[0] = m[5]; op.m[1] = m[6]; op.m[2] = m[9]; op.m[3] = m[10]; return op;
    }
    if (row_unit(0) && row_unit(1)) {
        op.k = Kind::CTL2; op.q[0] = p.q[0]; op.q[1] = p.q[1]; op.gq[0] = p.q[0]; op.gq[1] = p.q[1];
        op.m[0] = m[10]; op.m[1] = m[11]; op.m[2] = m[14]; op.m[3] = m[15]; return op;
    }
    if (row_unit(0) && row_unit(2)) {
        op.k = Kind::CTL2; op.q[0] = p.q[1]; op.q[1] = p.q[0]; op.gq[0] = p.q[1]; op.gq[1] = p.q[0];
        op.m[0] = m[5]; op.m[1] = m[7]; op.m[2] = m[13]; op.m[3] = m[15]; return op;
    }
    op.k = Kind::G2;
    for (int i = 0; i < 16; ++i) op.m[i] = m[i];
    return op;
}

static int rank_kind(Kind k) {
    switch (k) {
    case Kind::D1: return 0;
    case Kind::D2: return 1;
    case Kind::SUB2: case Kind::CTL2: return 2;
    case Kind::G1: return 3;
    default: return 4;
    }
}

std::vector<Op> extract_prefix_and_fuse(const Circuit& c, bool enable_fuse, bool enable_prefix, ProductInit& pinit) {
    // Expand any 3-qubit CCX (Toffoli) gates into exact 15-gate Clifford+T for dense/BFP execution
    std::vector<Gate> expanded;
    expanded.reserve(c.gates.size());
    for (const Gate& g : c.gates) {
        if (g.nq == 3 && g.name == "ccx") {
            const int c1 = g.q[0], c2 = g.q[1], t = g.q[2];
            Gate tmp; std::vector<double> none;
            auto add1 = [&](const char* nm, int q) { make_gate(nm, {q}, none, tmp); expanded.push_back(tmp); };
            auto add2 = [&](const char* nm, int a, int b) { make_gate(nm, {a, b}, none, tmp); expanded.push_back(tmp); };
            add1("h", t); add2("cx", c2, t); add1("tdg", t); add2("cx", c1, t);
            add1("t", t); add2("cx", c2, t); add1("tdg", t); add2("cx", c1, t);
            add1("t", c2); add1("t", t); add1("h", t); add2("cx", c1, c2);
            add1("t", c1); add1("tdg", c2); add2("cx", c1, c2);
        } else {
            expanded.push_back(g);
        }
    }

    pinit.amp.assign(static_cast<size_t>(c.n), {cd(1.0, 0.0), cd(0.0, 0.0)});
    std::vector<char> can_absorb(static_cast<size_t>(c.n), enable_prefix ? 1 : 0);

    std::vector<Gate> rem;
    rem.reserve(expanded.size());
    for (const Gate& g : expanded) {
        if (g.nq == 1 && can_absorb[static_cast<size_t>(g.q[0])]) {
            auto& a = pinit.amp[static_cast<size_t>(g.q[0])];
            cd n0 = g.m[0] * a[0] + g.m[1] * a[1];
            cd n1 = g.m[2] * a[0] + g.m[3] * a[1];
            a[0] = n0; a[1] = n1;
            continue;
        }
        if (g.nq == 0) {
            for (int i = 0; i < g.obs_n; ++i) can_absorb[static_cast<size_t>(g.obs_q[i])] = 0;
        } else {
            can_absorb[static_cast<size_t>(g.q[0])] = 0;
            if (g.nq == 2) can_absorb[static_cast<size_t>(g.q[1])] = 0;
        }
        rem.push_back(g);
    }

    pinit.fixed_mask = 0;
    pinit.fixed_val = 0;
    int superposed = 0;
    for (int q = 0; q < c.n; ++q) {
        const bool z0 = (pinit.amp[static_cast<size_t>(q)][0].real() == 0.0 && pinit.amp[static_cast<size_t>(q)][0].imag() == 0.0);
        const bool z1 = (pinit.amp[static_cast<size_t>(q)][1].real() == 0.0 && pinit.amp[static_cast<size_t>(q)][1].imag() == 0.0);
        if (z0 && !z1) { pinit.fixed_mask |= (u64(1) << q); pinit.fixed_val |= (u64(1) << q); }
        else if (!z0 && z1) { pinit.fixed_mask |= (u64(1) << q); }
        else ++superposed;
    }
    pinit.is_sparse = (pinit.fixed_mask != 0 && superposed < c.n - 2);

    std::vector<Op> out;
    Pending p;
    int obs_count = 0;
    auto flush = [&]() { if (p.nq) out.push_back(classify(p)); p.nq = 0; };
    for (const Gate& g : rem) {
        if (g.nq == 0) {
            flush();
            Op o; o.k = Kind::OBS; o.obs_id = obs_count++; o.obs_n = g.obs_n;
            o.obs_q[0] = g.obs_q[0]; o.obs_q[1] = g.obs_q[1];
            out.push_back(o);
            continue;
        }
        if (!enable_fuse) {
            flush(); p.nq = g.nq; p.q[0] = g.q[0]; p.q[1] = g.q[1];
            for (int i = 0; i < 16; ++i) p.m[i] = g.m[i];
            flush(); continue;
        }
        if (p.nq == 0) { p.nq = g.nq; p.q[0] = g.q[0]; p.q[1] = g.q[1]; for (int i = 0; i < 16; ++i) p.m[i] = g.m[i]; continue; }
        if (p.nq == 1 && g.nq == 1 && p.q[0] == g.q[0]) { matmul2(g.m, p.m, p.m); continue; }
        if (p.nq == 2 && g.nq == 1 && (g.q[0] == p.q[0] || g.q[0] == p.q[1])) {
            cd k[16]; kron_1q(g.m, g.q[0] == p.q[0] ? 0 : 1, k);
            Pending t = p; matmul4(k, p.m, t.m);
            if (rank_kind(classify(t).k) <= rank_kind(classify(p).k)) { p = t; continue; }
        } else if (p.nq == 1 && g.nq == 2 && (p.q[0] == g.q[0] || p.q[0] == g.q[1])) {
            cd k[16]; kron_1q(p.m, p.q[0] == g.q[0] ? 0 : 1, k);
            Pending t; t.nq = 2; t.q[0] = g.q[0]; t.q[1] = g.q[1]; matmul4(g.m, k, t.m);
            Pending alone; alone.nq = 2; alone.q[0] = g.q[0]; alone.q[1] = g.q[1];
            for (int i = 0; i < 16; ++i) alone.m[i] = g.m[i];
            if (rank_kind(classify(t).k) <= rank_kind(classify(alone).k)) { p = t; continue; }
        }
        if (p.nq == 2 && g.nq == 2 && ((g.q[0] == p.q[0] && g.q[1] == p.q[1]) || (g.q[0] == p.q[1] && g.q[1] == p.q[0]))) {
            cd gm[16];
            if (g.q[0] == p.q[0]) for (int i = 0; i < 16; ++i) gm[i] = g.m[i];
            else swap_roles(g.m, gm);
            matmul4(gm, p.m, p.m); continue;
        }
        flush();
        p.nq = g.nq; p.q[0] = g.q[0]; p.q[1] = g.q[1]; for (int i = 0; i < 16; ++i) p.m[i] = g.m[i];
    }
    flush();
    return out;
}

std::vector<Pass> plan_passes(int n, const std::vector<Op>& ops, int K, int lowb_req, bool reorder, bool nonlocal_diag) {
    K = std::min(K, n);
    const int lowb = std::min(lowb_req, std::max(0, K - 2));
    std::vector<Pass> passes;
    if (ops.empty()) {
        Pass p;
        for (int q = 0; q < K; ++q) p.local.push_back(q);
        p.r0 = K;
        p.bufbit.assign(static_cast<size_t>(n), -1);
        for (int q = 0; q < K; ++q) { p.bufbit[static_cast<size_t>(q)] = q; p.lmask |= u64(1) << q; }
        p.runoff = {0};
        passes.push_back(std::move(p));
        return passes;
    }

    std::vector<char> in(static_cast<size_t>(n), 0);
    std::vector<Op> cur;
    int used = 0;

    auto reset = [&]() {
        std::fill(in.begin(), in.end(), 0);
        used = 0;
        cur.clear();
        for (int q = 0; q < lowb; ++q) { in[static_cast<size_t>(q)] = 1; ++used; }
    };

    auto close = [&]() {
        if (cur.empty()) return;
        Pass p;
        for (int q = 0; q < n && used < K; ++q) if (!in[static_cast<size_t>(q)]) { in[static_cast<size_t>(q)] = 1; ++used; }
        for (int q = 0; q < n; ++q) if (in[static_cast<size_t>(q)]) p.local.push_back(q);
        int r0 = 0;
        while (r0 < n && in[static_cast<size_t>(r0)]) ++r0;
        p.r0 = r0;
        p.bufbit.assign(static_cast<size_t>(n), -1);
        for (int q = 0; q < r0; ++q) p.bufbit[static_cast<size_t>(q)] = q;
        std::vector<int> others;
        for (int q : p.local) if (q >= r0) others.push_back(q);
        for (size_t j = 0; j < others.size(); ++j) p.bufbit[static_cast<size_t>(others[j])] = r0 + int(j);
        for (int q : p.local) p.lmask |= u64(1) << q;
        p.runoff.resize(size_t(1) << others.size());
        for (size_t u = 0; u < p.runoff.size(); ++u) {
            u64 off = 0;
            for (size_t i = 0; i < others.size(); ++i) if ((u >> i) & 1) off |= u64(1) << others[i];
            p.runoff[u] = off;
        }
        for (Op o : cur) {
            if (o.k == Kind::OBS) {
                for (int i = 0; i < o.obs_n; ++i) o.obs_q[i] = p.bufbit[static_cast<size_t>(o.obs_q[i])];
                p.obs_ids.push_back(o.obs_id);
            } else if (is_diag(o.k) && nonlocal_diag) {
                o.gq[0] = o.q[0]; o.gq[1] = o.q[1];
                o.bq[0] = p.bufbit[static_cast<size_t>(o.q[0])];
                o.bq[1] = (o.q[1] >= 0) ? p.bufbit[static_cast<size_t>(o.q[1])] : -1;
                o.q[0] = o.bq[0]; o.q[1] = o.bq[1];
            } else {
                o.gq[0] = o.q[0]; o.gq[1] = o.q[1];
                o.q[0] = p.bufbit[static_cast<size_t>(o.q[0])];
                if (o.q[1] >= 0) o.q[1] = p.bufbit[static_cast<size_t>(o.q[1])];
                o.bq[0] = o.q[0]; o.bq[1] = o.q[1];
            }
            p.ops.push_back(o);
        }
        passes.push_back(std::move(p));
        reset();
    };

    auto qubits_of = [](const Op& o, int* qs) {
        int k = 0;
        if (o.k == Kind::OBS) { for (int i = 0; i < o.obs_n; ++i) qs[k++] = o.obs_q[i]; }
        else { qs[k++] = o.q[0]; if (o.q[1] >= 0) qs[k++] = o.q[1]; }
        return k;
    };

    auto needs_local = [&](const Op& o) -> bool {
        if (nonlocal_diag && is_diag(o.k)) return false;
        return true;
    };

    auto place = [&](const Op& o) {
        if (needs_local(o)) {
            int qs[2]; const int k = qubits_of(o, qs);
            for (int i = 0; i < k; ++i) if (!in[static_cast<size_t>(qs[i])]) { in[static_cast<size_t>(qs[i])] = 1; ++used; }
        }
        cur.push_back(o);
    };

    reset();
    if (!reorder) {
        for (const Op& o : ops) {
            int extra = 0;
            if (needs_local(o)) {
                int qs[2]; const int k = qubits_of(o, qs);
                for (int i = 0; i < k; ++i) if (!in[static_cast<size_t>(qs[i])]) ++extra;
            }
            if (used + extra > K) close();
            place(o);
        }
        close();
        return passes;
    }

    const size_t NO = ops.size();
    std::vector<std::vector<int>> adj(NO);
    std::vector<int> indeg(NO, 0);
    std::vector<int> last_nondiag(static_cast<size_t>(n), -1);
    std::vector<std::vector<int>> diag_group(static_cast<size_t>(n));

    auto add_edge = [&](int u, int v) { adj[static_cast<size_t>(u)].push_back(v); ++indeg[static_cast<size_t>(v)]; };

    for (size_t i = 0; i < NO; ++i) {
        int qs[2]; const int k = qubits_of(ops[i], qs);
        const bool diag = is_diag(ops[i].k);
        for (int j = 0; j < k; ++j) {
            const size_t q = static_cast<size_t>(qs[j]);
            if (diag) {
                if (last_nondiag[q] >= 0) add_edge(last_nondiag[q], int(i));
                diag_group[q].push_back(int(i));
            } else {
                if (!diag_group[q].empty()) {
                    for (int d : diag_group[q]) add_edge(d, int(i));
                    diag_group[q].clear();
                } else if (last_nondiag[q] >= 0) {
                    add_edge(last_nondiag[q], int(i));
                }
                last_nondiag[q] = int(i);
            }
        }
    }

    std::vector<int> ready;
    ready.reserve(NO);
    for (size_t i = 0; i < NO; ++i) if (indeg[i] == 0) ready.push_back(int(i));

    size_t placed = 0;
    while (placed < NO) {
        int best_idx = -1, best_extra = 100, best_score = -1000000;
        for (size_t ri = 0; ri < ready.size(); ++ri) {
            const int i = ready[ri];
            const Op& o = ops[static_cast<size_t>(i)];
            int extra = 0;
            if (needs_local(o)) {
                int qs[2]; const int k = qubits_of(o, qs);
                for (int j = 0; j < k; ++j) if (!in[static_cast<size_t>(qs[j])]) ++extra;
            }
            if (used + extra > K) continue;
            int score = -extra * 10000 + (is_diag(o.k) ? 500 : 0) + int(adj[static_cast<size_t>(i)].size()) * 5 - i;
            if (best_idx < 0 || extra < best_extra || (extra == best_extra && score > best_score)) {
                best_idx = int(ri); best_extra = extra; best_score = score;
            }
        }
        if (best_idx < 0) {
            if (cur.empty()) die("internal: no schedulable op fits an empty pass");
            close();
            continue;
        }
        const int u = ready[static_cast<size_t>(best_idx)];
        ready[static_cast<size_t>(best_idx)] = ready.back();
        ready.pop_back();
        place(ops[static_cast<size_t>(u)]);
        ++placed;
        for (int v : adj[static_cast<size_t>(u)]) {
            if (--indeg[static_cast<size_t>(v)] == 0) ready.push_back(v);
        }
    }
    close();
    return passes;
}

} // namespace qsim
