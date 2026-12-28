#include "ftlq/modules.hpp"
#include "ftlq/ftl_ram.hpp"
#include "ftlq/pool.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <sys/resource.h>

namespace qsim {

static double mem_available_gib() {
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256]; double v = -1;
    while (std::fgets(line, sizeof line, f))
        if (std::strncmp(line, "MemAvailable:", 13) == 0) { v = std::atof(line + 13) / (1024.0 * 1024.0); break; }
    std::fclose(f);
    return v;
}

template <class R>
int simulate(const Circuit& c, const Options& opt) {
    using S = Simd<R>;
    constexpr int W = S::W;
    constexpr int LW = S::LW;
    const double t0 = now_s();
    const int n = c.n;
    if (n < LW || n > 40) die("qsim requires qubit count in %s..40", std::to_string(LW).c_str());

    const u64 N = u64(1) << n;
    const size_t bytes = size_t(N) * 2 * sizeof(R);
    const double gib = double(bytes) / double(u64(1) << 30);

    ProductInit pinit;
    std::vector<Op> ops = extract_prefix_and_fuse(c, opt.fuse, opt.prefix, pinit);
    const int K = std::min(opt.block, n);
    const int lowb_eff = std::max(LW, std::min(opt.lowb, std::max(LW, K - 2)));
    std::vector<Pass> passes = plan_passes(n, ops, K, lowb_eff, opt.reorder, opt.nonlocal_diag);

    std::vector<std::vector<VOp2<R>>> vops2(passes.size());
    for (size_t i = 0; i < passes.size(); ++i) {
        vops2[i].resize(passes[i].ops.size());
        for (size_t j = 0; j < passes[i].ops.size(); ++j) {
            const Op& o = passes[i].ops[j];
            if (o.k == Kind::SUB2 || o.k == Kind::CTL2 || o.k == Kind::G2) vops2[i][j] = make_vop2<R>(o);
        }
    }

    int nobs = 0;
    for (const Op& o : ops) if (o.k == Kind::OBS) ++nobs;
    std::vector<int> obs_dim(static_cast<size_t>(nobs), 2);
    for (const Op& o : ops) if (o.k == Kind::OBS) obs_dim[static_cast<size_t>(o.obs_id)] = o.obs_n == 1 ? 2 : 4;

    const bool do_numa = opt.numa_split && n >= 16 && !opt.check_emitter;
    std::vector<int> cpus = do_numa ? dual_socket_cpus() : affinity_cpus();
    int T = opt.threads > 0 ? opt.threads : int(cpus.size());
    if (do_numa && T > 1) T &= ~1; // keep balanced halves across Socket 0 & Socket 1
    if (T < 1) T = 1;
    constexpr u64 CHUNKS = 1024;
    const size_t bufN = size_t(1) << K;
    const size_t buf_bytes = (bufN * sizeof(R) + 63) / 64 * 64;

    const bool use_sparse = opt.sparse && pinit.is_sparse && !do_numa;
    if (!use_sparse) {
        double obs_bytes = 0;
        for (int d : obs_dim) obs_bytes += double(CHUNKS) * 2.0 * d * d * sizeof(double);
        const double need = (double(bytes) + 2.0 * T * double(buf_bytes) + obs_bytes) / double(u64(1) << 30);
        if (need > 8.0) {
            const double avail = mem_available_gib();
            if (avail < 0 || avail - need < opt.min_free_gib) {
                std::fprintf(stderr, "qsim: refused: needs %.1f GiB, MemAvailable %.1f GiB (min_free %.0f GiB)\n",
                             need, avail, opt.min_free_gib);
                return 3;
            }
        }
    }

    size_t page_bytes = 0, mapped_bytes = 0, page_b1 = 0, map_b1 = 0;
    bool used_hugetlb = false, htlb1 = false;
    R* g = nullptr;
    R* g1 = nullptr;
    const u64 half_N = N >> 1;
    if (do_numa) {
        g  = static_cast<R*>(alloc_state_numa(bytes >> 1, 0, page_bytes, used_hugetlb, mapped_bytes));
        g1 = static_cast<R*>(alloc_state_numa(bytes >> 1, 1, page_b1, htlb1, map_b1));
    } else {
        g  = static_cast<R*>(alloc_state(bytes, page_bytes, used_hugetlb, mapped_bytes));
    }
    Pool pool(T, cpus, opt.pin);

    const u64 nvecs_total = N >> LW;
    const size_t sparse_vec_cap = size_t(std::min<u64>(nvecs_total / 8 + 1, 262144ULL));
    bool sparse_active = use_sparse;
    std::vector<u64> active_vecs;
    std::vector<std::vector<u64>> thread_out_vecs(static_cast<size_t>(T));
    if (sparse_active) {
        const u64 free_mask = (N - 1) & ~pinit.fixed_mask;
        if (std::popcount(free_mask) > 18) sparse_active = false;
    }

    const Pass& p0 = passes[0];
    const size_t M0 = size_t(1) << p0.local.size();
    R* linit_re = static_cast<R*>(std::aligned_alloc(64, (M0 * sizeof(R) + 63) / 64 * 64));
    R* linit_im = static_cast<R*>(std::aligned_alloc(64, (M0 * sizeof(R) + 63) / 64 * 64));
    std::vector<int> p0_global_of_bit(p0.local.size(), -1);
    for (int q : p0.local) p0_global_of_bit[static_cast<size_t>(p0.bufbit[static_cast<size_t>(q)])] = q;
    {
        linit_re[0] = R(1); linit_im[0] = R(0);
        for (size_t b = 0; b < p0.local.size(); ++b) {
            const int gq = p0_global_of_bit[b];
            const cd a0 = pinit.amp[static_cast<size_t>(gq)][0], a1 = pinit.amp[static_cast<size_t>(gq)][1];
            const size_t half = size_t(1) << b;
            for (size_t i = 0; i < half; ++i) {
                cd v{static_cast<double>(linit_re[i]), static_cast<double>(linit_im[i])};
                cd v0 = v * a0, v1 = v * a1;
                linit_re[i] = R(v0.real()); linit_im[i] = R(v0.imag());
                linit_re[i + half] = R(v1.real()); linit_im[i + half] = R(v1.imag());
            }
        }
    }
    std::vector<int> p0_ext;
    for (int q = 0; q < n; ++q) if (p0.bufbit[static_cast<size_t>(q)] < 0) p0_ext.push_back(q);

    const double t_alloc = now_s();
    const double t_init = now_s();

    std::vector<R*> bre(static_cast<size_t>(T)), bim(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) {
        bre[static_cast<size_t>(t)] = static_cast<R*>(std::aligned_alloc(64, buf_bytes));
        bim[static_cast<size_t>(t)] = static_cast<R*>(std::aligned_alloc(64, buf_bytes));
        if (!bre[static_cast<size_t>(t)] || !bim[static_cast<size_t>(t)]) die("OOM for thread buffers");
    }
    std::vector<std::vector<double>> obs_acc(static_cast<size_t>(nobs));
    for (int i = 0; i < nobs; ++i) obs_acc[static_cast<size_t>(i)].assign(CHUNKS * 2 * size_t(obs_dim[static_cast<size_t>(i)] * obs_dim[static_cast<size_t>(i)]), 0.0);

    std::vector<double> fin(CHUNKS * 4, 0.0);
    const bool need_state_after = (opt.dump != nullptr) || opt.check_emitter;

    std::vector<double> pass_s;
    std::vector<u64> pass_blocks_run;

    for (size_t pi = 0; pi < passes.size(); ++pi) {
        const Pass& p = passes[pi];
        const auto& pv2 = vops2[pi];
        const bool is_first = (pi == 0);
        const bool is_last = (pi + 1 == passes.size());
        const bool skip_scatter = is_last && !need_state_after;
        const bool do_stream = (opt.stream && !is_first) || (is_first && !sparse_active);
        const double tp = now_s();
        const int m = int(p.local.size());
        const size_t M = size_t(1) << m;
        const u64 full = N - 1;
        const u64 rest = full & ~p.lmask;
        const u64 nb = u64(1) << (n - m);
        const u64 C = std::min<u64>(nb, CHUNKS);

        const int lo_bits = std::min(m, (sizeof(R) == 4) ? 9 : 8);

        std::vector<u64> sparse_bases;
        if (sparse_active) {
            if (is_first) {
                const u64 ext_free = rest & ~pinit.fixed_mask;
                const u64 ext_fixed_val = rest & pinit.fixed_val;
                const int nf = std::popcount(ext_free);
                if (nf <= 18) {
                    const u64 cnt = u64(1) << nf;
                    sparse_bases.reserve(size_t(cnt));
                    for (u64 k = 0; k < cnt; ++k) sparse_bases.push_back(ext_fixed_val | deposit(k, ext_free));
                } else {
                    sparse_active = false;
                }
            } else {
                sparse_bases.reserve(active_vecs.size());
                for (u64 v : active_vecs) sparse_bases.push_back((v << LW) & rest);
                std::sort(sparse_bases.begin(), sparse_bases.end());
                sparse_bases.erase(std::unique(sparse_bases.begin(), sparse_bases.end()), sparse_bases.end());
                if (sparse_bases.size() > sparse_vec_cap) sparse_active = false;
            }
        }

        auto run_block_ops = [&](R* re, R* im, u64 base, u64 ch) {
            exec_pass_fused<R>(re, im, M, lo_bits, base, ch, p, pv2, obs_acc, obs_dim);
        };

        std::atomic<u64> blocks_touched{0};
        const size_t RL = size_t(1) << p.r0;
        const size_t runs = p.runoff.size();

        if (sparse_active) {
            const size_t NB_SP = sparse_bases.size();
            for (int t = 0; t < T; ++t) thread_out_vecs[static_cast<size_t>(t)].clear();
            std::atomic<bool> sparse_overflow{false};

            pool.run([&](int t) {
                R* re = bre[static_cast<size_t>(t)];
                R* im = bim[static_cast<size_t>(t)];
                auto& outv = thread_out_vecs[static_cast<size_t>(t)];
                const size_t i0 = NB_SP * size_t(t) / size_t(T);
                const size_t i1 = NB_SP * size_t(t + 1) / size_t(T);
                double fin_t[4] = {};
                u64 local_touched = 0;

                for (size_t bi = i0; bi < i1; ++bi) {
                    const u64 base = sparse_bases[bi];
                    const u64 ch = u64(t) % CHUNKS;
                    if (is_first) {
                        cd base_amp(1.0, 0.0);
                        for (int q : p0_ext) base_amp *= pinit.amp[static_cast<size_t>(q)][(base >> q) & 1ULL];
                        if (base_amp.real() == 0.0 && base_amp.imag() == 0.0) continue;
                        vk_materialize<R>(re, im, M, linit_re, linit_im, base_amp);
                    } else {
                        std::memset(re, 0, M * sizeof(R));
                        std::memset(im, 0, M * sizeof(R));
                        if (active_vecs.size() <= runs * 2) {
                            for (u64 v : active_vecs) {
                                const u64 idx = v << LW;
                                if ((idx & rest) != base) continue;
                                const u64 loc_idx = idx & p.lmask;
                                size_t b_off = size_t(loc_idx & ((u64(1) << p.r0) - 1));
                                u64 rem_bits = loc_idx & ~((u64(1) << p.r0) - 1);
                                while (rem_bits) {
                                    int q = std::countr_zero(rem_bits);
                                    b_off |= size_t(1) << p.bufbit[static_cast<size_t>(q)];
                                    rem_bits &= rem_bits - 1;
                                }
                                aosoa_gather_run(g, idx, W, re + b_off, im + b_off);
                            }
                        } else {
                            for (size_t u = 0; u < runs; ++u)
                                aosoa_gather_run(g, base + p.runoff[u], RL, re + (u << p.r0), im + (u << p.r0));
                        }
                    }
                    ++local_touched;
                    run_block_ops(re, im, base, ch);
                    if (is_last) reduce_block_q0<R>(re, im, M, fin_t);

                    if (!skip_scatter) {
                        for (size_t u = 0; u < runs; ++u) {
                            const R* dr = re + (u << p.r0);
                            const R* di = im + (u << p.r0);
                            const u64 run_base = base + p.runoff[u];
                            for (size_t e = 0; e < RL; e += W) {
                                bool nz_vec = false;
                                for (int l = 0; l < W; ++l)
                                    if (dr[e + size_t(l)] != R(0) || di[e + size_t(l)] != R(0)) { nz_vec = true; break; }
                                if (nz_vec) {
                                    aosoa_scatter_run<R, false>(g, run_base + e, W, dr + e, di + e);
                                    if (outv.size() <= sparse_vec_cap) outv.push_back((run_base + e) >> LW);
                                    else sparse_overflow.store(true, std::memory_order_relaxed);
                                }
                            }
                        }
                        if (!is_first) {
                            for (u64 v : active_vecs) {
                                const u64 idx = v << LW;
                                if ((idx & rest) != base) continue;
                                const u64 loc_idx = idx & p.lmask;
                                size_t b_off = size_t(loc_idx & ((u64(1) << p.r0) - 1));
                                u64 rem_bits = loc_idx & ~((u64(1) << p.r0) - 1);
                                while (rem_bits) {
                                    int q = std::countr_zero(rem_bits);
                                    b_off |= size_t(1) << p.bufbit[static_cast<size_t>(q)];
                                    rem_bits &= rem_bits - 1;
                                }
                                bool nz_vec = false;
                                for (int l = 0; l < W; ++l)
                                    if (re[b_off + size_t(l)] != R(0) || im[b_off + size_t(l)] != R(0)) { nz_vec = true; break; }
                                if (!nz_vec) aosoa_scatter_run<R, false>(g, idx, W, re + b_off, im + b_off);
                            }
                        }
                    }
                }
                if (is_last && i0 < i1) {
                    const u64 ch = u64(t) % CHUNKS;
                    for (int k = 0; k < 4; ++k) fin[ch * 4 + size_t(k)] += fin_t[k];
                }
                blocks_touched.fetch_add(local_touched, std::memory_order_relaxed);
            });

            if (sparse_overflow.load(std::memory_order_relaxed)) {
                sparse_active = false;
                active_vecs.clear();
            } else {
                active_vecs.clear();
                for (int t = 0; t < T; ++t)
                    active_vecs.insert(active_vecs.end(), thread_out_vecs[static_cast<size_t>(t)].begin(), thread_out_vecs[static_cast<size_t>(t)].end());
                std::sort(active_vecs.begin(), active_vecs.end());
                active_vecs.erase(std::unique(active_vecs.begin(), active_vecs.end()), active_vecs.end());
                if (active_vecs.size() > sparse_vec_cap) { sparse_active = false; active_vecs.clear(); }
            }
        } else {
            pool.run([&](int t) {
                R* re = bre[static_cast<size_t>(t)];
                R* im = bim[static_cast<size_t>(t)];
                const u64 c0 = C * u64(t) / u64(T), c1 = C * u64(t + 1) / u64(T);
                u64 local_touched = 0;

                for (u64 ch = c0; ch < c1; ++ch) {
                    const u64 b0 = nb * ch / C, b1 = nb * (ch + 1) / C;
                    double fin_ch[4] = {};

                    for (u64 blk = b0; blk < b1; ++blk) {
                        const u64 base = deposit(blk, rest);
                        if (is_first) {
                            cd base_amp(1.0, 0.0);
                            for (int q : p0_ext) base_amp *= pinit.amp[static_cast<size_t>(q)][(base >> q) & 1ULL];
                            vk_materialize<R>(re, im, M, linit_re, linit_im, base_amp);
                        } else {
                            for (size_t u = 0; u < runs; ++u) {
                                const u64 off = base + p.runoff[u];
                                if (do_numa) {
                                    const R* src = (off >= half_N) ? g1 : g;
                                    aosoa_gather_run(src, off & (half_N - 1), RL, re + (u << p.r0), im + (u << p.r0));
                                } else {
                                    aosoa_gather_run(g, off, RL, re + (u << p.r0), im + (u << p.r0));
                                }
                            }
                        }
                        ++local_touched;
                        run_block_ops(re, im, base, ch);
                        if (is_last) reduce_block_q0<R>(re, im, M, fin_ch);
                        if (!skip_scatter) {
                            if (do_stream) {
                                for (size_t u = 0; u < runs; ++u) {
                                    const u64 off = base + p.runoff[u];
                                    if (do_numa) {
                                        R* dst = (off >= half_N) ? g1 : g;
                                        aosoa_scatter_run<R, true>(dst, off & (half_N - 1), RL, re + (u << p.r0), im + (u << p.r0));
                                    } else {
                                        aosoa_scatter_run<R, true>(g, off, RL, re + (u << p.r0), im + (u << p.r0));
                                    }
                                }
                            } else {
                                for (size_t u = 0; u < runs; ++u) {
                                    const u64 off = base + p.runoff[u];
                                    if (do_numa) {
                                        R* dst = (off >= half_N) ? g1 : g;
                                        aosoa_scatter_run<R, false>(dst, off & (half_N - 1), RL, re + (u << p.r0), im + (u << p.r0));
                                    } else {
                                        aosoa_scatter_run<R, false>(g, off, RL, re + (u << p.r0), im + (u << p.r0));
                                    }
                                }
                            }
                        }
                    }
                    if (is_last) for (int k = 0; k < 4; ++k) fin[ch * 4 + size_t(k)] = fin_ch[k];
                }
                blocks_touched.fetch_add(local_touched, std::memory_order_relaxed);
#if defined(__AVX512F__)
                if (do_stream && !skip_scatter) _mm_sfence();
#endif
            });
        }

        pass_blocks_run.push_back(blocks_touched.load(std::memory_order_relaxed));
        pass_s.push_back(now_s() - tp);
    }
    const double t_apply = now_s();

    double rho[4] = {};
    for (u64 ch = 0; ch < CHUNKS; ++ch)
        for (int k = 0; k < 4; ++k) rho[k] += fin[ch * 4 + size_t(k)];
    const double norm = rho[0] + rho[1];
    double rho_e[8] = {rho[0] / norm, 0, rho[2] / norm, rho[3] / norm, rho[2] / norm, -rho[3] / norm, rho[1] / norm, 0};
    const double p1 = rho_e[6];
    const double s_e = entropy_bits(rho_e, 2);

    double check_err = -1;
    if (opt.check_emitter) {
        auto get_amp = [&](u64 idx) -> cd {
            const u64 v = idx >> LW, l = idx & (u64(W) - 1);
            const R* p = g + (v << (LW + 1));
            return cd(double(p[l]), double(p[W + l]));
        };
        const double cth = std::cos(opt.theta / 2), sth = std::sin(opt.theta / 2);
        std::vector<double> e(static_cast<size_t>(n), 0.0);
        e[0] = 1.0;
        for (int sw = 0; sw < opt.sweeps; ++sw)
            for (int j = 1; j < n; ++j) {
                const double a = e[0], b = e[static_cast<size_t>(j)];
                e[0] = cth * a + sth * b; e[static_cast<size_t>(j)] = -sth * a + cth * b;
            }
        double err = 0;
        if (sparse_active) {
            for (u64 v : active_vecs) {
                const u64 base_idx = v << LW;
                for (int l = 0; l < W; ++l) {
                    const u64 idx = base_idx + u64(l);
                    if (std::popcount(idx) != 1) err = std::max(err, std::abs(get_amp(idx)));
                }
            }
        } else {
            std::vector<double> ch_err(CHUNKS, 0.0);
            pool.run([&](int t) {
                const u64 c0 = CHUNKS * u64(t) / u64(T), c1 = CHUNKS * u64(t + 1) / u64(T);
                for (u64 ch = c0; ch < c1; ++ch) {
                    const u64 a = N * ch / CHUNKS, b = N * (ch + 1) / CHUNKS;
                    double mx = 0;
                    for (u64 idx = a; idx < b; ++idx)
                        if (std::popcount(idx) != 1) mx = std::max(mx, std::abs(get_amp(idx)));
                    ch_err[ch] = mx;
                }
            });
            for (double v : ch_err) err = std::max(err, v);
        }
        err = std::max(err, std::abs(get_amp(1) - cd(e[0], 0)));
        for (int j = 1; j < n; ++j) err = std::max(err, std::abs(get_amp(u64(1) << j) - cd(e[static_cast<size_t>(j)], 0)));
        err = std::max(err, std::abs(get_amp(0)));
        check_err = err;
    }

    const double t_final = now_s();

    for (int i = 0; i < nobs; ++i) {
        const int dim = obs_dim[static_cast<size_t>(i)];
        double r[32] = {};
        for (u64 ch = 0; ch < CHUNKS; ++ch)
            for (int k = 0; k < 2 * dim * dim; ++k) r[k] += obs_acc[static_cast<size_t>(i)][ch * 2 * size_t(dim * dim) + size_t(k)];
        double tr = 0; for (int x = 0; x < dim; ++x) tr += r[2 * (x * dim + x)];
        for (int k = 0; k < 2 * dim * dim; ++k) r[k] /= tr;
        std::printf("{\"step\":%d,\"dim\":%d,\"trace\":%.17g,\"p1\":%.17g,\"entropy_bits\":%.17g,\"rho\":[", i + 1, dim, tr,
                    dim == 2 ? r[6] : r[2 * 5] + r[2 * 15], entropy_bits(r, dim));
        for (int k = 0; k < 2 * dim * dim; ++k) std::printf("%s%.17g", k ? "," : "", r[k]);
        std::printf("]}\n");
    }

    if (opt.dump) {
        FILE* f = std::fopen(opt.dump, "wb");
        if (!f) die("cannot write dump '%s'", opt.dump);
        constexpr size_t B = 1 << 16;
        std::vector<R> stage(2 * B);
        for (u64 i = 0; i < N; i += B) {
            const size_t cnt = size_t(std::min<u64>(B, N - i));
            for (size_t k = 0; k < cnt; k += W) {
                const u64 idx = i + k;
                const R* base_ptr = (do_numa && idx >= half_N) ? g1 : g;
                const u64 loc = do_numa ? (idx & (half_N - 1)) : idx;
                const u64 v = loc >> LW;
                const R* src = base_ptr + (v << (LW + 1));
                for (int l = 0; l < W; ++l) {
                    stage[2 * (k + size_t(l))] = src[l];
                    stage[2 * (k + size_t(l)) + 1] = src[W + l];
                }
            }
            if (std::fwrite(stage.data(), sizeof(R), 2 * cnt, f) != 2 * cnt) die("short write to dump");
        }
        std::fclose(f);
    }

    const double t_end = now_s();
    size_t nfused = 0, ngates = 0;
    for (const Op& o : ops) if (o.k != Kind::OBS) ++nfused;
    for (const Gate& gg : c.gates) if (gg.nq) ++ngates;
    struct rusage ru; getrusage(RUSAGE_SELF, &ru);
    std::printf("{\"n\":%d,\"precision\":\"%s\",\"compiler\":\"%s\",\"threads\":%d,\"numa_split\":%s,\"gates\":%zu,\"fused_ops\":%zu,\"passes\":%zu,"
                "\"block_qubits\":%d,\"sparse_end\":%s,\"hugetlb\":%s,\"page_kb\":%zu,",
                n, sizeof(R) == 8 ? "double" : "single", QSIM_COMPILER, T, do_numa ? "true" : "false", ngates, nfused, passes.size(), K,
                sparse_active ? "true" : "false", used_hugetlb ? "true" : "false", page_bytes / 1024);
    std::printf("\"seconds_alloc\":%.6f,\"seconds_init\":%.6f,\"seconds_apply\":%.6f,\"seconds_final\":%.6f,\"seconds_total\":%.6f,",
                t_alloc - t0, t_init - t_alloc, t_apply - t_init, t_final - t_apply, t_end - t0);
    std::printf("\"norm\":%.17g,\"p1_emitter\":%.17g,\"s_emitter_bits\":%.17g,\"state_gib\":%.3f,\"peak_rss_gib\":%.3f",
                norm, p1, s_e, gib, double(ru.ru_maxrss) / (1024.0 * 1024.0));
    if (check_err >= 0) std::printf(",\"emitter_check_max_abs_err\":%.3g", check_err);
    std::printf(",\"pass_seconds\":[");
    for (size_t k = 0; k < pass_s.size(); ++k) std::printf("%s%.4f", k ? "," : "", pass_s[k]);
    std::printf("],\"pass_blocks\":[");
    for (size_t k = 0; k < pass_blocks_run.size(); ++k) std::printf("%s%llu", k ? "," : "", (unsigned long long)pass_blocks_run[k]);
    std::printf("]}\n");
    std::fflush(stdout);

    std::free(linit_re); std::free(linit_im);
    for (int t = 0; t < T; ++t) { std::free(bre[static_cast<size_t>(t)]); std::free(bim[static_cast<size_t>(t)]); }
    munmap(g, mapped_bytes);
    if (g1) munmap(g1, map_b1);
    const double tol = sizeof(R) == 8 ? 1e-10 : 1e-4;
    if (!(std::fabs(norm - 1.0) < tol)) { std::fprintf(stderr, "qsim: FAILED norm %.17g\n", norm); return 4; }
    if (check_err >= 0 && !(check_err < (sizeof(R) == 8 ? 1e-12 : 1e-5))) {
        std::fprintf(stderr, "qsim: FAILED emitter check %.3g\n", check_err); return 5;
    }
    return 0;
}

template int simulate<double>(const Circuit&, const Options&);
template int simulate<float>(const Circuit&, const Options&);

} // namespace qsim
