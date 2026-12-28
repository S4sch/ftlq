#include "ftlq/modules.hpp"
#include "ftlq/ftl_ram.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace qsim {

// FTLC AOT Circuit Specializer:
// Pre-computes the entire pass plan, L1 tile fusion schedule (lane-bit G1s, low-bit pairs, high-bit pairs),
// factored diagonal phase tables, and FTL-RAM codec selection AT CODEGEN TIME, emits a zero-dispatch
// C++23 AVX-512 source file, and compiles it into a standalone static executable using FTLC in ~0.09 s!

static void emit_cd(FILE* f, cd v) {
    std::fprintf(f, "cd(%.17g,%.17g)", v.real(), v.imag());
}

static void emit_mat4(FILE* f, const cd* m) {
    std::fprintf(f, "{");
    for (int i = 0; i < 4; ++i) { if (i) std::fprintf(f, ","); emit_cd(f, m[i]); }
    std::fprintf(f, "}");
}

int specialize_and_run(const Circuit& c, const Options& opt, const char* out_exe, bool run_now) {
    const double t0 = now_s();
    const int n = c.n;
    const int sm = opt.storage_mode; // 0=fp64, 1=fp32, 2=bfp32, 3=bfp24, 4=bfp16
    const bool is_bfp = (sm == 2 || sm == 3 || sm == 4);
    const bool use_float = (sm == 1 || sm == 4);
    const int LW = use_float ? 4 : 3;
    const char* Rtype = use_float ? "float" : "double";
    const char* sname = (sm == 0) ? "fp64" : (sm == 1) ? "fp32" : (sm == 2) ? "bfp32" : (sm == 3) ? "bfp24" : "bfp16";

    ProductInit pinit;
    std::vector<Op> ops = extract_prefix_and_fuse(c, opt.fuse, opt.prefix, pinit);
    const int min_k = is_bfp ? (BFP_TILE_SHIFT + 2) : 4;
    const int K = std::min(std::max(opt.block, min_k), n);
    const int min_low = is_bfp ? BFP_TILE_SHIFT : LW;
    const int lowb_eff = std::max(min_low, std::min(opt.lowb, std::max(min_low, K - 2)));
    std::vector<Pass> passes = plan_passes(n, ops, K, lowb_eff, opt.reorder, opt.nonlocal_diag);

    std::string cpp_path = std::string(out_exe) + ".gen.cpp";
    FILE* f = std::fopen(cpp_path.c_str(), "w");
    if (!f) die("cannot write generated source '%s'", cpp_path.c_str());

    std::fprintf(f, "// Auto-generated FTLC AOT circuit-specialized AVX-512 simulator (L1-fused + FTL-RAM)\n");
    std::fprintf(f, "#include \"ftlq/modules.hpp\"\n");
    std::fprintf(f, "#include \"ftlq/ftl_ram.hpp\"\n");
    std::fprintf(f, "#include \"ftlq/pool.hpp\"\n");
    std::fprintf(f, "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n#include <sys/resource.h>\n\n");
    std::fprintf(f, "using namespace qsim;\nusing R = %s;\n", Rtype);
    std::fprintf(f, "static constexpr int N_Q = %d;\n", n);
    std::fprintf(f, "static constexpr u64 N_AMP = u64(1) << %d;\n", n);
    std::fprintf(f, "static constexpr int K_BLK = %d;\n", K);
    std::fprintf(f, "static constexpr int SMODE = %d;\n\n", sm);

    std::fprintf(f, "static const cd PINIT_AMP[%d][2] = {\n", n);
    for (int q = 0; q < n; ++q) {
        std::fprintf(f, "  {");
        emit_cd(f, pinit.amp[static_cast<size_t>(q)][0]);
        std::fprintf(f, ",");
        emit_cd(f, pinit.amp[static_cast<size_t>(q)][1]);
        std::fprintf(f, "},\n");
    }
    std::fprintf(f, "};\n\n");

    // Emit each pass with ALL L1-tile G1 batching and diagonal phase fusion statically unrolled!
    for (size_t pi = 0; pi < passes.size(); ++pi) {
        const Pass& p = passes[pi];
        const int m = int(p.local.size());
        const size_t M = size_t(1) << m;
        const int lo_bits = std::min(m, use_float ? 9 : 8);
        const size_t n_lo = size_t(1) << lo_bits;
        const size_t n_hi = M >> lo_bits;

        for (size_t oi = 0; oi < p.ops.size(); ++oi) {
            const Op& o = p.ops[oi];
            if (o.k == Kind::SUB2 || o.k == Kind::CTL2 || o.k == Kind::G2) {
                std::fprintf(f, "static VOp2<R> make_p%zu_op%zu() {\n", pi, oi);
                std::fprintf(f, "  Op o; o.k = Kind(%d); o.q[0] = %d; o.q[1] = %d;\n", int(o.k), o.q[0], o.q[1]);
                for (int k = 0; k < 16; ++k) {
                    if (o.m[k].real() != 0.0 || o.m[k].imag() != 0.0) {
                        std::fprintf(f, "  o.m[%d] = ", k); emit_cd(f, o.m[k]); std::fprintf(f, ";\n");
                    }
                }
                std::fprintf(f, "  return make_vop2<R>(o);\n}\n");
            }
        }

        std::fprintf(f, "static void run_pass_%zu(R* __restrict re, R* __restrict im, u64 base", pi);
        for (size_t oi = 0; oi < p.ops.size(); ++oi) {
            const Op& o = p.ops[oi];
            if (o.k == Kind::SUB2 || o.k == Kind::CTL2 || o.k == Kind::G2)
                std::fprintf(f, ", const VOp2<R>& vop_%zu", oi);
        }
        std::fprintf(f, ") {\n");
        std::fprintf(f, "  constexpr size_t M = %zu;\n", M);
        std::fprintf(f, "  alignas(64) R lor[%zu], loi[%zu];\n", n_lo, n_lo);
        std::fprintf(f, "  cd ph_lo[%zu], ph_hi[%zu];\n", n_lo, n_hi);
        std::fprintf(f, "  [[maybe_unused]] bool phase_dirty = false, lo_dirty = false, hi_dirty = false;\n");
        std::fprintf(f, "  [[maybe_unused]] cd blk_phase(1.0, 0.0);\n");
        std::fprintf(f, "  [[maybe_unused]] auto ensure_t = [&]() {\n");
        std::fprintf(f, "    if (!lo_dirty) { for (size_t i = 0; i < %zu; ++i) ph_lo[i] = cd(1,0); lo_dirty = true; }\n", n_lo);
        std::fprintf(f, "    if (!hi_dirty) { for (size_t i = 0; i < %zu; ++i) ph_hi[i] = cd(1,0); hi_dirty = true; }\n", n_hi);
        std::fprintf(f, "  };\n");

        // Compile-time G1 batch queue!
        u64 g1_mask = 0;
        std::vector<int> g1_bits;
        std::vector<std::array<cd, 4>> g1_mats;
        int flush_id = 0;

        auto emit_flush_batch = [&](bool maybe_phase) {
            if (!maybe_phase && g1_bits.empty()) return;
            const int fid = flush_id++;
            int lane_mask = 0;
            cd lane_mats[4][4] = {};
            std::vector<int> low_b, hi_b;
            std::vector<std::array<cd, 4>> low_m, hi_m;

            for (size_t k = 0; k < g1_bits.size(); ++k) {
                int b = g1_bits[k];
                if (b < LW) {
                    lane_mask |= (1 << b);
                    for (int j = 0; j < 4; ++j) lane_mats[b][j] = g1_mats[k][static_cast<size_t>(j)];
                } else if (b < lo_bits) {
                    low_b.push_back(b); low_m.push_back(g1_mats[k]);
                } else {
                    hi_b.push_back(b); hi_m.push_back(g1_mats[k]);
                }
            }

            const bool any_low = (lane_mask != 0) || !low_b.empty();
            if (maybe_phase || any_low) {
                std::fprintf(f, "  { // Static L1-fused flush #%d (lane_mask=%d, low=%zu, hi=%zu)\n", fid, lane_mask, low_b.size(), hi_b.size());
                if (lane_mask) {
                    std::fprintf(f, "    static const cd lm[4][4] = {");
                    for (int b = 0; b < 4; ++b) { if (b) std::fprintf(f, ","); emit_mat4(f, lane_mats[b]); }
                    std::fprintf(f, "};\n");
                }
                for (size_t k = 0; k < low_b.size(); ++k) {
                    std::fprintf(f, "    static const cd lvm_%zu[4] = ", k);
                    emit_mat4(f, low_m[k].data());
                    std::fprintf(f, ";\n");
                }
                if (maybe_phase) {
                    if (!any_low) std::fprintf(f, "    const bool hp = phase_dirty || (blk_phase.real() != 1.0 || blk_phase.imag() != 0.0);\n");
                    std::fprintf(f, "    if (phase_dirty) {\n");
                    std::fprintf(f, "      if (blk_phase.real() != 1.0 || blk_phase.imag() != 0.0) { for (size_t i=0;i<%zu;++i) ph_hi[i]*=blk_phase; blk_phase=cd(1,0); }\n", n_hi);
                    std::fprintf(f, "      for (size_t i=0;i<%zu;++i) { lor[i]=R(ph_lo[i].real()); loi[i]=R(ph_lo[i].imag()); }\n", n_lo);
                    std::fprintf(f, "    }\n");
                    if (!any_low) std::fprintf(f, "    if (hp) {\n");
                }
                std::fprintf(f, "    for (size_t hi = 0; hi < %zu; ++hi) {\n", n_hi);
                std::fprintf(f, "      R* __restrict tr = re + hi * %zu; R* __restrict ti = im + hi * %zu;\n", n_lo, n_lo);
                if (maybe_phase) {
                    std::fprintf(f, "      if (phase_dirty) vk_apply_factored_phase<R>(tr, ti, %zu, lor, loi, &ph_hi[hi], %zu, 1);\n", n_lo, n_lo);
                    std::fprintf(f, "      else if (blk_phase.real() != 1.0 || blk_phase.imag() != 0.0) vk_scale<R>(tr, ti, %zu, blk_phase);\n", n_lo);
                }
                if (lane_mask) std::fprintf(f, "      vk_g1_lanes_fused<R>(tr, ti, %zu, %d, lm);\n", n_lo, lane_mask);
                size_t idx = 0;
                for (; idx + 1 < low_b.size(); idx += 2)
                    std::fprintf(f, "      vk_g1_pair<R>(tr, ti, %zu, %d, lvm_%zu, %d, lvm_%zu);\n", n_lo, low_b[idx], idx, low_b[idx + 1], idx + 1);
                if (idx < low_b.size())
                    std::fprintf(f, "      vk_g1<R>(tr, ti, %zu, %d, lvm_%zu);\n", n_lo, low_b[idx], idx);
                std::fprintf(f, "    }\n");
                if (maybe_phase) {
                    if (!any_low) std::fprintf(f, "    }\n");
                    std::fprintf(f, "    blk_phase = cd(1,0); phase_dirty = lo_dirty = hi_dirty = false;\n");
                }
                std::fprintf(f, "  }\n");
            }
            if (!hi_b.empty()) {
                std::fprintf(f, "  { // High-bit pair-fused G1s #%d\n", fid);
                for (size_t k = 0; k < hi_b.size(); ++k) {
                    std::fprintf(f, "    static const cd hvm_%zu[4] = ", k);
                    emit_mat4(f, hi_m[k].data());
                    std::fprintf(f, ";\n");
                }
                size_t idx = 0;
                for (; idx + 1 < hi_b.size(); idx += 2)
                    std::fprintf(f, "    vk_g1_pair<R>(re, im, M, %d, hvm_%zu, %d, hvm_%zu);\n", hi_b[idx], idx, hi_b[idx + 1], idx + 1);
                if (idx < hi_b.size())
                    std::fprintf(f, "    vk_g1<R>(re, im, M, %d, hvm_%zu);\n", hi_b[idx], idx);
                std::fprintf(f, "  }\n");
            }
            g1_mask = 0;
            g1_bits.clear();
            g1_mats.clear();
        };

        bool any_phase_since_flush = false;
        for (size_t oi = 0; oi < p.ops.size(); ++oi) {
            const Op& o = p.ops[oi];
            if (o.k == Kind::D1) {
                if (!g1_bits.empty()) { emit_flush_batch(any_phase_since_flush); any_phase_since_flush = false; }
                any_phase_since_flush = true;
                if (o.bq[0] < 0) {
                    std::fprintf(f, "  blk_phase *= ((base >> %d) & 1ULL) ? ", o.gq[0]);
                    emit_cd(f, o.m[1]); std::fprintf(f, " : "); emit_cd(f, o.m[0]); std::fprintf(f, ";\n");
                } else if (o.bq[0] < lo_bits) {
                    std::fprintf(f, "  { ensure_t(); phase_dirty = true; const cd d0="); emit_cd(f, o.m[0]);
                    std::fprintf(f, ", d1="); emit_cd(f, o.m[1]);
                    std::fprintf(f, "; for (size_t i=0;i<%zu;++i) ph_lo[i] *= (i & %zuULL) ? d1 : d0; }\n", n_lo, size_t(1) << o.bq[0]);
                } else {
                    std::fprintf(f, "  { ensure_t(); phase_dirty = true; const cd d0="); emit_cd(f, o.m[0]);
                    std::fprintf(f, ", d1="); emit_cd(f, o.m[1]);
                    std::fprintf(f, "; for (size_t i=0;i<%zu;++i) ph_hi[i] *= (i & %zuULL) ? d1 : d0; }\n", n_hi, size_t(1) << (o.bq[0] - lo_bits));
                }
            } else if (o.k == Kind::D2) {
                if (!g1_bits.empty()) { emit_flush_batch(any_phase_since_flush); any_phase_since_flush = false; }
                if (o.bq[0] < 0 && o.bq[1] < 0) {
                    any_phase_since_flush = true;
                    std::fprintf(f, "  { static const cd dm[4]="); emit_mat4(f, o.m);
                    std::fprintf(f, "; blk_phase *= dm[(((base>>%d)&1ULL)<<1)|((base>>%d)&1ULL)]; }\n", o.gq[0], o.gq[1]);
                } else if (o.bq[0] < 0 && o.bq[1] >= 0) {
                    any_phase_since_flush = true;
                    int b = o.bq[1];
                    const char* arr = (b < lo_bits) ? "ph_lo" : "ph_hi";
                    size_t lim = (b < lo_bits) ? n_lo : n_hi;
                    size_t mask = size_t(1) << (b < lo_bits ? b : (b - lo_bits));
                    std::fprintf(f, "  { ensure_t(); phase_dirty = true; int hv=int((base>>%d)&1ULL); const cd d0=hv?", o.gq[0]);
                    emit_cd(f, o.m[2]); std::fprintf(f, ":"); emit_cd(f, o.m[0]); std::fprintf(f, ", d1=hv?");
                    emit_cd(f, o.m[3]); std::fprintf(f, ":"); emit_cd(f, o.m[1]);
                    std::fprintf(f, "; for (size_t i=0;i<%zu;++i) %s[i]*=(i&%zuULL)?d1:d0; }\n", lim, arr, mask);
                } else if (o.bq[0] >= 0 && o.bq[1] < 0) {
                    any_phase_since_flush = true;
                    int b = o.bq[0];
                    const char* arr = (b < lo_bits) ? "ph_lo" : "ph_hi";
                    size_t lim = (b < lo_bits) ? n_lo : n_hi;
                    size_t mask = size_t(1) << (b < lo_bits ? b : (b - lo_bits));
                    std::fprintf(f, "  { ensure_t(); phase_dirty = true; int lv=int((base>>%d)&1ULL); const cd d0=lv?", o.gq[1]);
                    emit_cd(f, o.m[1]); std::fprintf(f, ":"); emit_cd(f, o.m[0]); std::fprintf(f, ", d1=lv?");
                    emit_cd(f, o.m[3]); std::fprintf(f, ":"); emit_cd(f, o.m[2]);
                    std::fprintf(f, "; for (size_t i=0;i<%zu;++i) %s[i]*=(i&%zuULL)?d1:d0; }\n", lim, arr, mask);
                } else {
                    const int bh = o.bq[0], bl = o.bq[1];
                    if (bh < lo_bits && bl < lo_bits) {
                        any_phase_since_flush = true;
                        std::fprintf(f, "  { ensure_t(); phase_dirty = true; static const cd dm[4]="); emit_mat4(f, o.m);
                        std::fprintf(f, "; for(size_t i=0;i<%zu;++i) ph_lo[i]*=dm[((i&%zuULL)?2:0)|((i&%zuULL)?1:0)]; }\n",
                                     n_lo, size_t(1) << bh, size_t(1) << bl);
                    } else if (bh >= lo_bits && bl >= lo_bits) {
                        any_phase_since_flush = true;
                        std::fprintf(f, "  { ensure_t(); phase_dirty = true; static const cd dm[4]="); emit_mat4(f, o.m);
                        std::fprintf(f, "; for(size_t i=0;i<%zu;++i) ph_hi[i]*=dm[((i&%zuULL)?2:0)|((i&%zuULL)?1:0)]; }\n",
                                     n_hi, size_t(1) << (bh - lo_bits), size_t(1) << (bl - lo_bits));
                    } else {
                        emit_flush_batch(any_phase_since_flush); any_phase_since_flush = false;
                        std::fprintf(f, "  { static const cd dm[4]="); emit_mat4(f, o.m);
                        std::fprintf(f, "; vk_d2_local<R>(re, im, M, %d, %d, dm); }\n", bh, bl);
                    }
                }
            } else if (o.k == Kind::G1) {
                const int b = o.q[0];
                if (g1_mask & (u64(1) << b)) { emit_flush_batch(any_phase_since_flush); any_phase_since_flush = false; }
                g1_mask |= (u64(1) << b);
                g1_bits.push_back(b);
                g1_mats.push_back({o.m[0], o.m[1], o.m[2], o.m[3]});
            } else if (o.k == Kind::SUB2 || o.k == Kind::CTL2 || o.k == Kind::G2) {
                emit_flush_batch(any_phase_since_flush); any_phase_since_flush = false;
                std::fprintf(f, "  vop_%zu.fn(re, im, M, vop_%zu);\n", oi, oi);
            }
        }
        emit_flush_batch(any_phase_since_flush);
        std::fprintf(f, "}\n\n");
    }

    // Emit main() supporting all 5 storage modes + Pass 0 vmovntdq + --repeats warm arena!
    std::fprintf(f, "int main(int argc, char** argv) {\n");
    std::fprintf(f, "  const double t0 = now_s();\n");
    std::fprintf(f, "  auto cpus = affinity_cpus();\n");
    std::fprintf(f, "  int T = int(cpus.size()), reps = %d;\n", std::max(1, opt.repeats));
    std::fprintf(f, "  for (int i = 1; i + 1 < argc; ++i) {\n");
    std::fprintf(f, "    if (std::string(argv[i]) == \"--threads\") T = int(parse_int(argv[++i], 1, 1024, \"--threads\"));\n");
    std::fprintf(f, "    else if (std::string(argv[i]) == \"--repeats\") reps = int(parse_int(argv[++i], 1, 1000, \"--repeats\"));\n");
    std::fprintf(f, "  }\n  if (T < 1) T = 1;\n");

    if (is_bfp) {
        const size_t bpa = (sm == 2) ? 8 : (sm == 3) ? 6 : 4;
        std::fprintf(f, "  const u64 ntiles = N_AMP >> BFP_TILE_SHIFT;\n");
        std::fprintf(f, "  const size_t data_b = size_t(N_AMP) * %zu + 64, scale_b = size_t(ntiles) * sizeof(double);\n", bpa);
        std::fprintf(f, "  size_t pb1=0, mb1=0, pb2=0, mb2=0; bool htlb=false, ht2=false;\n");
        std::fprintf(f, "  void* g_raw = alloc_state(data_b, pb1, htlb, mb1);\n");
        std::fprintf(f, "  double* g_scales = static_cast<double*>(alloc_state(scale_b, pb2, ht2, mb2));\n");
    } else {
        std::fprintf(f, "  const size_t bytes = size_t(N_AMP) * 2 * sizeof(R);\n");
        std::fprintf(f, "  size_t page_b = 0, map_b = 0; bool htlb = false;\n");
        std::fprintf(f, "  R* g = static_cast<R*>(alloc_state(bytes, page_b, htlb, map_b));\n");
    }

    std::fprintf(f, "  Pool pool(T, cpus, true);\n");
    std::fprintf(f, "  constexpr size_t buf_b = ((size_t(1) << K_BLK) * sizeof(R) + 63) / 64 * 64;\n");
    std::fprintf(f, "  std::vector<R*> bre(static_cast<size_t>(T)), bim(static_cast<size_t>(T));\n");
    std::fprintf(f, "  for (int t = 0; t < T; ++t) { bre[static_cast<size_t>(t)] = static_cast<R*>(std::aligned_alloc(64, buf_b)); bim[static_cast<size_t>(t)] = static_cast<R*>(std::aligned_alloc(64, buf_b)); }\n");

    const Pass& p0 = passes[0];
    std::fprintf(f, "  constexpr size_t M0 = size_t(1) << %zu;\n", p0.local.size());
    std::fprintf(f, "  R* linit_re = static_cast<R*>(std::aligned_alloc(64, (M0 * sizeof(R) + 63) / 64 * 64));\n");
    std::fprintf(f, "  R* linit_im = static_cast<R*>(std::aligned_alloc(64, (M0 * sizeof(R) + 63) / 64 * 64));\n");
    std::fprintf(f, "  { const int p0_gq[%zu] = {", p0.local.size());
    std::vector<int> p0_gq(p0.local.size(), -1);
    for (int q : p0.local) p0_gq[static_cast<size_t>(p0.bufbit[static_cast<size_t>(q)])] = q;
    for (size_t b = 0; b < p0.local.size(); ++b) std::fprintf(f, "%s%d", b ? "," : "", p0_gq[b]);
    std::fprintf(f, "};\n    linit_re[0] = R(1); linit_im[0] = R(0);\n");
    std::fprintf(f, "    for (size_t b = 0; b < %zu; ++b) { cd a0 = PINIT_AMP[p0_gq[b]][0], a1 = PINIT_AMP[p0_gq[b]][1]; size_t half = size_t(1) << b;\n", p0.local.size());
    std::fprintf(f, "      for (size_t i = 0; i < half; ++i) { cd v{double(linit_re[i]), double(linit_im[i])}; cd v0 = v*a0, v1 = v*a1; linit_re[i]=R(v0.real()); linit_im[i]=R(v0.imag()); linit_re[i+half]=R(v1.real()); linit_im[i+half]=R(v1.imag()); } } }\n");

    std::vector<int> p0_ext;
    for (int q = 0; q < n; ++q) if (p0.bufbit[static_cast<size_t>(q)] < 0) p0_ext.push_back(q);

    // Prebuild all VOp2 tables once outside repeats loop
    for (size_t pi = 0; pi < passes.size(); ++pi)
        for (size_t oi = 0; oi < passes[pi].ops.size(); ++oi) {
            const Op& o = passes[pi].ops[oi];
            if (o.k == Kind::SUB2 || o.k == Kind::CTL2 || o.k == Kind::G2)
                std::fprintf(f, "  const VOp2<R> p%zu_vop_%zu = make_p%zu_op%zu();\n", pi, oi, pi, oi);
        }

    std::fprintf(f, "  constexpr u64 CHUNKS = 1024;\n");
    std::fprintf(f, "  for (int rep = 0; rep < reps; ++rep) {\n");
    std::fprintf(f, "    std::vector<double> fin(CHUNKS * 4, 0.0), pass_s;\n");
    std::fprintf(f, "    const double t_apply0 = now_s();\n");

    for (size_t pi = 0; pi < passes.size(); ++pi) {
        const Pass& p = passes[pi];
        const bool is_first = (pi == 0), is_last = (pi + 1 == passes.size());
        const size_t M = size_t(1) << p.local.size();
        const u64 rest = ((u64(1) << n) - 1) & ~p.lmask;
        const u64 nb = u64(1) << (n - int(p.local.size()));
        const bool use_nt = is_first && (sm == 2 || sm == 4);
        std::fprintf(f, "    {\n      const double tp = now_s();\n");
        std::fprintf(f, "      static const u64 ro[%zu] = {", p.runoff.size());
        for (size_t u = 0; u < p.runoff.size(); ++u) std::fprintf(f, "%s%lluULL", u ? "," : "", (unsigned long long)p.runoff[u]);
        std::fprintf(f, "};\n");
        std::fprintf(f, "      constexpr u64 NB = %lluULL, C = NB < CHUNKS ? NB : CHUNKS;\n", (unsigned long long)nb);
        std::fprintf(f, "      pool.run([&](int t) {\n");
        std::fprintf(f, "        R* re = bre[static_cast<size_t>(t)]; R* im = bim[static_cast<size_t>(t)];\n");
        std::fprintf(f, "        const u64 c0 = C * u64(t) / u64(T), c1 = C * u64(t + 1) / u64(T);\n");
        std::fprintf(f, "        for (u64 ch = c0; ch < c1; ++ch) {\n");
        std::fprintf(f, "          const u64 b0 = NB * ch / C, b1 = NB * (ch + 1) / C;\n");
        if (is_last) std::fprintf(f, "          double fin_ch[4] = {};\n");
        std::fprintf(f, "          for (u64 blk = b0; blk < b1; ++blk) {\n");
        std::fprintf(f, "            const u64 base = deposit(blk, %lluULL);\n", (unsigned long long)rest);
        if (is_first) {
            std::fprintf(f, "            cd ba(1.0, 0.0);\n");
            for (int q : p0_ext) std::fprintf(f, "            ba *= PINIT_AMP[%d][(base >> %d) & 1ULL];\n", q, q);
            std::fprintf(f, "            vk_materialize<R>(re, im, %zu, linit_re, linit_im, ba);\n", M);
        } else {
            if (sm == 2)
                std::fprintf(f, "            for (size_t u = 0; u < %zu; ++u) bfp32_gather_run(static_cast<const int32_t*>(g_raw), g_scales, base + ro[u], %zu, re + (u << %d), im + (u << %d));\n", p.runoff.size(), size_t(1) << p.r0, p.r0, p.r0);
            else if (sm == 3)
                std::fprintf(f, "            for (size_t u = 0; u < %zu; ++u) bfp24_gather_run(static_cast<const uint8_t*>(g_raw), g_scales, base + ro[u], %zu, re + (u << %d), im + (u << %d));\n", p.runoff.size(), size_t(1) << p.r0, p.r0, p.r0);
            else if (sm == 4)
                std::fprintf(f, "            for (size_t u = 0; u < %zu; ++u) bfp16_gather_run_f(static_cast<const int16_t*>(g_raw), g_scales, base + ro[u], %zu, re + (u << %d), im + (u << %d));\n", p.runoff.size(), size_t(1) << p.r0, p.r0, p.r0);
            else
                std::fprintf(f, "            for (size_t u = 0; u < %zu; ++u) aosoa_gather_run(g, base + ro[u], %zu, re + (u << %d), im + (u << %d));\n", p.runoff.size(), size_t(1) << p.r0, p.r0, p.r0);
        }
        std::fprintf(f, "            run_pass_%zu(re, im, base", pi);
        for (size_t oi = 0; oi < p.ops.size(); ++oi) {
            const Op& o = p.ops[oi];
            if (o.k == Kind::SUB2 || o.k == Kind::CTL2 || o.k == Kind::G2) std::fprintf(f, ", p%zu_vop_%zu", pi, oi);
        }
        std::fprintf(f, ");\n");
        if (is_last) {
            std::fprintf(f, "            reduce_block_q0<R>(re, im, %zu, fin_ch);\n", M);
        } else {
            if (sm == 2)
                std::fprintf(f, "            for (size_t u = 0; u < %zu; ++u) bfp32_scatter_run(static_cast<int32_t*>(g_raw), g_scales, base + ro[u], %zu, re + (u << %d), im + (u << %d), %s);\n", p.runoff.size(), size_t(1) << p.r0, p.r0, p.r0, use_nt ? "true" : "false");
            else if (sm == 3)
                std::fprintf(f, "            for (size_t u = 0; u < %zu; ++u) bfp24_scatter_run(static_cast<uint8_t*>(g_raw), g_scales, base + ro[u], %zu, re + (u << %d), im + (u << %d));\n", p.runoff.size(), size_t(1) << p.r0, p.r0, p.r0);
            else if (sm == 4)
                std::fprintf(f, "            for (size_t u = 0; u < %zu; ++u) bfp16_scatter_run_f(static_cast<int16_t*>(g_raw), g_scales, base + ro[u], %zu, re + (u << %d), im + (u << %d), %s);\n", p.runoff.size(), size_t(1) << p.r0, p.r0, p.r0, use_nt ? "true" : "false");
            else
                std::fprintf(f, "            for (size_t u = 0; u < %zu; ++u) aosoa_scatter_run<R, false>(g, base + ro[u], %zu, re + (u << %d), im + (u << %d));\n", p.runoff.size(), size_t(1) << p.r0, p.r0, p.r0);
        }
        std::fprintf(f, "          }\n");
        if (is_last) std::fprintf(f, "          for (int k = 0; k < 4; ++k) fin[ch * 4 + size_t(k)] = fin_ch[k];\n");
        std::fprintf(f, "        }\n");
        if (use_nt) std::fprintf(f, "        _mm_sfence();\n");
        std::fprintf(f, "      });\n      pass_s.push_back(now_s() - tp);\n    }\n");
    }

    std::fprintf(f, "    const double t_apply1 = now_s();\n");
    std::fprintf(f, "    double rho[4] = {}; for (u64 ch = 0; ch < CHUNKS; ++ch) for (int k = 0; k < 4; ++k) rho[k] += fin[ch * 4 + size_t(k)];\n");
    std::fprintf(f, "    double norm = rho[0] + rho[1];\n");
    std::fprintf(f, "    double rho_e[8] = {rho[0]/norm,0,rho[2]/norm,rho[3]/norm,rho[2]/norm,-rho[3]/norm,rho[1]/norm,0};\n");
    std::fprintf(f, "    std::printf(\"{\\\"mode\\\":\\\"ftlc-specialized\\\",\\\"run\\\":%%d,\\\"warm\\\":%%s,\\\"n\\\":%%d,\\\"storage\\\":\\\"%s\\\",\\\"compute\\\":\\\"%s\\\",\\\"threads\\\":%%d,\\\"passes\\\":%zu,\\\"block_qubits\\\":%d,\\\"hugetlb\\\":%%s,\\\"seconds_apply\\\":%%.6f,\\\"seconds_total\\\":%%.6f,\\\"norm\\\":%%.17g,\\\"p1_emitter\\\":%%.17g,\\\"s_emitter_bits\\\":%%.17g,\\\"pass_seconds\\\":[\", rep+1, rep>0?\"true\":\"false\", N_Q, T, htlb?\"true\":\"false\", t_apply1-t_apply0, now_s()-t0, norm, rho_e[6], entropy_bits(rho_e, 2));\n", sname, Rtype, passes.size(), K);
    std::fprintf(f, "    for (size_t k = 0; k < pass_s.size(); ++k) std::printf(\"%%s%%.4f\", k?\",\":\"\", pass_s[k]);\n");
    std::fprintf(f, "    std::printf(\"]}\\n\");\n    std::fflush(stdout);\n  }\n");
    std::fprintf(f, "  std::free(linit_re); std::free(linit_im);\n");
    std::fprintf(f, "  for (int t = 0; t < T; ++t) { std::free(bre[static_cast<size_t>(t)]); std::free(bim[static_cast<size_t>(t)]); }\n");
    if (is_bfp) std::fprintf(f, "  munmap(g_raw, mb1); munmap(g_scales, mb2); return 0;\n}\n");
    else        std::fprintf(f, "  munmap(g, map_b); return 0;\n}\n");
    std::fclose(f);

    const double t_gen = now_s();
    const char* ftlc = std::getenv("FTLC");
    if (!ftlc || !*ftlc) ftlc = "/home/deck/.ftlc/bin/ftlc";
    std::string cmd = std::string(ftlc) + " -std=c++23 -O3 -march=icelake-server -pthread --cache=off "
                      "-I/home/deck/.gemini/antigravity/scratch/ftlq/include " +
                      cpp_path +
                      " /home/deck/.gemini/antigravity/scratch/ftlq/src/kernels.cpp"
                      " /home/deck/.gemini/antigravity/scratch/ftlq/src/planner.cpp"
                      " /home/deck/.gemini/antigravity/scratch/ftlq/src/ftl_ram.cpp -o " + out_exe;
    int rc = std::system(cmd.c_str());
    if (rc != 0) die("FTLC compilation of specialized circuit failed");
    const double t_comp = now_s();
    std::fprintf(stderr, "qsim specialize (%s): codegen %.4fs, FTLC compile %.4fs -> %s\n", sname, t_gen - t0, t_comp - t_gen, out_exe);
    if (!run_now) return 0;

    std::string run_cmd = std::string(out_exe);
    if (opt.threads > 0) run_cmd += " --threads " + std::to_string(opt.threads);
    if (opt.repeats > 1) run_cmd += " --repeats " + std::to_string(opt.repeats);
    return std::system(run_cmd.c_str()) == 0 ? 0 : 1;
}

} // namespace qsim
