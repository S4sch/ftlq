#include "ftlq/modules.hpp"
#include "ftlq/ftl_ram.hpp"
#include "ftlq/exact_ring.hpp"
#include "ftlq/qasm.hpp"

#include <cstdio>
#include <string>

static void usage() {
    std::fprintf(stderr,
        "FTLQ — Faster-Than-Light Quantum Simulator (C++23 AVX-512 + FTLC + FTL-RAM + Exact Z[1/sqrt(2),i])\n"
        "usage: ftlq run FILE [options]              simulate a circuit text file (.txt or .qasm)\n"
        "       ftlq qasm FILE [options]             simulate an OpenQASM 2.0 / 3.0 circuit file\n"
        "       ftlq exact FILE [options]            run on the Exact Algebraic Z[1/sqrt(2),i] Clifford+T backend (0 drift!)\n"
        "       ftlq emitter N [options]             built-in open-system emitter circuit\n"
        "       ftlq driven N [options]              built-in dense driven spin-bath circuit\n"
        "       ftlq specialize FILE OUT [options]   emit & FTLC-compile a circuit-specialized binary (~0.11s) and run it\n"
        "       ftlq spec-driven N OUT [options]     specialize & FTLC-compile built-in driven spin-bath circuit\n"
        "storage/backend options:\n"
        "       --exact  (Z[1/sqrt(2),i] exact algebraic Clifford+T, 0.0 rounding error)\n"
        "       --bfp32  (8.125 B/amp, fp64 L2, 35q=260GiB, ~13-digit P1)   --bfp24  (6.125 B/amp, fp64 L2, 36q=392GiB, ~10-digit P1)\n"
        "       --bfp16  (4.125 B/amp, fp32 L2, 36q=264GiB, max speed)      --adp    (FTL-ADP dynamic ZERO/CONST/BFP16/HI32)\n"
        "       --float  (fp32 storage+compute, compensated fp64 reduction) --rho01  (zero-copy 4x4 reduced density matrix on q0,q1)\n"
        "       --numa-split (dual-socket top-qubit NUMA sharding across Node 0 + Node 1, 128T -> 35q fp64 / 36q bfp32 / 37q bfp16!)\n"
        "tuning options:\n"
        "       --threads T  --repeats R  --dump PATH  --block K  --low B  --adp-budget F  --adp-thresh T\n"
        "       --no-fuse  --no-prefix  --no-sparse  --no-nonlocal-diag  --no-reorder  --stream  --no-pin  --no-run\n"
        "       --min-free-gib G (default 150)  --theta X  --sweeps S  --steps  --check  --coupling G  --layers L  --seed S\n");
}

static bool ends_with(const std::string& s, const char* suf) {
    size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

int main(int argc, char** argv) {
    using namespace qsim;
    if (argc < 3) { usage(); return 2; }
    std::string mode = argv[1];
    Options opt;
    bool run_specialized = true;
    bool block_explicit = false;
    const bool is_spec = (mode == "specialize" || mode == "spec-driven");
    int arg_start = is_spec ? 4 : 3;
    if (is_spec && argc < 4) { usage(); return 2; }

    for (int i = arg_start; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* { if (i + 1 >= argc) die("option %s needs a value", a.c_str()); return argv[++i]; };
        if (a == "--threads") opt.threads = int(parse_int(next(), 1, 1024, "--threads"));
        else if (a == "--float") { opt.single = true; opt.storage_mode = 1; }
        else if (a == "--bfp32") { opt.single = false; opt.storage_mode = 2; }
        else if (a == "--bfp24") { opt.single = false; opt.storage_mode = 3; }
        else if (a == "--bfp16") { opt.single = false; opt.storage_mode = 4; }
        else if (a == "--adp")   { opt.single = false; opt.storage_mode = 5; }
        else if (a == "--exact") { opt.single = false; opt.storage_mode = 6; }
        else if (a == "--rho01") opt.rho01 = true;
        else if (a == "--numa-split") opt.numa_split = true;
        else if (a == "--adp-budget") opt.adp_budget = parse_real(next(), "--adp-budget");
        else if (a == "--adp-thresh") opt.adp_thresh = parse_real(next(), "--adp-thresh");
        else if (a == "--repeats") opt.repeats = int(parse_int(next(), 1, 1000, "--repeats"));
        else if (a == "--dump") opt.dump = next();
        else if (a == "--block") { opt.block = int(parse_int(next(), 4, 24, "--block")); block_explicit = true; }
        else if (a == "--low") opt.lowb = int(parse_int(next(), 3, 20, "--low"));
        else if (a == "--no-fuse") opt.fuse = false;
        else if (a == "--no-prefix") opt.prefix = false;
        else if (a == "--no-sparse") opt.sparse = false;
        else if (a == "--no-nonlocal-diag") opt.nonlocal_diag = false;
        else if (a == "--no-reorder") opt.reorder = false;
        else if (a == "--stream") opt.stream = true;
        else if (a == "--no-stream") opt.stream = false;
        else if (a == "--no-pin") opt.pin = false;
        else if (a == "--no-run") run_specialized = false;
        else if (a == "--min-free-gib") opt.min_free_gib = parse_real(next(), "--min-free-gib");
        else if (a == "--theta") opt.theta = parse_real(next(), "--theta");
        else if (a == "--sweeps") opt.sweeps = int(parse_int(next(), 1, 1000, "--sweeps"));
        else if (a == "--steps") opt.steps = true;
        else if (a == "--check") opt.check_emitter = true;
        else if (a == "--coupling") opt.coupling = parse_real(next(), "--coupling");
        else if (a == "--layers") opt.layers = int(parse_int(next(), 1, 100, "--layers"));
        else if (a == "--seed") opt.seed = u64(parse_int(next(), 0, 1000000000L, "--seed"));
        else { usage(); die("unknown option '%s'", a.c_str()); }
    }

    Circuit c;
    if (mode == "qasm") {
        c = read_qasm(argv[2]);
    } else if (mode == "run" || mode == "specialize" || mode == "exact") {
        std::string p = argv[2];
        c = ends_with(p, ".qasm") ? read_qasm(argv[2]) : read_circuit(argv[2]);
        if (mode == "exact") opt.storage_mode = 6;
    } else if (mode == "emitter") {
        c = emitter_circuit(int(parse_int(argv[2], 4, 40, "emitter N")), opt.theta, opt.sweeps, opt.steps);
    } else if (mode == "driven" || mode == "spec-driven") {
        c = driven_circuit(int(parse_int(argv[2], 4, 40, "driven N")), opt.coupling, opt.layers, opt.seed);
    } else {
        usage();
        return 2;
    }

    if (opt.rho01) {
        if (c.n < 2) die("--rho01 requires at least 2 qubits");
        Gate o; o.nq = 0; o.obs_n = 2; o.obs_q[0] = 0; o.obs_q[1] = 1;
        c.gates.push_back(o);
    }

    if (!block_explicit && (opt.storage_mode == 1 || opt.storage_mode == 4)) {
        opt.block = 16; // float L2 scratch is 2x smaller (512 KiB at K=16 -> fewer DRAM passes!)
    }

    if (is_spec) return specialize_and_run(c, opt, argv[3], run_specialized);
    if (opt.storage_mode == 6) return simulate_exact_ring(c, opt);
    if (opt.storage_mode == 2) return simulate_bfp(c, opt, StorageMode::BFP32);
    if (opt.storage_mode == 3) return simulate_bfp(c, opt, StorageMode::BFP24);
    if (opt.storage_mode == 4) return simulate_bfp(c, opt, StorageMode::BFP16);
    if (opt.storage_mode == 5) return simulate_adp(c, opt);
    return opt.single ? simulate<float>(c, opt) : simulate<double>(c, opt);
}
