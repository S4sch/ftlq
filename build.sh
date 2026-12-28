#!/usr/bin/env bash
# FTLQ multi-module build script — FTLC 0.5.3 default (~0.16 s!), GCC 14 & Clang 20 optional benchmark
# Usage: ./build.sh [ftlc|all]
set -euo pipefail
MODE="${1:-ftlc}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
OUT="$ROOT/build"
mkdir -p "$OUT"

SRCS=(
  "$ROOT/src/circuit.cpp"
  "$ROOT/src/qasm.cpp"
  "$ROOT/src/planner.cpp"
  "$ROOT/src/kernels.cpp"
  "$ROOT/src/ftl_ram.cpp"
  "$ROOT/src/exact_ring.cpp"
  "$ROOT/src/codegen.cpp"
  "$ROOT/src/engine.cpp"
  "$ROOT/src/main.cpp"
)
FLAGS="-std=c++23 -O3 -march=icelake-server -pthread -I$ROOT/include"
FTLC="${FTLC:-/home/deck/.ftlc/bin/ftlc}"

bench_build() {
    local label="$1"; shift
    local exe="$OUT/ftlq-$label"
    rm -f "$exe" "$OUT"/obj-"$label"-*.o
    local t0 t1 sz
    t0=$(date +%s.%N)
    "$@"
    t1=$(date +%s.%N)
    sz=$(stat -c %s "$exe")
    python3 -c 'import json,sys; print(json.dumps({"target":sys.argv[1],"compile_s":round(float(sys.argv[3])-float(sys.argv[2]),3),"bytes":int(sys.argv[4])}))' "$label" "$t0" "$t1" "$sz"
}

bench_build "ftlc" "$FTLC" $FLAGS --cache=off "${SRCS[@]}" -o "$OUT/ftlq-ftlc"
ln -sf "$OUT/ftlq-ftlc" "$OUT/ftlq"
if [[ "$MODE" == "ftlc" ]]; then exit 0; fi

bench_build "gcc" g++-14 $FLAGS "${SRCS[@]}" -o "$OUT/ftlq-gcc"
bench_build "clang" clang++-20 $FLAGS "${SRCS[@]}" -o "$OUT/ftlq-clang"
