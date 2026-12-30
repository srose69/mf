#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
# The static checks of the repository, nothing is suppressed on the command line (the exceptions are in .clang-tidy and beside the code):
#   1. the strict GCC warnings of the CPU code (g++-14, C++23, -Wconversion -Wsign-conversion -Wold-style-cast ...), tree build/lint
#   2. clang-tidy over every CPU translation unit
#   3. the CUDA code with clang as the CUDA compiler for sm_61 against the headers of GCC 12 (the host of nvcc), strict warnings and clang-tidy, tree build/lint-cuda
#   4. cppcheck over the compile database of the CPU tree
# Usage: tools/lint.sh [gcc|tidy|cuda|cppcheck]   (all four without an argument); the exit status is 1 if any check reports anything.
set -u
cd "$(dirname "$0")/.."
python=${PYTHON:-python3}
jobs=${JOBS:-$(nproc)}
status=0
omp_shim=$(mktemp -d)                # GCC's omp.h for clang-tidy (clang has no libomp here); clang rejects the attribute form of __malloc__ in it
printf '#define __malloc__(...) __malloc__\n#include "%s"\n#undef __malloc__\n' "$(gcc -print-file-name=include)/omp.h" > "$omp_shim/omp.h"
trap 'rm -rf "$omp_shim"' EXIT

warn_flags="-Wpedantic -Wshadow -Wconversion -Wsign-conversion -Wold-style-cast -Wcast-qual -Wnon-virtual-dtor -Woverloaded-virtual -Wnull-dereference -Wdouble-promotion -Wformat=2 -Wimplicit-fallthrough -Wuseless-cast -Wduplicated-cond -Wduplicated-branches -Wlogical-op -Wmissing-declarations -Wredundant-decls"

gcc_check() {
  cmake -S . -B build/lint -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-14 -DMF_CUDA=OFF -DMF_BUILD_BENCH=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
        -DPython3_EXECUTABLE="$python" "-DCMAKE_CXX_FLAGS=$warn_flags" > /dev/null || return 1
  local log; log=$(cmake --build build/lint --clean-first -j "$jobs" 2>&1)
  echo "$log" | grep -E "warning:|error" && return 1
  echo "gcc: clean"
}

tidy_check() {
  [ -f build/lint/compile_commands.json ] || { echo "run 'tools/lint.sh gcc' first"; return 1; }
  local out; out=$("$python" -I -c 'import json; print("\n".join(sorted({c["file"] for c in json.load(open("build/lint/compile_commands.json"))})))' \
    | xargs -P "$jobs" -n 1 clang-tidy-18 -p build/lint --quiet --extra-arg=-isystem"$omp_shim" 2> /dev/null | grep -E "warning:|error:" | sort -u)
  [ -z "$out" ] && { echo "clang-tidy (cpu): clean"; return 0; }
  echo "$out"; return 1
}

cuda_check() {
  cmake -S . -B build/lint-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_COMPILER=clang++-18 -DCMAKE_CUDA_ARCHITECTURES=61 \
        "-DCMAKE_CUDA_FLAGS=--cuda-path=/usr/local/cuda --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/12 -Wall -Wextra -Wconversion -Wshadow" -DMF_CUDA=ON -DMF_BUILD_BENCH=ON \
        -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DPython3_EXECUTABLE="$python" > /dev/null || return 1
  local log; log=$(cmake --build build/lint-cuda --clean-first -j "$jobs" 2>&1)
  echo "$log" | grep -E "warning:|error" && return 1
  local out; out=$("$python" -I -c 'import json; print("\n".join(sorted({c["file"] for c in json.load(open("build/lint-cuda/compile_commands.json")) if c["file"].endswith(".cu")})))' \
    | xargs -P "$jobs" -n 1 clang-tidy-18 -p build/lint-cuda --quiet 2> /dev/null | grep -E "warning:|error:" | grep -v "^build/" | sort -u)
  [ -z "$out" ] && { echo "cuda (clang, clang-tidy): clean"; return 0; }
  echo "$out"; return 1
}

cppcheck_check() {
  [ -f build/lint/compile_commands.json ] || { echo "run 'tools/lint.sh gcc' first"; return 1; }
  local out; out=$(cppcheck --project=build/lint/compile_commands.json -D__SIZEOF_INT128__=16 -D__AVX2__ -D_OPENMP --platform=unix64 --enable=warning,style,performance,portability --inline-suppr --suppressions-list=tools/cppcheck.suppress \
    --std=c++20 --suppress=missingIncludeSystem --suppress=checkersReport --suppress=unmatchedSuppression -j "$jobs" --quiet --template='{file}:{line}: [{severity}:{id}] {message}' 2>&1 \
    | grep -v "^build/" | sort -u)
  [ -z "$out" ] && { echo "cppcheck: clean"; return 0; }
  echo "$out"; return 1
}

case "${1:-all}" in
  gcc) gcc_check || status=1 ;;
  tidy) tidy_check || status=1 ;;
  cuda) cuda_check || status=1 ;;
  cppcheck) cppcheck_check || status=1 ;;
  all) gcc_check || status=1; tidy_check || status=1; cuda_check || status=1; cppcheck_check || status=1 ;;
  *) echo "usage: tools/lint.sh [gcc|tidy|cuda|cppcheck]"; status=2 ;;
esac
exit $status
