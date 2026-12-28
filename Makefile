# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
# MF tests and benchmarks. CPU targets need g++ or clang++ (C++17); CUDA targets need nvcc and g++-12. NVFLAGS selects the architecture (sm_61 and newer; CUDA 13
# no longer builds for sm_61).
CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -march=native -fopenmp -Wall -Wextra
NVCC     ?= /usr/local/cuda/bin/nvcc
NVFLAGS  ?= -ccbin g++-12 -arch=sm_61 -O3 -std=c++17 -Xcompiler -fopenmp

TESTS = t_core t_quant t_unpack t_layout t_gemv t_gemm t_determinism
HDRS  = mf.hpp quant.hpp gemv.hpp gemm.hpp

all: $(addprefix tests/,$(TESTS)) tests/bench_cpu

tests/%: tests/%.cpp $(HDRS) tests/common.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

test: $(addprefix tests/,$(TESTS))
	@for t in $(TESTS); do echo "== $$t"; ./tests/$$t || exit 1; done

bench: tests/bench_cpu
	./tests/bench_cpu

# BSMF (block-scaled MF tensors): CPU kernels in bsmf/cpu, CUDA kernels in bsmf/cuda.
BSMF_HPP = bsmf/cpu/bsmf.hpp bsmf/mf16.hpp
tests/t_bsmf_fast: tests/t_bsmf_fast.cpp tests/bsmf_common.hpp $(BSMF_HPP)
	$(CXX) $(CXXFLAGS) $< -o $@
tests/bench_bsmf: tests/bench_bsmf.cpp $(BSMF_HPP)
	$(CXX) $(CXXFLAGS) $< -o $@
tests/t_mf16_consistency: tests/t_mf16_consistency.cpp mf.hpp bsmf/mf16.hpp
	$(CXX) $(CXXFLAGS) $< -o $@
test-bsmf: tests/t_bsmf_fast tests/t_mf16_consistency
	./tests/t_mf16_consistency && ./tests/t_bsmf_fast && python3 tests/t_bsmf.py

# The CPU tests of both libraries under AddressSanitizer and UBSan (binaries in SAN_DIR, slower than `make test`).
SAN_DIR   ?= /tmp/mf-san
SAN_FLAGS ?= -O1 -g -std=c++17 -march=native -fopenmp -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer
test-san: $(HDRS) $(BSMF_HPP) tests/common.hpp tests/bsmf_common.hpp
	@mkdir -p $(SAN_DIR)
	@for t in $(TESTS) t_bsmf_fast t_mf16_consistency; do echo "== $$t (asan, ubsan)"; $(CXX) $(SAN_FLAGS) tests/$$t.cpp -o $(SAN_DIR)/$$t && $(SAN_DIR)/$$t || exit 1; done

# CUDA (select the device with CUDA_VISIBLE_DEVICES). The BSMF kernels are built one instance per object (width_block_N, N = 0: GEMM) so that make -j builds them in parallel.
BSMF_WB  = 4_8 4_16 4_32 6_8 6_16 6_32
BSMF_N   = 0 1 2 3 4 5 6 7 8
BSMF_DIR ?= bsmf/build
BSMF_DEFS ?=
BSMF_OBJ = $(foreach wb,$(BSMF_WB),$(foreach n,$(BSMF_N),$(BSMF_DIR)/bsmf_$(wb)_$(n).o))
BSMF_CUH = bsmf/cuda/bsmf.cuh bsmf/cuda/bsmf_kernels.cuh $(BSMF_HPP)
$(BSMF_DIR)/bsmf_%.o: bsmf/cuda/bsmf_inst.cu $(BSMF_CUH)
	@mkdir -p $(BSMF_DIR)
	$(NVCC) $(NVFLAGS) $(BSMF_DEFS) -DIW=$(word 1,$(subst _, ,$*)) -DIB=$(word 2,$(subst _, ,$*)) -DIN=$(word 3,$(subst _, ,$*)) -c $< -o $@
tests/t_bsmf_cuda: tests/t_bsmf_cuda.cu tests/bsmf_common.hpp bsmf/cuda/bsmf.cuh $(BSMF_OBJ)
	$(NVCC) $(NVFLAGS) $< $(BSMF_OBJ) -o $@

# Mutation experiments for the BSMF tests (every run must fail). The mutation is compiled into the device objects only; the test binary, and with it the host
# reference, stays unmutated (building both with the switch makes the test compare the mutation with itself). Select the device with CUDA_VISIBLE_DEVICES.
#   make mutate-bsmf MUT=A_GT    strict comparison at the boundary of the MF16-A scale rule      (bsmf/mf16.hpp, mf16a_need)
#   make mutate-bsmf MUT=A_MU    scale mantissa of MF16-A rounded down instead of up              (bsmf/mf16.hpp, mf16a_need)
#   make mutate-bsmf MUT=D16     MF4 plane sums merged before the 16-bit product                  (bsmf/cuda/bsmf_kernels.cuh, block_acc)
# The CPU kernels share mf16.hpp with their reference, so A_GT and A_MU are caught on the CPU by tests/t_bsmf.py only:
#   BSMF_CXXFLAGS=-DBSMF_MUTATE_A_GT python3 tests/t_bsmf.py
MUT_DIR = bsmf/build_$(MUT)
$(MUT_DIR)/t_bsmf_cuda: tests/t_bsmf_cuda.cu tests/bsmf_common.hpp bsmf/cuda/bsmf.cuh $(BSMF_OBJ)
	$(NVCC) $(NVFLAGS) $< $(BSMF_OBJ) -o $@
mutate-bsmf:
	@test -n "$(MUT)" || { echo "usage: make mutate-bsmf MUT=A_GT|A_MU|D16"; exit 1; }
	$(MAKE) BSMF_DIR=$(MUT_DIR) BSMF_DEFS=-DBSMF_MUTATE_$(MUT) $(MUT_DIR)/t_bsmf_cuda
	-./$(MUT_DIR)/t_bsmf_cuda | tail -n 8
tests/bench_bsmf_cuda: tests/bench_bsmf_cuda.cu tests/bsmf_common.hpp bsmf/cuda/bsmf.cuh $(BSMF_OBJ)
	$(NVCC) $(NVFLAGS) $< $(BSMF_OBJ) -o $@

tests/t_cuda: tests/t_cuda.cu gemv.cuh gemm.cuh $(HDRS)
	$(NVCC) $(NVFLAGS) $< -o $@
tests/bench_cuda: tests/bench_cuda.cu gemv.cuh gemm.cuh $(HDRS)
	$(NVCC) $(NVFLAGS) $< -o $@

# the independent Python decoder over every code of every MF format
crosscheck: tests/dump_codes
	./tests/dump_codes > tests/codes.txt && python3 paper/scripts/crosscheck.py tests/codes.txt

clean:
	rm -f tests/t_mf16_consistency tests/codes.txt $(addprefix tests/,$(TESTS)) tests/bench_cpu tests/bench_multi tests/bench_quant tests/dump_codes tests/t_cuda tests/bench_cuda tests/bench_bsmf tests/bench_bsmf_cuda tests/t_bsmf_cuda tests/t_bsmf_fast
	rm -f $(BSMF_OBJ)
	rm -rf bsmf/build_A_GT bsmf/build_A_MU bsmf/build_D16
.PHONY: all test bench clean test-bsmf crosscheck mutate-bsmf test-san
