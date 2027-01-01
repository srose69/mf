// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// Every code against every code. For the BSMF weights of width MF_TEST_W (one
// program per width, built by tests/CMakeLists.txt) and every block size: one
// weight row for every pair (code, relative code kappa) holds that code in one
// element (the others are zero) and one activation row for every MF8 code
// (MF16-A: all 65536 codes, in chunks of 1024, with three relative codes) holds
// that code in the same element; the output at (row, column) is then the
// product of two elements. The expected value is the definition
// (kernels/reference/mul.hpp), Q[rho] T[kappa] K_w K_x mu 2^x of the scale
// byte; the CPU kernel of the format, reference::gemm and reference::gemv (one
// call per activation row) must all give exactly it, for every range q of the
// relative code (MF16-A: 1, 17, 32), with the element at a different position
// of the block in every case; the weights of profile U, and of profile Q with a
// random table of steps (the definition K = A[G] + J D[G]) for three ranges q.
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "kernels/reference/gemv.hpp"
#include "mf/gemm.hpp"
#include "support/harness.hpp"
#include "support/random.hpp"
#ifndef MF_TEST_W
#error "define MF_TEST_W (4, 6 or 8)"
#endif
using namespace mf;
namespace {
constexpr size_t kK = 32;  // one block of the activation scale
constexpr uint8_t kScaleBytes[4] = {
    0x00, 0x07, 0x40, 0x7F};  // mu 8 x 0; mu 15 x 0; mu 8 x 8; mu 15 x 15: the
                              // corners and the middle of the scale byte
constexpr uint8_t kRowCodes[4] = {128, 191, 255, 160};

void Fast(const BsmfView& A, const ActView& X, const Out& o) {
  constexpr int kW = MF_TEST_W;
  if (X.w == 16) {
    if (A.b == 8)
      Gemm<Bsmf<kW, 8>, Mf16a>(A, X, o);
    else if (A.b == 16)
      Gemm<Bsmf<kW, 16>, Mf16a>(A, X, o);
    else
      Gemm<Bsmf<kW, 32>, Mf16a>(A, X, o);
  } else {
    if (A.b == 8)
      Gemm<Bsmf<kW, 8>, Mf8a>(A, X, o);
    else if (A.b == 16)
      Gemm<Bsmf<kW, 16>, Mf8a>(A, X, o);
    else
      Gemm<Bsmf<kW, 32>, Mf8a>(A, X, o);
  }
}
constexpr uint32_t kKappa16[3] = {
    0, 7, 15};  // MF16-A: 65536 codes per weight row, so three relative codes
// variant: the scale byte kScaleBytes[variant] of the block; xw: the bits of
// the activation codes, 8 (MF8-A) or 16 (MF16-A); chunk: the activation codes
// chunk 1024 .. chunk 1024 + 1023 (xw = 16)
struct Case {
  int b, q, variant, pos, xw, chunk;
  bool profile_q;
};

void ProductCase(const Case& c, std::mt19937& g) {
  constexpr int kW = MF_TEST_W;
  // The weights of profile Q have a random table of steps, the largest that
  // equal steps give in the odd variants.
  const std::vector<uint8_t> steps =
      c.profile_q ? RandomSteps(g, kW, (c.variant & 1) != 0)
                  : std::vector<uint8_t>{};
  auto weight_k = [&](uint32_t code) {
    return c.profile_q ? reference::LatticeIntQ(kW, steps.data(), code)
                       : reference::LatticeInt(kW, code);
  };
  const bool wide = c.xw == 16;
  const size_t ncodes = size_t(1) << kW, nkappa = wide ? 3 : 16,
               M = ncodes * nkappa, N = wide ? 1024 : 256, p = size_t(c.pos),
               b = size_t(c.b);
  const size_t first = size_t(c.chunk) * N;  // the activation code of column 0
  const uint8_t sbyte = kScaleBytes[c.variant];
  // weights: row = kappa 2^w + code; all blocks of the row carry kappa, element
  // p the code, the rest zero; the row code from a table
  auto da = RandomTensor(g, M, kK, kW, c.b, false, Layout::kDword,
                         c.profile_q ? steps.data() : nullptr);
  da[6] = uint8_t(c.q);
  {
    const BsmfView v = ParseBsmf(da.data(), da.size());
    uint8_t* el = Writable(da, v.elem);
    uint8_t* rel = Writable(da, v.relcode);
    uint8_t* rc = Writable(da, v.rowcode);
    for (size_t r = 0; r < M; ++r) {
      const uint32_t cw = uint32_t(r % ncodes),
                     kappa = wide ? kKappa16[r / ncodes] : uint32_t(r / ncodes);
      rc[r] = kRowCodes[(cw / 2 + kappa) % 4];
      for (size_t k = 0; k < kK; ++k)
        v.geometry.WriteCode(el, r, k, k == p ? cw : 0);
      for (size_t j = 0; j < v.Nblk(); ++j)
        v.geometry.WriteRel(rel, r, j, uint8_t(kappa));
    }
  }
  // activations: row = code; element p the code, the rest zero; the scale byte
  // of the block
  auto dx = RandomAct(g, N, kK, int(g() % 7) - 3, false, c.xw);
  {
    const ActView v = ParseAct(dx.data(), dx.size());
    uint8_t* codes = Writable(dx, v.codes);
    uint8_t* sc = Writable(dx, v.scale);
    for (size_t j = 0; j < N; ++j) {
      uint8_t* row = codes + j * v.stride;
      std::fill(row, row + kK * size_t(v.w / 8), uint8_t(0));
      const size_t cx = first + j;
      row[p * size_t(v.w / 8)] = uint8_t(cx);
      if (wide) row[2 * p + 1] = uint8_t(cx >> 8);
      sc[j * v.sstride] = sbyte;
    }
  }
  const BsmfView A = ParseBsmf(da.data(), da.size());
  const ActView X = ParseAct(dx.data(), dx.size());
  std::vector<i128> want(M * N), kern(M * N), ref(M * N), vec(M * N), col(M);
  for (size_t r = 0; r < M; ++r) {
    const uint32_t cw = uint32_t(r % ncodes);
    const int32_t tk = A.T[wide ? kKappa16[r / ncodes] : uint32_t(r / ncodes)];
    for (size_t j = 0; j < N; ++j)
      want[r * N + j] = reference::MulExact(
          reference::MulK(weight_k(cw), tk, uint32_t(first + j), sbyte, c.xw),
          A.rowcode[r]);
  }
  {
    Out o;
    o.exact = kern.data();
    Fast(A, X, o);
  }
  {
    Out o;
    o.exact = ref.data();
    reference::Gemm(A, X, o);
  }
  for (size_t j = 0; j < N; ++j) {
    ActView x1 = X;
    x1.rows = 1;
    x1.codes = X.codes + j * X.stride;
    x1.scale = X.scale + j * X.sstride;
    Out o;
    o.exact = col.data();
    reference::Gemv(A, x1, o);
    for (size_t r = 0; r < M; ++r) vec[r * N + j] = col[r];
  }
  // the first mismatch of each is named: the weight code and the activation
  // code
  auto bad = [&](const std::vector<i128>& got) {
    for (size_t i = 0; i < got.size(); ++i)
      if (got[i] != want[i]) return int64_t(i);
    return int64_t(-1);
  };
  const std::pair<const char*, int64_t> r[3] = {
      {"gemm", bad(ref)}, {"gemv", bad(vec)}, {"kernel", bad(kern)}};
  for (const auto& x : r)
    MF_EXPECT(x.second < 0,
              "%s w=%d xw=%d b=%zu q=%d profile_q=%d variant=%d pos=%zu: "
              "weight code %lld kappa row %lld x activation code %lld",
              x.first, kW, c.xw, b, c.q, int(c.profile_q), c.variant, p,
              static_cast<long long>(x.second / int64_t(N)) %
                  static_cast<long long>(ncodes),
              static_cast<long long>(x.second / int64_t(N)) /
                  static_cast<long long>(ncodes),
              static_cast<long long>(first + size_t(x.second % int64_t(N))));
}
}  // namespace

int main() {
  // the lattice of MF16-U at its corners, written out here (formats/mf16.hpp: K
  // = m + max(0, m - 17408), top node 32767 = 48126 = kMf16Kmax)
  CHECK(reference::LatticeInt(16, 0) == 0 &&
            reference::LatticeInt(16, 17408) == 17408 &&
            reference::LatticeInt(16, 17409) == 17410 &&
            reference::LatticeInt(16, 0x7FFF) == 48126 &&
            reference::LatticeInt(16, 0x8000 | 0x7FFF) == -48126 &&
            reference::LatticeInt(16, 0x8000) == 0,
        "lattice of MF16-U");
  std::vector<Case> cases;
  // Profile U with every range q of the relative code, profile Q with three of
  // them (the range does not depend on the lattice).
  for (int chunk = 0; chunk < 64; ++chunk)
    for (const int q : {1, 17, 32})
      for (const int b : {8, 16, 32})
        for (int v = 0; v < 4; ++v) {
          cases.push_back({b, q, v, (q * 7 + b + v * 3 + chunk) % int(kK), 16,
                           chunk, false});  // MF16-A: the long cases first
          if (q == 17) {
            cases.push_back({b, q, v, (q * 7 + b + v * 3 + chunk) % int(kK), 16,
                             chunk, true});
          }
        }
  for (int q = kQMin; q <= kQMax; ++q)
    for (const int b : {8, 16, 32})
      for (int v = 0; v < 4; ++v) {
        cases.push_back({b, q, v, (q * 7 + b + v * 3) % int(kK), 8, 0, false});
        if (q == 1 || q == 17 || q == kQMax) {
          cases.push_back({b, q, v, (q * 7 + b + v * 3) % int(kK), 8, 0, true});
        }
      }
  mf_test::Run(cases, 400 + MF_TEST_W, ProductCase);
  return mf_test::Report(
      ("every code times every code, BSMF" + std::to_string(MF_TEST_W))
          .c_str());
}
