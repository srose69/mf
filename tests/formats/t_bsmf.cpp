// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The BSMF format (mf/formats/bsmf.hpp): the geometry against the accessors in
// both layouts, relayout, the checks of the parser, the lattice of profile Q
// and the encoder in both layouts.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "mf/encode.hpp"
#include "mf/formats/bsmf.hpp"
#include "support/harness.hpp"
#include "support/random.hpp"

namespace {

using mf::Layout;
using mf::Profile;

constexpr Layout kLayouts[] = {Layout::kLane, Layout::kDword};

// Checks that every code and relative code written into a tensor reads back,
// in both layouts, for shapes with padded rows and chunks.
void CheckAccessors(std::mt19937& g, int w, int b, size_t rows, size_t cols) {
  for (const Layout layout : kLayouts) {
    const mf::BsmfGeometry geometry(w, b, rows, cols, Profile::kU, layout);
    std::vector<uint8_t> d = mf::BlankBsmf(geometry, 12, 1.0f, nullptr);
    std::vector<uint32_t> codes(rows * cols);
    std::vector<uint8_t> rel(rows * cols / size_t(b));
    uint8_t* rel_region = d.data() + geometry.relcode_offset;
    uint8_t* elem_region = d.data() + geometry.elem_offset;
    for (size_t r = 0; r < rows; ++r) {
      for (size_t k = 0; k < cols; ++k) {
        codes[r * cols + k] = mf_test::Draw(g) & ((1u << w) - 1);
        geometry.WriteCode(elem_region, r, k, codes[r * cols + k]);
      }
      for (size_t j = 0; j < cols / size_t(b); ++j) {
        rel[r * (cols / size_t(b)) + j] = uint8_t(mf_test::Draw(g) & 15);
        geometry.WriteRel(rel_region, r, j, rel[r * (cols / size_t(b)) + j]);
      }
    }
    bool same = true;
    for (size_t r = 0; r < rows; ++r) {
      for (size_t k = 0; k < cols; ++k) {
        same &= geometry.ReadCode(elem_region, r, k) == codes[r * cols + k];
      }
      for (size_t j = 0; j < cols / size_t(b); ++j) {
        same &= geometry.ReadRel(rel_region, r, j) ==
                rel[r * (cols / size_t(b)) + j];
      }
    }
    MF_EXPECT(same,
              "w=%d b=%d %zux%zu layout %d: a code or a relative code "
              "does not read back",
              w, b, rows, cols, int(layout));
    // the padding of the rows and the chunks stays zero
    const mf::BsmfView v = mf::ParseBsmf(d.data(), d.size());
    bool zero = true;
    for (size_t r = rows; r < geometry.groups * mf::kGroupRows; ++r) {
      for (size_t k = 0; k < geometry.chunks * mf::kChunkElements; ++k) {
        zero &= geometry.ReadCode(elem_region, r, k) == 0;
      }
    }
    MF_EXPECT(zero, "w=%d b=%d %zux%zu: the padding rows are not zero", w, b,
              rows, cols);
    MF_EXPECT(v.rows == rows && v.cols == cols && v.w == w && v.b == b,
              "the parsed header differs");
  }
}

// Checks relayout: the same codes in the other layout, and back.
void CheckRelayout(std::mt19937& g, int w, int b, size_t rows, size_t cols) {
  const std::vector<uint8_t> lane =
      RandomTensor(g, rows, cols, w, b, false, Layout::kLane);
  const std::vector<uint8_t> dword =
      mf::Relayout(lane.data(), lane.size(), Layout::kDword);
  const std::vector<uint8_t> back =
      mf::Relayout(dword.data(), dword.size(), Layout::kLane);
  MF_EXPECT(back == lane, "w=%d b=%d %zux%zu: relayout twice differs", w, b,
            rows, cols);
  const mf::BsmfView a = mf::ParseBsmf(lane.data(), lane.size());
  const mf::BsmfView c = mf::ParseBsmf(dword.data(), dword.size());
  bool same = c.layout == Layout::kDword;
  for (size_t r = 0; r < rows; ++r) {
    for (size_t k = 0; k < cols; ++k) same &= a.Code(r, k) == c.Code(r, k);
    for (size_t j = 0; j < a.Nblk(); ++j) same &= a.Rel(r, j) == c.Rel(r, j);
  }
  MF_EXPECT(same, "w=%d b=%d %zux%zu: the codes differ between the layouts", w,
            b, rows, cols);
}

// Returns whether the parser refuses `d` after `edit` changed it.
template <class Edit>
bool Refuses(std::vector<uint8_t> d, Edit edit) {
  edit(d);
  try {
    mf::ParseBsmf(d.data(), d.size());
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

void CheckParser(std::mt19937& g) {
  const std::vector<uint8_t> d = RandomTensor(g, 40, 64, 4, 16);
  MF_EXPECT(Refuses(d, [](auto& v) { v[20] = 2; }), "a layout byte of 2");
  MF_EXPECT(Refuses(d, [](auto& v) { v[21] = 2; }), "a profile byte of 2");
  MF_EXPECT(Refuses(d, [](auto& v) { v[22] = 1; }), "a reserved byte");
  MF_EXPECT(Refuses(d, [](auto& v) { v[7] = 1; }), "a reserved byte 7");
  MF_EXPECT(Refuses(d, [](auto& v) { v[5] = 24; }), "a block of 24");
  MF_EXPECT(Refuses(d, [](auto& v) { v[4] = 5; }), "a width of 5");
  MF_EXPECT(Refuses(d, [](auto& v) { v[6] = 0; }), "q of 0");
  MF_EXPECT(Refuses(d, [](auto& v) { v.pop_back(); }), "a truncated tensor");
  MF_EXPECT(Refuses(d, [](auto& v) { v[0] = 'X'; }), "a wrong magic");
  const uint8_t zero_step[4] = {1, 0, 1, 1};
  const uint8_t huge_steps[8] = {255, 255, 255, 255, 255, 255, 255, 255};
  const mf::BsmfGeometry q(4, 16, 40, 64, Profile::kQ, Layout::kLane);
  const mf::BsmfGeometry q6(6, 16, 40, 64, Profile::kQ, Layout::kLane);
  MF_EXPECT(Refuses(mf::BlankBsmf(q, 12, 1.0f, zero_step), [](auto&) {}),
            "a step of 0");
  MF_EXPECT(Refuses(mf::BlankBsmf(q6, 12, 1.0f, huge_steps), [](auto&) {}),
            "a lattice integer above the limit");
  const uint8_t steps[4] = {1, 2, 3, 4};
  MF_EXPECT(!Refuses(mf::BlankBsmf(q, 12, 1.0f, steps), [](auto&) {}),
            "a valid tensor of profile Q is refused");
}

// Checks the lattices of the profiles.
void CheckLattice() {
  for (const int w : {4, 6, 8}) {
    const mf::ElementLattice u = mf::MakeLatticeU(w);
    bool same = true;
    for (uint32_t m = 0; m < u.Count(); ++m) {
      same &= u.k[m] == mf::ElementK(w, m);
    }
    MF_EXPECT(same, "w=%d: profile U differs from element_k", w);
  }
  const uint8_t steps[4] = {1, 2, 3, 4};
  const mf::ElementLattice q = mf::MakeLattice(4, steps);
  const int32_t want[8] = {0, 1, 2, 4, 6, 9, 12, 16};
  bool same = true;
  for (int m = 0; m < 8; ++m) same &= q.k[m] == want[m];
  MF_EXPECT(same, "the lattice of the steps 1 2 3 4");
  MF_EXPECT(q.SignedK(0x8 | 5) == -9 && q.SignedK(5) == 9, "signed_k");
}

// Checks that the encoder gives the same values in both layouts, and that
// the steps of profile Q go to the header and to the values.
void CheckEncoder(std::mt19937& g, int w, int b, size_t rows, size_t cols) {
  std::normal_distribution<double> normal;
  std::vector<double> values(rows * cols);
  std::ranges::generate(values, [&] { return normal(g); });
  const uint8_t steps[16] = {1, 2, 2, 3, 1, 1, 2, 4, 1, 2, 3, 1, 2, 1, 1, 2};
  for (const bool use_steps : {false, true}) {
    std::vector<uint8_t> by_layout[2];
    for (int i = 0; i < 2; ++i) {
      mf::BsmfOptions options;
      options.layout = kLayouts[i];
      options.steps = use_steps ? steps : nullptr;
      by_layout[i] = mf::EncodeBsmf(values.data(), rows, cols, w, b, options);
    }
    const mf::BsmfView lane =
        mf::ParseBsmf(by_layout[0].data(), by_layout[0].size());
    const mf::BsmfView dword =
        mf::ParseBsmf(by_layout[1].data(), by_layout[1].size());
    std::vector<float> a(rows * cols), c(rows * cols);
    mf::DecodeBsmf(lane, a.data());
    mf::DecodeBsmf(dword, c.data());
    MF_EXPECT(a == c && lane.profile == (use_steps ? Profile::kQ : Profile::kU),
              "w=%d b=%d %zux%zu steps %d: the layouts decode differently", w,
              b, rows, cols, int(use_steps));
    MF_EXPECT(mf::Relayout(by_layout[0].data(), by_layout[0].size(),
                           Layout::kDword) == by_layout[1],
              "w=%d b=%d: relayout of the encoded bytes", w, b);
  }
}

}  // namespace

int main() {
  bool rejected = false;
  try {
    mf::BlankBsmf({}, 12, 1.0f, nullptr);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  MF_EXPECT(rejected, "blank BSMF requires room for its header");

  std::mt19937 g(2026);
  for (const int w : {4, 6, 8}) {
    for (const int b : {8, 16, 32}) {
      for (const size_t rows :
           {size_t(1), size_t(7), size_t(32), size_t(33), size_t(70)}) {
        for (const size_t cols : {size_t(32), size_t(96), size_t(64 + 32)}) {
          CheckAccessors(g, w, b, rows, cols);
          CheckRelayout(g, w, b, rows, cols);
          CheckEncoder(g, w, b, rows, cols);
        }
        CheckAccessors(g, w, 8, rows, 40);  // A last chunk of 8 elements.
      }
    }
  }
  CheckParser(g);
  CheckLattice();
  return mf_test::Report("BSMF format");
}
