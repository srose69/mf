// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The format of the MF weights (mf/formats/mfw.hpp): the geometry against the
// accessors in both layouts, relayout, the checks of the parser, and the
// lattices of the profiles against the lattices of the core library.
#include <cstdio>
#include <random>
#include <vector>

#include "mf/core/mf.hpp"
#include "mf/formats/mfw.hpp"
#include "support/harness.hpp"
#include "support/random.hpp"

namespace {

using mf::Layout;
using mf::Profile;

constexpr Layout kLayouts[] = {Layout::kLane, Layout::kDword};
constexpr int kWidths[] = {4, 6, 8, 16};

// Returns a tensor of the width `w` in the layout `layout`, profile U, of
// random codes; `codes` receives them.
std::vector<uint8_t> RandomMfw(std::mt19937& g, int w, Layout layout,
                               size_t rows, size_t cols,
                               std::vector<uint32_t>& codes) {
  const mf::MfwGeometry geometry(w, rows, cols, Profile::kU, layout);
  int32_t steps[32];
  mf::MfwStepsU(w, steps);
  std::vector<uint8_t> d = mf::BlankMfw(geometry, -9, steps);
  codes.resize(rows * cols);
  for (size_t r = 0; r < rows; ++r) {
    for (size_t k = 0; k < cols; ++k) {
      codes[r * cols + k] = mf_test::Draw(g) & ((1u << w) - 1);
      geometry.WriteCode(d.data() + geometry.elem_offset, r, k,
                         codes[r * cols + k]);
    }
  }
  return d;
}

// Checks that every code written into a tensor reads back, in both layouts, for
// shapes with padded rows and chunks, and that the padding stays zero.
void CheckAccessors(std::mt19937& g, int w, size_t rows, size_t cols) {
  for (const Layout layout : kLayouts) {
    std::vector<uint32_t> codes;
    const std::vector<uint8_t> d = RandomMfw(g, w, layout, rows, cols, codes);
    const mf::MfwView v = mf::ParseMfw(d.data(), d.size());
    bool same = v.exponent == -9 && v.layout == layout;
    for (size_t r = 0; r < rows; ++r) {
      for (size_t k = 0; k < cols; ++k)
        same &= v.Code(r, k) == codes[r * cols + k];
    }
    MF_EXPECT(same, "w=%d %zux%zu layout %d: a code does not read back", w,
              rows, cols, int(layout));
    bool zero = true;
    for (size_t r = 0; r < v.geometry.groups * mf::kGroupRows; ++r) {
      for (size_t k = r < rows ? cols : 0;
           k < v.geometry.chunks * mf::kChunkElements; ++k) {
        zero &= v.Code(r, k) == 0;
      }
    }
    MF_EXPECT(zero, "w=%d %zux%zu layout %d: the padding is not zero", w, rows,
              cols, int(layout));
  }
}

// Checks that relayout is a permutation of the dwords: both ways and twice.
void CheckRelayout(std::mt19937& g, int w, size_t rows, size_t cols) {
  std::vector<uint32_t> codes;
  const std::vector<uint8_t> lane =
      RandomMfw(g, w, Layout::kLane, rows, cols, codes);
  const std::vector<uint8_t> dword =
      mf::RelayoutMfw(lane.data(), lane.size(), Layout::kDword);
  MF_EXPECT(mf::RelayoutMfw(dword.data(), dword.size(), Layout::kLane) == lane,
            "w=%d %zux%zu: relayout twice differs", w, rows, cols);
  const mf::MfwView c = mf::ParseMfw(dword.data(), dword.size());
  bool same = c.layout == Layout::kDword;
  for (size_t r = 0; r < rows; ++r) {
    for (size_t k = 0; k < cols; ++k)
      same &= c.Code(r, k) == codes[r * cols + k];
  }
  MF_EXPECT(same, "w=%d %zux%zu: the codes differ between the layouts", w, rows,
            cols);
}

// Returns whether the parser refuses `d` after `edit` changed it.
template <class Edit>
bool Refuses(std::vector<uint8_t> d, Edit edit) {
  edit(d);
  try {
    mf::ParseMfw(d.data(), d.size());
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

void CheckParser(std::mt19937& g) {
  std::vector<uint32_t> codes;
  const std::vector<uint8_t> d = RandomMfw(g, 8, Layout::kLane, 40, 64, codes);
  MF_EXPECT(Refuses(d, [](auto& v) { v[5] = 2; }), "a layout byte of 2");
  MF_EXPECT(Refuses(d, [](auto& v) { v[6] = 2; }), "a profile byte of 2");
  MF_EXPECT(Refuses(d, [](auto& v) { v[7] = 1; }), "a reserved byte 7");
  MF_EXPECT(Refuses(d, [](auto& v) { v[20] = 1; }), "a reserved byte 20");
  MF_EXPECT(Refuses(d, [](auto& v) { v[4] = 5; }), "a width of 5");
  MF_EXPECT(Refuses(d, [](auto& v) { v[17] = 0x7F; }), "an exponent above 160");
  MF_EXPECT(Refuses(d, [](auto& v) { v.pop_back(); }), "a truncated tensor");
  MF_EXPECT(Refuses(d, [](auto& v) { v[0] = 'X'; }), "a wrong magic");
  const int32_t zero_step[4] = {1, 0, 1, 1};
  const int32_t huge_steps[8] = {255, 255, 255, 255, 255, 255, 255, 255};
  const mf::MfwGeometry q(4, 40, 64, Profile::kQ, Layout::kLane);
  const mf::MfwGeometry q6(6, 40, 64, Profile::kQ, Layout::kLane);
  MF_EXPECT(Refuses(mf::BlankMfw(q, 0, zero_step), [](auto&) {}),
            "a step of 0");
  MF_EXPECT(Refuses(mf::BlankMfw(q6, 0, huge_steps), [](auto&) {}),
            "a lattice integer above the limit");
  const int32_t steps[4] = {1, 2, 3, 4};
  MF_EXPECT(!Refuses(mf::BlankMfw(q, 0, steps), [](auto&) {}),
            "a valid tensor of profile Q is refused");
}

// Checks the lattices of the profiles against the core library: the lattice
// integer of every code, for the eight formats.
void CheckLattice() {
  for (int f = 0; f < int(mf::core::Format::kCount); ++f) {
    const mf::core::QU& q = mf::core::Qu(static_cast<mf::core::Format>(f));
    int32_t steps[32]{};
    for (int g = 0; g < q.nG; ++g) steps[g] = q.D[g];
    const mf::MfwLattice lattice = mf::MakeMfwLattice(q.w, steps);
    bool same = true;
    for (uint32_t code = 0; code < (uint32_t{1} << q.w); ++code) {
      same &= lattice.SignedK(code) == mf::core::QuDec(q, code);
    }
    MF_EXPECT(same, "format %d: the lattice differs from the core library", f);
  }
  for (const int w : kWidths) {
    int32_t steps[32];
    mf::MfwStepsU(w, steps);
    const mf::MfwLattice u = mf::MakeMfwLattice(w, steps);
    bool same = true;
    for (uint32_t m = 0; m < (uint32_t{1} << (w - 1)); ++m) {
      same &= u.K(m) == mf::MfwElementK(w, m);
    }
    MF_EXPECT(same, "w=%d: profile U differs from MfwElementK", w);
  }
}

}  // namespace

int main() {
  bool rejected = false;
  try {
    mf::BlankMfw({}, 0, nullptr);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  MF_EXPECT(rejected, "blank MFW requires room for its header");

  std::mt19937 g(2026);
  for (const int w : kWidths) {
    for (const size_t rows :
         {size_t(1), size_t(7), size_t(32), size_t(33), size_t(70)}) {
      for (const size_t cols : {size_t(32), size_t(40), size_t(96)}) {
        CheckAccessors(g, w, rows, cols);
        CheckRelayout(g, w, rows, cols);
      }
    }
  }
  CheckParser(g);
  CheckLattice();
  return mf_test::Report("MFW format");
}
