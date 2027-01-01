// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
#include <iterator>
#include <vector>

#include "mf/core/mf.hpp"
#include "mf/encode.hpp"
#include "mf/gemm.hpp"

static_assert(std::size(mf::kBuiltWeights) == MF_EXPECT_WEIGHT_COUNT + 1);
#if MF_EXPECT_WEIGHT_COUNT == 1
#ifndef MF_WEIGHTS
#error "a single BSMF pair must propagate its C++ type macro"
#endif
static_assert(mf::Built(mf::WeightsT::kWidth, mf::WeightsT::kBlock));
#else
#ifdef MF_WEIGHTS
#error "zero or multiple BSMF pairs must not select one consumer type"
#endif
#endif
#if MF_BUILT_MF8A + MF_BUILT_MF16A == 1
#ifndef MF_ACTS
#error "a single activation format must propagate its C++ type macro"
#endif
static_assert(mf::BuiltActs(mf::ActsT::kWidth));
#else
#ifdef MF_ACTS
#error "multiple activation formats must not select one consumer type"
#endif
#endif
static_assert(mf::core::kQU[7].kmax == 48126);

int main() {
  const std::vector<float> values(32, 1.0f);
  for (int act : {8, 16}) {
    const auto bytes = act == 8 ? mf::EncodeMf8a(values.data(), 1, 32)
                                : mf::EncodeMf16a(values.data(), 1, 32);
    const auto x = mf::ParseAct(bytes.data(), bytes.size());
    for (int width : {4, 6, 8, 16}) {
      for (auto profile : {mf::Profile::kU, mf::Profile::kQ}) {
        const mf::MfwGeometry g(width, 1, 32, profile, mf::Layout::kDword);
        int32_t steps[32] = {};
        mf::MfwStepsU(width, steps);
        auto wb = mf::BlankMfw(g, 0, steps);
        for (size_t k = 0; k < 32; ++k)
          g.WriteCode(wb.data() + g.elem_offset, 0, k, 1);
        const auto w = mf::ParseMfw(wb.data(), wb.size());
        try {
          const auto y = mf::GemmMf16a(w, x, 0);
          if (!mf::AllowedActs(act)) return 1;
          mf::Mf16aResult ref(1, 1, 0);
          auto out = ref.MakeOut();
          out.mt = 1;
          out.E = mf::MfwScales(w.exponent, x.Exponent(), 0);
          mf::GemmMfwReference(w, x, out);
          if (y.codes != ref.codes || y.scales != ref.scales ||
              y.Value(0, 0) == 0)
            return 2;
        } catch (const mf::NotBuiltError&) {
          if (mf::AllowedActs(act)) return 3;
        }
      }
    }
    for (int width : {4, 6, 8}) {
      for (int block : {8, 16, 32}) {
        mf::BsmfOptions options;
        options.layout = mf::Layout::kDword;
        const auto wb = mf::EncodeBsmf(values.data(), 1, 32, width, block, options);
        const auto w = mf::ParseBsmf(wb.data(), wb.size());
        const bool allowed = mf::Allowed(width, block) && mf::AllowedActs(act);
        try {
          const auto y = mf::GemmMf16a(w, x, 0);
          if (!allowed || y.Value(0, 0) == 0) return 4;
        } catch (const mf::NotBuiltError&) {
          if (allowed) return 5;
        }
      }
    }
  }
}