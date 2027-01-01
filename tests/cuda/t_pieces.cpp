// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// Host-side launch partitioning at the limit of CUDA grid.y; no device needed.
#include <vector>

#include "kernels/cuda/entry.cuh"
#include "support/harness.hpp"

int main() {
  using namespace mf::cuda::kernels;
  // The tile of the BSMF GEMM has 32 weight rows (two weight planes) or 64.
  constexpr unsigned kGridRows = 32767 * 64;
  for (const unsigned rows : {kGridRows - 1, kGridRows, kGridRows + 1}) {
    std::vector<uint8_t> weights(rows), scales(rows / 32 + 16);
    std::vector<uint16_t> codes(rows);
    int8_t planes[32] = {};
    uint8_t act_scales[16] = {};
    for (const bool a : {false, true}) {
      Args args{};
      args.elements = weights.data();
      args.element_stride = 1;
      args.rows = rows;
      args.cols = 32;
      args.plane0 = args.plane1 = planes;
      args.act_scales = act_scales;
      args.act_scale_stride = 16;
      args.codes = codes.data();
      args.out_stride = 1;
      args.out_scales = a ? scales.data() : nullptr;
      args.code_stride = args.codes_left = rows;
      args.scale_stride_out = args.scales_left = unsigned(scales.size());
      size_t covered = 0, pieces = 0;
      ForEachPiece(args, 1, kIndexLimit, [&](const Args& p, unsigned tokens) {
        MF_EXPECT(p.rows > 0 && (p.rows + 31) / 32 <= 65535,
                  "rows=%u: piece exceeds grid.y", rows);
        MF_EXPECT(tokens == 1 && p.elements == weights.data() + covered &&
                      p.codes == codes.data() + covered,
                  "rows=%u: wrong piece offset", rows);
        if (a)
          MF_EXPECT(p.out_scales == scales.data() + covered / 32,
                    "rows=%u: wrong scale offset", rows);
        covered += p.rows;
        ++pieces;
      });
      MF_EXPECT(covered == rows && pieces == (rows > kGridRows ? 2u : 1u),
                "rows=%u: missing or extra piece", rows);
    }
  }
  return mf_test::Report("CUDA launch pieces");
}
