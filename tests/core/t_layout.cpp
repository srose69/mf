// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// Layout guarantees of every tensor the library emits: 64-byte base, 16-byte
// rows, zero padding, dense stream.
#include <print>

#include "common.hpp"
namespace {
void CheckLayout(const Tensor& t, const char* what) {
  CHECK(reinterpret_cast<uintptr_t>(t.Data()) % 64 == 0,
        "%s: base not 64-byte aligned", what);
  CHECK(t.RowBytes() % 16 == 0, "%s: row stride %zu", what, t.RowBytes());
  CHECK(t.Pcols() % 32 == 0 && t.Pcols() >= t.Cols(), "%s: pcols %zu cols %zu",
        what, t.Pcols(), t.Cols());
  if (t.Block()) {
    CHECK(reinterpret_cast<uintptr_t>(t.BlockScales()) % 64 == 0,
          "%s: scales base", what);
    CHECK(t.BsStride() % 8 == 0 && t.BsStride() >= t.BlocksPerRow(),
          "%s: scale stride", what);
    CHECK(t.Pcols() % size_t(t.Block()) == 0, "%s: pcols vs block", what);
    for (size_t r = 0; r < t.Rows(); ++r)
      for (size_t b = t.BlocksPerRow(); b < t.BsStride(); ++b)
        CHECK(t.BlockScalesRow(r)[b] == 0, "%s: scale padding not zero", what);
  }
  // every bit outside the first `cols` elements of a row (and the 64-byte tail)
  // is zero
  const int w = t.Width();
  for (size_t r = 0; r < t.Rows(); ++r) {
    const uint8_t* p = t.Row(r);
    for (size_t k = t.Cols(); k < t.Pcols(); ++k) {
      const size_t bit = k * size_t(w), j = bit >> 3;
      const uint32_t v = (uint32_t(p[j]) | uint32_t(p[j + 1]) << 8 |
                          uint32_t(p[j + 2]) << 16) >>
                         (bit & 7);
      CHECK((v & ((1u << w) - 1)) == 0,
            "%s: padding element %zu of row %zu not zero", what, k, r);
    }
    for (size_t j = (t.Pcols() * size_t(w) + 7) / 8; j < t.RowBytes(); ++j)
      CHECK(p[j] == 0, "%s: row tail byte", what);
  }
}
}  // namespace
int main() {
  std::mt19937 g(9);
  std::normal_distribution<float> nd(0, 1);
  const Format qf[] = {Format::kMF4Q,  Format::kMF4U, Format::kMF6Q,
                       Format::kMF6U,  Format::kMF8Q, Format::kMF8U,
                       Format::kMF16Q, Format::kMF16U};
  size_t n = 0;
  for (int rep = 0; rep < 200; ++rep) {
    const Format f = qf[g() % 8], f2 = qf[g() % 8];
    const size_t rows = 1 + g() % 9, cols = 1 + g() % 300;
    std::vector<float> x(std::max<size_t>(rows, 3) * cols);
    std::generate(x.begin(), x.end(), [&] {
      return nd(g);
    });  // at least three rows: the gemm operand below
    CheckLayout(Quantize(x.data(), rows, cols, f, kAutoScale), "quantize");
    for (const int block : {32, 64, 128})
      CheckLayout(QuantizeBlocked(x.data(), rows, cols, f, block),
                  "quantize_blocked");
    const Tensor a = Quantize(x.data(), rows, cols, f, kAutoScale);
    CheckLayout(Requantize(a, f2, 0), "requantize");
    // dense stream round trip
    const Tensor back =
        Tensor::FromDenseBytes(rows, cols, f, a.DenseBytes(), a.Scale());
    CHECK(back.DenseBytes() == a.DenseBytes(), "dense round trip");
    for (size_t i = 0; i < a.Size(); ++i)
      CHECK(a.Get(i) == back.Get(i), "dense element");
    const Tensor bb = Quantize(x.data(), 3, cols, f2, kAutoScale);
    Options o;
    o.scale = PickOutScale(a, bb, f, 2);
    CheckLayout(Gemm(a, bb, o), "gemm");
    ++n;
  }
  // known vector: MF6 [1,2,3,4] -> 81 30 10; MF16 [0x3000, 0xB000] -> 00 30 00
  // B0
  Tensor t6(1, 4, Format::kMF6Q);
  for (uint32_t i = 0; i < 4; ++i) t6.Set(0, i, i + 1);
  CHECK(t6.DenseBytes() == std::vector<uint8_t>({0x81, 0x30, 0x10}),
        "dense stream, MF6 [1,2,3,4]");
  Tensor t16(1, 2, Format::kMF16Q);
  t16.Set(0, 0, 0x3000);
  t16.Set(0, 1, 0xB000);
  CHECK(t16.DenseBytes() == std::vector<uint8_t>({0x00, 0x30, 0x00, 0xB0}),
        "dense stream, MF16");
  // formats that are not one of the eight storage formats do not build a tensor
  for (const Format bad : {Format::kSame, Format::kCount, Format(200)}) {
    bool threw = false;
    try {
      const Tensor t(1, 1, bad);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw, "Tensor accepts format %d", int(bad));
  }
  std::println("layout: {} rounds, {} ({} failures)", n,
               mf_test::Fails() ? "FAILED" : "OK", mf_test::Fails().load());
  return mf_test::Fails() != 0;
}
