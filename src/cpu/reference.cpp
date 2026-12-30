// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// MF | the scalar reference kernel, as a function of the library
// (mf::GemmReference).
#include "kernels/reference/gemm.hpp"
#include "kernels/reference/mfw.hpp"
#include "mf/gemm.hpp"
namespace mf {
void GemmReference(const BsmfView& w, const ActView& x, const Out& out) {
  reference::Gemm(w, x, out);
}
void GemmMfwReference(const MfwView& w, const ActView& x, const Out& out) {
  reference::GemmMfw(w, x, out);
}
}  // namespace mf
