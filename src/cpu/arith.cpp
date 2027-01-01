// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// MF | the host entry points of MF-A addition and multiplication.
#include <stdexcept>

#include "kernels/reference/ops.hpp"
#include "mf/ops.hpp"

namespace mf {
namespace {
void CheckOutputScale(int ko) {
  if (ko < -32768 || ko > 32767)
    throw std::invalid_argument("MF-A arithmetic requires a fixed 16-bit ko");
}
}  // namespace

void Add(const ActView& a, const ActView& b, int ko, const Out& out) {
  CheckOutputScale(ko);
  reference::Add(a, b, ko, out);
}

void Mul(const ActView& a, const ActView& b, int ko, const Out& out) {
  CheckOutputScale(ko);
  reference::Mul(a, b, ko, out);
}

}  // namespace mf
