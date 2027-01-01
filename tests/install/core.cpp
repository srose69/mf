// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
#include "mf/core/mf.hpp"

#if defined(MF_WEIGHTS) || defined(MF_ACTS)
#error "mf::core must not propagate the BSMF/activation choice"
#endif
static_assert(mf::core::kQU[0].kmax == 28);
static_assert(mf::core::kQU[7].kmax == 48126);
int main() { return mf::core::QuDec(mf::core::kQU[0], 1) != 1; }