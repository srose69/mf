// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// MF | the tasks of the BSMF encoder on AVX2 (kernels/cpu/intel/encode/
// bsmf.hpp). This file is compiled for AVX2 and FMA; src/encode.cpp calls it
// only on a CPU that has them.
#include "mf/build_config.hpp"

#if MF_BUILT_INTEL
#include "kernels/cpu/intel/encode/bsmf.hpp"
#include "src/encode_tasks.hpp"

namespace mf::detail {

BsmfEncodeKernels IntelEncodeKernels() {
  return MakeEncodeKernels<intel::SearchKernels>();
}

}  // namespace mf::detail
#endif  // MF_BUILT_INTEL
