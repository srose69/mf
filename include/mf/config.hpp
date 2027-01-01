// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// MF | the formats a build of the library contains, and the compile-time choice
// of one weight and one activation format.
//
// The CMake build writes mf/build_config.hpp with the formats it compiled
// (options MF_WEIGHTS and MF_ACTS, lists; all by default, MF_WEIGHTS=none: no
// BSMF format):
//   MF_BUILT_WEIGHTS(X)   X(width, block) for every BSMF format with kernels
//   MF_BUILT_MF8A         1 if the kernels for MF8-A activations are built
//   MF_BUILT_MF16A        1 if the kernels for MF16-A activations are built
//   MF_BUILT_INTEL        1 if the Intel kernels (AVX2) are built; otherwise
//                         the CPU calls run the scalar reference
//   MF_BUILT_CUDA         1 if the CUDA kernels are built
// A program that uses one weight and one activation format names them,
// -DMF_WEIGHTS=Bsmf4B16 -DMF_ACTS=Mf16a: then mf::WeightsT and mf::ActsT are
// these types, and the calls that take parsed tensors (mf::Gemm(BsmfView,
// ActView, ...)) go straight to that one kernel instead of choosing among all
// built formats.
#ifndef MF_CONFIG_HPP_
#define MF_CONFIG_HPP_
#if defined(__has_include)
#if __has_include("mf/build_config.hpp")
#include "mf/build_config.hpp"
#endif
#endif
#ifndef MF_BUILT_WEIGHTS
#define MF_BUILT_WEIGHTS(X) \
  X(4, 8) X(4, 16) X(4, 32) X(6, 8) X(6, 16) X(6, 32) X(8, 8) X(8, 16) X(8, 32)
#define MF_BUILT_MF8A 1
#define MF_BUILT_MF16A 1
#define MF_BUILT_INTEL 0
#define MF_BUILT_CUDA 0
#endif
#include <stdexcept>
#include <utility>

#include "mf/formats/bsmf4.hpp"
#include "mf/formats/bsmf6.hpp"
#include "mf/formats/bsmf8.hpp"
#include "mf/formats/mf8a.hpp"
namespace mf {
// A format that the build does not contain, or that MF_WEIGHTS / MF_ACTS
// exclude.
struct NotBuiltError : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};
#ifdef MF_WEIGHTS
using WeightsT = MF_WEIGHTS;
#endif
#ifdef MF_ACTS
using ActsT = MF_ACTS;
#endif
// The weight formats of this build, (width, block), and whether its activation
// formats are in it.
// The entry (0, 0) ends the list and keeps the array from being empty in a
// build with no BSMF format (MF_WEIGHTS=none).
#define MF_PAIR_(W_, B_) std::pair<int, int>{(W_), (B_)},
inline constexpr std::pair<int, int> kBuiltWeights[] = {
    MF_BUILT_WEIGHTS(MF_PAIR_) std::pair<int, int>{0, 0}};
#undef MF_PAIR_
inline constexpr bool kBuiltMf8a = MF_BUILT_MF8A != 0,
                      kBuiltMf16a = MF_BUILT_MF16A != 0;
// Whether a weight format (width, block) and an activation format (width 8:
// MF8-A, 16: MF16-A) are in this build, and allowed by MF_WEIGHTS and MF_ACTS.
constexpr bool Built(int w, int b) {
  // A loop: constexpr in C++17, std::any_of is constexpr from C++20.
  // NOLINTNEXTLINE(readability-use-anyofallof)
  for (const std::pair<int, int>& f : kBuiltWeights)
    if (f.first == w && f.second == b) return true;
  return false;
}
// cppcheck-suppress duplicateValueTernary ; both are 1 in a build of both
// activation formats, the function is for the builds that drop one
constexpr bool BuiltActs(int width) {
  // cppcheck-suppress duplicateValueTernary
  return width == 8 ? kBuiltMf8a : kBuiltMf16a;
}
constexpr bool Allowed(int w, int b) {
#ifdef MF_WEIGHTS
  return w == WeightsT::kWidth && b == WeightsT::kBlock && Built(w, b);
#else
  return Built(w, b);
#endif
}
constexpr bool AllowedActs(int width) {
#ifdef MF_ACTS
  return width == ActsT::kWidth && BuiltActs(width);
#else
  return BuiltActs(width);
#endif
}
}  // namespace mf
#endif  // MF_CONFIG_HPP_
