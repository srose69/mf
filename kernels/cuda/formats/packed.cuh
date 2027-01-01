// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The activations of the GEMM tile (dp4a/tile.cuh) in shared memory, and the
// dot products over them. The packed MF-A codes are decoded once per tile, when
// the tile is staged, into the operand of the multiply-accumulate that follows;
// no plane of the activations is written to global memory.
//
// TileActs<kBits> has:
//   kChunkWords  the words of one chunk of 32 elements of a token in shared
//                memory;
//   Stage()      decodes eight codes into the words of one part of the chunk;
//   Load()       reads the registers of one part (eight elements);
//   Sums, Mac()  the sums of the dot products of a part with a plane of the
//                weights (four int8 lattice integers per word), and
//   Value()      their combination into the exact sum over the elements.
//
// MF16-A. A lattice integer K < 2^16 does not fit the lanes of dp2a, which
// are int16 (K <= 48126). The signed value v = s K is written v = c + 32767 s
// with the sign s = +/-1 of the code: c = s (K - 32767) lies within the
// int16 and is never zero (32767 is no lattice integer), so that both halves
// of a register are formed with one carry-free sequence. The dot product with
// the weights w is then the sum of c w (dp2a, two elements per lane pair) and
// 32767 times the sum of s w (dp4a): one register of the signs holds four
// elements, 0.75 instructions per element in all.
//
// MF8-A. K <= 182 has two int8 planes, K = x0 + 2 x1 (mf8.cuh): two dp4a per
// four elements.
#ifndef MF_KERNELS_CUDA_FORMATS_PACKED_CUH_
#define MF_KERNELS_CUDA_FORMATS_PACKED_CUH_

#include <cstdint>

#include "kernels/cuda/common/load.cuh"
#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/common/ptx.cuh"
#include "kernels/cuda/formats/mf8.cuh"
#include "mf/formats/mf16.hpp"

namespace mf::cuda::kernels {

// Returns the codes of the register `codes` (two MF16 codes) as the int16
// pair c = s (K - 32767) of the signed lattice integers. K = m + max(0, m -
// kMf16Knee) is formed in both halves at once (a bias keeps every halfword
// above its borrow). With y = K xor 0x8000 = K - 32768 the positive c is y + 1
// and the negative c = 32767 - K is the complement of y: no halfword carries
// into the other, as K is never 32767 (it is no lattice integer).
MF_DEVICE uint32_t CenterMf16Pair(uint32_t codes) {
  constexpr uint32_t kKnee = (kMf16Knee << 16) | kMf16Knee;
  const uint32_t m = codes & 0x7FFF7FFFu;
  const uint32_t biased = (codes | 0x80008000u) - kKnee;
  const uint32_t above = Permute(biased, 0, 0xBB99u);
  const uint32_t y = (m + (biased & above & 0x7FFF7FFFu)) ^ 0x80008000u;
  const uint32_t negative = Permute(codes, 0, 0xBB99u);
  return (y ^ negative) + (~negative & 0x00010001u);
}

// Returns the signs s = +1 / -1 of the codes of the registers `a` (elements 0
// and 1) and `b` (2 and 3) as four int8 lanes.
MF_DEVICE uint32_t SignLanes(uint32_t a, uint32_t b) {
  return Permute(__byte_perm(a, b, 0x7531u), 0, 0xBA98u) | 0x01010101u;
}

template <int kBits>
struct TileActs;

// The offsets of a part in a chunk are a few words.
// NOLINTBEGIN(bugprone-implicit-widening-of-multiplication-result)

template <>
struct TileActs<16> {
  // 16 registers of c pairs (two elements each), then 8 of signs (four).
  static constexpr int kChunkWords = 24;
  static constexpr int kCodeWords = 4;  // The words of eight codes.

  struct Regs {
    uint32_t pair[4];
    uint32_t sign[2];
  };

  // Decodes the eight codes of the part `part` of a chunk.
  MF_DEVICE static void Stage(const uint32_t (&codes)[4], uint32_t* chunk,
                              int part) {
    const uint4 pairs =
        make_uint4(CenterMf16Pair(codes[0]), CenterMf16Pair(codes[1]),
                   CenterMf16Pair(codes[2]), CenterMf16Pair(codes[3]));
    *reinterpret_cast<uint4*>(chunk + 4 * part) = pairs;
    *reinterpret_cast<uint2*>(chunk + 16 + 2 * part) = make_uint2(
        SignLanes(codes[0], codes[1]), SignLanes(codes[2], codes[3]));
  }

  MF_DEVICE static void Load(const uint32_t* chunk, int part, Regs& x) {
    LoadSharedWords<4>(chunk + 4 * part, x.pair);
    LoadSharedWords<2>(chunk + 16 + 2 * part, x.sign);
  }

  struct Sums {
    int dot, sign;
  };

  // Adds the part `x` times the eight weights `w` (two words) to `s`.
  MF_DEVICE static void Mac(Sums& s, const Regs& x, const uint32_t* w) {
    s.dot = Dp2a<false>(x.pair[0], w[0], s.dot);
    s.dot = Dp2a<true>(x.pair[1], w[0], s.dot);
    s.dot = Dp2a<false>(x.pair[2], w[1], s.dot);
    s.dot = Dp2a<true>(x.pair[3], w[1], s.dot);
    s.sign = Dp4a(x.sign[0], w[0], s.sign);
    s.sign = Dp4a(x.sign[1], w[1], s.sign);
  }

  // |sign| <= 32 elements times the digit of a plane (below 2^7).
  MF_DEVICE static int Value(const Sums& s) {
    return MulAdd16(s.sign, 32767, s.dot);
  }
};

template <>
struct TileActs<8> {
  // Eight registers of the plane x0, then eight of the plane x1.
  static constexpr int kChunkWords = 16;
  static constexpr int kCodeWords = 2;

  struct Regs {
    uint32_t x0[2];
    uint32_t x1[2];
  };

  MF_DEVICE static void Stage(const uint32_t (&codes)[2], uint32_t* chunk,
                              int part) {
    uint32_t x0[2], x1[2];
    DecodeMf8U(codes[0], x0[0], x1[0]);
    DecodeMf8U(codes[1], x0[1], x1[1]);
    *reinterpret_cast<uint2*>(chunk + 2 * part) = make_uint2(x0[0], x0[1]);
    *reinterpret_cast<uint2*>(chunk + 8 + 2 * part) = make_uint2(x1[0], x1[1]);
  }

  MF_DEVICE static void Load(const uint32_t* chunk, int part, Regs& x) {
    LoadSharedWords<2>(chunk + 2 * part, x.x0);
    LoadSharedWords<2>(chunk + 8 + 2 * part, x.x1);
  }

  struct Sums {
    int plane0, plane1;
  };

  MF_DEVICE static void Mac(Sums& s, const Regs& x, const uint32_t* w) {
    s.plane0 = Dp4a(x.x0[0], w[0], s.plane0);
    s.plane0 = Dp4a(x.x0[1], w[1], s.plane0);
    s.plane1 = Dp4a(x.x1[0], w[0], s.plane1);
    s.plane1 = Dp4a(x.x1[1], w[1], s.plane1);
  }

  MF_DEVICE static int Value(const Sums& s) {
    return s.plane0 + s.plane1 + s.plane1;
  }
};

// NOLINTEND(bugprone-implicit-widening-of-multiplication-result)

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_FORMATS_PACKED_CUH_
