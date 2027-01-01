// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The GEMV pipeline of BSMF weights times up to 8 activation rows (tokens) of
// MF8-A or MF16-A. A warp handles kRows weight rows; every lane takes chunks
// of 32 elements, decodes the weights of a chunk once and keeps them in
// registers for all the tokens, and the rows of the warp share every
// activation word that is loaded. The activations come in halves of 16
// elements, the next half loading while the current one is used. The 32 lanes
// are reduced by recursive halving. The output is the static MF16 code, or
// MF16-A in one pass (a CTA per scale block, see GemvCtaMf16a).
//
// The activation planes hold V = K mu (formats/act.cuh), so a dot product of a
// half chunk is weighted by T alone. How the dot products of a half chunk
// become weighted sums depends on the block of the weights (the strategy tags):
// WholeBlockTag (blocks of 32: the dot products of both halves are weighted
// after the second) and SubBlockTag (blocks of 8 and 16: every block is
// weighted on its own). The weighted sums are folded per group of planes.
#ifndef MF_KERNELS_CUDA_DP4A_PIPELINE_CUH_
#define MF_KERNELS_CUDA_DP4A_PIPELINE_CUH_

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "kernels/cuda/common/args.hpp"
#include "kernels/cuda/common/load.cuh"
#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/common/probe.cuh"
#include "kernels/cuda/common/sync.cuh"
#include "kernels/cuda/common/wide.cuh"
#include "kernels/cuda/dp4a/dot.cuh"
#include "kernels/cuda/dp4a/tuning.cuh"
#include "kernels/cuda/formats/act.cuh"
#include "kernels/cuda/formats/bsmf.cuh"
#include "kernels/cuda/formats/mf.cuh"
#include "kernels/cuda/formats/mf16.cuh"
#include "kernels/cuda/formats/mf16a.cuh"
#include "kernels/cuda/formats/mf8a.cuh"

namespace mf::cuda::kernels {

// The resident warps per SM that the GEMV kernels with up to 2 rows per warp
// are compiled for: launch bounds of at most 65536 / (32 kGemvWarps)
// registers per thread. The kernels with 4 rows keep the registers they take.
#ifndef MF_GEMV_WARPS
#define MF_GEMV_WARPS 16
#endif
constexpr int kGemvWarps = MF_GEMV_WARPS;

struct WholeBlockTag {};
struct SubBlockTag {};

// The sizes of a GEMV kernel of a format pair, kRows rows per warp and
// kTokens activation rows, fixed at compile time.
template <int kWidthArg, int kBlockArg, int kBitsArg, int kRowsArg,
          int kTokensArg>
struct GemvConfig {
  static constexpr int kWidth = kWidthArg;
  static constexpr int kBlock = kBlockArg;
  static constexpr int kBits = kBitsArg;
  static constexpr int kRows = kRowsArg;
  static constexpr int kTokens = kTokensArg;
  using Act = ActFormat<kBits>;
  using Operand = HalfOperand<Act::kPlanes>;
  using Accumulator = typename Act::Accumulator;

  static constexpr int kPlanes = Act::kPlanes;
  static constexpr int kWeightPlanes = Elem<kWidth>::kPlanes;
  static constexpr int kPlaneShift = Elem<kWidth>::kPlaneShift;
  static constexpr int kBlocksPerChunk = 32 / kBlock;
  static constexpr int kWords = kBlock / 4;
  static constexpr int kStepWords = kWords < 4 ? kWords : 4;
  static constexpr int kBlocksPerHalf = kBlock == 32 ? 1 : kBlocksPerChunk / 2;
  static constexpr int kPairs = (kBlocksPerChunk + 1) / 2;
  // The planes of the activations that one sum holds, the sums of a chunk, and
  // whether T d is a 16-bit product (formats/act.cuh).
  static constexpr int kGroup =
      GroupPlanes(kBits, WeightFormat<kWidth>::kKmax, kMaxRelativeScale);
  static constexpr int kGroups = (kPlanes + kGroup - 1) / kGroup;
  static constexpr bool kNarrow =
      NarrowProducts(WeightFormat<kWidth>::kKmax, kMaxRelativeScale);
  using Strategy = std::conditional_t<kBlock == 32, WholeBlockTag, SubBlockTag>;
};

// The weights of a chunk of kRows rows, decoded, and their T: two 16-bit
// values per word.
template <class Config>
struct ChunkWeights {
  uint32_t w[Config::kRows][8 * Config::kWeightPlanes];
  uint32_t t[Config::kRows][Config::kPairs];

  // Returns T of block j of the chunk in row r.
  MF_DEVICE int BlockT(int r, int j) const {
    return static_cast<int>((t[r][j / 2] >> (16 * (j & 1))) & 0xFFFFu);
  }
};

// The sums of a row of the warp for one token: the weighted sums per group of
// planes and the dot products of a block of 32 that spans both halves.
template <class Config>
struct RowState {
  int s[Config::kGroups];
  int d[Config::kPlanes];
};

// The activations of the current token: where its chunk is, and the half and
// the scale byte in hand.
template <class Config>
struct ActivationStream {
  const int8_t* plane0;
  const uint8_t* scale;
  typename Config::Operand current;
  uint32_t scale_byte;
};

// Loads the T and the elements of the chunk `chunk` of the rows `row0` ..
// `row0` + kRows - 1.
template <class Config>
MF_DEVICE void LoadChunk(const Args& args, unsigned row0, unsigned chunk,
                         const int32_t* table_t, ChunkWeights<Config>& cw) {
  using Relative = RelativeCodes<Config::kBlock>;
  MF_UNROLL
  for (int r = 0; r < Config::kRows; ++r) {
    const unsigned row = row0 + static_cast<unsigned>(r);
    const uint32_t codes =
        Relative::Word(args.relative_codes +
                           Relative::Offset(args.relative_stride, row, chunk),
                       chunk);
    MF_UNROLL
    for (int j = 0; j < Config::kPairs; ++j) {
      uint32_t pair = static_cast<uint32_t>(table_t[(codes >> (8 * j)) & 15]);
      if (2 * j + 1 < Config::kBlocksPerChunk) {
        pair |= static_cast<uint32_t>(table_t[(codes >> (8 * j + 4)) & 15])
                << 16;
      }
      cw.t[r][j] = pair;
    }
  }
  MF_UNROLL
  for (int r = 0; r < Config::kRows; ++r) {
    Elem<Config::kWidth>::Load(
        args.elements +
            ElementOffset<Config::kWidth>(
                args.element_stride, row0 + static_cast<unsigned>(r), chunk),
        nullptr, cw.w[r]);
  }
}

// Loads the half `half` (16 elements) of every plane of a token.
template <class Config>
MF_DEVICE void LoadHalf(const Args& args, const int8_t* plane0, int half,
                        typename Config::Operand& out) {
  MF_UNROLL
  for (int p = 0; p < Config::kPlanes; ++p) {
    LoadGlobalWords<4>(
        // The offset stays far below 2^32: a 32-bit multiply is enough.
        // NOLINTBEGIN(bugprone-implicit-widening-of-multiplication-result)
        plane0 + size_t{static_cast<unsigned>(p)} * args.plane_stride +
            16 * half,
        out.planes[p]);
    // NOLINTEND(bugprone-implicit-widening-of-multiplication-result)
  }
}

// Moves the stream to the next token: one row (`cols` elements and
// `act_scale_stride` scale bytes) further, plus `dependency`.
template <class Config>
MF_DEVICE void NextToken(const Args& args, unsigned dependency,
                         ActivationStream<Config>& stream) {
  stream.plane0 += args.cols + dependency;
  stream.scale += args.act_scale_stride + dependency;
}

// Adds to `d` the dot products of `kWords` words of the weight row `w`, from
// the word `word` of every weight plane, with every plane of the activations
// `x` from the word `offset`: the planes of the weights counted 2^(kPlaneShift
// p) times.
template <class Config, int kWords>
MF_DEVICE void BlockDots(int (&d)[Config::kPlanes], const uint32_t* w, int word,
                         const typename Config::Operand& x, int offset) {
  MF_UNROLL
  for (int q = 0; q < Config::kPlanes; ++q) {
    int sum = DotWords<kWords>(d[q], &w[word], x.planes[q] + offset);
    MF_UNROLL
    for (int p = 1; p < Config::kWeightPlanes; ++p) {
      sum += DotWords<kWords>(0, &w[8 * p + word], x.planes[q] + offset)
             << (Config::kPlaneShift * p);
    }
    d[q] = sum;
  }
}

// Adds the dot products `d` of a block, weighted by `t`, to the sums of the
// groups of planes.
template <class Config>
MF_DEVICE void WeighPlanes(int (&s)[Config::kGroups],
                           const int (&d)[Config::kPlanes], int t) {
  MF_UNROLL
  for (int q = 0; q < Config::kPlanes; ++q) {
    const int g = q / Config::kGroup;
    s[g] = Weigh<Config::kNarrow>(
        s[g], d[q], t, kPlaneBits * (q - GroupFirst(q, Config::kGroup)));
  }
}

// Adds the half of a chunk of row r for blocks of 32: the dot products of
// both halves are weighted after the second.
template <class Config>
MF_DEVICE void AccumulateHalf(WholeBlockTag /*unused*/,
                              const ChunkWeights<Config>& cw, int r,
                              const typename Config::Operand& x, int half,
                              RowState<Config>& state) {
  BlockDots<Config, 4>(state.d, cw.w[r], 4 * half, x, 0);
  if (half == 1) WeighPlanes<Config>(state.s, state.d, cw.BlockT(r, 0));
}

// Adds the half of a chunk of row r for blocks of 8 and 16: every block is
// weighted on its own.
template <class Config>
MF_DEVICE void AccumulateHalf(SubBlockTag /*unused*/,
                              const ChunkWeights<Config>& cw, int r,
                              const typename Config::Operand& x, int half,
                              RowState<Config>& state) {
  MF_UNROLL
  for (int j = 0; j < Config::kBlocksPerHalf; ++j) {
    const int offset = j * Config::kWords;
    int d[Config::kPlanes] = {};
    BlockDots<Config, Config::kWords>(d, cw.w[r], 4 * half + offset, x, offset);
    WeighPlanes<Config>(state.s, d,
                        cw.BlockT(r, half * Config::kBlocksPerHalf + j));
  }
}

// Adds the half `half` of the operand `x` for every row of the warp.
template <class Config>
MF_DEVICE void AccumulateRows(const ChunkWeights<Config>& cw,
                              const typename Config::Operand& x, int half,
                              RowState<Config> (&state)[Config::kRows]) {
  MF_UNROLL
  for (int r = 0; r < Config::kRows; ++r) {
    AccumulateHalf<Config>(typename Config::Strategy{}, cw, r, x, half,
                           state[r]);
  }
}

// Adds the half `half` for every row; in the probe build without the compute
// one xor of the operands instead, so that the loads are not dead code.
template <class Config>
MF_DEVICE void ConsumeHalf(
    const ChunkWeights<Config>& cw, const typename Config::Operand& x, int half,
    int token, RowState<Config> (&state)[Config::kRows],
    typename Config::Accumulator (&acc)[Config::kRows][Config::kTokens]) {
  if constexpr (kProbeNoCompute) {
    uint32_t touch = static_cast<uint32_t>(half);
    MF_UNROLL
    for (int p = 0; p < Config::kPlanes; ++p) {
      MF_UNROLL
      for (int i = 0; i < 4; ++i) touch ^= x.planes[p][i];
    }
    if (half == 0) {  // The weights of the chunk, once.
      MF_UNROLL
      for (int r = 0; r < Config::kRows; ++r) {
        MF_UNROLL
        for (int i = 0; i < 8 * Config::kWeightPlanes; ++i) touch ^= cw.w[r][i];
        MF_UNROLL
        for (int i = 0; i < Config::kPairs; ++i) touch ^= cw.t[r][i];
      }
    }
    AddShifted(acc[0][token], static_cast<int>(touch), 0);
  } else {
    AccumulateRows<Config>(cw, x, half, state);
  }
}

// Folds the weighted sums of the token into its accumulators, one fold per
// group of planes.
template <class Config>
MF_DEVICE void FinishToken(
    uint32_t scale_byte, int token,
    const RowState<Config> (&state)[Config::kRows],
    typename Config::Accumulator (&acc)[Config::kRows][Config::kTokens]) {
  if constexpr (!kProbeNoCompute) {
    MF_UNROLL
    for (int r = 0; r < Config::kRows; ++r) {
      MF_UNROLL
      for (int g = 0; g < Config::kGroups; ++g) {
        Config::Act::Fold(acc[r][token], state[r].s[g], scale_byte,
                          kPlaneBits * g * Config::kGroup);
      }
    }
  }
}

// Returns the dependency of the loads of a token: 0, formed from the sums of
// the token two before it (MF8 weights only). The first half of token n + 1
// loads after the sums of token n - 2 are complete, so ptxas cannot move the
// loads of all the tokens to the top of the chunk (which takes about 220
// registers for 8 tokens) and keeps two tokens ahead in flight.
template <class Config>
MF_DEVICE unsigned LoadDependency(
    const Args& args, int token,
    const typename Config::Accumulator (&acc)[Config::kRows][Config::kTokens]) {
  if (Config::kWidth != 8 || token < 2) return 0u;
  uint32_t t = 0;
  MF_UNROLL
  for (int r = 0; r < Config::kRows; ++r) t |= LowWord(acc[r][token - 2]);
  return t & args.dependency_mask;
}

// Adds the chunk of the stream to the accumulators of token `token`.
template <class Config>
MF_DEVICE void ProcessToken(
    const Args& args, const ChunkWeights<Config>& cw,
    ActivationStream<Config>& stream, int token,
    typename Config::Accumulator (&acc)[Config::kRows][Config::kTokens]) {
  const uint32_t scale_byte = stream.scale_byte;
  RowState<Config> state[Config::kRows] = {};
  typename Config::Operand next;
  LoadHalf<Config>(args, stream.plane0, 1, next);  // Second half meanwhile.
  ConsumeHalf<Config>(cw, stream.current, 0, token, state, acc);
  stream.current = next;
  const bool has_next = token + 1 < Config::kTokens;
  uint32_t next_scale = 0;
  if (has_next) {  // First half of the next token meanwhile.
    NextToken<Config>(args, LoadDependency<Config>(args, token, acc), stream);
    LoadHalf<Config>(args, stream.plane0, 0, next);
    next_scale = LoadByteReadOnly(stream.scale);
  }
  ConsumeHalf<Config>(cw, stream.current, 1, token, state, acc);
  if (has_next) stream.current = next;
  FinishToken<Config>(scale_byte, token, state, acc);
  stream.scale_byte = next_scale;
}

// Adds the exact sums of the weight rows row0 .. row0 + kRows - 1 with the
// kTokens activation rows to `acc`, over the chunks lane, lane + 32, ... of
// this lane.
template <class Config>
MF_DEVICE void GemvSums(
    const Args& args, unsigned row0, int lane, const int32_t* table_t,
    typename Config::Accumulator (&acc)[Config::kRows][Config::kTokens]) {
  for (unsigned chunk = static_cast<unsigned>(lane); 32 * chunk < args.cols;
       chunk += 32) {
    // Filled by the call below.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    ChunkWeights<Config> cw;
    LoadChunk<Config>(args, row0, chunk, table_t, cw);
    // Filled below.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    ActivationStream<Config> stream;
    // The offset stays far below 2^32: a 32-bit multiply is enough.
    // NOLINTBEGIN(bugprone-implicit-widening-of-multiplication-result)
    stream.plane0 = args.plane0 + chunk * 32;
    // NOLINTEND(bugprone-implicit-widening-of-multiplication-result)
    stream.scale = args.act_scales + chunk;
    LoadHalf<Config>(args, stream.plane0, 0, stream.current);
    stream.scale_byte = LoadByteReadOnly(stream.scale);
    MF_UNROLL
    for (int token = 0; token < Config::kTokens; ++token) {
      ProcessToken<Config>(args, cw, stream, token, acc);
    }
  }
}

MF_HOST_DEVICE constexpr int CeilPowerOfTwo(int v) {
  int p = 1;
  while (p < v) p *= 2;
  return p;
}

MF_HOST_DEVICE constexpr int Log2(int v) {
  int l = 0;
  while ((1 << l) < v) ++l;
  return l;
}

// The sum of one output over the lanes of a warp, owned by one lane.
template <class Accumulator>
struct LaneSum {
  Accumulator sum;
  int index;  // The output r kTokens + token that the sum belongs to.
  bool owns;  // Whether this lane owns an output.
};

// Sums the kRows kTokens outputs of a warp over its 32 lanes by recursive
// halving: at every step a lane hands the half of its values that its partner
// keeps, so V values cost V - 1 exchanges instead of 5 V (a shuffle costs
// four ordinary instructions on this architecture). The last steps sum the
// remaining value over the lanes that own the same index. A lane owns at most
// one output, and which one depends on the lane only.
template <class Config>
MF_DEVICE LaneSum<typename Config::Accumulator> ReduceOverLanes(
    const typename Config::Accumulator (&acc)[Config::kRows][Config::kTokens],
    int lane) {
  using Accumulator = typename Config::Accumulator;
  constexpr int kValues = Config::kRows * Config::kTokens;
  constexpr int kPadded = CeilPowerOfTwo(kValues);
  constexpr int kSteps = Log2(kPadded);
  static_assert(kValues <= 32, "a warp holds at most 32 outputs");
  Accumulator v[kPadded] = {};
  MF_UNROLL
  for (int k = 0; k < kValues; ++k) {
    v[k] = acc[k / Config::kTokens][k % Config::kTokens];
  }
  MF_UNROLL
  for (int step = 0; step < kSteps; ++step) {
    const int half = kPadded >> (step + 1), mask = 16 >> step;
    const bool upper = (lane & mask) != 0;
    MF_UNROLL
    for (int t = 0; t < kPadded / 2; ++t) {
      if (t >= half) continue;
      const Accumulator send = Select(upper, v[t], v[t + half]);
      const Accumulator keep = Select(upper, v[t + half], v[t]);
      v[t] = Add(keep, ShuffleXor(send, mask));
    }
  }
  Accumulator x = v[0];
  MF_UNROLL
  for (int mask = 16 >> kSteps; mask > 0; mask >>= 1) {
    x = Add(x, ShuffleXor(x, mask));
  }
  const int index = kSteps == 0 ? 0 : (lane >> (5 - kSteps)) & (kPadded - 1);
  const bool owns = (lane & (31 >> kSteps)) == 0 && index < kValues;
  return LaneSum<Accumulator>{x, index, owns};
}

// The static MF16 output: a CTA of 4 warps, kRows rows per warp.
template <int kWidth, int kBlock, int kTokens, int kRows, int kBits>
MF_DEVICE void GemvBody(const Args& args) {
  using Config = GemvConfig<kWidth, kBlock, kBits, kRows, kTokens>;
  __shared__ int32_t table_t[16];
  if (threadIdx.x < 16) table_t[threadIdx.x] = args.table_t[threadIdx.x];
  __syncthreads();
  const unsigned warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const unsigned row0 = warp * kRows;
  if (row0 >= args.rows) return;
  const int lane = static_cast<int>(threadIdx.x & 31);
  typename Config::Accumulator acc[kRows][kTokens] = {};
  GemvSums<Config>(args, row0, lane, table_t, acc);
  const auto lane_sum = ReduceOverLanes<Config>(acc, lane);
  const unsigned row = row0 + static_cast<unsigned>(lane_sum.index / kTokens);
  if (lane_sum.owns && row < args.rows) {
    const unsigned index =
        row * args.out_stride + static_cast<unsigned>(lane_sum.index % kTokens);
    StoreOutput(args, index, lane_sum.sum,
                static_cast<uint32_t>(args.table_q[args.row_codes[row]]));
  }
}

// The MF16-A output in one pass. A CTA of kWarps = 32 / kRows warps covers
// one scale block of 32 rows at a time, every warp kRows of them as in the
// static kernels (so as many warps are in flight), and the CTAs are
// persistent: CTA j takes the blocks j, j + gridDim.x, ... After block i a
// warp puts the sums its lanes own into shared memory (the buffer i mod
// kBuffers, nothing goes to global memory) and counts itself in. Once all
// warps have counted themselves in for block i - 1, its columns are rounded,
// column n by the warp (i - 1) kTokens + n mod kWarps (a warp rounds at most
// one column of a block): a lane per row, the scale byte the maximum of the
// bytes its 32 rows need (a shuffle), the codes stored as one 64-byte
// segment. A warp waits only for warps a whole block behind it, never at a
// barrier for the slowest warp of every block, and the rounding, the costly
// part of the output, runs once per output in a full warp.
constexpr int kBuffers = 4;  // Blocks of sums in use at a time.

// The shared state of the kernel: the sums of the blocks in use [buffer]
// [column][row of the block], and per buffer the warps counted in, the
// columns rounded and the releases.
template <class Config>
struct GemvAShared {
  typename Config::Accumulator sums[kBuffers][Config::kTokens][32];
  int ready[kBuffers], rounded[kBuffers], released[kBuffers];
};

// Rounds column `token` of block `block` from the sums in buffer `buffer`,
// one row per lane; the last column of the block releases the buffer.
template <class Config, int kWarps>
MF_DEVICE void RoundColumn(const Args& args, GemvAShared<Config>& shared,
                           unsigned block, int buffer, int token, int lane) {
  WaitAtLeast(&shared.ready[buffer], kWarps);
  __threadfence_block();
  const unsigned row = block * 32 + static_cast<unsigned>(lane);
  const bool valid = row < args.rows;
  const unsigned token_index = static_cast<unsigned>(token);
  const auto sum = shared.sums[buffer][token][lane];
  const uint32_t q =
      valid ? static_cast<uint32_t>(args.table_q[args.row_codes[row]]) : 0u;
  const SignedProduct product = ScaleOutput(args, sum, q);
  uint32_t byte =
      valid ? ScaleByteNeeded(product.magnitude, args.tensor_exponent + 3) : 0u;
  MF_UNROLL
  for (int mask = 16; mask > 0; mask >>= 1) {
    byte = max(byte, __shfl_xor_sync(0xFFFFFFFFu, byte, mask));
  }
  const unsigned code_index = token_index * args.code_stride + row;
  if (valid) {
    args.codes[code_index] = RoundMf16A(product, args.tensor_exponent, byte);
    if (args.exact_hi != nullptr) {
      StoreOutput<true>(args, row * args.out_stride + token_index, sum, q);
    }
  } else if (row < args.codes_left) {
    args.codes[code_index] = 0;
  }
  if (lane == 0) StoreScaleByte(args, token_index, block, byte);
  __threadfence_block();
  __syncwarp();
  if (lane == 0 &&
      atomicAdd(&shared.rounded[buffer], 1) == Config::kTokens - 1) {
    shared.ready[buffer] = 0;
    shared.rounded[buffer] = 0;
    __threadfence_block();
#ifndef MF_MUTATE_HOLD
    // A test build leaves the buffer unreleased: a CTA with more than
    // kBuffers blocks traps, so the tests must fail.
    atomicAdd(&shared.released[buffer], 1);
#endif
  }
}

// Returns the column that the warp rounds after block `block_index` of the
// CTA, or -1 (column n of block j goes to the warp j kTokens + n mod kWarps).
template <int kTokens, int kWarps>
MF_DEVICE int ColumnToRound(int warp, unsigned previous_block_index) {
  const int token = static_cast<int>(
      (static_cast<unsigned>(warp) - previous_block_index * kTokens) &
      (kWarps - 1));
  return token < kTokens ? token : -1;
}

template <int kWidth, int kBlock, int kTokens, int kRows, int kBits>
MF_DEVICE void GemvABody(const Args& args) {
  using Config = GemvConfig<kWidth, kBlock, kBits, kRows, kTokens>;
  constexpr int kWarps = 32 / kRows;
  static_assert((kWarps & (kWarps - 1)) == 0 && kTokens <= kWarps,
                "warps per CTA: a power of two, at least the tokens");
  __shared__ int32_t table_t[16];
  __shared__ GemvAShared<Config> shared;
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int warp = static_cast<int>(threadIdx.x / 32);
  if (threadIdx.x < 16) table_t[threadIdx.x] = args.table_t[threadIdx.x];
  if (threadIdx.x < kBuffers) {
    shared.ready[threadIdx.x] = shared.rounded[threadIdx.x] = 0;
    shared.released[threadIdx.x] = 0;
  }
  __syncthreads();
  unsigned i = 0, block = blockIdx.x;
  for (; block * 32 < args.rows; block += gridDim.x, ++i) {
    const int buffer = static_cast<int>(i & (kBuffers - 1));
    const unsigned row0 = block * 32 + static_cast<unsigned>(warp * kRows);
    typename Config::Accumulator acc[kRows][kTokens] = {};
    if (row0 < args.rows) GemvSums<Config>(args, row0, lane, table_t, acc);
    const auto lane_sum = ReduceOverLanes<Config>(acc, lane);
    // The rounding of block i - kBuffers has released this buffer.
    WaitAtLeast(&shared.released[buffer], static_cast<int>(i / kBuffers));
    if (lane_sum.owns) {
      shared.sums[buffer][lane_sum.index % kTokens]
                 [warp * kRows + lane_sum.index / kTokens] = lane_sum.sum;
    }
    __threadfence_block();
    __syncwarp();
    if (lane == 0) atomicAdd(&shared.ready[buffer], 1);
    const int token = i > 0 ? ColumnToRound<kTokens, kWarps>(warp, i - 1) : -1;
    if (token >= 0) {
      RoundColumn<Config, kWarps>(args, shared, block - gridDim.x,
                                  static_cast<int>((i - 1) & (kBuffers - 1)),
                                  token, lane);
    }
  }
  const int token = i > 0 ? ColumnToRound<kTokens, kWarps>(warp, i - 1) : -1;
  if (token >= 0) {
    RoundColumn<Config, kWarps>(args, shared, block - gridDim.x,
                                static_cast<int>((i - 1) & (kBuffers - 1)),
                                token, lane);
  }
}

template <int kWidth, int kBlock, int kTokens, int kRows, int kBits>
__global__ void __launch_bounds__(128, kGemvWarps / 4) GemvWarps(
    const Args args) {
  ProbeBegin();
  GemvBody<kWidth, kBlock, kTokens, kRows, kBits>(args);
  ProbeEnd(args);
}

template <int kWidth, int kBlock, int kTokens, int kRows, int kBits>
__global__ void GemvWarpsUnbounded(const Args args) {
  ProbeBegin();
  GemvBody<kWidth, kBlock, kTokens, kRows, kBits>(args);
  ProbeEnd(args);
}

template <int kWidth, int kBlock, int kTokens, int kRows, int kBits>
__global__ void __launch_bounds__(512, kGemvWarps >= 32 ? kGemvWarps / 16 : 1)
GemvCtaMf16a(const Args args) {
  ProbeBegin();
  GemvABody<kWidth, kBlock, kTokens, kRows, kBits>(args);
  ProbeEnd(args);
}

template <int kWidth, int kBlock, int kTokens, int kRows, int kBits>
inline void LaunchGemv(const Args& args, cudaStream_t stream) {
  constexpr unsigned kThreads = 128;
  const unsigned rows_per_block = kThreads / 32 * kRows;
  const unsigned blocks = (args.rows + rows_per_block - 1) / rows_per_block;
  if constexpr (kRows >= 4) {
    GemvWarpsUnbounded<kWidth, kBlock, kTokens, kRows, kBits>
        <<<blocks, kThreads, 0, stream>>>(args);
  } else {
    GemvWarps<kWidth, kBlock, kTokens, kRows, kBits>
        <<<blocks, kThreads, 0, stream>>>(args);
  }
  MF_CUDA_CHECK(cudaGetLastError());
}

// The MF16-A kernel runs as many persistent CTAs as the SMs hold (or
// `args.ctas`), at most one per block.
template <int kWidth, int kBlock, int kTokens, int kRows, int kBits>
inline void LaunchGemvA(const Args& args, cudaStream_t stream) {
  constexpr int kThreads = 32 / kRows * 32;
  void (*const kernel)(const Args) =
      GemvCtaMf16a<kWidth, kBlock, kTokens, kRows, kBits>;
  static const int kPerSm = [kernel] {
    int n = 0;
    MF_CUDA_CHECK(
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kernel, kThreads, 0));
    return n > 0 ? n : 1;
  }();
  int device = 0, sms = 0;
  MF_CUDA_CHECK(cudaGetDevice(&device));
  MF_CUDA_CHECK(
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  const unsigned blocks = (args.rows + 31) / 32;
  const unsigned resident = static_cast<unsigned>(kPerSm * sms);
  const unsigned grid = std::min(blocks, args.ctas != 0 ? args.ctas : resident);
  kernel<<<grid, kThreads, 0, stream>>>(args);
  MF_CUDA_CHECK(cudaGetLastError());
}

// Runs the GEMV kernel for kTokens activation rows with `rows_per_warp` weight
// rows per warp: 1, 2 or 4 (4 only for up to four tokens, larger tiles lose
// to register pressure). The MF16-A output takes 2: a CTA of 16 warps holds a
// scale block.
template <int kWidth, int kBlock, int kTokens, int kBits>
void RunGemv(const Args& args, int rows_per_warp, cudaStream_t stream) {
  if (args.out_scales != nullptr) {
    LaunchGemvA<kWidth, kBlock, kTokens, 2, kBits>(args, stream);
  } else if (kTokens <= 4 && rows_per_warp >= 4) {
    LaunchGemv<kWidth, kBlock, kTokens, (kTokens <= 4 ? 4 : 2), kBits>(args,
                                                                       stream);
  } else if (rows_per_warp >= 2) {
    LaunchGemv<kWidth, kBlock, kTokens, 2, kBits>(args, stream);
  } else {
    LaunchGemv<kWidth, kBlock, kTokens, 1, kBits>(args, stream);
  }
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_DP4A_PIPELINE_CUH_
