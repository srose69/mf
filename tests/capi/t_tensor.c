/* SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial */
/* Copyright 2026 Ivan K. (Simple Rose) */
/* The MF tensors of the C interface, from C: the quantizers and the values
   they return, the exact product against sums computed in double, the output
   formats, the coefficients, the blocks, the flags, and the errors of invalid
   calls. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mf/mf.h"

/* The counters of the test. */
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
static int fails, cases;
static void check(int ok, const char* what) {
  ++cases;
  if (!ok) {
    ++fails;
    printf("FAIL %s (%s)\n", what, mf_last_error());
  }
}
/* the bytes of two buffers are equal */
static int same_bytes(const void* a, const void* b, size_t n) {
  return memcmp(a, b, n) == 0;
}
static int status_is(mf_status got, mf_status want, const char* what) {
  check(got == want, what);
  return got == want;
}
/* a float buffer is equal bit for bit to the doubles rounded to float */
static int equals_rounded(const float* got, const double* want, size_t n) {
  size_t i;
  for (i = 0; i < n; ++i) {
    const float f = (float)want[i];
    if (!same_bytes(&f, &got[i], sizeof f)) return 0;
  }
  return 1;
}
/* bfloat16 of a finite float, to nearest even */
static unsigned short to_bf16(float f) {
  unsigned u;
  memcpy(&u, &f, sizeof u);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (unsigned short)(u >> 16);
}

/* values m / 32 for m in -72 .. 72: exact in MF8-U at the exponent 0 */
static void test_round_trip(void) {
  float v[145], back[145];
  unsigned short h[145], hb[145];
  mf_tensor *t = NULL, *t16 = NULL;
  mf_tensor_info info;
  int i;
  for (i = 0; i < 145; ++i) v[i] = (float)(i - 72) / 32.0f;
  if (!status_is(
          mf_tensor_from_values(v, MF_F32, 1, 145, MF_FORMAT_MF8U, 0, 0, &t),
          MF_OK, "from_values f32"))
    return;
  check(mf_tensor_get_info(t, &info) == MF_OK && info.rows == 1 &&
            info.cols == 145 && info.format == MF_FORMAT_MF8U &&
            info.scale == 0 && info.block == 0 && info.flags == 0,
        "info");
  check(mf_tensor_to_values(t, MF_F32, back) == MF_OK &&
            same_bytes(v, back, sizeof v),
        "MF8-U round trip");
  /* the values in bfloat16: the 8-bit grid points fit its 8-bit significand */
  check(mf_tensor_to_values(t, MF_BF16, hb) == MF_OK, "to bf16");
  for (i = 0; i < 145; ++i) h[i] = to_bf16(v[i]);
  check(memcmp(h, hb, sizeof h) == 0, "MF8-U in bfloat16");
  /* MF8-U to MF16-U and back: the exact value, one rounding */
  if (status_is(mf_tensor_requantize(t, MF_FORMAT_MF16U, 0, &t16), MF_OK,
                "requantize to MF16-U")) {
    memset(back, 0, sizeof back);
    check(mf_tensor_to_values(t16, MF_F32, back) == MF_OK &&
              same_bytes(v, back, sizeof v),
          "MF16-U holds the MF8-U values");
    mf_tensor_free(t16);
  }
  mf_tensor_free(t);
  /* automatic exponent: the largest value does not saturate */
  {
    const float big[4] = {1000.0f, -3.0f, 0.5f, 0.0f};
    mf_tensor* a = NULL;
    if (status_is(mf_tensor_from_values(big, MF_F32, 1, 4, MF_FORMAT_MF16U,
                                        MF_TENSOR_AUTO_SCALE, 0, &a),
                  MF_OK, "auto scale")) {
      mf_tensor_get_info(a, &info);
      float out[4];
      check(info.scale > 0 && info.flags == 0, "auto scale is above 0");
      mf_tensor_to_values(a, MF_F32, out);
      check(fabsf(out[0] - 1000.0f) < 1.0f && out[3] == 0.0f, "auto values");
      mf_tensor_free(a);
    }
  }
}

/* A B^T of two tensors as MF16-A on the CPU (A is m x k, B is n x k) at the
   output exponent ko, decoded into out (m x n floats); 1 for success */
static int product_values(const mf_tensor* a, const mf_tensor* b, size_t m,
                          size_t n, int ko, float* out) {
  unsigned char* codes = calloc(m, mf_acts_code_stride(n, 16));
  unsigned char* scales = calloc(m, mf_acts_scale_stride(n));
  mf_acts_ref y = {codes, scales, m, n, 16, 0};
  int ok =
      mf_tensor_gemm_acts(a, b, &y, ko, NULL) == MF_OK &&
      mf_decode_mf16a((const uint16_t*)codes, scales, n, m, y.kx, out) == MF_OK;
  free(codes);
  free(scales);
  return ok;
}

/* A (2 x 4) times B (2 x 4)^T of 0/1 patterns times 1/32: the sums are n /
   1024 for a small integer n */
static void test_product(void) {
  const float a[8] = {1, 0, 1, 0, 1, 1, 0, 0};
  const float b[8] = {1, 1, 0, 0, 0, 1, 1, 1};
  const float c[4] = {1, 2, 2, 1};
  const int n[4] = {1, 1, 2, 1};
  float as[8], bs[8], cs[4], y[4], want[4];
  double exact[4];
  mf_tensor *ta = NULL, *tb = NULL, *tc = NULL, *td = NULL;
  mf_tensor_gemm_options opt;
  int i;
  for (i = 0; i < 8; ++i) {
    as[i] = a[i] / 32.0f;
    bs[i] = b[i] / 32.0f;
  }
  for (i = 0; i < 4; ++i) cs[i] = c[i] / 32768.0f;
  if (mf_tensor_from_values(as, MF_F32, 2, 4, MF_FORMAT_MF8U, 0, 0, &ta) !=
          MF_OK ||
      mf_tensor_from_values(bs, MF_F32, 2, 4, MF_FORMAT_MF8U, 0, 0, &tb) !=
          MF_OK ||
      mf_tensor_from_values(cs, MF_F32, 2, 2, MF_FORMAT_MF8U, -10, 0, &tc) !=
          MF_OK) {
    check(0, "product operands");
    return;
  }
  for (i = 0; i < 4; ++i) exact[i] = n[i] / 1024.0;
  /* the automatic exponent puts the largest sum at the top node: the others are
     within the resolution of MF16-A, not necessarily on its grid */
  {
    int close = product_values(ta, tb, 2, 2, MF_AUTO, y);
    for (i = 0; i < 4; ++i)
      if (fabs((double)y[i] - exact[i]) > 2.0 * 0x1p-14 * 2.0 / 1024.0)
        close = 0;
    check(close, "product as MF16-A, automatic exponent");
  }
  check(product_values(ta, tb, 2, 2, -8, y) && equals_rounded(y, exact, 4),
        "product as MF16-A, ko = -8");
  /* D = A B^T in MF8-U at the exponent -10: n 2^-10 is on its grid */
  memset(&opt, 0, sizeof opt);
  opt.format = MF_FORMAT_SAME;
  opt.scale = -10;
  opt.alpha = 1.0f;
  opt.beta = 1.0f;
  if (status_is(mf_tensor_gemm(ta, tb, NULL, &opt, NULL, &td), MF_OK, "gemm")) {
    check(mf_tensor_to_values(td, MF_F32, y) == MF_OK &&
              equals_rounded(y, exact, 4),
          "gemm values");
    mf_tensor_free(td);
  }
  /* D = 2 A B^T + C */
  opt.alpha = 2.0f;
  for (i = 0; i < 4; ++i) exact[i] = 2.0 * n[i] / 1024.0 + c[i] / 32768.0;
  for (i = 0; i < 4; ++i) want[i] = (float)exact[i];
  if (status_is(mf_tensor_gemm(ta, tb, tc, &opt, NULL, &td), MF_OK,
                "gemm with C")) {
    check(mf_tensor_to_values(td, MF_F32, y) == MF_OK &&
              same_bytes(y, want, sizeof y),
          "2 A B^T + C");
    mf_tensor_free(td);
  }
  mf_tensor_free(ta);
  mf_tensor_free(tb);
  mf_tensor_free(tc);
}

/* blocks of 32: the product of the dequantized values, summed in double, equals
   the product of the library to float32 precision */
static void test_blocks(void) {
  enum { kRows = 6, kCols = 96, kOut = 5 };
  float x[kRows * kCols], w[kOut * kCols], dx[kRows * kCols], dw[kOut * kCols];
  float y[kRows * kOut];
  double exact[kRows * kOut];
  mf_tensor *tx = NULL, *tw = NULL;
  mf_tensor_info info;
  unsigned s = 7u;
  size_t i, r, o, k;
  for (i = 0; i < (size_t)kRows * kCols; ++i) {
    s = s * 1103515245u + 12345u;
    x[i] = ((float)((s >> 8) & 0xFFFF) / 65536.0f - 0.5f) *
           (1.0f + (float)(i / 32 % 5));
  }
  for (i = 0; i < (size_t)kOut * kCols; ++i) {
    s = s * 1103515245u + 12345u;
    w[i] = ((float)((s >> 8) & 0xFFFF) / 65536.0f - 0.5f) * 0.1f;
  }
  if (mf_tensor_from_values(x, MF_F32, kRows, kCols, MF_FORMAT_MF8Q,
                            MF_TENSOR_AUTO_SCALE, 32, &tx) != MF_OK ||
      mf_tensor_from_values(w, MF_F32, kOut, kCols, MF_FORMAT_MF8U,
                            MF_TENSOR_AUTO_SCALE, 32, &tw) != MF_OK) {
    check(0, "blocked operands");
    return;
  }
  check(mf_tensor_get_info(tx, &info) == MF_OK && info.block == 32 &&
            info.format == MF_FORMAT_MF8Q,
        "blocked info");
  mf_tensor_to_values(tx, MF_F32, dx);
  mf_tensor_to_values(tw, MF_F32, dw);
  for (r = 0; r < kRows; ++r)
    for (o = 0; o < kOut; ++o) {
      double sum = 0;
      for (k = 0; k < kCols; ++k)
        sum += (double)dx[r * kCols + k] * (double)dw[o * kCols + k];
      exact[r * kOut + o] = sum;
    }
  check(product_values(tx, tw, kRows, kOut, MF_AUTO, y), "blocked");
  {
    double peak = 0;
    for (i = 0; i < (size_t)kRows * kOut; ++i)
      if (fabs(exact[i]) > peak) peak = fabs(exact[i]);
    /* MF16-A keeps 15 bits of every block: the error is far below 2^-12 of the
       largest sum */
    for (i = 0; i < (size_t)kRows * kOut; ++i)
      if (fabs((double)y[i] - exact[i]) > peak * 0x1p-12) {
        check(0, "blocked product");
        break;
      }
  }
  /* a blocked operand against an unblocked one */
  {
    mf_tensor* plain = NULL;
    mf_tensor* d = NULL;
    mf_tensor_from_values(w, MF_F32, kOut, kCols, MF_FORMAT_MF8U, 0, 0, &plain);
    status_is(mf_tensor_gemm(tx, plain, NULL, NULL, NULL, &d),
              MF_ERROR_ARGUMENT, "block sizes differ");
    mf_tensor_free(plain);
  }
  mf_tensor_free(tx);
  mf_tensor_free(tw);
}

static void test_flags(void) {
  float v[4] = {1.0f, 0.0f, 0.0f, 0.0f}, out[4];
  mf_tensor *t = NULL, *u = NULL;
  mf_tensor_info info;
  v[1] = INFINITY;
  v[2] = -INFINITY;
  v[3] = NAN;
  if (!status_is(
          mf_tensor_from_values(v, MF_F32, 1, 4, MF_FORMAT_MF8U, 0, 0, &t),
          MF_OK, "non-finite values"))
    return;
  mf_tensor_get_info(t, &info);
  check((info.flags & MF_FLAG_OVERFLOW) && (info.flags & MF_FLAG_INVALID),
        "overflow and invalid flags");
  mf_tensor_to_values(t, MF_F32, out);
  check(out[0] == 1.0f && out[1] > 5.0f && out[2] < -5.0f && out[3] == 0.0f,
        "infinity saturates, NaN is zero");
  v[0] = 0.01f;
  v[1] = v[2] = v[3] = 0.0f;
  if (mf_tensor_from_values(v, MF_F32, 1, 4, MF_FORMAT_MF8U, 0, 0, &u) ==
      MF_OK) {
    mf_tensor_get_info(u, &info);
    check((info.flags & MF_FLAG_INEXACT) != 0, "inexact flag");
    mf_tensor_free(u);
  }
  mf_tensor_free(t);
}

static void test_errors(void) {
  const float v[64] = {0};
  mf_tensor *t = NULL, *u = NULL, *d = NULL;
  mf_tensor_info info;
  status_is(mf_tensor_from_values(NULL, MF_F32, 1, 4, MF_FORMAT_MF8U, 0, 0, &t),
            MF_ERROR_ARGUMENT, "values NULL");
  status_is(mf_tensor_from_values(v, MF_F32, 1, 4, MF_FORMAT_MF8U, 0, 0, NULL),
            MF_ERROR_ARGUMENT, "out NULL");
  status_is(mf_tensor_from_values(v, MF_F32, 0, 4, MF_FORMAT_MF8U, 0, 0, &t),
            MF_ERROR_ARGUMENT, "zero rows");
  /* NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange): invalid */
  status_is(mf_tensor_from_values(v, MF_F32, 1, 4, (mf_format)99, 0, 0, &t),
            MF_ERROR_ARGUMENT, "unknown format");
  status_is(mf_tensor_from_values(v, MF_F32, 1, 4, MF_FORMAT_SAME, 0, 0, &t),
            MF_ERROR_ARGUMENT, "MF_FORMAT_SAME is not a tensor format");
  status_is(mf_tensor_from_values(v, MF_F32, 1, 4, MF_FORMAT_MF8U, 161, 0, &t),
            MF_ERROR_ARGUMENT, "scale out of range");
  status_is(mf_tensor_from_values(v, MF_F32, 1, 4, MF_FORMAT_MF8U, 0, 12, &t),
            MF_ERROR_ARGUMENT, "block not a multiple of 8");
  /* NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange): invalid */
  status_is(
      /* NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange) */
      mf_tensor_from_values(v, (mf_dtype)7, 1, 4, MF_FORMAT_MF8U, 0, 0, &t),
      MF_ERROR_ARGUMENT, "unknown element type");
  check(t == NULL, "no tensor after an error");
  status_is(mf_tensor_get_info(NULL, &info), MF_ERROR_ARGUMENT, "info NULL");
  if (mf_tensor_from_values(v, MF_F32, 2, 8, MF_FORMAT_MF8U, 0, 0, &t) ==
          MF_OK &&
      mf_tensor_from_values(v, MF_F32, 2, 16, MF_FORMAT_MF8U, 0, 0, &u) ==
          MF_OK) {
    status_is(mf_tensor_gemm(t, u, NULL, NULL, NULL, &d), MF_ERROR_ARGUMENT,
              "columns differ");
    status_is(mf_tensor_requantize(t, MF_FORMAT_SAME, 0, &d), MF_ERROR_ARGUMENT,
              "requantize to MF_FORMAT_SAME");
    status_is(mf_tensor_requantize(t, MF_FORMAT_MF4U, 200, &d),
              MF_ERROR_ARGUMENT, "requantize scale");
  } else {
    check(0, "error operands");
  }
  mf_tensor_free(t);
  mf_tensor_free(u);
  mf_tensor_free(NULL);
}

/* MF-A activations times an MF tensor: Y = X W^T into MF16-A. `exact`: the
   data is small enough for the sums to be exact in double and float, so the
   output must equal, byte for byte, the MF16-A encoding of the sums. */
static void linear_case(mf_format wf, int block, int xw, int exact,
                        const char* name) {
  enum { kN = 3, kK = 64, kM = 96 };
  float xv[kN * kK], wv[kM * kK], xf[kN * kK], wf_values[kM * kK];
  float sums[kN * kM], decoded[kN * kM];
  double exact_sums[kN * kM], peak = 0;
  const size_t xcs = mf_acts_code_stride(kK, xw),
               xss = mf_acts_scale_stride(kK);
  const size_t ycs = mf_acts_code_stride(kM, 16),
               yss = mf_acts_scale_stride(kM);
  unsigned char *xc = calloc(kN, xcs), *xs = calloc(kN, xss);
  unsigned char *yc = calloc(kN, ycs), *ys = calloc(kN, yss);
  unsigned char *rc = calloc(kN, ycs), *rs = calloc(kN, yss);
  mf_acts_ref x = {xc, xs, kN, kK, xw, MF_AUTO};
  mf_acts_ref y = {yc, ys, kN, kM, 16, 0};
  mf_acts_ref ref = {rc, rs, kN, kM, 16, 0};
  mf_tensor* w = NULL;
  unsigned s = 99u;
  size_t i, n, m, k;
  for (i = 0; i < (size_t)kN * kK; ++i) {
    s = s * 1103515245u + 12345u;
    xv[i] = exact ? (float)((int)((s >> 10) % 33) - 16) / 8.0f
                  : ((float)((s >> 8) & 0xFFFF) / 65536.0f - 0.5f) * 2.0f;
  }
  for (i = 0; i < (size_t)kM * kK; ++i) {
    s = s * 1103515245u + 12345u;
    wv[i] = exact ? (float)((int)((s >> 10) % 13) - 6) / 2.0f
                  : ((float)((s >> 8) & 0xFFFF) / 65536.0f - 0.5f) * 0.6f;
  }
  if (mf_acts_from_values(xv, MF_F32, &x, NULL) != MF_OK ||
      mf_acts_to_values(&x, MF_F32, xf, NULL) != MF_OK ||
      mf_tensor_from_values(wv, MF_F32, kM, kK, wf, MF_TENSOR_AUTO_SCALE, block,
                            &w) != MF_OK ||
      mf_tensor_to_values(w, MF_F32, wf_values) != MF_OK) {
    check(0, name);
    goto done;
  }
  for (n = 0; n < kN; ++n)
    for (m = 0; m < kM; ++m) {
      double sum = 0;
      for (k = 0; k < kK; ++k)
        sum += (double)xf[n * kK + k] * (double)wf_values[m * kK + k];
      exact_sums[n * kM + m] = sum;
      sums[n * kM + m] = (float)sum;
      if (fabs(sum) > peak) peak = fabs(sum);
    }
  if (exact) {
    int representable = 1;
    for (i = 0; i < (size_t)kN * kM; ++i)
      if ((double)sums[i] != exact_sums[i]) representable = 0;
    check(representable, "the sums are exact in float");
    check(mf_tensor_linear(w, &x, &y, 0, NULL) == MF_OK, name);
    ref.kx = 0;
    check(mf_acts_from_values(sums, MF_F32, &ref, NULL) == MF_OK &&
              memcmp(yc, rc, kN * ycs) == 0 && memcmp(ys, rs, kN * yss) == 0,
          "MF-A x MF tensor equals the MF16-A encoding of the exact sums");
  }
  /* any ko, and MF_AUTO: the values are those of the sums to the resolution of
     MF16-A, and nothing saturates */
  {
    int ok = 1;
    check(mf_tensor_linear(w, &x, &y, MF_AUTO, NULL) == MF_OK, name);
    check(mf_acts_to_values(&y, MF_F32, decoded, NULL) == MF_OK, name);
    for (i = 0; i < (size_t)kN * kM; ++i)
      if (fabs((double)decoded[i] - exact_sums[i]) > peak * 0x1p-10) ok = 0;
    check(ok, "values of MF_AUTO");
  }
done:
  mf_tensor_free(w);
  free(xc);
  free(xs);
  free(yc);
  free(ys);
  free(rc);
  free(rs);
}

static void test_linear(void) {
  const int widths[2] = {8, 16};
  int i;
  for (i = 0; i < 2; ++i) {
    linear_case(MF_FORMAT_MF4U, 0, widths[i], 1, "MF4-U weights, exact");
    linear_case(MF_FORMAT_MF4U, 0, widths[i], 0, "MF4-U weights");
    linear_case(MF_FORMAT_MF6Q, 0, widths[i], 0, "MF6-Q weights");
    linear_case(MF_FORMAT_MF8Q, 32, widths[i], 0, "MF8-Q blocks of 32");
    linear_case(MF_FORMAT_MF8U, 8, widths[i], 0, "MF8-U blocks of 8");
    linear_case(MF_FORMAT_MF16U, 0, widths[i], 0, "MF16-U weights");
  }
  {
    const float v[64] = {0};
    unsigned char c[128] = {0}, sc[16] = {0}, yc[64] = {0}, ys[16] = {0};
    mf_acts_ref x = {c, sc, 1, 64, 16, 0}, y = {yc, ys, 1, 2, 16, 0};
    mf_tensor *w = NULL, *w32 = NULL, *blocked = NULL;
    mf_options options = {MF_DEVICE_CUDA, MF_KERNEL_AUTO, 0, NULL};
    mf_tensor_from_values(v, MF_F32, 2, 64, MF_FORMAT_MF4U, 0, 0, &w);
    mf_tensor_from_values(v, MF_F32, 2, 32, MF_FORMAT_MF4U, 0, 0, &w32);
    mf_tensor_from_values(v, MF_F32, 2, 64, MF_FORMAT_MF4U, 0, 32, &blocked);
    status_is(mf_tensor_linear(w, &x, &y, 0, NULL), MF_OK, "zero operands");
    status_is(mf_tensor_linear(w32, &x, &y, 0, NULL), MF_ERROR_ARGUMENT,
              "linear: columns differ");
    y.width = 8;
    status_is(mf_tensor_linear(w, &x, &y, 0, NULL), MF_ERROR_ARGUMENT,
              "linear: y is MF16-A");
    y.width = 16;
    y.cols = 3;
    status_is(mf_tensor_linear(w, &x, &y, 0, NULL), MF_ERROR_ARGUMENT,
              "linear: y shape");
    y.cols = 2;
    status_is(mf_tensor_linear(w, &x, &y, 100000, NULL), MF_ERROR_ARGUMENT,
              "linear: ko range");
    status_is(mf_tensor_linear(blocked, &x, &y, 0, &options),
              MF_ERROR_NOT_BUILT, "linear: blocks run on the CPU only");
    status_is(mf_tensor_linear(NULL, &x, &y, 0, NULL), MF_ERROR_ARGUMENT,
              "linear: w NULL");
    mf_tensor_free(blocked);
    mf_tensor_free(w);
    mf_tensor_free(w32);
  }
}

int main(void) {
  float probe = 0;
  mf_tensor* t = NULL;
  const mf_status s =
      mf_tensor_from_values(&probe, MF_F32, 1, 1, MF_FORMAT_MF8U, 0, 0, &t);
  if (s == MF_ERROR_NOT_BUILT) {
    printf("MF tensors: not available on this CPU, skipped\n");
    return 0;
  }
  mf_tensor_free(t);
  test_round_trip();
  test_product();
  test_blocks();
  test_linear();
  test_flags();
  test_errors();
  printf("%d cases, %d failed\n", cases, fails);
  return fails != 0;
}
