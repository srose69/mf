/* SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial */
/* Copyright 2026 Ivan K. (Simple Rose) */
/* The C interface from C: the encoders, the product on the CPU (and on a CUDA
   device if there is one) against the scalar reference, the decoded values
   against the codes, the byte round trip of the tensors, and the errors of
   invalid calls. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mf/mf.h"

typedef struct {
  int fails, cases;
} counters;
static counters* tally(void) {
  static counters c;
  return &c;
}
static void check(int ok, const char* what) {
  counters* c = tally();
  ++c->cases;
  if (!ok) {
    ++c->fails;
    printf("FAIL %s (%s)\n", what, mf_last_error());
  }
}
/* the values of two float buffers are equal bit for bit (also for -0 and NaN)
 */
static int same_bits(const float* a, const float* b, size_t n) {
  size_t i;
  for (i = 0; i < n; ++i) {
    uint32_t x, y;
    memcpy(&x, &a[i], sizeof x);
    memcpy(&y, &b[i], sizeof y);
    if (x != y) return 0;
  }
  return 1;
}

int main(void) {
  const size_t M = 70, N = 5, K = 256;
  float* W = malloc(sizeof(float) * M * K);
  float* X = malloc(sizeof(float) * N * K);
  unsigned s = 12345u;
  size_t i;
  for (i = 0; i < M * K; ++i) {
    s = s * 1103515245u + 12345u;
    W[i] = ((float)((s >> 8) & 0xFFFF) / 65536.0f - 0.5f) *
           (1.0f + (float)(i / K % 7));
  }
  for (i = 0; i < N * K; ++i) {
    s = s * 1103515245u + 12345u;
    X[i] = ((float)((s >> 8) & 0xFFFF) / 65536.0f - 0.5f) * 3.0f;
  }
  printf("libmf %s, CUDA %s\n", mf_version(), mf_has_cuda() ? "yes" : "no");
  {
    mf_weights* w = NULL;
    mf_weights_info wi;
    int af;
    check(mf_weights_encode_f32(W, M, K, 4, 16, MF_LAYOUT_DWORD, MF_PROFILE_U,
                                NULL, &w) == MF_OK,
          "encode the weights");
    check(mf_weights_get_info(w, &wi) == MF_OK && wi.width == 4 &&
              wi.block == 16 && wi.rows == M && wi.cols == K && wi.q >= 3 &&
              wi.q <= 16,
          "weights info");
    for (af = 0; af < 2; ++af) { /* MF8-A, then MF16-A activations */
      mf_acts* x = NULL;
      mf_acts_info xi;
      int dev, fmt;
      check(mf_acts_encode_f32(X, N, K, af ? MF_ACTS_MF16A : MF_ACTS_MF8A,
                               &x) == MF_OK,
            "encode the activations");
      check(mf_acts_get_info(x, &xi) == MF_OK && xi.rows == N && xi.cols == K &&
                xi.width == (af ? 16 : 8),
            "activations info");
      for (fmt = 0; fmt < 2; ++fmt)
        for (dev = 0; dev < 1 + (mf_has_cuda() && !af);
             ++dev) { /* the device takes MF8-A only */
          const size_t nc = fmt ? N * mf_mf16a_ystride(M) : M * N,
                       ns = fmt ? N * mf_mf16a_sstride(M) : 1;
          uint16_t* c0 = calloc(nc, 2);
          uint16_t* c1 = calloc(nc, 2);
          uint8_t* s0 = calloc(ns, 1);
          uint8_t* s1 = calloc(ns, 1);
          int64_t* h0 = calloc(M * N, 8);
          int64_t* h1 = calloc(M * N, 8);
          uint64_t* l0 = calloc(M * N, 8);
          uint64_t* l1 = calloc(M * N, 8);
          float* v = calloc(M * N, 4);
          float* v2 = calloc(M * N, 4);
          mf_output ref, got;
          mf_options ro, go;
          int ok;
          memset(&ref, 0, sizeof ref);
          memset(&ro, 0, sizeof ro);
          ref.format = (mf_output_format)fmt;
          ref.ko = mf_suggest_ko(w, x, ref.format);
          ref.codes = c0;
          ref.scales = fmt ? s0 : NULL;
          ref.exact_hi = h0;
          ref.exact_lo = l0;
          ro.kernel = MF_KERNEL_REFERENCE;
          got = ref;
          got.codes = c1;
          got.scales = fmt ? s1 : NULL;
          got.exact_hi = h1;
          got.exact_lo = l1;
          got.values = v;
          go = ro;
          go.kernel = MF_KERNEL_AUTO;
          go.device = dev ? MF_DEVICE_CUDA : MF_DEVICE_CPU;
          ok = mf_gemm(w, x, &ref, &ro) == MF_OK &&
               mf_gemm(w, x, &got, &go) == MF_OK;
          ok = ok && memcmp(c0, c1, nc * 2) == 0 &&
               (!fmt || memcmp(s0, s1, ns) == 0) &&
               memcmp(h0, h1, M * N * 8) == 0 && memcmp(l0, l1, M * N * 8) == 0;
          check(ok,
                fmt ? (dev ? "MF16-A on the CUDA device against the reference"
                           : "MF16-A on the CPU against the reference")
                    : (dev ? "MF16 on the CUDA device against the reference"
                           : "MF16 on the CPU against the reference"));
          check((fmt ? mf_decode_mf16a(c1, s1, M, N, ref.ko, v2)
                     : mf_decode_mf16(c1, M, N, ref.ko, v2)) == MF_OK &&
                    same_bits(v, v2, M * N),
                "values against the decoded codes");
          {
            double e = 0, r = 0;
            float* wd = malloc(sizeof(float) * M * K);
            float* xd = malloc(sizeof(float) * N * K);
            size_t m, n, k;
            mf_weights_decode(w, wd);
            mf_acts_decode(x, xd);
            for (n = 0; n < N; ++n)
              for (m = 0; m < M; ++m) {
                double y = 0;
                for (k = 0; k < K; ++k)
                  y += (double)wd[m * K + k] * xd[n * K + k];
                e += (y - v[n * M + m]) * (y - v[n * M + m]);
                r += y * y;
              }
            check(e <= r * 1e-7,
                  "the outputs against the product of the decoded operands");
            free(wd);
            free(xd);
          }
          free(c0);
          free(c1);
          free(s0);
          free(s1);
          free(h0);
          free(h1);
          free(l0);
          free(l1);
          free(v);
          free(v2);
        }
      { /* the bytes of a tensor load back to the same tensor */
        size_t n1 = 0, n2 = 0;
        const void* b1 = mf_weights_bytes(w, &n1);
        mf_weights* w2 = NULL;
        mf_acts* x2 = NULL;
        const void* b2;
        check(mf_weights_load(b1, n1, &w2) == MF_OK &&
                  (b2 = mf_weights_bytes(w2, &n2)) != NULL && n1 == n2 &&
                  memcmp(b1, b2, n1) == 0,
              "weights: bytes round trip");
        b1 = mf_acts_bytes(x, &n1);
        check(mf_acts_load(b1, n1, &x2) == MF_OK &&
                  (b2 = mf_acts_bytes(x2, &n2)) != NULL && n1 == n2 &&
                  memcmp(b1, b2, n1) == 0,
              "activations: bytes round trip");
        check(mf_weights_load(b1, n1, &w2) == MF_ERROR_FORMAT &&
                  strlen(mf_last_error()) > 0,
              "weights: activation bytes are refused");
        mf_weights_free(w2);
        mf_acts_free(x2);
      }
      mf_acts_free(x);
    }
    mf_weights_free(w);
  }
  { /* invalid calls */
    mf_weights* w = NULL;
    mf_acts* x = NULL;
    mf_output y;
    memset(&y, 0, sizeof y);
    check(mf_weights_encode_f32(W, M, K, 5, 16, MF_LAYOUT_DWORD, MF_PROFILE_U,
                                NULL, &w) == MF_ERROR_ARGUMENT,
          "width 5 is refused");
    check(mf_weights_encode_f32(W, M, K, 4, 24, MF_LAYOUT_DWORD, MF_PROFILE_U,
                                NULL, &w) == MF_ERROR_ARGUMENT,
          "a block that does not divide cols is refused");
    check(mf_acts_encode_f32(X, N, 40, MF_ACTS_MF8A, &x) == MF_ERROR_ARGUMENT,
          "MF8-A with cols % 32 != 0 is refused");
    check(mf_acts_encode_f32(X, N, 40, MF_ACTS_MF16A, &x) == MF_ERROR_ARGUMENT,
          "MF16-A with cols % 32 != 0 is refused");
    check(mf_acts_encode_f32(X, N, 32, (mf_acts_format)7, &x) ==
              MF_ERROR_ARGUMENT,
          "an unknown activation format is refused");
    W[3] = NAN;
    check(mf_weights_encode_f32(W, M, K, 4, 16, MF_LAYOUT_DWORD, MF_PROFILE_U,
                                NULL, &w) == MF_ERROR_ARGUMENT,
          "a NaN weight is refused");
    W[3] = 0;
    check(mf_gemm(NULL, NULL, &y, NULL) == MF_ERROR_ARGUMENT,
          "null tensors are refused");
    check(mf_weights_encode_f32(W, M, K, 6, 32, MF_LAYOUT_DWORD, MF_PROFILE_Q,
                                NULL, &w) == MF_OK &&
              mf_acts_encode_f32(X, N, K - 32, MF_ACTS_MF16A, &x) == MF_OK &&
              mf_gemm(w, x, &y, NULL) == MF_ERROR_ARGUMENT,
          "operands of different cols are refused");
    mf_weights_free(w);
    mf_acts_free(x);
  }
  free(W);
  free(X);
  printf("C interface: %d cases, %s (%d failures)\n", tally()->cases,
         tally()->fails ? "FAILED" : "OK", tally()->fails);
  return tally()->fails != 0;
}
