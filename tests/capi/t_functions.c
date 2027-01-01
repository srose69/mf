/* SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial */
/* Copyright 2026 Ivan K. (Simple Rose) */
/* The functions of a layer on MF-A tensors through the C interface: every
   function on the CPU and, with a CUDA device, on it, with the output scale
   chosen (MF_AUTO) and given; the codes, the scale bytes, the exponent and the
   flags of the device must be those of the CPU. The flags of the domain errors
   and the errors of invalid calls. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mf/mf.h"
#ifdef MF_TEST_CUDA
#include <cuda_runtime.h>
#endif

#define ROWS 24
#define COLS 288
#define N ((size_t)ROWS * COLS)

/* The counters of the test. */
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
static int fails, cases;

static void check(int ok, const char* what, const char* name) {
  ++cases;
  if (!ok) {
    ++fails;
    printf("FAIL %s %s (%s)\n", name, what, mf_last_error());
  }
}

static const mf_options kCpu = {MF_DEVICE_CPU, MF_KERNEL_AUTO, 0, NULL};
#ifdef MF_TEST_CUDA
static const mf_options kCuda = {MF_DEVICE_CUDA, MF_KERNEL_AUTO, 0, NULL};
#endif

/* An MF-A tensor in host memory; `dev` is its copy on the device (its buffers
   are those of `dev`). */
typedef struct {
  mf_acts_ref host, dev;
  size_t codes, scales; /* bytes */
} tensor;

static tensor make(size_t rows, size_t cols, int width) {
  tensor t;
  memset(&t, 0, sizeof t);
  t.codes = rows * mf_acts_code_stride(cols, width);
  t.scales = rows * mf_acts_scale_stride(cols);
  t.host.codes = calloc(t.codes, 1);
  t.host.scales = calloc(t.scales, 1);
  t.host.rows = rows;
  t.host.cols = cols;
  t.host.width = width;
  t.dev = t.host;
#ifdef MF_TEST_CUDA
  if (mf_has_cuda()) {
    void* scales = NULL;
    cudaMalloc(&t.dev.codes, t.codes);
    cudaMalloc(&scales, t.scales);
    t.dev.scales = scales;
  }
#endif
  return t;
}

/* Copies the host buffers to the device. */
static void upload(const tensor* t) {
#ifdef MF_TEST_CUDA
  if (mf_has_cuda()) {
    cudaMemcpy(t->dev.codes, t->host.codes, t->codes, cudaMemcpyHostToDevice);
    cudaMemcpy(t->dev.scales, t->host.scales, t->scales,
               cudaMemcpyHostToDevice);
  }
#else
  (void)t;
#endif
}

static tensor encode(const float* values, size_t rows, size_t cols, int width) {
  tensor t = make(rows, cols, width);
  t.host.kx = MF_AUTO;
  check(mf_acts_from_values(values, MF_F32, &t.host, &kCpu) == MF_OK, "",
        "encode");
  t.dev.kx = t.host.kx;
  upload(&t);
  return t;
}

static void release(tensor* t) {
#ifdef MF_TEST_CUDA
  if (mf_has_cuda()) {
    cudaFree(t->dev.codes);
    cudaFree(t->dev.scales);
  }
#endif
  free(t->host.codes);
  free(t->host.scales);
}

typedef mf_status (*unary)(const mf_acts_ref*, mf_acts_ref*, int, unsigned*,
                           const mf_options*);
typedef mf_status (*binary)(const mf_acts_ref*, const mf_acts_ref*,
                            mf_acts_ref*, int, unsigned*, const mf_options*);

/* One of the entries: of one tensor, of two, or RMSNorm (neither). */
typedef struct {
  const char* name;
  unary one;
  binary two;
} function;

static mf_status run(const function* f, const mf_acts_ref* x,
                     const mf_acts_ref* x2, mf_acts_ref* y, int ko,
                     unsigned* flags, const mf_options* options) {
  if (f->one != NULL) return f->one(x, y, ko, flags, options);
  if (f->two != NULL) return f->two(x, x2, y, ko, flags, options);
  return mf_rmsnorm(x, x2, 10737u, -30, y, ko, flags, options);
}

/* Runs the function on the CPU and on the device and compares; returns the
   output scale of the CPU. */
static int compare(const function* f, const tensor* x, const tensor* x2,
                   int ko) {
  tensor y = make(x->host.rows, x->host.cols, 16);
  unsigned flags = 99;
  int chosen;
  check(run(f, &x->host, &x2->host, &y.host, ko, &flags, &kCpu) == MF_OK,
        "on the CPU", f->name);
  chosen = y.host.kx;
  check(ko == MF_AUTO || chosen == ko, "the output scale", f->name);
#ifdef MF_TEST_CUDA
  if (mf_has_cuda()) {
    unsigned device_flags = 99;
    uint8_t* codes = malloc(y.codes);
    uint8_t* scales = malloc(y.scales);
    check(run(f, &x->dev, &x2->dev, &y.dev, ko, &device_flags, &kCuda) == MF_OK,
          "on the device", f->name);
    cudaMemcpy(codes, y.dev.codes, y.codes, cudaMemcpyDeviceToHost);
    cudaMemcpy(scales, y.dev.scales, y.scales, cudaMemcpyDeviceToHost);
    check(y.dev.kx == chosen && device_flags == flags &&
              memcmp(codes, y.host.codes, y.codes) == 0 &&
              memcmp(scales, y.host.scales, y.scales) == 0,
          "the device matches", f->name);
    free(codes);
    free(scales);
  }
#endif
  release(&y);
  return chosen;
}

static void check_cache(const tensor* x, tensor* y) {
#ifdef MF_TEST_CUDA
  if (!mf_has_cuda()) return;
  for (int pass = 0; pass < 2; ++pass) {
    cudaStream_t stream = NULL;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) !=
        cudaSuccess) {
      check(0, "create stream", "cache");
      return;
    }
    mf_options options = kCuda;
    options.stream = stream;
    check(mf_sigmoid(&x->dev, &y->dev, -16, NULL, &options) == MF_OK,
          "enqueue on a transient stream", "cache");
    check(cudaStreamDestroy(stream) == cudaSuccess, "destroy stream", "cache");
    check(mf_cuda_trim_cache(options.cuda_device) == MF_OK &&
              mf_cuda_trim_cache(options.cuda_device) == MF_OK,
          "trim after destroying the stream and trim again", "cache");
    check(mf_sigmoid(&x->host, &y->host, -16, NULL, NULL) == MF_OK,
          "host result", "cache");
    uint8_t* codes = malloc(y->codes);
    uint8_t* scales = malloc(y->scales);
    check(codes != NULL && scales != NULL &&
              cudaMemcpy(codes, y->dev.codes, y->codes,
                         cudaMemcpyDeviceToHost) == cudaSuccess &&
              cudaMemcpy(scales, y->dev.scales, y->scales,
                         cudaMemcpyDeviceToHost) == cudaSuccess &&
              memcmp(codes, y->host.codes, y->codes) == 0 &&
              memcmp(scales, y->host.scales, y->scales) == 0,
          "trim waits for the correct result on the destroyed stream", "cache");
    free(codes);
    free(scales);
  }
  check(mf_cuda_trim_cache(-1) == MF_ERROR_CUDA, "invalid device", "cache");
  cudaStream_t stream = NULL;
  cudaGraph_t graph = NULL;
  if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
      cudaSuccess) {
    mf_options options = kCuda;
    options.stream = stream;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) ==
        cudaSuccess) {
      check(mf_sigmoid(&x->dev, &y->dev, -16, NULL, &options) == MF_ERROR_CUDA,
            "a captured graph cannot retain a cache pointer", "cache");
      check(cudaStreamEndCapture(stream, &graph) == cudaSuccess,
            "rejection leaves capture valid", "cache");
      if (graph != NULL) cudaGraphDestroy(graph);
    } else {
      check(0, "begin capture", "cache");
    }
    cudaStreamDestroy(stream);
  } else {
    check(0, "create capture stream", "cache");
  }
#else
  (void)x;
  (void)y;
  check(mf_cuda_trim_cache(0) == MF_ERROR_NOT_BUILT, "CPU-only build", "cache");
#endif
}

int main(void) {
  static const function kFunctions[] = {
      {"sigmoid", mf_sigmoid, NULL}, {"tanh", mf_tanh, NULL},
      {"gelu", mf_gelu, NULL},       {"exp2", mf_exp2, NULL},
      {"exp", mf_exp, NULL},         {"log2", mf_log2, NULL},
      {"sqrt", mf_sqrt, NULL},       {"rsqrt", mf_rsqrt, NULL},
      {"silu", mf_silu, NULL},       {"softmax", mf_softmax, NULL},
      {"pow", NULL, mf_pow},         {"div", NULL, mf_div},
      {"swiglu", NULL, mf_swiglu},   {"rmsnorm", NULL, NULL}};
  static float x[N], b[N], gain[COLS];
  unsigned s = 777u;
  size_t i, f;
  int width;
  for (i = 0; i < N; ++i) {
    s = s * 1103515245u + 12345u;
    /* Both signs and zeros: every domain and its errors. */
    x[i] = i % 31 == 0 ? 0.0f
                       : ((float)((s >> 8) & 0xFFFF) / 65536.0f - 0.45f) * 4.0f;
    s = s * 1103515245u + 12345u;
    b[i] = 0.5f + (float)((s >> 8) & 0xFFFF) / 65536.0f * 1.5f;
  }
  for (i = 0; i < COLS; ++i) {
    s = s * 1103515245u + 12345u;
    gain[i] = 0.5f + (float)((s >> 8) & 0xFFFF) / 65536.0f;
  }
  printf("libmf %s, CUDA %s\n", mf_version(), mf_has_cuda() ? "yes" : "no");
  check(MF_VERSION_MAJOR >= 3 && strcmp(mf_version(), MF_VERSION_STRING) == 0,
        "installed C header matches the library", "version");
  for (width = 8; width <= 16; width += 8) {
    tensor tx = encode(x, ROWS, COLS, width);
    tensor tb = encode(b, ROWS, COLS, 24 - width);
    tensor tg = encode(gain, 1, COLS, 24 - width);
    for (f = 0; f < sizeof kFunctions / sizeof kFunctions[0]; ++f) {
      const function* fn = &kFunctions[f];
      const int rms = fn->one == NULL && fn->two == NULL;
      const tensor* second = rms ? &tg : &tb;
      const int chosen = compare(fn, &tx, second, MF_AUTO);
      compare(fn, &tx, second, chosen - 9);
      compare(fn, &tx, second, chosen + 24);
    }
    /* The flags of the domain errors: x has negative values and zeros. */
    {
      tensor y = make(ROWS, COLS, 16);
      tensor zero;
      unsigned flags = 0;
      static const float zeros[N];
      check(mf_log2(&tx.host, &y.host, 0, &flags, NULL) == MF_OK &&
                flags == (MF_FLAG_INVALID | MF_FLAG_OVERFLOW),
            "flags", "log2");
      check(mf_sqrt(&tx.host, &y.host, 0, &flags, NULL) == MF_OK &&
                flags == MF_FLAG_INVALID,
            "flags", "sqrt");
      zero = encode(zeros, ROWS, COLS, width);
      check(mf_rsqrt(&zero.host, &y.host, 0, &flags, NULL) == MF_OK &&
                flags == MF_FLAG_OVERFLOW,
            "flags", "rsqrt of zero");
      release(&zero);
      release(&y);
    }
    release(&tx);
    release(&tb);
    release(&tg);
  }
  /* The errors of invalid calls. */
  {
    tensor a = encode(b, ROWS, COLS, 16), y = make(ROWS, COLS + 32, 16);
    unsigned flags = 0;
    check(mf_sigmoid(&a.host, &y.host, 0, &flags, NULL) == MF_ERROR_ARGUMENT,
          "y of another shape", "sigmoid");
    check(mf_sigmoid(NULL, &y.host, 0, &flags, NULL) == MF_ERROR_ARGUMENT,
          "x NULL", "sigmoid");
    check(mf_pow(&a.host, NULL, &a.host, 0, &flags, NULL) == MF_ERROR_ARGUMENT,
          "x2 NULL", "pow");
    check(mf_rmsnorm(&a.host, &a.host, 1u, -30, &a.host, 0, &flags, NULL) ==
              MF_ERROR_ARGUMENT,
          "a gain of many rows", "rmsnorm");
    release(&a);
    release(&y);
  }
  {
    tensor x0 = encode(b, ROWS, COLS, 16), y = make(ROWS, COLS, 16);
    check(
        mf_sigmoid(&x0.host, &y.host, 32768, NULL, NULL) == MF_ERROR_ARGUMENT &&
            mf_add(&x0.host, &x0.host, &y.host, -32769, NULL) ==
                MF_ERROR_ARGUMENT,
        "fixed ko outside the 16-bit range", "exponents");
    check_cache(&x0, &y);
    release(&x0);
    release(&y);
  }
  printf("C interface, the functions: %d checks, %s (%d failures)\n", cases,
         fails == 0 ? "OK" : "FAILED", fails);
  return fails != 0;
}
