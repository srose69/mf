// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// mf_tensor_linear on a CUDA device (mf/mf.h): MF-A tensors in device memory
// times the MF tensors of every width and profile. The output (codes, scale
// bytes and exponent) equals byte for byte that of the CPU, for a given output
// exponent and for MF_AUTO, at shapes with partial groups of rows. A tensor
// with blocks is refused on the device. Run on one device:
// CUDA_VISIBLE_DEVICES=<id>.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "mf/mf.h"

namespace {

// The counters of the test.
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
size_t fails = 0, cases = 0;

void Check(bool ok, const char* what) {
  ++cases;
  if (!ok && ++fails <= 20) {
    std::printf("FAIL %s (%s)\n", what, mf_last_error());
  }
}

// Device memory of `bytes` bytes, zeroed.
class DeviceBuffer {
 public:
  explicit DeviceBuffer(size_t bytes) : bytes_(bytes) {
    if (cudaMalloc(&data_, bytes) != cudaSuccess) {
      data_ = nullptr;
    } else {
      cudaMemset(data_, 0, bytes);
    }
  }
  ~DeviceBuffer() { cudaFree(data_); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&&) = delete;
  DeviceBuffer& operator=(DeviceBuffer&&) = delete;

  [[nodiscard]] void* data() const { return data_; }
  [[nodiscard]] bool ok() const { return data_ != nullptr; }

  void Upload(const void* host) {
    cudaMemcpy(data_, host, bytes_, cudaMemcpyHostToDevice);
  }
  void Download(void* host) const {
    cudaMemcpy(host, data_, bytes_, cudaMemcpyDeviceToHost);
  }

 private:
  void* data_ = nullptr;
  size_t bytes_;
};

// An MF-A tensor in host memory.
struct HostActs {
  // ref is filled in the body.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
  HostActs(size_t rows, size_t cols, int width)
      : code_bytes(rows * mf_acts_code_stride(cols, width)),
        scale_bytes(rows * mf_acts_scale_stride(cols)),
        codes(code_bytes),
        scales(scale_bytes) {
    ref.codes = codes.data();
    ref.scales = scales.data();
    ref.rows = rows;
    ref.cols = cols;
    ref.width = width;
    ref.kx = MF_AUTO;
  }

  size_t code_bytes, scale_bytes;
  std::vector<unsigned char> codes, scales;
  mf_acts_ref ref;
};

// Compares mf_tensor_linear on the device with that on the CPU: `w` of
// `format` (rows m x cols k) times n rows of activations of `act_width` bits.
void LinearCase(mf_format format, int act_width, size_t n, size_t k, size_t m,
                int ko, const char* name) {
  std::mt19937 g(unsigned(format) * 977u + unsigned(act_width) + unsigned(n));
  std::normal_distribution<float> normal;
  std::vector<float> xv(n * k), wv(m * k);
  for (float& v : xv) v = normal(g);
  for (float& v : wv) v = normal(g) * 0.1f;
  HostActs x(n, k, act_width);
  mf_tensor* w = nullptr;
  Check(mf_acts_from_values(xv.data(), MF_F32, &x.ref, nullptr) == MF_OK &&
            mf_tensor_from_values(wv.data(), MF_F32, m, k, format,
                                  MF_TENSOR_AUTO_SCALE, 0, &w) == MF_OK,
        name);
  if (w == nullptr) return;

  HostActs host_y(n, m, 16);
  host_y.ref.kx = 0;
  Check(mf_tensor_linear(w, &x.ref, &host_y.ref, ko, nullptr) == MF_OK, name);

  DeviceBuffer x_codes(x.code_bytes), x_scales(x.scale_bytes);
  const DeviceBuffer y_codes(host_y.code_bytes), y_scales(host_y.scale_bytes);
  Check(x_codes.ok() && x_scales.ok() && y_codes.ok() && y_scales.ok(), name);
  x_codes.Upload(x.codes.data());
  x_scales.Upload(x.scales.data());
  mf_acts_ref device_x = x.ref;
  device_x.codes = x_codes.data();
  device_x.scales = static_cast<unsigned char*>(x_scales.data());
  mf_acts_ref device_y = host_y.ref;
  device_y.codes = y_codes.data();
  device_y.scales = static_cast<unsigned char*>(y_scales.data());
  device_y.kx = 0;
  const mf_options options = {MF_DEVICE_CUDA, MF_KERNEL_AUTO, 0, nullptr};
  Check(mf_tensor_linear(w, &device_x, &device_y, ko, &options) == MF_OK, name);
  cudaDeviceSynchronize();

  std::vector<unsigned char> codes(host_y.code_bytes),
      scales(host_y.scale_bytes);
  y_codes.Download(codes.data());
  y_scales.Download(scales.data());
  Check(codes == host_y.codes && scales == host_y.scales &&
            device_y.kx == host_y.ref.kx,
        name);
  mf_tensor_free(w);
}

// Checks that a tensor with blocks is refused on the device.
void CheckBlocks() {
  std::vector<float> v(size_t{2} * 64, 0.5f);
  mf_tensor* w = nullptr;
  Check(mf_tensor_from_values(v.data(), MF_F32, 2, 64, MF_FORMAT_MF4U, 0, 32,
                              &w) == MF_OK,
        "blocked tensor");
  const HostActs x(1, 64, 16);
  HostActs y(1, 2, 16);
  y.ref.kx = 0;
  const mf_options options = {MF_DEVICE_CUDA, MF_KERNEL_AUTO, 0, nullptr};
  Check(mf_tensor_linear(w, &x.ref, &y.ref, 0, &options) == MF_ERROR_NOT_BUILT,
        "blocks run on the CPU only");
  mf_tensor_free(w);
}

// Fills `v` with normal values of the scale `sigma`.
void Fill(std::vector<float>& v, unsigned seed, float sigma) {
  std::mt19937 g(seed);
  std::normal_distribution<float> normal;
  for (float& x : v) x = normal(g) * sigma;
}

// Compares mf_tensor_gemm and mf_tensor_gemm_acts on the device with the CPU:
// A (m x k, format fa) times B (n x k, format fb), blocks of `block`: the same
// tensor (format, exponent, flags, values) and the same values in every type.
void ProductCase(mf_format fa, mf_format fb, size_t m, size_t n, size_t k,
                 int block, const char* name) {
  std::vector<float> av(m * k), bv(n * k);
  Fill(av, unsigned(fa) * 31u + unsigned(m), 1.0f);
  Fill(bv, unsigned(fb) * 17u + unsigned(n), 0.3f);
  mf_tensor *a = nullptr, *b = nullptr;
  Check(mf_tensor_from_values(av.data(), MF_F32, m, k, fa, MF_TENSOR_AUTO_SCALE,
                              block, &a) == MF_OK &&
            mf_tensor_from_values(bv.data(), MF_F32, n, k, fb,
                                  MF_TENSOR_AUTO_SCALE, block, &b) == MF_OK,
        name);
  if (a == nullptr || b == nullptr) return;
  const mf_options options = {MF_DEVICE_CUDA, MF_KERNEL_AUTO, 0, nullptr};
  const mf_tensor_gemm_options gemm = {MF_FORMAT_MF16U, -4, 1.0f, 1.0f};
  for (const mf_tensor_gemm_options* g :
       {static_cast<const mf_tensor_gemm_options*>(nullptr), &gemm}) {
    mf_tensor *host = nullptr, *device = nullptr;
    Check(mf_tensor_gemm(a, b, nullptr, g, nullptr, &host) == MF_OK &&
              mf_tensor_gemm(a, b, nullptr, g, &options, &device) == MF_OK,
          name);
    if (host == nullptr || device == nullptr) continue;
    mf_tensor_info host_info, device_info;
    std::vector<float> host_values(m * n), device_values(m * n);
    Check(mf_tensor_get_info(host, &host_info) == MF_OK &&
              mf_tensor_get_info(device, &device_info) == MF_OK &&
              host_info.format == device_info.format &&
              host_info.scale == device_info.scale &&
              host_info.flags == device_info.flags &&
              mf_tensor_to_values(host, MF_F32, host_values.data()) == MF_OK &&
              mf_tensor_to_values(device, MF_F32, device_values.data()) ==
                  MF_OK &&
              host_values == device_values,
          name);
    mf_tensor_free(host);
    mf_tensor_free(device);
  }
  // The product as MF16-A: the buffers of the CPU in host memory, those of the
  // device in device memory; the same codes, scale bytes and exponent.
  for (const int ko : {MF_AUTO, -6}) {
    HostActs host_y(m, n, 16);
    host_y.ref.kx = 0;
    const DeviceBuffer y_codes(host_y.code_bytes), y_scales(host_y.scale_bytes);
    mf_acts_ref device_y = host_y.ref;
    device_y.codes = y_codes.data();
    device_y.scales = static_cast<unsigned char*>(y_scales.data());
    Check(mf_tensor_gemm_acts(a, b, &host_y.ref, ko, nullptr) == MF_OK &&
              mf_tensor_gemm_acts(a, b, &device_y, ko, &options) == MF_OK,
          name);
    cudaDeviceSynchronize();
    std::vector<unsigned char> codes(host_y.code_bytes),
        scales(host_y.scale_bytes);
    y_codes.Download(codes.data());
    y_scales.Download(scales.data());
    Check(codes == host_y.codes && scales == host_y.scales &&
              device_y.kx == host_y.ref.kx,
          name);
  }
  mf_tensor_free(a);
  mf_tensor_free(b);
}

// Checks what the device does not do: a C, an alpha other than 1, a block size
// that is not a multiple of 32.
void CheckProductErrors() {
  std::vector<float> v(size_t{4} * 64, 0.5f);
  mf_tensor *a = nullptr, *blocked = nullptr, *d = nullptr;
  Check(mf_tensor_from_values(v.data(), MF_F32, 4, 64, MF_FORMAT_MF8U, 0, 0,
                              &a) == MF_OK &&
            mf_tensor_from_values(v.data(), MF_F32, 4, 64, MF_FORMAT_MF8U, 0, 8,
                                  &blocked) == MF_OK,
        "operands");
  const mf_options options = {MF_DEVICE_CUDA, MF_KERNEL_AUTO, 0, nullptr};
  const mf_tensor_gemm_options twice = {MF_FORMAT_SAME, 0, 2.0f, 0.0f};
  Check(mf_tensor_gemm(a, a, a, nullptr, &options, &d) == MF_ERROR_ARGUMENT,
        "a C on the device");
  Check(
      mf_tensor_gemm(a, a, nullptr, &twice, &options, &d) == MF_ERROR_ARGUMENT,
      "alpha 2 on the device");
  Check(mf_tensor_gemm(blocked, blocked, nullptr, nullptr, &options, &d) ==
            MF_ERROR_ARGUMENT,
        "blocks of 8 on the device");
  Check(d == nullptr, "no tensor after an error");
  mf_tensor_free(a);
  mf_tensor_free(blocked);
}

void CheckProductDeviceSwitch() {
  int devices = 0, caller = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2 ||
      cudaGetDevice(&caller) != cudaSuccess) {
    std::printf("device switching: fewer than two CUDA devices, skipped\n");
    return;
  }
  const int other = caller == 0 ? 1 : 0;
  cudaDeviceProp properties{};
  if (cudaGetDeviceProperties(&properties, other) != cudaSuccess ||
      10 * properties.major + properties.minor < 61) {
    std::printf("device switching: second GPU unsupported, skipped\n");
    return;
  }

  constexpr size_t rows = 64, cols = 96;
  std::vector<float> values(rows * cols);
  Fill(values, 199, 1.0f);
  mf_tensor* operand = nullptr;
  Check(mf_tensor_from_values(values.data(), MF_F32, rows, cols, MF_FORMAT_MF8U,
                              0, 0, &operand) == MF_OK,
        "operands for switching CUDA devices");
  if (operand == nullptr) return;
  HostActs expected(rows, rows, 16);
  Check(mf_tensor_gemm_acts(operand, operand, &expected.ref, -9, nullptr) ==
            MF_OK,
        "host MF16-A product for device switching");
  mf_tensor* host = nullptr;
  std::vector<float> expected_values(rows * rows);
  Check(mf_tensor_gemm(operand, operand, nullptr, nullptr, nullptr, &host) ==
            MF_OK,
        "host tensor product for device switching");
  if (host == nullptr) {
    mf_tensor_free(operand);
    return;
  }
  mf_tensor_info expected_info{};
  Check(mf_tensor_get_info(host, &expected_info) == MF_OK &&
            mf_tensor_to_values(host, MF_F32, expected_values.data()) == MF_OK,
        "decode the host product for device switching");
  mf_tensor_free(host);
  for (const int target : {caller, other, caller}) {
    const mf_options options{MF_DEVICE_CUDA, MF_KERNEL_AUTO, target, nullptr};
    mf_tensor* result = nullptr;
    int current = -1;
    Check(mf_tensor_gemm(operand, operand, nullptr, nullptr, &options,
                         &result) == MF_OK &&
              cudaGetDevice(&current) == cudaSuccess && current == caller,
          "mf_tensor_gemm restores the caller's device");
    if (result != nullptr) {
      std::vector<float> actual(rows * rows);
      mf_tensor_info info{};
      Check(mf_tensor_get_info(result, &info) == MF_OK &&
                mf_tensor_to_values(result, MF_F32, actual.data()) == MF_OK &&
                info.format == expected_info.format &&
                info.scale == expected_info.scale &&
                info.flags == expected_info.flags && actual == expected_values,
            "bit-exact tensor product when switching GPU in one thread");
      mf_tensor_free(result);
    }
    Check(cudaSetDevice(target) == cudaSuccess,
          "select output allocation device");
    const DeviceBuffer codes(expected.code_bytes), scales(expected.scale_bytes);
    Check(cudaSetDevice(caller) == cudaSuccess,
          "restore caller before product");
    mf_acts_ref output{
        codes.data(), static_cast<uint8_t*>(scales.data()), rows, rows, 16, 0};
    Check(
        mf_tensor_gemm_acts(operand, operand, &output, -9, &options) == MF_OK &&
            cudaGetDevice(&current) == cudaSuccess && current == caller,
        "mf_tensor_gemm_acts restores the caller's device");
    Check(cudaSetDevice(target) == cudaSuccess &&
              cudaDeviceSynchronize() == cudaSuccess,
          "wait for switched-device output");
    std::vector<uint8_t> actual_codes(expected.code_bytes),
        actual_scales(expected.scale_bytes);
    codes.Download(actual_codes.data());
    scales.Download(actual_scales.data());
    Check(actual_codes == expected.codes && actual_scales == expected.scales,
          "bit-exact C API output when switching GPU in one thread");
    Check(cudaSetDevice(caller) == cudaSuccess,
          "restore device before freeing buffers");
  }
  mf_tensor_free(operand);
}

}  // namespace

int main() {
  if (mf_has_cuda() == 0) {
    std::printf("no CUDA device, skipped\n");
    return 0;
  }
  const mf_format formats[] = {MF_FORMAT_MF4Q,  MF_FORMAT_MF4U, MF_FORMAT_MF6Q,
                               MF_FORMAT_MF6U,  MF_FORMAT_MF8Q, MF_FORMAT_MF8U,
                               MF_FORMAT_MF16Q, MF_FORMAT_MF16U};
  const int ko_values[] = {0, MF_AUTO};
  for (const mf_format format : formats) {
    for (const int act_width : {8, 16}) {
      for (const int ko : ko_values) {
        LinearCase(format, act_width, 3, 64, 96, ko, "3 x 64 x 96");
        LinearCase(format, act_width, 40, 256, 70, ko, "40 x 256 x 70");
      }
    }
  }
  CheckBlocks();
  const mf_format pairs[][2] = {
      {MF_FORMAT_MF4U, MF_FORMAT_MF4U},   {MF_FORMAT_MF4Q, MF_FORMAT_MF8Q},
      {MF_FORMAT_MF6U, MF_FORMAT_MF8U},   {MF_FORMAT_MF8Q, MF_FORMAT_MF16U},
      {MF_FORMAT_MF16Q, MF_FORMAT_MF16Q}, {MF_FORMAT_MF16U, MF_FORMAT_MF4Q}};
  for (const auto& pair : pairs) {
    for (const int block : {0, 32}) {
      ProductCase(pair[0], pair[1], 40, 5, 96, block, "N = 5");
      ProductCase(pair[0], pair[1], 70, 100, 128, block, "N = 100");
    }
  }
  CheckProductErrors();
  CheckProductDeviceSwitch();
  std::printf("%zu cases, %zu failed\n", cases, fails);
  return fails != 0 ? 1 : 0;
}
