#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

#include "device.h"
#include "gelu.h"
#include "gpu_sycl.h"

namespace deepmd {
template <typename FPTYPE>
void gelu_gpu(FPTYPE* out, const FPTYPE* xx, const int_64 size);
template <typename FPTYPE>
void gelu_grad_gpu(FPTYPE* out, const FPTYPE* xx, const FPTYPE* dy,
                   const int_64 size);
template <typename FPTYPE>
void gelu_grad_grad_gpu(FPTYPE* out, const FPTYPE* xx, const FPTYPE* dy,
                        const FPTYPE* dy_2, const int_64 size);
}  // namespace deepmd

// GELU forward CPU reference (tanh approximation)
template <typename FPTYPE>
void gelu_fwd_cpu_ref(FPTYPE* out, const FPTYPE* xx, const int_64 size) {
  for (int_64 i = 0; i < size; i++) {
    out[i] = xx[i] * (FPTYPE)0.5 *
             ((FPTYPE)1.0 +
              tanh((FPTYPE)SQRT_2_PI * (xx[i] + (FPTYPE)0.044715 *
                                                      xx[i] * xx[i] * xx[i])));
  }
}

// GELU gradient CPU reference
template <typename FPTYPE>
void gelu_grad_cpu_ref(FPTYPE* out,
                       const FPTYPE* xx,
                       const FPTYPE* dy,
                       const int_64 size) {
  for (int_64 i = 0; i < size; i++) {
    const FPTYPE var =
        tanh((FPTYPE)SQRT_2_PI *
             (xx[i] + (FPTYPE)0.044715 * xx[i] * xx[i] * xx[i]));
    out[i] =
        dy[i] * ((FPTYPE)0.5 * (FPTYPE)SQRT_2_PI * xx[i] *
                     ((FPTYPE)1. - var * var) *
                     ((FPTYPE)0.134145 * xx[i] * xx[i] + (FPTYPE)1.) +
                 (FPTYPE)0.5 * var + (FPTYPE)0.5);
  }
}

// GELU second derivative CPU reference
template <typename FPTYPE>
void gelu_grad_grad_cpu_ref(FPTYPE* out,
                            const FPTYPE* xx,
                            const FPTYPE* dy,
                            const FPTYPE* dy_2,
                            const int_64 size) {
  for (int_64 i = 0; i < size; i++) {
    const FPTYPE var1 =
        tanh((FPTYPE)SQRT_2_PI *
             (xx[i] + (FPTYPE)0.044715 * xx[i] * xx[i] * xx[i]));
    const FPTYPE var2 = (FPTYPE)SQRT_2_PI * ((FPTYPE)1. - var1 * var1) *
                        ((FPTYPE)0.134145 * xx[i] * xx[i] + (FPTYPE)1.);
    out[i] = dy[i] * dy_2[i] *
             ((FPTYPE)0.134145 * (FPTYPE)SQRT_2_PI * xx[i] * xx[i] *
                  ((FPTYPE)1. - var1 * var1) -
              (FPTYPE)SQRT_2_PI * xx[i] * var2 *
                  ((FPTYPE)0.134145 * xx[i] * xx[i] + (FPTYPE)1.) * var1 +
              var2);
  }
}

template <typename FPTYPE>
bool allclose(const std::vector<FPTYPE>& got,
              const std::vector<FPTYPE>& expected,
              double rtol = 1e-5,
              double atol = 1e-6) {
  if (got.size() != expected.size()) return false;
  for (size_t i = 0; i < got.size(); ++i) {
    double diff = std::fabs(double(got[i]) - double(expected[i]));
    if (diff > atol + rtol * std::fabs(double(expected[i]))) {
      std::printf("mismatch at %zu: got %.12g expected %.12g (diff %.12g)\n",
                  i, double(got[i]), double(expected[i]), diff);
      return false;
    }
  }
  return true;
}

int main() {
  sycl::queue& q = deepmd::dp_sycl_queue();
  std::printf("device: %s\n",
              q.get_device().get_info<sycl::info::device::name>().c_str());

  const int_64 nloc = 100;
  std::vector<double> xx = {
      -0.65412617, -0.74208893, -2.21731157, 0.42540039,  -0.20889174,
      -1.37948692, 3.36373004,  -2.51647562, -2.985111,   -0.53251562,
      0.36373729,  -3.19052875, 0.37908265,  0.81605825,  1.66281318,
      2.71761869,  -0.89313006, 0.11503315,  2.2010268,   0.65498149,
      1.51153638,  0.71501482,  -1.27392131, -2.89503271, 0.53546578,
      1.4564317,   -2.36701143, 1.23009056,  0.20264839,  2.06037292,
      3.41302551,  -2.3175205,  -0.27628221, -1.35701656, 2.13781656,
      -0.52921087, -1.56774526, 2.92475766,  -3.17376756, -2.61726505,
      -0.89399621, -1.30025318, -3.98310127, 0.0378038,   -0.59195525,
      -0.71764632, 2.83774732,  -1.83266476, -3.52590216, 2.7735313,
      -1.52387184, -3.57984618, 3.44036277,  -1.52546413, 3.34095372,
      1.12462909,  0.64319821,  -3.94019443, -0.4976394,  -3.84744725,
      3.32683062,  -1.95707363, -1.73538352, -3.32614596, -1.46374614,
      3.32600174,  1.56399235,  3.42035556,  3.029476,    -3.99135473,
      2.22774417,  -2.27991379, -0.12769364, 3.27522847,  -1.18421457,
      -2.65598248, 0.37112235,  1.27091438,  1.82646907,  2.06702457,
      2.87834558,  0.63158531,  -1.76016732, -0.85704887, 1.07093632,
      -2.55155726, 0.60068505,  -0.36984068, -1.75685256, 1.2808404,
      3.07005843,  1.11521146,  2.3648244,   -2.79509595, 2.4611316,
      2.95155864,  3.45913518,  2.71155262,  0.49731474,  0.89416884};
  int passed = 0;
  int failed = 0;

  // --- Test 1: gelu_fwd ---
  {
    std::printf("Test 1: gelu_fwd (double, n=%ld)\n", (long)nloc);
    double *out_dev = NULL, *xx_dev = NULL;
    deepmd::malloc_device_memory_sync(xx_dev, xx);
    deepmd::malloc_device_memory(out_dev, nloc);
    deepmd::gelu_gpu<double>(out_dev, xx_dev, nloc);
    std::vector<double> out_sycl(nloc);
    deepmd::memcpy_device_to_host(out_dev, out_sycl);
    deepmd::delete_device_memory(out_dev);
    deepmd::delete_device_memory(xx_dev);

    std::vector<double> out_ref(nloc);
    gelu_fwd_cpu_ref<double>(out_ref.data(), xx.data(), nloc);

    if (allclose(out_sycl, out_ref, 1e-5, 1e-6)) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL\n");
      failed++;
    }
  }

  // --- Test 2: gelu_fwd_grad ---
  {
    std::printf("Test 2: gelu_fwd_grad (double, n=%ld)\n", (long)nloc);
    std::vector<double> dy(nloc, 1.0);
    double *out_dev = NULL, *xx_dev = NULL, *dy_dev = NULL;
    deepmd::malloc_device_memory_sync(xx_dev, xx);
    deepmd::malloc_device_memory_sync(dy_dev, dy);
    deepmd::malloc_device_memory(out_dev, nloc);
    deepmd::gelu_grad_gpu<double>(out_dev, xx_dev, dy_dev, nloc);
    std::vector<double> out_sycl(nloc);
    deepmd::memcpy_device_to_host(out_dev, out_sycl);
    deepmd::delete_device_memory(out_dev);
    deepmd::delete_device_memory(xx_dev);
    deepmd::delete_device_memory(dy_dev);

    std::vector<double> out_ref(nloc);
    gelu_grad_cpu_ref<double>(out_ref.data(), xx.data(), dy.data(), nloc);

    if (allclose(out_sycl, out_ref, 1e-5, 1e-6)) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL\n");
      failed++;
    }
  }

  // --- Test 3: gelu_fwd_grad_grad ---
  {
    std::printf("Test 3: gelu_fwd_grad_grad (double, n=%ld)\n", (long)nloc);
    std::vector<double> dy(nloc, 1.0);
    std::vector<double> dy_2(nloc, 1.0);
    double *out_dev = NULL, *xx_dev = NULL, *dy_dev = NULL, *dy_2_dev = NULL;
    deepmd::malloc_device_memory_sync(xx_dev, xx);
    deepmd::malloc_device_memory_sync(dy_dev, dy);
    deepmd::malloc_device_memory_sync(dy_2_dev, dy_2);
    deepmd::malloc_device_memory(out_dev, nloc);
    deepmd::gelu_grad_grad_gpu<double>(out_dev, xx_dev, dy_dev, dy_2_dev,
                                       nloc);
    std::vector<double> out_sycl(nloc);
    deepmd::memcpy_device_to_host(out_dev, out_sycl);
    deepmd::delete_device_memory(out_dev);
    deepmd::delete_device_memory(xx_dev);
    deepmd::delete_device_memory(dy_dev);
    deepmd::delete_device_memory(dy_2_dev);

    std::vector<double> out_ref(nloc);
    gelu_grad_grad_cpu_ref<double>(out_ref.data(), xx.data(), dy.data(),
                                   dy_2.data(), nloc);

    if (allclose(out_sycl, out_ref, 1e-5, 1e-6)) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL\n");
      failed++;
    }
  }

  std::printf("\n==========\nResults: %d passed, %d failed\n", passed, failed);
  return (failed > 0) ? 1 : 0;
}