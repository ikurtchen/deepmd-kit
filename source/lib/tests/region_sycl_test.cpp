#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

#include "device.h"
#include "gpu_sycl.h"

namespace deepmd {
template <typename FPTYPE>
void convert_to_inter_gpu(FPTYPE* ri,
                          const FPTYPE* rp,
                          const FPTYPE* rec_boxt);
template <typename FPTYPE>
void convert_to_phys_gpu(FPTYPE* rp,
                         const FPTYPE* ri,
                         const FPTYPE* boxt);
template <typename FPTYPE>
void volume_gpu(FPTYPE* volume, const FPTYPE* boxt);
}

template <typename FPTYPE>
void phys2Inter_cpu(FPTYPE* inter, const FPTYPE* phys, const FPTYPE* rec_boxt) {
  inter[0] = phys[0] * rec_boxt[0 * 3 + 0] + phys[1] * rec_boxt[0 * 3 + 1] +
             phys[2] * rec_boxt[0 * 3 + 2];
  inter[1] = phys[0] * rec_boxt[1 * 3 + 0] + phys[1] * rec_boxt[1 * 3 + 1] +
             phys[2] * rec_boxt[1 * 3 + 2];
  inter[2] = phys[0] * rec_boxt[2 * 3 + 0] + phys[1] * rec_boxt[2 * 3 + 1] +
             phys[2] * rec_boxt[2 * 3 + 2];
}

template <typename FPTYPE>
void inter2Phys_cpu(FPTYPE* phys, const FPTYPE* inter, const FPTYPE* boxt) {
  phys[0] = inter[0] * boxt[0 * 3 + 0] + inter[1] * boxt[1 * 3 + 0] +
            inter[2] * boxt[2 * 3 + 0];
  phys[1] = inter[0] * boxt[0 * 3 + 1] + inter[1] * boxt[1 * 3 + 1] +
            inter[2] * boxt[2 * 3 + 1];
  phys[2] = inter[0] * boxt[0 * 3 + 2] + inter[1] * boxt[1 * 3 + 2] +
            inter[2] * boxt[2 * 3 + 2];
}

template <typename FPTYPE>
FPTYPE compute_volume_cpu(const FPTYPE* boxt) {
  return boxt[0 * 3 + 0] * (boxt[1 * 3 + 1] * boxt[2 * 3 + 2] -
                            boxt[2 * 3 + 1] * boxt[1 * 3 + 2]) -
         boxt[0 * 3 + 1] * (boxt[1 * 3 + 0] * boxt[2 * 3 + 2] -
                            boxt[2 * 3 + 0] * boxt[1 * 3 + 2]) +
         boxt[0 * 3 + 2] * (boxt[1 * 3 + 0] * boxt[2 * 3 + 1] -
                            boxt[2 * 3 + 0] * boxt[1 * 3 + 1]);
}

bool allclose_vec(const std::vector<double>& got,
                  const std::vector<double>& expected,
                  double rtol,
                  double atol) {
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

  int passed = 0;
  int failed = 0;

  std::vector<double> boxt_data = {12.0, 0.0, 0.0, 0.0, 12.0, 0.0, 0.0, 0.0, 12.0};
  std::vector<double> rec_boxt_data = {1.0 / 12.0,       0.0, 0.0,
                                       0.0,         1.0 / 12.0, 0.0,
                                       0.0,               0.0, 1.0 / 12.0};
  std::vector<double> phys_data = {3.0, 4.0, 5.0};

  double *boxt_dev = NULL, *rec_boxt_dev = NULL;
  double *phys_dev = NULL, *inter_dev = NULL, *phys_out_dev = NULL;
  deepmd::malloc_device_memory_sync(boxt_dev, boxt_data);
  deepmd::malloc_device_memory_sync(rec_boxt_dev, rec_boxt_data);
  deepmd::malloc_device_memory_sync(phys_dev, phys_data);
  deepmd::malloc_device_memory(inter_dev, 3);
  deepmd::malloc_device_memory(phys_out_dev, 3);

  // Test 1: phys2inter
  {
    std::printf("Test 1: region_phys2inter (double)\n");
    deepmd::convert_to_inter_gpu<double>(inter_dev, phys_dev, rec_boxt_dev);
    std::vector<double> inter_sycl(3);
    deepmd::memcpy_device_to_host(inter_dev, inter_sycl);

    std::vector<double> inter_ref(3);
    phys2Inter_cpu(inter_ref.data(), phys_data.data(), rec_boxt_data.data());

    if (allclose_vec(inter_sycl, inter_ref, 1e-5, 1e-6)) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL\n");
      failed++;
    }
  }

  // Test 2: inter2phys
  {
    std::printf("Test 2: region_inter2phys (double)\n");
    std::vector<double> inter_test = {0.25, 1.0 / 3.0, 0.41666666};
    double* inter_test_dev = NULL;
    deepmd::malloc_device_memory_sync(inter_test_dev, inter_test);
    deepmd::convert_to_phys_gpu<double>(phys_out_dev, inter_test_dev, boxt_dev);
    std::vector<double> phys_sycl(3);
    deepmd::memcpy_device_to_host(phys_out_dev, phys_sycl);

    std::vector<double> phys_ref(3);
    inter2Phys_cpu(phys_ref.data(), inter_test.data(), boxt_data.data());

    if (allclose_vec(phys_sycl, phys_ref, 1e-5, 1e-6)) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL\n");
      failed++;
    }
    deepmd::delete_device_memory(inter_test_dev);
  }

  // Test 3: volume
  {
    std::printf("Test 3: region_volume (double)\n");
    double* vol_dev = NULL;
    deepmd::malloc_device_memory(vol_dev, 1);
    deepmd::volume_gpu<double>(vol_dev, boxt_dev);
    std::vector<double> vol_sycl(1);
    deepmd::memcpy_device_to_host(vol_dev, vol_sycl);

    double vol_ref = compute_volume_cpu(boxt_data.data());
    std::vector<double> vol_ref_vec = {vol_ref};
    if (allclose_vec(vol_sycl, vol_ref_vec, 1e-5, 1e-6)) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL\n");
      failed++;
    }
    deepmd::delete_device_memory(vol_dev);
  }

  deepmd::delete_device_memory(boxt_dev);
  deepmd::delete_device_memory(rec_boxt_dev);
  deepmd::delete_device_memory(phys_dev);
  deepmd::delete_device_memory(inter_dev);
  deepmd::delete_device_memory(phys_out_dev);

  std::printf("\n==========\nResults: %d passed, %d failed\n", passed, failed);
  return (failed > 0) ? 1 : 0;
}