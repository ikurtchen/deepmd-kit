#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

#include "device.h"
#include "gpu_sycl.h"

namespace deepmd {
template <typename FPTYPE>
void normalize_coord_sycl(FPTYPE* coord,
                          const int natom,
                          const FPTYPE* boxt,
                          const FPTYPE* rec_boxt);
template <typename FPTYPE>
void copy_coord_sycl(FPTYPE* out_c,
                     int* mapping,
                     const FPTYPE* in_c,
                     const int nall);
}

template <typename FPTYPE>
void normalize_coord_cpu(FPTYPE* coord,
                         const int natom,
                         const FPTYPE* boxt,
                         const FPTYPE* rec_boxt) {
  for (int i = 0; i < natom; i++) {
    FPTYPE* c = coord + i * 3;
    FPTYPE inter[3];
    inter[0] = c[0] * rec_boxt[0 * 3 + 0] + c[1] * rec_boxt[0 * 3 + 1] +
               c[2] * rec_boxt[0 * 3 + 2];
    inter[1] = c[0] * rec_boxt[1 * 3 + 0] + c[1] * rec_boxt[1 * 3 + 1] +
               c[2] * rec_boxt[1 * 3 + 2];
    inter[2] = c[0] * rec_boxt[2 * 3 + 0] + c[1] * rec_boxt[2 * 3 + 1] +
               c[2] * rec_boxt[2 * 3 + 2];
    for (int dd = 0; dd < 3; ++dd) {
      inter[dd] = std::fmod(inter[dd], (FPTYPE)1.);
      if (inter[dd] < (FPTYPE)0.) inter[dd] += (FPTYPE)1.;
    }
    c[0] = inter[0] * boxt[0 * 3 + 0] + inter[1] * boxt[1 * 3 + 0] +
           inter[2] * boxt[2 * 3 + 0];
    c[1] = inter[0] * boxt[0 * 3 + 1] + inter[1] * boxt[1 * 3 + 1] +
           inter[2] * boxt[2 * 3 + 1];
    c[2] = inter[0] * boxt[0 * 3 + 2] + inter[1] * boxt[1 * 3 + 2] +
           inter[2] * boxt[2 * 3 + 2];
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

  int passed = 0;
  int failed = 0;

  const int natom = 8;
  std::vector<double> boxt_data = {10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0};
  std::vector<double> rec_boxt_data = {0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1};

  std::vector<double> coord_data = {
      -1.0, 2.0,  3.0,
      12.0, 5.0,  7.0,
      4.0,  -3.0, 6.0,
      5.0,  6.0,  -2.0,
      10.5, 10.5, 10.5,
      0.05, 0.07, 0.02,
      15.0, 1.0,  1.0,
      2.0,  11.0, 3.0};

  // Test 1: coord_norm
  {
    std::printf("Test 1: coord_norm (double, n=%d)\n", natom);
    std::vector<double> coord_ref = coord_data;
    normalize_coord_cpu(coord_ref.data(), natom, boxt_data.data(),
                        rec_boxt_data.data());

    double *coord_dev = NULL, *boxt_dev = NULL, *rec_boxt_dev = NULL;
    deepmd::malloc_device_memory_sync(coord_dev, coord_data);
    deepmd::malloc_device_memory_sync(boxt_dev, boxt_data);
    deepmd::malloc_device_memory_sync(rec_boxt_dev, rec_boxt_data);

    deepmd::normalize_coord_sycl<double>(coord_dev, natom, boxt_dev,
                                          rec_boxt_dev);

    std::vector<double> coord_sycl(natom * 3);
    deepmd::memcpy_device_to_host(coord_dev, coord_sycl);

    if (allclose(coord_sycl, coord_ref, 1e-5, 1e-6)) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL\n");
      failed++;
    }

    deepmd::delete_device_memory(coord_dev);
    deepmd::delete_device_memory(boxt_dev);
    deepmd::delete_device_memory(rec_boxt_dev);
  }

  // Test 2: coord_copy
  {
    std::printf("Test 2: coord_copy (double, n=%d)\n", natom);
    std::vector<int> mapping_ref(natom);
    for (int i = 0; i < natom; i++) mapping_ref[i] = i;

    double *in_c_dev = NULL, *out_c_dev = NULL;
    int* mapping_dev = NULL;
    deepmd::malloc_device_memory_sync(in_c_dev, coord_data);
    deepmd::malloc_device_memory(out_c_dev, natom * 3);
    deepmd::malloc_device_memory(mapping_dev, natom);

    deepmd::copy_coord_sycl<double>(out_c_dev, mapping_dev, in_c_dev, natom);

    std::vector<double> out_c_sycl(natom * 3);
    std::vector<int> mapping_sycl(natom);
    deepmd::memcpy_device_to_host(out_c_dev, out_c_sycl);
    deepmd::memcpy_device_to_host(mapping_dev, mapping_sycl);

    bool ok = true;
    for (int i = 0; i < natom; i++) {
      if (mapping_sycl[i] != mapping_ref[i]) {
        std::printf("  mapping mismatch at %d: got %d expected %d\n", i,
                    mapping_sycl[i], mapping_ref[i]);
        ok = false;
      }
    }
    if (allclose(out_c_sycl, coord_data, 1e-5, 1e-6) && ok) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL\n");
      failed++;
    }

    deepmd::delete_device_memory(in_c_dev);
    deepmd::delete_device_memory(out_c_dev);
    deepmd::delete_device_memory(mapping_dev);
  }

  std::printf("\n==========\nResults: %d passed, %d failed\n", passed, failed);
  return (failed > 0) ? 1 : 0;
}