#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "device.h"
#include "gpu_sycl.h"
#include "prod_force.h"

namespace deepmd {
template <typename FPTYPE>
void prod_force_a_gpu(FPTYPE* force, const FPTYPE* net_deriv,
                      const FPTYPE* in_deriv, const int* nlist, const int nloc,
                      const int nall, const int nnei, const int nframes);
template <typename FPTYPE>
void prod_force_r_gpu(FPTYPE* force, const FPTYPE* net_deriv,
                      const FPTYPE* in_deriv, const int* nlist, const int nloc,
                      const int nall, const int nnei, const int nframes);
}  // namespace deepmd

template <typename FPTYPE>
void prod_force_a_cpu_ref(FPTYPE* force,
                          const FPTYPE* net_deriv,
                          const FPTYPE* in_deriv,
                          const int* nlist,
                          const int nloc,
                          const int nall,
                          const int nnei,
                          const int nframes) {
  const int ndescrpt = nnei * 4;
  memset(force, 0, sizeof(FPTYPE) * nframes * nall * 3);
  for (int fr = 0; fr < nframes; fr++) {
    for (int i = 0; i < nloc; i++) {
      int idx = fr * nloc + i;
      for (int jj = 0; jj < ndescrpt; jj++) {
        FPTYPE nd = net_deriv[idx * ndescrpt + jj];
        for (int dd = 0; dd < 3; dd++) {
          force[(fr * nall + i) * 3 + dd] -=
              nd * in_deriv[idx * ndescrpt * 3 + jj * 3 + dd];
        }
      }
      for (int jj = 0; jj < nnei; jj++) {
        int j_idx = nlist[idx * nnei + jj];
        if (j_idx < 0) continue;
        for (int dd = 0; dd < 3; dd++) {
          FPTYPE ft = (FPTYPE)0.;
          for (int idw = 0; idw < 4; idw++) {
            ft += net_deriv[idx * ndescrpt + jj * 4 + idw] *
                  in_deriv[idx * ndescrpt * 3 + (jj * 4 + idw) * 3 + dd];
          }
          force[fr * nall * 3 + j_idx * 3 + dd] += ft;
        }
      }
    }
  }
}

template <typename FPTYPE>
void prod_force_r_cpu_ref(FPTYPE* force,
                          const FPTYPE* net_deriv,
                          const FPTYPE* in_deriv,
                          const int* nlist,
                          const int nloc,
                          const int nall,
                          const int nnei,
                          const int nframes) {
  const int ndescrpt = nnei * 1;
  memset(force, 0, sizeof(FPTYPE) * nframes * nall * 3);
  for (int fr = 0; fr < nframes; fr++) {
    for (int i = 0; i < nloc; i++) {
      int idx = fr * nloc + i;
      for (int jj = 0; jj < ndescrpt; jj++) {
        FPTYPE nd = net_deriv[idx * ndescrpt + jj];
        for (int dd = 0; dd < 3; dd++) {
          force[(fr * nall + i) * 3 + dd] -=
              nd * in_deriv[idx * ndescrpt * 3 + jj * 3 + dd];
        }
      }
      for (int jj = 0; jj < nnei; jj++) {
        int j_idx = nlist[idx * nnei + jj];
        if (j_idx < 0) continue;
        for (int dd = 0; dd < 3; dd++) {
          force[fr * nall * 3 + j_idx * 3 + dd] +=
              net_deriv[idx * ndescrpt + jj] *
              in_deriv[idx * ndescrpt * 3 + jj * 3 + dd];
        }
      }
    }
  }
}

template <typename FPTYPE>
bool allclose(const std::vector<FPTYPE>& got,
              const std::vector<FPTYPE>& expected,
              double rtol = 1e-5,
              double atol = 1e-7) {
  if (got.size() != expected.size()) return false;
  for (size_t i = 0; i < got.size(); ++i) {
    double diff = std::fabs(double(got[i]) - double(expected[i]));
    if (diff > atol + rtol * std::fabs(double(expected[i]))) {
      std::printf("mismatch at %zu: got %.12g expected %.12g (diff %.12g)\n", i,
                  double(got[i]), double(expected[i]), diff);
      return false;
    }
  }
  return true;
}

int main() {
  sycl::queue& q = deepmd::dp_sycl_queue();
  std::printf("device: %s\n",
              q.get_device().get_info<sycl::info::device::name>().c_str());

  const int nloc = 4;
  const int nall = 6;
  const int nnei = 8;
  const int nframes = 1;

  int ndescrpt_a = nnei * 4;
  int ndescrpt_r = nnei * 1;

  int passed = 0;
  int failed = 0;

  // Build test data
  std::vector<double> net_deriv_a(nframes * nloc * ndescrpt_a);
  std::vector<double> in_deriv_a(nframes * nloc * ndescrpt_a * 3);
  std::vector<double> net_deriv_r(nframes * nloc * ndescrpt_r);
  std::vector<double> in_deriv_r(nframes * nloc * ndescrpt_r * 3);

  std::srand(42);
  for (size_t i = 0; i < net_deriv_a.size(); i++)
    net_deriv_a[i] = (double)std::rand() / RAND_MAX - 0.5;
  for (size_t i = 0; i < in_deriv_a.size(); i++)
    in_deriv_a[i] = (double)std::rand() / RAND_MAX - 0.5;
  for (size_t i = 0; i < net_deriv_r.size(); i++)
    net_deriv_r[i] = (double)std::rand() / RAND_MAX - 0.5;
  for (size_t i = 0; i < in_deriv_r.size(); i++)
    in_deriv_r[i] = (double)std::rand() / RAND_MAX - 0.5;

  // nlist: for each local atom, nnei neighbors (some ghost)
  std::vector<int> nlist(nframes * nloc * nnei);
  for (int fr = 0; fr < nframes; fr++) {
    for (int i = 0; i < nloc; i++) {
      for (int j = 0; j < nnei; j++) {
        int val = (i + j) % nall;
        if (j >= nnei / 2 && nall > 0) val = (i + j + 2) % nall;
        nlist[(fr * nloc + i) * nnei + j] = val;
      }
    }
  }

  // Test 1: prod_force_a
  {
    std::printf("Test 1: prod_force_a (double, nloc=%d, nall=%d, nnei=%d)\n",
                nloc, nall, nnei);

    int force_size = nframes * nall * 3;
    std::vector<double> force_ref(force_size);
    prod_force_a_cpu_ref<double>(force_ref.data(), net_deriv_a.data(),
                                  in_deriv_a.data(), nlist.data(), nloc, nall,
                                  nnei, nframes);

    double *force_dev = NULL, *net_deriv_dev = NULL, *in_deriv_dev = NULL;
    int* nlist_dev = NULL;
    deepmd::malloc_device_memory(force_dev, force_size);
    deepmd::malloc_device_memory_sync(net_deriv_dev, net_deriv_a);
    deepmd::malloc_device_memory_sync(in_deriv_dev, in_deriv_a);
    deepmd::malloc_device_memory_sync(nlist_dev, nlist);

    deepmd::prod_force_a_gpu<double>(force_dev, net_deriv_dev, in_deriv_dev,
                                     nlist_dev, nloc, nall, nnei, nframes);

    std::vector<double> force_sycl(force_size);
    deepmd::memcpy_device_to_host(force_dev, force_sycl);

    deepmd::delete_device_memory(force_dev);
    deepmd::delete_device_memory(net_deriv_dev);
    deepmd::delete_device_memory(in_deriv_dev);
    deepmd::delete_device_memory(nlist_dev);

    if (allclose(force_sycl, force_ref, 1e-5, 1e-7)) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL\n");
      failed++;
    }
  }

  // Test 2: prod_force_r
  {
    std::printf("Test 2: prod_force_r (double, nloc=%d, nall=%d, nnei=%d)\n",
                nloc, nall, nnei);

    int force_size = nframes * nall * 3;
    std::vector<double> force_ref(force_size);
    prod_force_r_cpu_ref<double>(force_ref.data(), net_deriv_r.data(),
                                  in_deriv_r.data(), nlist.data(), nloc, nall,
                                  nnei, nframes);

    double *force_dev = NULL, *net_deriv_dev = NULL, *in_deriv_dev = NULL;
    int* nlist_dev = NULL;
    deepmd::malloc_device_memory(force_dev, force_size);
    deepmd::malloc_device_memory_sync(net_deriv_dev, net_deriv_r);
    deepmd::malloc_device_memory_sync(in_deriv_dev, in_deriv_r);
    deepmd::malloc_device_memory_sync(nlist_dev, nlist);

    deepmd::prod_force_r_gpu<double>(force_dev, net_deriv_dev, in_deriv_dev,
                                     nlist_dev, nloc, nall, nnei, nframes);

    std::vector<double> force_sycl(force_size);
    deepmd::memcpy_device_to_host(force_dev, force_sycl);

    deepmd::delete_device_memory(force_dev);
    deepmd::delete_device_memory(net_deriv_dev);
    deepmd::delete_device_memory(in_deriv_dev);
    deepmd::delete_device_memory(nlist_dev);

    if (allclose(force_sycl, force_ref, 1e-5, 1e-7)) {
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