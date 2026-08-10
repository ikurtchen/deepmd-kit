#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "device.h"
#include "gpu_sycl.h"
#include "prod_force_grad.h"

namespace deepmd {
template <typename FPTYPE>
void prod_force_grad_a_gpu(FPTYPE* grad_net, const FPTYPE* grad,
                           const FPTYPE* env_deriv, const int* nlist,
                           const int nloc, const int nnei, const int nframes);
template <typename FPTYPE>
void prod_force_grad_r_gpu(FPTYPE* grad_net, const FPTYPE* grad,
                           const FPTYPE* env_deriv, const int* nlist,
                           const int nloc, const int nnei, const int nframes);
}  // namespace deepmd

template <typename FPTYPE>
inline FPTYPE dev_dot_cpu(const FPTYPE* arr1, const FPTYPE* arr2) {
  return arr1[0] * arr2[0] + arr1[1] * arr2[1] + arr1[2] * arr2[2];
}

template <typename FPTYPE>
void prod_force_grad_a_cpu_ref(FPTYPE* grad_net,
                               const FPTYPE* grad,
                               const FPTYPE* env_deriv,
                               const int* nlist,
                               const int nloc,
                               const int nnei,
                               const int nframes) {
  const int ndescrpt = nnei * 4;
  memset(grad_net, 0, sizeof(FPTYPE) * nframes * nloc * ndescrpt);
  for (int fr = 0; fr < nframes; fr++) {
    for (int i = 0; i < nloc; i++) {
      int idx = fr * nloc + i;
      FPTYPE grad_one[3];
      grad_one[0] = grad[idx * 3 + 0];
      grad_one[1] = grad[idx * 3 + 1];
      grad_one[2] = grad[idx * 3 + 2];
      for (int jj = 0; jj < ndescrpt; jj++) {
        grad_net[idx * ndescrpt + jj] -=
            dev_dot_cpu(grad_one, env_deriv + idx * ndescrpt * 3 + jj * 3);
      }
      for (int jj = 0; jj < nnei; jj++) {
        int j_idx = nlist[idx * nnei + jj];
        if (j_idx < 0) continue;
        if (j_idx >= nloc) j_idx = j_idx % nloc;
        const FPTYPE* g = grad + fr * nloc * 3 + j_idx * 3;
        for (int idw = 0; idw < 4; idw++) {
          grad_net[idx * ndescrpt + jj * 4 + idw] +=
              dev_dot_cpu(g,
                          env_deriv + idx * ndescrpt * 3 + jj * 4 * 3 +
                              idw * 3);
        }
      }
    }
  }
}

template <typename FPTYPE>
void prod_force_grad_r_cpu_ref(FPTYPE* grad_net,
                               const FPTYPE* grad,
                               const FPTYPE* env_deriv,
                               const int* nlist,
                               const int nloc,
                               const int nnei,
                               const int nframes) {
  const int ndescrpt = nnei * 1;
  memset(grad_net, 0, sizeof(FPTYPE) * nframes * nloc * ndescrpt);
  for (int fr = 0; fr < nframes; fr++) {
    for (int i = 0; i < nloc; i++) {
      int idx = fr * nloc + i;
      FPTYPE grad_one[3];
      grad_one[0] = grad[idx * 3 + 0];
      grad_one[1] = grad[idx * 3 + 1];
      grad_one[2] = grad[idx * 3 + 2];
      for (int jj = 0; jj < ndescrpt; jj++) {
        grad_net[idx * ndescrpt + jj] -=
            dev_dot_cpu(grad_one, env_deriv + idx * ndescrpt * 3 + jj * 3);
      }
      for (int jj = 0; jj < nnei; jj++) {
        int j_idx = nlist[idx * nnei + jj];
        if (j_idx < 0) continue;
        if (j_idx >= nloc) j_idx = j_idx % nloc;
        const FPTYPE* g = grad + fr * nloc * 3 + j_idx * 3;
        grad_net[idx * ndescrpt + jj] +=
            dev_dot_cpu(g, env_deriv + idx * ndescrpt * 3 + jj * 3);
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
  const int nnei = 8;
  const int nframes = 1;

  int ndescrpt_a = nnei * 4;
  int ndescrpt_r = nnei * 1;

  int passed = 0;
  int failed = 0;

  std::vector<double> grad(nframes * nloc * 3);
  std::vector<double> env_deriv_a(nframes * nloc * ndescrpt_a * 3);
  std::vector<double> env_deriv_r(nframes * nloc * ndescrpt_r * 3);

  std::srand(42);
  for (size_t i = 0; i < grad.size(); i++)
    grad[i] = (double)std::rand() / RAND_MAX - 0.5;
  for (size_t i = 0; i < env_deriv_a.size(); i++)
    env_deriv_a[i] = (double)std::rand() / RAND_MAX - 0.5;
  for (size_t i = 0; i < env_deriv_r.size(); i++)
    env_deriv_r[i] = (double)std::rand() / RAND_MAX - 0.5;

  std::vector<int> nlist(nframes * nloc * nnei);
  for (int fr = 0; fr < nframes; fr++) {
    for (int i = 0; i < nloc; i++) {
      for (int j = 0; j < nnei; j++) {
        nlist[(fr * nloc + i) * nnei + j] = (i + j) % nloc;
        if (j >= nnei / 2) nlist[(fr * nloc + i) * nnei + j] = (i + j + 2) % nloc;
      }
    }
  }

  // Test 1: prod_force_grad_a
  {
    std::printf(
        "Test 1: prod_force_grad_a (double, nloc=%d, nnei=%d)\n", nloc, nnei);

    int out_size = nframes * nloc * ndescrpt_a;
    std::vector<double> grad_net_ref(out_size);
    prod_force_grad_a_cpu_ref<double>(grad_net_ref.data(), grad.data(),
                                       env_deriv_a.data(), nlist.data(), nloc,
                                       nnei, nframes);

    double *grad_net_dev = NULL, *grad_dev = NULL, *env_deriv_dev = NULL;
    int* nlist_dev = NULL;
    deepmd::malloc_device_memory(grad_net_dev, out_size);
    deepmd::malloc_device_memory_sync(grad_dev, grad);
    deepmd::malloc_device_memory_sync(env_deriv_dev, env_deriv_a);
    deepmd::malloc_device_memory_sync(nlist_dev, nlist);

    deepmd::prod_force_grad_a_gpu<double>(grad_net_dev, grad_dev, env_deriv_dev,
                                          nlist_dev, nloc, nnei, nframes);

    std::vector<double> grad_net_sycl(out_size);
    deepmd::memcpy_device_to_host(grad_net_dev, grad_net_sycl);

    deepmd::delete_device_memory(grad_net_dev);
    deepmd::delete_device_memory(grad_dev);
    deepmd::delete_device_memory(env_deriv_dev);
    deepmd::delete_device_memory(nlist_dev);

    if (allclose(grad_net_sycl, grad_net_ref, 1e-5, 1e-7)) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL\n");
      failed++;
    }
  }

  // Test 2: prod_force_grad_r
  {
    std::printf(
        "Test 2: prod_force_grad_r (double, nloc=%d, nnei=%d)\n", nloc, nnei);

    int out_size = nframes * nloc * ndescrpt_r;
    std::vector<double> grad_net_ref(out_size);
    prod_force_grad_r_cpu_ref<double>(grad_net_ref.data(), grad.data(),
                                       env_deriv_r.data(), nlist.data(), nloc,
                                       nnei, nframes);

    double *grad_net_dev = NULL, *grad_dev = NULL, *env_deriv_dev = NULL;
    int* nlist_dev = NULL;
    deepmd::malloc_device_memory(grad_net_dev, out_size);
    deepmd::malloc_device_memory_sync(grad_dev, grad);
    deepmd::malloc_device_memory_sync(env_deriv_dev, env_deriv_r);
    deepmd::malloc_device_memory_sync(nlist_dev, nlist);

    deepmd::prod_force_grad_r_gpu<double>(grad_net_dev, grad_dev, env_deriv_dev,
                                          nlist_dev, nloc, nnei, nframes);

    std::vector<double> grad_net_sycl(out_size);
    deepmd::memcpy_device_to_host(grad_net_dev, grad_net_sycl);

    deepmd::delete_device_memory(grad_net_dev);
    deepmd::delete_device_memory(grad_dev);
    deepmd::delete_device_memory(env_deriv_dev);
    deepmd::delete_device_memory(nlist_dev);

    if (allclose(grad_net_sycl, grad_net_ref, 1e-5, 1e-7)) {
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