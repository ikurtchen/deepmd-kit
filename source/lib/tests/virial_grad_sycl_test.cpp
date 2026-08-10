#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "device.h"
#include "gpu_sycl.h"
#include "prod_virial_grad.h"

namespace deepmd {
template <typename FPTYPE>
void prod_virial_grad_a_gpu(FPTYPE* grad_net, const FPTYPE* grad,
                            const FPTYPE* env_deriv, const FPTYPE* rij,
                            const int* nlist, const int nloc, const int nnei);
template <typename FPTYPE>
void prod_virial_grad_r_gpu(FPTYPE* grad_net, const FPTYPE* grad,
                            const FPTYPE* env_deriv, const FPTYPE* rij,
                            const int* nlist, const int nloc, const int nnei);
}  // namespace deepmd

template <typename FPTYPE>
inline FPTYPE dev_dot9_cpu(const FPTYPE* arr1, const FPTYPE* arr2) {
  FPTYPE result = (FPTYPE)0.0;
  for (int ii = 0; ii < 9; ii++) {
    result += arr1[ii] * arr2[ii];
  }
  return result;
}

template <typename FPTYPE>
void prod_virial_grad_a_cpu_ref(FPTYPE* grad_net,
                                const FPTYPE* grad,
                                const FPTYPE* env_deriv,
                                const FPTYPE* rij,
                                const int* nlist,
                                const int nloc,
                                const int nnei) {
  const int ndescrpt = nnei * 4;
  memset(grad_net, 0, sizeof(FPTYPE) * nloc * ndescrpt);
  for (int i = 0; i < nloc; i++) {
    for (int jj = 0; jj < nnei; jj++) {
      int j_idx = nlist[i * nnei + jj];
      if (j_idx < 0) continue;
      FPTYPE grad_one[9];
      for (int k = 0; k < 9; k++) grad_one[k] = grad[k];
      for (int idw = 0; idw < 4; idw++) {
        FPTYPE tmp[9];
        for (int dd0 = 0; dd0 < 3; dd0++) {
          for (int dd1 = 0; dd1 < 3; dd1++) {
            tmp[dd0 * 3 + dd1] =
                rij[i * nnei * 3 + jj * 3 + dd1] *
                env_deriv[i * ndescrpt * 3 + jj * 4 * 3 + idw * 3 + dd0];
          }
        }
        grad_net[i * ndescrpt + jj * 4 + idw] -=
            (FPTYPE)-1.0 * dev_dot9_cpu(grad_one, tmp);
      }
    }
  }
}

template <typename FPTYPE>
void prod_virial_grad_r_cpu_ref(FPTYPE* grad_net,
                                const FPTYPE* grad,
                                const FPTYPE* env_deriv,
                                const FPTYPE* rij,
                                const int* nlist,
                                const int nloc,
                                const int nnei) {
  const int ndescrpt = nnei;
  memset(grad_net, 0, sizeof(FPTYPE) * nloc * ndescrpt);
  for (int i = 0; i < nloc; i++) {
    for (int jj = 0; jj < nnei; jj++) {
      int j_idx = nlist[i * nnei + jj];
      if (j_idx < 0) continue;
      FPTYPE grad_one[9];
      for (int k = 0; k < 9; k++) grad_one[k] = grad[k];
      FPTYPE tmp[9];
      for (int dd0 = 0; dd0 < 3; dd0++) {
        for (int dd1 = 0; dd1 < 3; dd1++) {
          tmp[dd0 * 3 + dd1] =
              rij[i * nnei * 3 + jj * 3 + dd1] *
              env_deriv[i * ndescrpt * 3 + jj * 3 + dd0];
        }
      }
      grad_net[i * ndescrpt + jj] -=
          (FPTYPE)-1.0 * dev_dot9_cpu(grad_one, tmp);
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

  int ndescrpt_a = nnei * 4;
  int ndescrpt_r = nnei * 1;

  int passed = 0;
  int failed = 0;

  std::vector<double> grad(9);
  std::vector<double> env_deriv_a(nloc * ndescrpt_a * 3);
  std::vector<double> rij(nloc * nnei * 3);
  std::vector<double> env_deriv_r(nloc * ndescrpt_r * 3);

  std::srand(42);
  for (size_t i = 0; i < grad.size(); i++)
    grad[i] = (double)std::rand() / RAND_MAX - 0.5;
  for (size_t i = 0; i < env_deriv_a.size(); i++)
    env_deriv_a[i] = (double)std::rand() / RAND_MAX - 0.5;
  for (size_t i = 0; i < rij.size(); i++)
    rij[i] = (double)std::rand() / RAND_MAX - 0.5;
  for (size_t i = 0; i < env_deriv_r.size(); i++)
    env_deriv_r[i] = (double)std::rand() / RAND_MAX - 0.5;

  std::vector<int> nlist(nloc * nnei);
  for (int i = 0; i < nloc; i++) {
    for (int j = 0; j < nnei; j++) {
      int val = (i + j) % nall;
      if (j >= nnei / 2) val = (i + j + 2) % nall;
      nlist[i * nnei + j] = val;
    }
  }

  // Test 1: prod_virial_grad_a
  {
    std::printf(
        "Test 1: prod_virial_grad_a (double, nloc=%d, nnei=%d)\n", nloc, nnei);

    int out_size = nloc * ndescrpt_a;
    std::vector<double> grad_net_ref(out_size);
    prod_virial_grad_a_cpu_ref<double>(grad_net_ref.data(), grad.data(),
                                        env_deriv_a.data(), rij.data(),
                                        nlist.data(), nloc, nnei);

    double *grad_net_dev = NULL, *grad_dev = NULL, *env_deriv_dev = NULL;
    double* rij_dev = NULL;
    int* nlist_dev = NULL;
    deepmd::malloc_device_memory(grad_net_dev, out_size);
    deepmd::malloc_device_memory_sync(grad_dev, grad);
    deepmd::malloc_device_memory_sync(env_deriv_dev, env_deriv_a);
    deepmd::malloc_device_memory_sync(rij_dev, rij);
    deepmd::malloc_device_memory_sync(nlist_dev, nlist);

    deepmd::prod_virial_grad_a_gpu<double>(
        grad_net_dev, grad_dev, env_deriv_dev, rij_dev, nlist_dev, nloc, nnei);

    std::vector<double> grad_net_sycl(out_size);
    deepmd::memcpy_device_to_host(grad_net_dev, grad_net_sycl);

    deepmd::delete_device_memory(grad_net_dev);
    deepmd::delete_device_memory(grad_dev);
    deepmd::delete_device_memory(env_deriv_dev);
    deepmd::delete_device_memory(rij_dev);
    deepmd::delete_device_memory(nlist_dev);

    if (allclose(grad_net_sycl, grad_net_ref, 1e-5, 1e-7)) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL\n");
      failed++;
    }
  }

  // Test 2: prod_virial_grad_r
  {
    std::printf(
        "Test 2: prod_virial_grad_r (double, nloc=%d, nnei=%d)\n", nloc, nnei);

    int out_size = nloc * ndescrpt_r;
    std::vector<double> grad_net_ref(out_size);
    prod_virial_grad_r_cpu_ref<double>(grad_net_ref.data(), grad.data(),
                                        env_deriv_r.data(), rij.data(),
                                        nlist.data(), nloc, nnei);

    double *grad_net_dev = NULL, *grad_dev = NULL, *env_deriv_dev = NULL;
    double* rij_dev = NULL;
    int* nlist_dev = NULL;
    deepmd::malloc_device_memory(grad_net_dev, out_size);
    deepmd::malloc_device_memory_sync(grad_dev, grad);
    deepmd::malloc_device_memory_sync(env_deriv_dev, env_deriv_r);
    deepmd::malloc_device_memory_sync(rij_dev, rij);
    deepmd::malloc_device_memory_sync(nlist_dev, nlist);

    deepmd::prod_virial_grad_r_gpu<double>(
        grad_net_dev, grad_dev, env_deriv_dev, rij_dev, nlist_dev, nloc, nnei);

    std::vector<double> grad_net_sycl(out_size);
    deepmd::memcpy_device_to_host(grad_net_dev, grad_net_sycl);

    deepmd::delete_device_memory(grad_net_dev);
    deepmd::delete_device_memory(grad_dev);
    deepmd::delete_device_memory(env_deriv_dev);
    deepmd::delete_device_memory(rij_dev);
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