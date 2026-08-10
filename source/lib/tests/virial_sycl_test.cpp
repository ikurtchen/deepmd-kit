#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "device.h"
#include "gpu_sycl.h"
#include "prod_virial.h"

namespace deepmd {
template <typename FPTYPE>
void prod_virial_a_gpu(FPTYPE* virial, FPTYPE* atom_virial,
                       const FPTYPE* net_deriv, const FPTYPE* in_deriv,
                       const FPTYPE* rij, const int* nlist, const int nloc,
                       const int nall, const int nnei);
template <typename FPTYPE>
void prod_virial_r_gpu(FPTYPE* virial, FPTYPE* atom_virial,
                       const FPTYPE* net_deriv, const FPTYPE* in_deriv,
                       const FPTYPE* rij, const int* nlist, const int nloc,
                       const int nall, const int nnei);
}  // namespace deepmd

template <typename FPTYPE>
void prod_virial_a_cpu_ref(FPTYPE* virial,
                           FPTYPE* atom_virial,
                           const FPTYPE* net_deriv,
                           const FPTYPE* in_deriv,
                           const FPTYPE* rij,
                           const int* nlist,
                           const int nloc,
                           const int nall,
                           const int nnei) {
  memset(virial, 0, sizeof(FPTYPE) * 9);
  memset(atom_virial, 0, sizeof(FPTYPE) * 9 * nall);
  const int ndescrpt = nnei * 4;
  for (int i = 0; i < nloc; i++) {
    for (int jj = 0; jj < nnei; jj++) {
      int j_idx = nlist[i * nnei + jj];
      if (j_idx < 0) continue;
      for (int dd0 = 0; dd0 < 3; dd0++) {
        for (int dd1 = 0; dd1 < 3; dd1++) {
          int idz = dd0 * 3 + dd1;
          FPTYPE vt = (FPTYPE)0.;
          for (int idw = 0; idw < 4; idw++) {
            vt += net_deriv[i * ndescrpt + jj * 4 + idw] *
                  rij[i * nnei * 3 + jj * 3 + dd1] *
                  in_deriv[i * ndescrpt * 3 + (jj * 4 + idw) * 3 + dd0];
          }
          atom_virial[j_idx * 9 + idz] += vt;
        }
      }
    }
  }
  for (int k = 0; k < 9; k++) {
    for (int ii = 0; ii < nall; ii++) {
      virial[k] += atom_virial[ii * 9 + k];
    }
  }
}

template <typename FPTYPE>
void prod_virial_r_cpu_ref(FPTYPE* virial,
                           FPTYPE* atom_virial,
                           const FPTYPE* net_deriv,
                           const FPTYPE* in_deriv,
                           const FPTYPE* rij,
                           const int* nlist,
                           const int nloc,
                           const int nall,
                           const int nnei) {
  memset(virial, 0, sizeof(FPTYPE) * 9);
  memset(atom_virial, 0, sizeof(FPTYPE) * 9 * nall);
  const int ndescrpt = nnei * 1;
  for (int i = 0; i < nloc; i++) {
    for (int jj = 0; jj < nnei; jj++) {
      int j_idx = nlist[i * nnei + jj];
      if (j_idx < 0) continue;
      for (int dd0 = 0; dd0 < 3; dd0++) {
        for (int dd1 = 0; dd1 < 3; dd1++) {
          int idz = dd0 * 3 + dd1;
          atom_virial[j_idx * 9 + idz] +=
              net_deriv[i * ndescrpt + jj] *
              rij[i * nnei * 3 + jj * 3 + dd1] *
              in_deriv[i * ndescrpt * 3 + jj * 3 + dd0];
        }
      }
    }
  }
  for (int k = 0; k < 9; k++) {
    for (int ii = 0; ii < nall; ii++) {
      virial[k] += atom_virial[ii * 9 + k];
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

  std::vector<double> net_deriv_a(nloc * ndescrpt_a);
  std::vector<double> in_deriv_a(nloc * ndescrpt_a * 3);
  std::vector<double> rij(nloc * nnei * 3);
  std::vector<double> net_deriv_r(nloc * ndescrpt_r);
  std::vector<double> in_deriv_r(nloc * ndescrpt_r * 3);

  std::srand(42);
  for (size_t i = 0; i < net_deriv_a.size(); i++)
    net_deriv_a[i] = (double)std::rand() / RAND_MAX - 0.5;
  for (size_t i = 0; i < in_deriv_a.size(); i++)
    in_deriv_a[i] = (double)std::rand() / RAND_MAX - 0.5;
  for (size_t i = 0; i < rij.size(); i++)
    rij[i] = (double)std::rand() / RAND_MAX - 0.5;
  for (size_t i = 0; i < net_deriv_r.size(); i++)
    net_deriv_r[i] = (double)std::rand() / RAND_MAX - 0.5;
  for (size_t i = 0; i < in_deriv_r.size(); i++)
    in_deriv_r[i] = (double)std::rand() / RAND_MAX - 0.5;

  std::vector<int> nlist(nloc * nnei);
  for (int i = 0; i < nloc; i++) {
    for (int j = 0; j < nnei; j++) {
      int val = (i + j) % nall;
      if (j >= nnei / 2) val = (i + j + 2) % nall;
      nlist[i * nnei + j] = val;
    }
  }

  // Test 1: prod_virial_a
  {
    std::printf("Test 1: prod_virial_a (double, nloc=%d, nall=%d, nnei=%d)\n",
                nloc, nall, nnei);

    std::vector<double> virial_ref(9);
    std::vector<double> atom_virial_ref(9 * nall);
    prod_virial_a_cpu_ref<double>(virial_ref.data(), atom_virial_ref.data(),
                                   net_deriv_a.data(), in_deriv_a.data(),
                                   rij.data(), nlist.data(), nloc, nall, nnei);

    double *virial_dev = NULL, *atom_virial_dev = NULL;
    double *net_deriv_dev = NULL, *in_deriv_dev = NULL, *rij_dev = NULL;
    int* nlist_dev = NULL;
    deepmd::malloc_device_memory(virial_dev, 9);
    deepmd::malloc_device_memory(atom_virial_dev, 9 * nall);
    deepmd::malloc_device_memory_sync(net_deriv_dev, net_deriv_a);
    deepmd::malloc_device_memory_sync(in_deriv_dev, in_deriv_a);
    deepmd::malloc_device_memory_sync(rij_dev, rij);
    deepmd::malloc_device_memory_sync(nlist_dev, nlist);

    deepmd::prod_virial_a_gpu<double>(virial_dev, atom_virial_dev,
                                       net_deriv_dev, in_deriv_dev, rij_dev,
                                       nlist_dev, nloc, nall, nnei);

    std::vector<double> virial_sycl(9);
    std::vector<double> atom_virial_sycl(9 * nall);
    deepmd::memcpy_device_to_host(virial_dev, virial_sycl);
    deepmd::memcpy_device_to_host(atom_virial_dev, atom_virial_sycl);

    deepmd::delete_device_memory(virial_dev);
    deepmd::delete_device_memory(atom_virial_dev);
    deepmd::delete_device_memory(net_deriv_dev);
    deepmd::delete_device_memory(in_deriv_dev);
    deepmd::delete_device_memory(rij_dev);
    deepmd::delete_device_memory(nlist_dev);

    bool ok_virial = allclose(virial_sycl, virial_ref, 1e-5, 1e-7);
    bool ok_atom = allclose(atom_virial_sycl, atom_virial_ref, 1e-5, 1e-7);

    if (ok_virial && ok_atom) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL (virial=%d, atom_virial=%d)\n",
                  ok_virial ? 1 : 0, ok_atom ? 1 : 0);
      failed++;
    }
  }

  // Test 2: prod_virial_r
  {
    std::printf("Test 2: prod_virial_r (double, nloc=%d, nall=%d, nnei=%d)\n",
                nloc, nall, nnei);

    std::vector<double> virial_ref(9);
    std::vector<double> atom_virial_ref(9 * nall);
    prod_virial_r_cpu_ref<double>(virial_ref.data(), atom_virial_ref.data(),
                                   net_deriv_r.data(), in_deriv_r.data(),
                                   rij.data(), nlist.data(), nloc, nall, nnei);

    double *virial_dev = NULL, *atom_virial_dev = NULL;
    double *net_deriv_dev = NULL, *in_deriv_dev = NULL, *rij_dev = NULL;
    int* nlist_dev = NULL;
    deepmd::malloc_device_memory(virial_dev, 9);
    deepmd::malloc_device_memory(atom_virial_dev, 9 * nall);
    deepmd::malloc_device_memory_sync(net_deriv_dev, net_deriv_r);
    deepmd::malloc_device_memory_sync(in_deriv_dev, in_deriv_r);
    deepmd::malloc_device_memory_sync(rij_dev, rij);
    deepmd::malloc_device_memory_sync(nlist_dev, nlist);

    deepmd::prod_virial_r_gpu<double>(virial_dev, atom_virial_dev,
                                       net_deriv_dev, in_deriv_dev, rij_dev,
                                       nlist_dev, nloc, nall, nnei);

    std::vector<double> virial_sycl(9);
    std::vector<double> atom_virial_sycl(9 * nall);
    deepmd::memcpy_device_to_host(virial_dev, virial_sycl);
    deepmd::memcpy_device_to_host(atom_virial_dev, atom_virial_sycl);

    deepmd::delete_device_memory(virial_dev);
    deepmd::delete_device_memory(atom_virial_dev);
    deepmd::delete_device_memory(net_deriv_dev);
    deepmd::delete_device_memory(in_deriv_dev);
    deepmd::delete_device_memory(rij_dev);
    deepmd::delete_device_memory(nlist_dev);

    bool ok_virial = allclose(virial_sycl, virial_ref, 1e-5, 1e-7);
    bool ok_atom = allclose(atom_virial_sycl, atom_virial_ref, 1e-5, 1e-7);

    if (ok_virial && ok_atom) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL (virial=%d, atom_virial=%d)\n",
                  ok_virial ? 1 : 0, ok_atom ? 1 : 0);
      failed++;
    }
  }

  std::printf("\n==========\nResults: %d passed, %d failed\n", passed, failed);
  return (failed > 0) ? 1 : 0;
}