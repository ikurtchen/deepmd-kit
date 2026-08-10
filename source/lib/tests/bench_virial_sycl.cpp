#ifndef DEEPMD_USE_SYCL
#define DEEPMD_USE_SYCL 1
#endif

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#include "device.h"
#include "prod_virial.h"

template <typename FPTYPE>
double bench_prod_virial_a(int nloc, int nall, int nnei, int warmup,
                           int iters) {
  int ndescrpt = nnei * 4;
  std::vector<FPTYPE> net_deriv(nloc * ndescrpt);
  std::vector<FPTYPE> in_deriv(nloc * ndescrpt * 3);
  std::vector<FPTYPE> rij(nloc * nnei * 3);
  std::vector<int> nlist(nloc * nnei);
  std::srand(42);
  for (size_t i = 0; i < net_deriv.size(); i++)
    net_deriv[i] = (FPTYPE)std::rand() / RAND_MAX - (FPTYPE)0.5;
  for (size_t i = 0; i < in_deriv.size(); i++)
    in_deriv[i] = (FPTYPE)std::rand() / RAND_MAX - (FPTYPE)0.5;
  for (size_t i = 0; i < rij.size(); i++)
    rij[i] = (FPTYPE)std::rand() / RAND_MAX - (FPTYPE)0.5;
  for (int i = 0; i < nloc; i++)
    for (int j = 0; j < nnei; j++)
      nlist[i * nnei + j] = (i + j) % nall;

  FPTYPE *virial_dev = NULL, *atom_virial_dev = NULL;
  FPTYPE *net_deriv_dev = NULL, *in_deriv_dev = NULL, *rij_dev = NULL;
  int *nlist_dev = NULL;
  deepmd::malloc_device_memory(virial_dev, 9);
  deepmd::malloc_device_memory(atom_virial_dev, 9 * nall);
  deepmd::malloc_device_memory_sync(net_deriv_dev, net_deriv);
  deepmd::malloc_device_memory_sync(in_deriv_dev, in_deriv);
  deepmd::malloc_device_memory_sync(rij_dev, rij);
  deepmd::malloc_device_memory_sync(nlist_dev, nlist);

  sycl::queue &q = deepmd::dp_sycl_queue();

  std::vector<double> times;
  times.reserve(iters);

  for (int iter = -warmup; iter < iters; iter++) {
    FPTYPE zero = 0;
    q.memset(virial_dev, 0, sizeof(FPTYPE) * 9);
    q.memset(atom_virial_dev, 0, sizeof(FPTYPE) * 9 * nall);
    q.wait();

    auto start = std::chrono::high_resolution_clock::now();
    deepmd::prod_virial_a_gpu<FPTYPE>(virial_dev, atom_virial_dev,
                                       net_deriv_dev, in_deriv_dev, rij_dev,
                                       nlist_dev, nloc, nall, nnei);
    auto end = std::chrono::high_resolution_clock::now();

    if (iter >= 0) {
      double ms = std::chrono::duration<double, std::milli>(end - start)
                      .count();
      times.push_back(ms);
    }
  }

  deepmd::delete_device_memory(virial_dev);
  deepmd::delete_device_memory(atom_virial_dev);
  deepmd::delete_device_memory(net_deriv_dev);
  deepmd::delete_device_memory(in_deriv_dev);
  deepmd::delete_device_memory(rij_dev);
  deepmd::delete_device_memory(nlist_dev);

  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

int main() {
  sycl::queue &q = deepmd::dp_sycl_queue();
  std::printf(
      "device: %s\n",
      q.get_device().get_info<sycl::info::device::name>().c_str());

  // Shape set: representative ML workload sizes
  struct Config {
    const char *name;
    int nloc;
    int nall;
    int nnei;
  };
  Config configs[] = {
      {"small  (4,6,8)", 4, 6, 8},
      {"medium (128,192,32)", 128, 192, 32},
      {"medium (256,384,64)", 256, 384, 64},
      {"large  (512,768,128)", 512, 768, 128},
      {"large  (1024,1536,128)", 1024, 1536, 128},
  };
  const int warmup = 3, iters = 20;

  std::printf("\n%-30s %12s %12s\n", "Config", "FP32(ms)", "FP64(ms)");
  std::printf("%-30s %12s %12s\n", "------", "--------", "--------");

  for (auto &cfg : configs) {
    double fp32 = bench_prod_virial_a<float>(cfg.nloc, cfg.nall, cfg.nnei,
                                              warmup, iters);
    double fp64 = bench_prod_virial_a<double>(cfg.nloc, cfg.nall, cfg.nnei,
                                               warmup, iters);
    std::printf("%-30s %12.4f %12.4f\n", cfg.name, fp32, fp64);
  }

  std::printf("\ndone.\n");
  return 0;
}