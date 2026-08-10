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
#include "gpu_sycl.h"

namespace deepmd {
void nlist_build_sycl(int* ilist, int* temp_nlist, const double* c_cpy,
                       const int* type, const double rcut2, const int nloc,
                       const int nall, const int mem_size, const int nframes);
void nlist_build_sycl(int* ilist, int* temp_nlist, const float* c_cpy,
                       const int* type, const float rcut2, const int nloc,
                       const int nall, const int mem_size, const int nframes);
void nlist_prefix_scan_sycl(int* numneigh, int* nei_order,
                             const int* temp_nlist, const int mem_size,
                             const int nloc, const int nall, const int nrows);
}

template <typename FPTYPE>
double bench_nlist_build(int nloc, int nall, int nframes, int warmup,
                          int iters) {
  int mem_size = nall;
  int_64 nrows = int_64(nframes) * nloc;
  FPTYPE rcut = 3.5;
  FPTYPE rcut2 = rcut * rcut;

  std::vector<FPTYPE> c_cpy(nframes * nall * 3);
  std::vector<int> type(nframes * nall);
  std::srand(42);
  for (int i = 0; i < nframes * nall; i++) {
    c_cpy[i * 3 + 0] = (FPTYPE)std::rand() / RAND_MAX * 10.0;
    c_cpy[i * 3 + 1] = (FPTYPE)std::rand() / RAND_MAX * 10.0;
    c_cpy[i * 3 + 2] = (FPTYPE)std::rand() / RAND_MAX * 10.0;
    type[i] = (i < nloc) ? i : i - nloc;
  }

  FPTYPE* c_cpy_dev = NULL;
  int *ilist_dev = NULL, *temp_nlist_dev = NULL, *type_dev = NULL;
  deepmd::malloc_device_memory(ilist_dev, nrows);
  deepmd::malloc_device_memory(temp_nlist_dev, nrows * mem_size);
  deepmd::malloc_device_memory_sync(c_cpy_dev, c_cpy);
  deepmd::malloc_device_memory_sync(type_dev, type);

  sycl::queue& q = deepmd::dp_sycl_queue();

  double total_ms = 0.0;
  std::vector<double> times;
  times.reserve(iters);

  for (int iter = -warmup; iter < iters; iter++) {
    deepmd::memset_device_memory(temp_nlist_dev, -1, nrows * mem_size);
    auto start = std::chrono::high_resolution_clock::now();
    deepmd::nlist_build_sycl(ilist_dev, temp_nlist_dev, c_cpy_dev, type_dev,
                              rcut2, nloc, nall, mem_size, nframes);
    q.wait();
    auto end = std::chrono::high_resolution_clock::now();

    if (iter >= 0) {
      double ms =
          std::chrono::duration<double, std::milli>(end - start).count();
      times.push_back(ms);
    }
  }

  deepmd::delete_device_memory(ilist_dev);
  deepmd::delete_device_memory(temp_nlist_dev);
  deepmd::delete_device_memory(c_cpy_dev);
  deepmd::delete_device_memory(type_dev);

  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

double bench_nlist_prefix_scan(int nloc, int nall, int nframes, int warmup,
                                int iters) {
  int mem_size = nall + 5;
  int_64 nrows = int_64(nframes) * nloc;

  std::vector<int> temp_nlist_host(nrows * mem_size, -1);
  for (int_64 row = 0; row < nrows; row++) {
    for (int ii = 0; ii < nall; ii++) {
      if ((ii % 3) == 0) {
        temp_nlist_host[row * mem_size + ii] = ii;
      }
    }
  }

  sycl::queue& q = deepmd::dp_sycl_queue();
  int *numneigh_dev = NULL, *nei_order_dev = NULL, *temp_nlist_dev = NULL;
  numneigh_dev = sycl::malloc_device<int>(nrows, q);
  nei_order_dev = sycl::malloc_device<int>(nrows * mem_size, q);
  temp_nlist_dev = sycl::malloc_device<int>(nrows * mem_size, q);
  q.memcpy(temp_nlist_dev, temp_nlist_host.data(),
           sizeof(int) * nrows * mem_size)
      .wait();

  std::vector<double> times;
  times.reserve(iters);

  for (int iter = -warmup; iter < iters; iter++) {
    q.memset(nei_order_dev, 0, sizeof(int) * nrows * mem_size).wait();
    auto start = std::chrono::high_resolution_clock::now();
    deepmd::nlist_prefix_scan_sycl(numneigh_dev, nei_order_dev, temp_nlist_dev,
                                    mem_size, nloc, nall, nrows);
    q.wait();
    auto end = std::chrono::high_resolution_clock::now();

    if (iter >= 0) {
      double ms =
          std::chrono::duration<double, std::milli>(end - start).count();
      times.push_back(ms);
    }
  }

  sycl::free(numneigh_dev, q);
  sycl::free(nei_order_dev, q);
  sycl::free(temp_nlist_dev, q);

  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

struct BenchResult {
  double median_ms, p90_ms, stddev_ms, min_ms;
};

BenchResult benchmark_kernel_launch(double (*fn)(int, int, int, int, int),
                                     int nloc, int nall, int nframes,
                                     int warmup, int iters) {
  sycl::queue& q = deepmd::dp_sycl_queue();

  std::vector<double> times;
  times.reserve(iters);

  for (int iter = -warmup; iter < iters; iter++) {
    double ms = fn(nloc, nall, nframes, 0, 1);
    if (iter >= 0) {
      times.push_back(ms);
    }
  }

  std::sort(times.begin(), times.end());
  BenchResult r;
  r.median_ms = times[iters / 2];
  r.min_ms = times[0];
  r.p90_ms = times[std::min(iters - 1, (int)(iters * 0.9))];

  double sum = 0, sq = 0;
  for (auto t : times) {
    sum += t;
    sq += t * t;
  }
  double mean = sum / iters;
  r.stddev_ms = std::sqrt(sq / iters - mean * mean);
  return r;
}

int main(int argc, char** argv) {
  bool verbose = false;
  int warmup = 3, iters = 20;
  for (int i = 1; i < argc; i++) {
    std::string a(argv[i]);
    if (a == "-v") verbose = true;
    else if (a == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
    else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
  }

  sycl::queue& q = deepmd::dp_sycl_queue();
  std::printf(
      "# device: %s\n",
      q.get_device().get_info<sycl::info::device::name>().c_str());
  std::printf("# warmup=%d iters=%d\n", warmup, iters);

  struct Config {
    const char* name;
    const char* cls;
    int nloc;
    int nall;
    int nframes;
  };

  Config configs[] = {
      {"small_test", "edge", 4, 8, 1},
      {"medium_64", "model", 64, 128, 1},
      {"medium_128", "model", 128, 256, 1},
      {"medium_256", "model", 256, 512, 1},
      {"medium_2frm_128", "model", 64, 128, 2},
      {"medium_2frm_256", "model", 128, 256, 2},
      {"large_512", "general", 512, 1024, 1},
      {"large_2frm_512", "general", 512, 1024, 2},
      {"xl_1024", "general", 1024, 2048, 1},
  };
  constexpr int nshapes = sizeof(configs) / sizeof(configs[0]);

  std::printf(
      "# shape,class,nloc,nall,nframes,"
      "nlist_build_fp64_ms,nlist_build_fp32_ms,nlist_prefix_scan_ms\n");

  for (auto& cfg : configs) {
    if (verbose) {
      std::fprintf(stderr, "  benchmarking %s (nloc=%d nall=%d)...\n", cfg.name,
                   cfg.nloc, cfg.nall);
    }

    double build_fp64 =
        bench_nlist_build<double>(cfg.nloc, cfg.nall, cfg.nframes, warmup,
                                   iters);
    double build_fp32 = bench_nlist_build<float>(cfg.nloc, cfg.nall,
                                                  cfg.nframes, warmup, iters);
    double scan = bench_nlist_prefix_scan(cfg.nloc, cfg.nall, cfg.nframes,
                                           warmup, iters);

    std::printf("%s,%s,%d,%d,%d,%.4f,%.4f,%.4f\n", cfg.name, cfg.cls, cfg.nloc,
                cfg.nall, cfg.nframes, build_fp64, build_fp32, scan);
  }

  return 0;
}