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
void env_mat_a_sycl(double* em, double* em_deriv, double* rij,
                     const double* coord, const double* avg, const double* std,
                     const int* type, const int* nlist, const int nnei,
                     const double rmin, const double rmax, const int nloc,
                     const int nall, const int nframes);
void env_mat_r_sycl(double* em, double* em_deriv, double* rij,
                     const double* coord, const double* avg, const double* std,
                     const int* type, const int* nlist, const int nnei,
                     const double rmin, const double rmax, const int nloc,
                     const int nall, const int nframes);
}  // namespace deepmd

struct BenchResult {
  double median_ms, p90_ms, stddev_ms, min_ms;
  bool valid;
};

BenchResult bench_env_mat_a(int nframes, int nloc, int nall, int nnei,
                             int warmup, int iters) {
  double rmin = 0.5, rmax = 5.0;
  int_64 nblocks = int_64(nframes) * nloc;
  int ndescrpt_a = nnei * 4;

  int n_em = nblocks * nnei * 4;
  int n_deriv = nblocks * nnei * 12;
  int n_rij = nblocks * nnei * 3;

  std::vector<double> coord(nframes * nall * 3);
  std::vector<int> type(nframes * nall);
  std::vector<int> nlist(nblocks * nnei);
  std::vector<double> avg(nall * ndescrpt_a);
  std::vector<double> stddev(nall * ndescrpt_a);

  std::srand(42);
  for (int i = 0; i < nframes * nall; i++) {
    coord[i * 3 + 0] = (double)std::rand() / RAND_MAX * 5.0;
    coord[i * 3 + 1] = (double)std::rand() / RAND_MAX * 5.0;
    coord[i * 3 + 2] = (double)std::rand() / RAND_MAX * 5.0;
    type[i] = i % 2 + 1;
  }
  for (int_64 i = 0; i < nblocks; i++) {
    for (int j = 0; j < nnei; j++) {
      nlist[i * nnei + j] = (j < nall) ? j : -1;
    }
  }
  for (int i = 0; i < nall * ndescrpt_a; i++) {
    avg[i] = 0.1 + 0.01 * (i % nall);
    stddev[i] = 1.0 + 0.001 * (i % nall);
  }

  sycl::queue& q = deepmd::dp_sycl_queue();
  double *em_dev, *em_deriv_dev, *rij_dev, *coord_dev, *avg_dev, *std_dev;
  int *type_dev, *nlist_dev;
  em_dev = sycl::malloc_device<double>(n_em, q);
  em_deriv_dev = sycl::malloc_device<double>(n_deriv, q);
  rij_dev = sycl::malloc_device<double>(n_rij, q);
  coord_dev = sycl::malloc_device<double>(nframes * nall * 3, q);
  avg_dev = sycl::malloc_device<double>(nall * ndescrpt_a, q);
  std_dev = sycl::malloc_device<double>(nall * ndescrpt_a, q);
  type_dev = sycl::malloc_device<int>(nframes * nall, q);
  nlist_dev = sycl::malloc_device<int>(nblocks * nnei, q);

  q.memcpy(coord_dev, coord.data(), sizeof(double) * nframes * nall * 3);
  q.memcpy(avg_dev, avg.data(), sizeof(double) * nall * ndescrpt_a);
  q.memcpy(std_dev, stddev.data(), sizeof(double) * nall * ndescrpt_a);
  q.memcpy(type_dev, type.data(), sizeof(int) * nframes * nall);
  q.memcpy(nlist_dev, nlist.data(), sizeof(int) * nblocks * nnei).wait();

  std::vector<double> times;
  times.reserve(iters);

  for (int iter = -warmup; iter < iters; iter++) {
    q.memset(em_dev, 0, sizeof(double) * n_em).wait();
    q.memset(em_deriv_dev, 0, sizeof(double) * n_deriv).wait();
    q.memset(rij_dev, 0, sizeof(double) * n_rij).wait();

    auto start = std::chrono::high_resolution_clock::now();
    deepmd::env_mat_a_sycl(em_dev, em_deriv_dev, rij_dev, coord_dev, avg_dev,
                            std_dev, type_dev, nlist_dev, nnei, rmin, rmax,
                            nloc, nall, nframes);
    q.wait();
    auto end = std::chrono::high_resolution_clock::now();

    if (iter >= 0) {
      double ms =
          std::chrono::duration<double, std::milli>(end - start).count();
      times.push_back(ms);
    }
  }

  sycl::free(em_dev, q);
  sycl::free(em_deriv_dev, q);
  sycl::free(rij_dev, q);
  sycl::free(coord_dev, q);
  sycl::free(avg_dev, q);
  sycl::free(std_dev, q);
  sycl::free(type_dev, q);
  sycl::free(nlist_dev, q);

  std::sort(times.begin(), times.end());
  BenchResult r;
  r.valid = true;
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

BenchResult bench_env_mat_r(int nframes, int nloc, int nall, int nnei,
                             int warmup, int iters) {
  double rmin = 0.5, rmax = 5.0;
  int_64 nblocks = int_64(nframes) * nloc;
  int ndescrpt_r = nnei;

  int n_em = nblocks * nnei;
  int n_deriv = nblocks * nnei * 3;
  int n_rij = nblocks * nnei * 3;

  std::vector<double> coord(nframes * nall * 3);
  std::vector<int> type(nframes * nall);
  std::vector<int> nlist(nblocks * nnei);
  std::vector<double> avg(nall * ndescrpt_r);
  std::vector<double> stddev(nall * ndescrpt_r);

  std::srand(42);
  for (int i = 0; i < nframes * nall; i++) {
    coord[i * 3 + 0] = (double)std::rand() / RAND_MAX * 5.0;
    coord[i * 3 + 1] = (double)std::rand() / RAND_MAX * 5.0;
    coord[i * 3 + 2] = (double)std::rand() / RAND_MAX * 5.0;
    type[i] = i % 2 + 1;
  }
  for (int_64 i = 0; i < nblocks; i++) {
    for (int j = 0; j < nnei; j++) {
      nlist[i * nnei + j] = (j < nall) ? j : -1;
    }
  }
  for (int i = 0; i < nall * ndescrpt_r; i++) {
    avg[i] = 0.05 + 0.01 * (i % nall);
    stddev[i] = 1.0 + 0.001 * (i % nall);
  }

  sycl::queue& q = deepmd::dp_sycl_queue();
  double *em_dev, *em_deriv_dev, *rij_dev, *coord_dev, *avg_dev, *std_dev;
  int *type_dev, *nlist_dev;
  em_dev = sycl::malloc_device<double>(n_em, q);
  em_deriv_dev = sycl::malloc_device<double>(n_deriv, q);
  rij_dev = sycl::malloc_device<double>(n_rij, q);
  coord_dev = sycl::malloc_device<double>(nframes * nall * 3, q);
  avg_dev = sycl::malloc_device<double>(nall * ndescrpt_r, q);
  std_dev = sycl::malloc_device<double>(nall * ndescrpt_r, q);
  type_dev = sycl::malloc_device<int>(nframes * nall, q);
  nlist_dev = sycl::malloc_device<int>(nblocks * nnei, q);

  q.memcpy(coord_dev, coord.data(), sizeof(double) * nframes * nall * 3);
  q.memcpy(avg_dev, avg.data(), sizeof(double) * nall * ndescrpt_r);
  q.memcpy(std_dev, stddev.data(), sizeof(double) * nall * ndescrpt_r);
  q.memcpy(type_dev, type.data(), sizeof(int) * nframes * nall);
  q.memcpy(nlist_dev, nlist.data(), sizeof(int) * nblocks * nnei).wait();

  std::vector<double> times;
  times.reserve(iters);

  for (int iter = -warmup; iter < iters; iter++) {
    q.memset(em_dev, 0, sizeof(double) * n_em).wait();
    q.memset(em_deriv_dev, 0, sizeof(double) * n_deriv).wait();
    q.memset(rij_dev, 0, sizeof(double) * n_rij).wait();

    auto start = std::chrono::high_resolution_clock::now();
    deepmd::env_mat_r_sycl(em_dev, em_deriv_dev, rij_dev, coord_dev, avg_dev,
                            std_dev, type_dev, nlist_dev, nnei, rmin, rmax,
                            nloc, nall, nframes);
    q.wait();
    auto end = std::chrono::high_resolution_clock::now();

    if (iter >= 0) {
      double ms =
          std::chrono::duration<double, std::milli>(end - start).count();
      times.push_back(ms);
    }
  }

  sycl::free(em_dev, q);
  sycl::free(em_deriv_dev, q);
  sycl::free(rij_dev, q);
  sycl::free(coord_dev, q);
  sycl::free(avg_dev, q);
  sycl::free(std_dev, q);
  sycl::free(type_dev, q);
  sycl::free(nlist_dev, q);

  std::sort(times.begin(), times.end());
  BenchResult r;
  r.valid = true;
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
    int nframes;
    int nloc;
    int nall;
    int nnei;
  };

  Config configs[] = {
      {"small_test", "edge", 1, 4, 8, 4},
      {"medium_64", "model", 1, 32, 64, 32},
      {"medium_128", "model", 1, 64, 128, 64},
      {"medium_256", "model", 1, 128, 256, 128},
      {"medium_2frm_128", "model", 2, 64, 128, 64},
      {"medium_2frm_256", "model", 2, 128, 256, 128},
      {"large_512", "general", 1, 256, 512, 256},
      {"large_2frm_512", "general", 2, 256, 512, 256},
      {"xl_1024", "general", 1, 512, 1024, 512},
  };
  constexpr int nshapes = sizeof(configs) / sizeof(configs[0]);

  std::printf("# shape,class,nframes,nloc,nall,nnei,"
              "env_mat_a_fp64_ms,env_mat_r_fp64_ms\n");

  for (auto& cfg : configs) {
    if (verbose) {
      std::fprintf(stderr, "  benchmarking %s (nloc=%d nnei=%d)...\n",
                   cfg.name, cfg.nloc, cfg.nnei);
    }

    BenchResult ra = bench_env_mat_a(cfg.nframes, cfg.nloc, cfg.nall, cfg.nnei,
                                      warmup, iters);
    BenchResult rr = bench_env_mat_r(cfg.nframes, cfg.nloc, cfg.nall, cfg.nnei,
                                      warmup, iters);

    std::printf("%s,%s,%d,%d,%d,%d,%.4f,%.4f\n", cfg.name, cfg.cls,
                cfg.nframes, cfg.nloc, cfg.nall, cfg.nnei, ra.median_ms,
                rr.median_ms);
  }

  std::printf("\ndone.\n");
  return 0;
}