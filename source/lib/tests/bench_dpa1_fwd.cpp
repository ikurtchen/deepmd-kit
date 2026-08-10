// SPDX-License-Identifier: LGPL-3.0-or-later
// Standalone single-kernel benchmark for dpa1_graph_forward_sycl.
// Measures forward-kernel execution time in isolation for profiling/optimization.
// Config: N1=8, N2=16, NG=16, BASIS_DIM=4, ACT=0, STRIP=0, EPT=4
//         n_edge=32, n_node=8, ntypes=2
//
// Build with SYCL (JIT, no AOT) so it can be the unitrace/stall + IGC-shader-dump target:
//   cd build_sycl && cmake --build . --target bench_dpa1_fwd -j
// Run:
//   ONEAPI_DEVICE_SELECTOR=level_zero:gpu ./build_sycl/source/lib/src/gpu/bench_dpa1_fwd
//   ONEAPI_DEVICE_SELECTOR=level_zero:gpu ./build_sycl/source/lib/src/gpu/bench_dpa1_fwd --iters 50

#include <sycl/sycl.hpp>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>
#include <numeric>
#include <chrono>

// ---- Declare SYCL kernel entry point ----
extern "C" {
void dpa1_graph_forward_sycl(
    sycl::queue& q, int N1, int N2, int NG, int act, int strip, int ept,
    int basis_dim, int64_t n_edge, int ntypes, int one_side, int resnet2,
    int resnet3, int smooth, float rcut, float rcut_smth, float protection,
    float inv_nnei, const float* edge_vec, const int64_t* edge_index,
    const bool* edge_mask, const int64_t* atype, const float* davg,
    const float* inv_dstd, const float* w1, const float* w2, const float* b2,
    const float* idt1, const float* idt2, const float* w3, const float* b3,
    const float* idt3, const float* pair_table, const float* gate_table,
    const int* order, float* gr, float* pre2_saved, float* g_saved,
    int64_t e_pad);
}

// ---- Input generation helpers ----

static void rand_fill(std::vector<float>& v, unsigned seed) {
  srand(seed);
  for (size_t i = 0; i < v.size(); ++i)
    v[i] = (float)((double)rand() / RAND_MAX * 2.0 - 1.0);
}

static std::vector<int> build_order(int64_t n_edge, const int64_t* edge_index,
                                     const char* edge_mask, int64_t n_node) {
  std::vector<int> order(n_edge);
  std::vector<int64_t> counts(n_node + 1, 0);
  for (int64_t e = 0; e < n_edge; ++e) {
    if (edge_mask[e]) counts[edge_index[n_edge + e] + 1]++;
  }
  for (int64_t i = 0; i < n_node; ++i) counts[i + 1] += counts[i];
  std::vector<int64_t> pos = counts;
  for (int64_t e = 0; e < n_edge; ++e) {
    if (edge_mask[e]) {
      order[pos[edge_index[n_edge + e]]++] = static_cast<int>(e);
    } else {
      order[e] = static_cast<int>(e);
    }
  }
  return order;
}

// ---- Benchmark configuration ----

struct FwdConfig {
  // Shape parameters (matching test config)
  int N1 = 8, N2 = 16, NG = 16;
  int BASIS_DIM = 4, ACT = 0, STRIP = 0, EPT = 4;
  int64_t n_edge = 32, n_node = 8; int ntypes = 2;
  int one_side = 0, resnet2 = 0, resnet3 = 0, smooth = 0;
  float rcut = 5.0f, rcut_smth = 0.5f, protection = 1.0f;
  float inv_nnei = 1.0f / 4.0f;
  int64_t e_pad;

  // Input host buffers
  std::vector<float> edge_vec, w1, w2, b2, w3, b3;
  std::vector<float> pair_table;
  std::vector<float> davg, inv_dstd;
  std::vector<int64_t> edge_idx, atype;
  std::vector<char> edge_mask;
  std::vector<int> order;
  // Output host buffers (for retrieval only, not correctness)
  std::vector<float> gr, pre2_saved, g_saved;

  void generate(unsigned seed) {
    e_pad = n_edge + 4;

    edge_vec.resize(n_edge * 3);
    edge_idx.resize(n_edge * 2);
    edge_mask.resize(n_edge, 1);
    atype.resize(n_node);
    davg.resize(ntypes * 4, 0.f);
    inv_dstd.resize(ntypes * 4, 1.f);
    w1.resize(N1); w2.resize(N1 * N2); b2.resize(N2);
    w3.resize(N2 * NG); b3.resize(NG);
    pair_table.resize(ntypes * ntypes * N1, 0.f);
    order.resize(n_edge);

    gr.resize(n_node * BASIS_DIM * NG, 0.f);
    pre2_saved.resize(N2 * e_pad, 0.f);
    g_saved.resize(NG * e_pad, 0.f);

    rand_fill(edge_vec, seed);
    rand_fill(w1, seed + 1);
    rand_fill(w2, seed + 2);
    rand_fill(b2, seed + 3);
    rand_fill(w3, seed + 4);
    rand_fill(b3, seed + 5);
    rand_fill(pair_table, seed + 6);

    for (int i = 0; i < n_node; ++i) atype[i] = i % ntypes;
    for (int64_t i = 0; i < n_edge; ++i) {
      edge_idx[i] = rand() % n_node;
      edge_idx[n_edge + i] = rand() % n_node;
    }
    order = build_order(n_edge, edge_idx.data(), edge_mask.data(), n_node);
  }
};

// ---- USM device-buffer wrapper ----

struct FwdDeviceBuffers {
  float *d_ev, *d_da, *d_id, *d_w1, *d_w2, *d_b2, *d_w3, *d_b3, *d_pt;
  int64_t *d_ei, *d_at;
  bool *d_em;
  int *d_od;
  float *d_gr, *d_p2, *d_gs;
  sycl::queue& q;

  FwdDeviceBuffers(const FwdConfig& cfg, sycl::queue& q_) : q(q_) {
    d_ev = sycl::malloc_device<float>(cfg.edge_vec.size(), q);
    d_ei = sycl::malloc_device<int64_t>(cfg.edge_idx.size(), q);
    d_em = sycl::malloc_device<bool>(cfg.edge_mask.size(), q);
    d_at = sycl::malloc_device<int64_t>(cfg.atype.size(), q);
    d_da = sycl::malloc_device<float>(cfg.davg.size(), q);
    d_id = sycl::malloc_device<float>(cfg.inv_dstd.size(), q);
    d_w1 = sycl::malloc_device<float>(cfg.w1.size(), q);
    d_w2 = sycl::malloc_device<float>(cfg.w2.size(), q);
    d_b2 = sycl::malloc_device<float>(cfg.b2.size(), q);
    d_w3 = sycl::malloc_device<float>(cfg.w3.size(), q);
    d_b3 = sycl::malloc_device<float>(cfg.b3.size(), q);
    d_pt = sycl::malloc_device<float>(cfg.pair_table.size(), q);
    d_od = sycl::malloc_device<int>(cfg.order.size(), q);
    d_gr = sycl::malloc_device<float>(cfg.gr.size(), q);
    d_p2 = sycl::malloc_device<float>(cfg.pre2_saved.size(), q);
    d_gs = sycl::malloc_device<float>(cfg.g_saved.size(), q);
  }

  void upload(const FwdConfig& cfg) {
    q.memcpy(d_ev, cfg.edge_vec.data(), cfg.edge_vec.size() * sizeof(float));
    q.memcpy(d_ei, cfg.edge_idx.data(), cfg.edge_idx.size() * sizeof(int64_t));
    q.memcpy(d_em, reinterpret_cast<const bool*>(cfg.edge_mask.data()), cfg.edge_mask.size() * sizeof(bool));
    q.memcpy(d_at, cfg.atype.data(), cfg.atype.size() * sizeof(int64_t));
    q.memcpy(d_da, cfg.davg.data(), cfg.davg.size() * sizeof(float));
    q.memcpy(d_id, cfg.inv_dstd.data(), cfg.inv_dstd.size() * sizeof(float));
    q.memcpy(d_w1, cfg.w1.data(), cfg.w1.size() * sizeof(float));
    q.memcpy(d_w2, cfg.w2.data(), cfg.w2.size() * sizeof(float));
    q.memcpy(d_b2, cfg.b2.data(), cfg.b2.size() * sizeof(float));
    q.memcpy(d_w3, cfg.w3.data(), cfg.w3.size() * sizeof(float));
    q.memcpy(d_b3, cfg.b3.data(), cfg.b3.size() * sizeof(float));
    q.memcpy(d_pt, cfg.pair_table.data(), cfg.pair_table.size() * sizeof(float));
    q.memcpy(d_od, cfg.order.data(), cfg.order.size() * sizeof(int));
    q.memset(d_gr, 0, cfg.gr.size() * sizeof(float));
    q.memset(d_p2, 0, cfg.pre2_saved.size() * sizeof(float));
    q.memset(d_gs, 0, cfg.g_saved.size() * sizeof(float)).wait();
  }

  void retrieve(FwdConfig& cfg) {
    q.memcpy(cfg.gr.data(), d_gr, cfg.gr.size() * sizeof(float));
    q.memcpy(cfg.pre2_saved.data(), d_p2, cfg.pre2_saved.size() * sizeof(float));
    q.memcpy(cfg.g_saved.data(), d_gs, cfg.g_saved.size() * sizeof(float)).wait();
  }

  ~FwdDeviceBuffers() {
    sycl::free(d_ev, q); sycl::free(d_ei, q); sycl::free(d_em, q);
    sycl::free(d_at, q); sycl::free(d_da, q); sycl::free(d_id, q);
    sycl::free(d_w1, q); sycl::free(d_w2, q); sycl::free(d_b2, q);
    sycl::free(d_w3, q); sycl::free(d_b3, q); sycl::free(d_pt, q);
    sycl::free(d_od, q); sycl::free(d_gr, q); sycl::free(d_p2, q);
    sycl::free(d_gs, q);
  }
};

// ---- Statistics helpers ----

static double median(std::vector<double>& v) {
  size_t n = v.size();
  if (n == 0) return 0.0;
  std::sort(v.begin(), v.end());
  if (n % 2 == 0) return (v[n / 2 - 1] + v[n / 2]) * 0.5;
  return v[n / 2];
}

static double p90(std::vector<double>& v) {
  size_t n = v.size();
  if (n == 0) return 0.0;
  std::sort(v.begin(), v.end());
  size_t idx = static_cast<size_t>(n * 0.9);
  if (idx >= n) idx = n - 1;
  return v[idx];
}

static double mean(const std::vector<double>& v) {
  if (v.empty()) return 0.0;
  return std::accumulate(v.begin(), v.end(), 0.0) / v.size();
}

// ---- Main benchmark ----

int main(int argc, char** argv) {
  int warmup = 3, iters = 20;
  unsigned seed = 42;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
    else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
    else if (a == "--seed" && i + 1 < argc) seed = (unsigned)std::atoi(argv[++i]);
  }

  try {
    sycl::queue q{sycl::gpu_selector_v};
    auto device = q.get_device();
    std::printf("device    : %s\n", device.get_info<sycl::info::device::name>().c_str());
    std::printf("config    : N1=%d N2=%d NG=%d BASIS_DIM=%d ACT=%d STRIP=%d EPT=%d\n",
                8, 16, 16, 4, 0, 0, 4);
    std::printf("data      : n_edge=%d n_node=%d ntypes=%d seed=%u\n",
                32, 8, 2, seed);
    std::printf("benchmarks: warmup=%d iters=%d\n\n", warmup, iters);

    FwdConfig cfg;
    cfg.generate(seed);

    // ---- Device allocation + upload ----
    FwdDeviceBuffers dev(cfg, q);
    dev.upload(cfg);

    // ---- Warmup ----
    std::printf("--- warmup (%d iterations) ---\n", warmup);
    for (int i = 0; i < warmup; ++i) {
      dpa1_graph_forward_sycl(q, cfg.N1, cfg.N2, cfg.NG, cfg.ACT, cfg.STRIP,
                               cfg.EPT, cfg.BASIS_DIM, cfg.n_edge, cfg.ntypes,
                               cfg.one_side, cfg.resnet2, cfg.resnet3,
                               cfg.smooth, cfg.rcut, cfg.rcut_smth,
                               cfg.protection, cfg.inv_nnei,
                               dev.d_ev, dev.d_ei, dev.d_em, dev.d_at,
                               dev.d_da, dev.d_id,
                               dev.d_w1, dev.d_w2, dev.d_b2,
                               nullptr, nullptr,
                               dev.d_w3, dev.d_b3, nullptr,
                               dev.d_pt, nullptr, dev.d_od,
                               dev.d_gr, dev.d_p2, dev.d_gs, cfg.e_pad);
    }
    q.wait();
    std::printf("  warmup complete\n\n");

    // ---- Timed runs ----
    std::printf("--- timed runs (%d iterations) ---\n", iters);
    std::vector<double> times_ms;
    times_ms.reserve(iters);

    for (int i = 0; i < iters; ++i) {
      auto t0 = std::chrono::high_resolution_clock::now();

      dpa1_graph_forward_sycl(q, cfg.N1, cfg.N2, cfg.NG, cfg.ACT, cfg.STRIP,
                               cfg.EPT, cfg.BASIS_DIM, cfg.n_edge, cfg.ntypes,
                               cfg.one_side, cfg.resnet2, cfg.resnet3,
                               cfg.smooth, cfg.rcut, cfg.rcut_smth,
                               cfg.protection, cfg.inv_nnei,
                               dev.d_ev, dev.d_ei, dev.d_em, dev.d_at,
                               dev.d_da, dev.d_id,
                               dev.d_w1, dev.d_w2, dev.d_b2,
                               nullptr, nullptr,
                               dev.d_w3, dev.d_b3, nullptr,
                               dev.d_pt, nullptr, dev.d_od,
                               dev.d_gr, dev.d_p2, dev.d_gs, cfg.e_pad);
      q.wait();  // host sync for wall-clock timing

      auto t1 = std::chrono::high_resolution_clock::now();
      double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      times_ms.push_back(ms);
      std::printf("  iter %2d: %8.3f ms\n", i + 1, ms);
    }

    // ---- Summary statistics ----
    std::vector<double> sorted = times_ms;
    std::sort(sorted.begin(), sorted.end());

    double min_ms = sorted.front();
    double max_ms = sorted.back();
    double med_ms = median(sorted);
    double p90_ms = p90(sorted);
    double avg_ms = mean(times_ms);

    // Standard deviation
    double var = 0.0;
    for (double t : times_ms) var += (t - avg_ms) * (t - avg_ms);
    double std_ms = std::sqrt(var / times_ms.size());

    std::printf("\n--- summary ---\n");
    std::printf("  count    : %zu\n", times_ms.size());
    std::printf("  avg      : %8.3f ms\n", avg_ms);
    std::printf("  median   : %8.3f ms\n", med_ms);
    std::printf("  p90      : %8.3f ms\n", p90_ms);
    std::printf("  min      : %8.3f ms\n", min_ms);
    std::printf("  max      : %8.3f ms\n", max_ms);
    std::printf("  stddev   : %8.3f ms\n", std_ms);

    // Retrieve outputs (no correctness check)
    dev.retrieve(cfg);
    std::printf("\n  output shape: gr=(%zu) pre2=(%zu) g_saved=(%zu)\n",
                cfg.gr.size(), cfg.pre2_saved.size(), cfg.g_saved.size());

    // Perf metric: us per edge
    printf("  us/edge   : %8.3f\n", med_ms * 1000.0 / cfg.n_edge);

    printf("\nbench_dpa1_fwd: PASS (timing only)\n");
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "SYCL exception: %s (%s:%d)\n",
                 e.what(), __FILE__, __LINE__);
    return 1;
  }
  return 0;
}