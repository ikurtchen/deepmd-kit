// SPDX-License-Identifier: LGPL-3.0-or-later
// Debug: compare SYCL intermediate values for specific edges
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <cstdint>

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

int main() {
  sycl::queue q;
  printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  
  // Same config as production test
  constexpr int N1 = 8, N2 = 16, NG = 16, BASIS_DIM = 4;
  const int act = 0, strip = 0, ept = 4, resnet2 = 0, resnet3 = 0;
  int64_t n_edge = 32, n_node = 8, ntypes = 2;
  int one_side = 0, smooth = 0;
  float rcut = 6.0f, rcut_smth = 0.5f, protection = 0.0f, inv_nnei = 0.25f;
  int64_t e_pad = n_edge + 4;
  
  // Test data (matching production test seed 42)
  std::vector<float> edge_vec(n_edge * 3);
  std::vector<int64_t> edge_idx(n_edge * 2);
  std::vector<char> edge_mask(n_edge, 1);
  std::vector<int64_t> atype(n_node);
  std::vector<float> davg(ntypes * 4, 0.f), inv_dstd(ntypes * 4, 1.f);
  std::vector<float> w1(N1), w2(N1 * N2), w3(N2 * NG);
  std::vector<float> b2(N2), b3(NG);
  std::vector<float> idt1, idt2, idt3;
  std::vector<float> pair_table(ntypes * ntypes * N1, 0.f);
  std::vector<float> gate_table(ntypes * ntypes * NG, 0.f);
  std::vector<int> order(n_edge);
  
  srand(42);
  auto randf = []{ return (float)((double)rand() / RAND_MAX * 2.0 - 1.0); };
  for (auto& v : edge_vec) v = randf();
  for (int i = 0; i < n_node; i++) atype[i] = i % ntypes;
  for (int64_t i = 0; i < n_edge; i++) {
    edge_idx[i] = rand() % n_node;
    edge_idx[n_edge + i] = rand() % n_node;
  }
  // Build order (same as cpu_build_order)
  {
    std::vector<int64_t> counts(n_node + 1, 0);
    for (int64_t e = 0; e < n_edge; e++)
      if (edge_mask[e]) counts[edge_idx[n_edge + e] + 1]++;
    for (int64_t i = 0; i < n_node; i++) counts[i + 1] += counts[i];
    auto pos = counts;
    for (int64_t e = 0; e < n_edge; e++)
      if (edge_mask[e]) order[pos[edge_idx[n_edge + e]]++] = (int)e;
  }
  
  for (auto& v : w1) v = randf();
  for (auto& v : w2) v = randf();
  for (auto& v : w3) v = randf();
  for (auto& v : b2) v = randf();
  for (auto& v : b3) v = randf();
  
  std::vector<float> gr(n_node * BASIS_DIM * NG, 0.f);
  std::vector<float> pre2(N2 * e_pad, 0.f);
  std::vector<float> g_saved(NG * e_pad, 0.f);
  
  dpa1_graph_forward_sycl(q, N1, N2, NG, act, strip, ept, BASIS_DIM,
                           n_edge, ntypes, one_side, resnet2, resnet3,
                           smooth, rcut, rcut_smth, protection, inv_nnei,
                           edge_vec.data(), edge_idx.data(),
                           (const bool*)edge_mask.data(), atype.data(),
                           davg.data(), inv_dstd.data(),
                           w1.data(), w2.data(), b2.data(),
                           nullptr, nullptr, w3.data(), b3.data(), nullptr,
                           pair_table.data(), gate_table.data(), order.data(),
                           gr.data(), pre2.data(), g_saved.data(), e_pad);
  q.wait();
  
  // Print gr for nodes 0-3
  printf("gr (node, basis, c):\n");
  for (int node = 0; node < n_node; node++) {
    for (int k = 0; k < BASIS_DIM; k++) {
      printf("  node=%d basis=%d: ", node, k);
      for (int c = 0; c < std::min(4, NG); c++) {
        printf("%.6f ", gr[(node * BASIS_DIM + k) * NG + c]);
      }
      printf("\n");
    }
  }
  
  // Print pre2 for all channels (first 8)
  printf("\npre2 (c, edge):\n");
  for (int c = 0; c < std::min(4, N2); c++) {
    printf("  c=%d: ", c);
    for (int e = 0; e < n_edge; e++) printf("%.4f ", pre2[c * e_pad + e]);
    printf("\n");
  }
  
  // Print g_saved (first 8 channels)
  printf("\ng_saved (c, edge):\n");
  for (int c = 0; c < std::min(4, NG); c++) {
    printf("  c=%d: ", c);
    for (int e = 0; e < n_edge; e++) printf("%.4f ", g_saved[c * e_pad + e]);
    printf("\n");
  }
  
  return 0;
}
