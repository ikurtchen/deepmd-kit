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
  constexpr int N1 = 8, N2 = 16, NG = 16, BASIS_DIM = 4;
  const int act = 0, strip = 0, ept = 4;
  int64_t n_edge = 32, n_node = 8, ntypes = 2;
  int one_side = 0, resnet2 = 0, resnet3 = 0, smooth = 0;
  float rcut = 5.0f, rcut_smth = 0.5f, protection = 1.0f, inv_nnei = 0.25f;

  std::vector<float> edge_vec(n_edge * 3);
  std::vector<int64_t> edge_idx(n_edge * 2);
  std::vector<char> edge_mask(n_edge, 1);
  std::vector<int64_t> atype(n_node);
  std::vector<float> davg(ntypes * 4, 0.f), inv_dstd(ntypes * 4, 1.f);
  std::vector<float> w1(N1), w2(N1 * N2), b2(N2);
  std::vector<float> w3(N2 * NG), b3(NG);
  std::vector<float> pair_table(ntypes * ntypes * N1, 0.f);
  std::vector<int> order(n_edge);

  auto rand_fill = [](std::vector<float>& v) { for (auto& x : v) x = (float)rand() / RAND_MAX; };
  srand(42); rand_fill(edge_vec);
  srand(43); rand_fill(w1);
  srand(44); rand_fill(w2);
  srand(45); rand_fill(b2);
  srand(46); rand_fill(w3);
  srand(47); rand_fill(b3);
  srand(48); rand_fill(pair_table);

  for (int i = 0; i < n_node; ++i) atype[i] = i % ntypes;
  srand(99);
  for (int64_t i = 0; i < n_edge; ++i) {
    edge_idx[i] = rand() % n_node;
    edge_idx[n_edge + i] = rand() % n_node;
  }
  // Build CSR order
  std::vector<int> head(n_node, -1), next(n_edge, -1);
  for (int64_t i = 0; i < n_edge; ++i) {
    int dst = edge_idx[n_edge + i];
    if (head[dst] == -1) { head[dst] = i; }
    else { next[i] = next[head[dst]]; next[head[dst]] = i; }
  }
  int pos = 0;
  for (int n = 0; n < n_node; ++n)
    for (int e = head[n]; e != -1; e = next[e]) order[pos++] = e;

  int64_t e_pad = n_edge + 4;
  std::vector<float> gr_sycl(n_node * BASIS_DIM * NG, 0.f);
  std::vector<float> pre2_sycl(N2 * e_pad, 0.f);
  std::vector<float> g_saved_sycl(NG * e_pad, 0.f);

  printf("Starting SYCL forward...\n"); fflush(stdout);

  auto* d_ev = sycl::malloc_device<float>(edge_vec.size(), q);
  auto* d_ei = sycl::malloc_device<int64_t>(edge_idx.size(), q);
  auto* d_em = sycl::malloc_device<bool>(edge_mask.size(), q);
  auto* d_at = sycl::malloc_device<int64_t>(atype.size(), q);
  auto* d_da = sycl::malloc_device<float>(davg.size(), q);
  auto* d_id = sycl::malloc_device<float>(inv_dstd.size(), q);
  auto* d_w1 = sycl::malloc_device<float>(w1.size(), q);
  auto* d_w2 = sycl::malloc_device<float>(w2.size(), q);
  auto* d_b2 = sycl::malloc_device<float>(b2.size(), q);
  auto* d_w3 = sycl::malloc_device<float>(w3.size(), q);
  auto* d_b3 = sycl::malloc_device<float>(b3.size(), q);
  auto* d_pt = sycl::malloc_device<float>(pair_table.size(), q);
  auto* d_od = sycl::malloc_device<int>(order.size(), q);
  auto* d_gr = sycl::malloc_device<float>(gr_sycl.size(), q);
  auto* d_p2 = sycl::malloc_device<float>(pre2_sycl.size(), q);
  auto* d_gs = sycl::malloc_device<float>(g_saved_sycl.size(), q);

  q.memcpy(d_ev, edge_vec.data(), edge_vec.size() * sizeof(float));
  q.memcpy(d_ei, edge_idx.data(), edge_idx.size() * sizeof(int64_t));
  q.memcpy(d_em, reinterpret_cast<const bool*>(edge_mask.data()), edge_mask.size() * sizeof(bool));
  q.memcpy(d_at, atype.data(), atype.size() * sizeof(int64_t));
  q.memcpy(d_da, davg.data(), davg.size() * sizeof(float));
  q.memcpy(d_id, inv_dstd.data(), inv_dstd.size() * sizeof(float));
  q.memcpy(d_w1, w1.data(), w1.size() * sizeof(float));
  q.memcpy(d_w2, w2.data(), w2.size() * sizeof(float));
  q.memcpy(d_b2, b2.data(), b2.size() * sizeof(float));
  q.memcpy(d_w3, w3.data(), w3.size() * sizeof(float));
  q.memcpy(d_b3, b3.data(), b3.size() * sizeof(float));
  q.memcpy(d_pt, pair_table.data(), pair_table.size() * sizeof(float));
  q.memcpy(d_od, order.data(), order.size() * sizeof(int));
  q.memset(d_gr, 0, gr_sycl.size() * sizeof(float));
  q.memset(d_p2, 0, pre2_sycl.size() * sizeof(float));
  q.memset(d_gs, 0, g_saved_sycl.size() * sizeof(float)).wait();

  dpa1_graph_forward_sycl(q, N1, N2, NG, act, strip, ept, BASIS_DIM,
                           n_edge, ntypes, one_side, resnet2, resnet3,
                           smooth, rcut, rcut_smth, protection, inv_nnei,
                           d_ev, d_ei, d_em, d_at, d_da, d_id,
                           d_w1, d_w2, d_b2, nullptr, nullptr, d_w3, d_b3, nullptr,
                           d_pt, nullptr, d_od, d_gr, d_p2, d_gs, e_pad);

  q.memcpy(gr_sycl.data(), d_gr, gr_sycl.size() * sizeof(float));
  q.memcpy(pre2_sycl.data(), d_p2, pre2_sycl.size() * sizeof(float));
  q.memcpy(g_saved_sycl.data(), d_gs, g_saved_sycl.size() * sizeof(float)).wait();

  printf("gr_sycl values:\n");
  for (int n = 0; n < n_node; ++n) {
    printf("  node %d: ", n);
    for (int k = 0; k < BASIS_DIM; ++k) {
      printf("k%d=[", k);
      for (int g_i = 0; g_i < NG; ++g_i)
        printf("%.4f ", gr_sycl[n * BASIS_DIM * NG + k * NG + g_i]);
      printf("] ");
    }
    printf("\n");
  }

  printf("\npre2_sycl[0][0..2]=%.4f %.4f %.4f\n",
         pre2_sycl[0], pre2_sycl[1], pre2_sycl[2]);

  // Free memory
  sycl::free(d_ev, q); sycl::free(d_ei, q); sycl::free(d_em, q);
  sycl::free(d_at, q); sycl::free(d_da, q); sycl::free(d_id, q);
  sycl::free(d_w1, q); sycl::free(d_w2, q); sycl::free(d_b2, q);
  sycl::free(d_w3, q); sycl::free(d_b3, q); sycl::free(d_pt, q);
  sycl::free(d_od, q); sycl::free(d_gr, q); sycl::free(d_p2, q);
  sycl::free(d_gs, q);

  return 0;
}
