#include <sycl/sycl.hpp>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <cstdint>

// ---- Inline helpers ----
inline float act_val_lin(float z) { return z; }

// ---- Edge staging ----
template <int BASIS_DIM>
struct StageResult {
  float basis[BASIS_DIM];
  float sw;
  int pair_idx;
  int dst;
  bool valid;
};

template <int BASIS_DIM>
void cpu_stage_edge(int e, int64_t n_edge, int ntypes, int one_side,
                    float rcut, float rcut_smth, float protection,
                    const float* edge_vec, const int64_t* edge_index,
                    const char* edge_mask, const int64_t* atype,
                    const float* davg, const float* inv_dstd,
                    float* basis, float* sw, int* pair_idx, int* dst, bool* valid) {
  *valid = false;
  if (e < 0 || e >= n_edge) return;
  int src = edge_index[e], dst_node = edge_index[n_edge + e];
  if (src < 0 || dst_node < 0) return;
  *dst = dst_node;
  int nt = atype[src], ct = atype[dst_node];
  float ri = edge_vec[e * 3 + 0], rj = edge_vec[e * 3 + 1], rk = edge_vec[e * 3 + 2];
  float rr = ri * ri + rj * rj + rk * rk;
  float r = std::sqrt(rr);
  float u = r / rcut, uu = u * u;
  float s = 0.f, ds = 0.f;
  if (u < 1.f) {
    float u3 = uu * u, u4 = uu * uu, u5 = u4 * u;
    s = 1.f - 6.f * u5 + 15.f * u4 - 10.f * u3;
    ds = (-30.f * u4 + 60.f * u3 - 30.f * uu) / rcut;
  }
  float env = s, denv = -ds;
  float d0 = davg[(ct * ntypes + nt) * 4 + 0];
  float d1 = davg[(ct * ntypes + nt) * 4 + 1];
  float d2 = davg[(ct * ntypes + nt) * 4 + 2];
  float d3 = davg[(ct * ntypes + nt) * 4 + 3];
  float i0 = inv_dstd[(ct * ntypes + nt) * 4 + 0];
  float i1 = inv_dstd[(ct * ntypes + nt) * 4 + 1];
  float i2 = inv_dstd[(ct * ntypes + nt) * 4 + 2];
  float i3 = inv_dstd[(ct * ntypes + nt) * 4 + 3];
  float rr2 = r / rcut_smth;
  basis[0] = env;
  basis[1] = env * (rr2 - d1) * i1;
  basis[2] = env * (rr2 * rr2 - d2) * i2;
  basis[3] = env * (rr2 * rr2 * rr2 - d3) * i3;
  *sw = s;
  *pair_idx = one_side ? nt : ct * ntypes + nt;
  *valid = true;
}

// ---- CPU forward ----
template <int N1, int N2, int NG, int BASIS_DIM>
static void cpu_forward(
    int64_t n_edge, int ntypes, int one_side,
    float rcut, float rcut_smth, float protection, float inv_nnei,
    const float* edge_vec, const int64_t* edge_index, const char* edge_mask,
    const int64_t* atype, const float* davg, const float* inv_dstd,
    const float* w1, const float* w2, const float* b2,
    const float* w3, const float* b3,
    const float* pair_table, const int* order,
    float* gr, float* pre2_saved, float* g_saved, int64_t e_pad) {

  for (int64_t e_idx = 0; e_idx < n_edge; ++e_idx) {
    const int e = order[e_idx];
    float basis[BASIS_DIM]; float sw; int pair_idx, dst; bool valid;
    cpu_stage_edge<BASIS_DIM>(e, n_edge, ntypes, one_side, rcut, rcut_smth,
                              protection, edge_vec, edge_index, edge_mask,
                              atype, davg, inv_dstd, basis, &sw, &pair_idx, &dst, &valid);
    if (!valid) continue;
    const float mm = inv_nnei;
    float radial = basis[0];

    float h1[N1];
    for (int c = 0; c < N1; ++c) {
      int64_t row = static_cast<int64_t>(pair_idx);
      float pp = pair_table[row * N1 + c];
      h1[c] = act_val_lin(radial * w1[c] + pp);
    }

    float h2[N2];
    for (int c = 0; c < N2; ++c) {
      float acc = b2 ? b2[c] : 0.f;
      for (int k = 0; k < N1; ++k) acc += h1[k] * w2[k * N2 + c];
      float val = act_val_lin(acc);
      h2[c] = val;
      pre2_saved[static_cast<int64_t>(c) * e_pad + e_idx] = acc;
    }

    float g[NG];
    for (int c = 0; c < NG; ++c) {
      float acc = b3 ? b3[c] : 0.f;
      for (int k = 0; k < N2; ++k) acc += h2[k] * w3[k * NG + c];
      float val = act_val_lin(acc);
      g[c] = val;
      g_saved[static_cast<int64_t>(c) * e_pad + e_idx] = val;
    }

    if (dst >= 0) {
      for (int c = 0; c < NG; ++c) {
        for (int k = 0; k < BASIS_DIM; ++k) {
          gr[static_cast<int64_t>(dst) * BASIS_DIM * NG + k * NG + c] +=
              basis[k] * mm * g[c];
        }
      }
    }
  }
}

int main() {
  constexpr int N1 = 8, N2 = 16, NG = 16, BASIS_DIM = 4;
  int64_t n_edge = 32, n_node = 8, ntypes = 2;
  int one_side = 0;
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

  // Fixed seeds
  srand(42);
  auto rand_fill = [](std::vector<float>& v) { for (auto& x : v) x = (float)rand() / RAND_MAX; };
  rand_fill(edge_vec);
  srand(43); rand_fill(w1);
  srand(44); rand_fill(w2);
  srand(45); rand_fill(b2);
  srand(46); rand_fill(w3);
  srand(47); rand_fill(b3);
  srand(48); rand_fill(pair_table);

  for (int i = 0; i < n_node; ++i) atype[i] = i % ntypes;
  for (int64_t i = 0; i < n_edge; ++i) {
    edge_idx[i] = rand() % n_node;
    edge_idx[n_edge + i] = rand() % n_node;
  }
  // Build CSR order manually
  std::vector<int> head(n_node, -1), next(n_edge, -1);
  for (int64_t i = 0; i < n_edge; ++i) {
    int dst = edge_idx[n_edge + i];
    if (head[dst] == -1) { head[dst] = i; }
    else { next[i] = next[head[dst]]; next[head[dst]] = i; }
  }
  int pos = 0;
  for (int n = 0; n < n_node; ++n) {
    for (int e = head[n]; e != -1; e = next[e]) order[pos++] = e;
  }

  int64_t e_pad = n_edge + 4;
  std::vector<float> gr_cpu(n_node * BASIS_DIM * NG, 0.f);
  std::vector<float> pre2_cpu(N2 * e_pad, 0.f);
  std::vector<float> g_saved_cpu(NG * e_pad, 0.f);

  cpu_forward<N1, N2, NG, BASIS_DIM>(
      n_edge, ntypes, one_side, rcut, rcut_smth, protection, inv_nnei,
      edge_vec.data(), edge_idx.data(), edge_mask.data(), atype.data(),
      davg.data(), inv_dstd.data(), w1.data(), w2.data(), b2.data(),
      w3.data(), b3.data(), pair_table.data(), order.data(),
      gr_cpu.data(), pre2_cpu.data(), g_saved_cpu.data(), e_pad);

  // Print edge-by-edge results
  printf("Edge-by-edge debug:\n");
  for (int64_t e_idx = 0; e_idx < n_edge; ++e_idx) {
    const int e = order[e_idx];
    int dst = edge_idx[n_edge + e];
    printf("  e_idx=%lld e=%d dst=%d\n", e_idx, e, dst);
    printf("    h1[0]=%f\n", pre2_cpu[0 * e_pad + e_idx]); // wait, pre2 is N2*e_pad
    // Actually print first few gr contributions for this node
    printf("    g[0]=%f g[1]=%f\n", g_saved_cpu[0 * e_pad + e_idx], g_saved_cpu[1 * e_pad + e_idx]);
  }

  // Check gr
  printf("\ngr values:\n");
  for (int n = 0; n < n_node; ++n) {
    printf("  node %d: ", n);
    for (int k = 0; k < BASIS_DIM; ++k) {
      printf("k%d=[", k);
      for (int g_i = 0; g_i < NG; ++g_i)
        printf("%.4f ", gr_cpu[n * BASIS_DIM * NG + k * NG + g_i]);
      printf("] ");
    }
    printf("\n");
  }

  return 0;
}
