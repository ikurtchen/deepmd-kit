#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <cstdint>

inline float act_val_lin(float z) { return z; }

int main() {
  constexpr int N1 = 8, N2 = 16, NG = 16, BASIS_DIM = 4;
  int64_t n_edge = 32, n_node = 8, ntypes = 2;
  int one_side = 0;
  float rcut = 5.0f, rcut_smth = 0.5f, protection = 1.0f, inv_nnei = 0.25f;

  std::vector<float> edge_vec(n_edge * 3);
  std::vector<int64_t> edge_idx(n_edge * 2);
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

  // Print w3 for reference
  printf("w3[0..3 * NG + 0..3]:\n");
  for (int k = 0; k < 4; ++k) {
    printf("  k=%d:", k);
    for (int c = 0; c < 4; ++c) printf(" %.4f", w3[k * NG + c]);
    printf("\n");
  }

  // Compute the edge features for the first edge
  // edge 27: e=27, dst=0, src=3 (type1 -> type0)
  int e = 27;
  float ri = edge_vec[e*3], rj = edge_vec[e*3+1], rk = edge_vec[e*3+2];
  float rr = ri*ri + rj*rj + rk*rk;
  float r = std::sqrt(rr);
  float u = r / rcut;
  float uu = u * u;
  float s = 0.f;
  if (u < 1.f) {
    float u3 = uu * u, u4 = uu * uu, u5 = u4 * u;
    s = 1.f - 6.f * u5 + 15.f * u4 - 10.f * u3;
  }
  float env = s;
  float rr2 = r / rcut_smth;
  float basis[4] = {env, env * (rr2 - 0) * 1.f, env * (rr2*rr2 - 0) * 1.f, env * (rr2*rr2*rr2 - 0) * 1.f};
  printf("Edge %d: r=%.4f env=%.4f basis=[%.4f %.4f %.4f %.4f]\n", e, r, env, basis[0], basis[1], basis[2], basis[3]);
  printf("  basis[0]=%.4f (use as radial)\n", basis[0]);

  // Layer 1
  float h1[N1];
  printf("h1: ");
  for (int c = 0; c < N1; ++c) {
    float pp = pair_table[0 * N1 + c]; // pair_idx = 0 for both-side with alternating types
    h1[c] = act_val_lin(basis[0] * w1[c] + pp);
    printf("%.4f ", h1[c]);
  }
  printf("\n");

  // Layer 2  
  float h2[N2];
  printf("h2: ");
  for (int c = 0; c < N2; ++c) {
    float acc = b2[c];
    for (int k = 0; k < N1; ++k) acc += h1[k] * w2[k * N2 + c];
    h2[c] = act_val_lin(acc);
    printf("%.4f ", h2[c]);
  }
  printf("\n");

  // Layer 3
  printf("g: ");
  float g[NG];
  for (int c = 0; c < NG; ++c) {
    float acc = b3[c];
    for (int k = 0; k < N2; ++k) acc += h2[k] * w3[k * NG + c];
    g[c] = act_val_lin(acc);
    printf("%.4f ", g[c]);
  }
  printf("\n");

  // Moment walk: gr += basis[k] * inv_nnei * g[c]
  printf("Moment contributions for node 0:\n");
  for (int k = 0; k < BASIS_DIM; ++k) {
    printf("  k=%d: ", k);
    for (int c = 0; c < NG; ++c) {
      printf("%.4f ", basis[k] * inv_nnei * g[c]);
    }
    printf("\n");
  }

  return 0;
}
