#include <sycl/sycl.hpp>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <cstdint>

extern "C" __attribute__((visibility("default")))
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

// ---- switch ----
inline float switch_val(float r, float rmin, float rmax) {
  if (r >= rmax) return 0.f;
  if (r <= rmin) return 1.f;
  float u = (r - rmin) / (rmax - rmin);
  float u2 = u * u, u3 = u2 * u, u4 = u2 * u2, u5 = u4 * u;
  return 1.f - 6.f * u5 + 15.f * u4 - 10.f * u3;
}

template <int BASIS_DIM>
void cpu_stage_edge(int e, int64_t n_edge, int ntypes, int one_side,
                    float rcut, float rcut_smth, float protection,
                    const float* edge_vec, const int64_t* edge_index,
                    const char* edge_mask, const int64_t* atype,
                    const float* davg, const float* inv_dstd,
                    float* basis_out, float& sw_out, int& pair_out,
                    int& dst_out, bool& valid_out) {
  const int64_t src = edge_index[e];
  const int64_t dst = edge_index[n_edge + e];
  dst_out = static_cast<int>(dst);
  valid_out = edge_mask[e];
  const int ct = static_cast<int>(atype[dst]);
  const int nt = static_cast<int>(atype[src]);
  const float x = edge_vec[e * 3 + 0];
  const float y = edge_vec[e * 3 + 1];
  const float z = edge_vec[e * 3 + 2];
  float len = std::sqrt(x * x + y * y + z * z);
  len += valid_out ? 0.f : 1.f;
  const float q = len + protection;
  const float sw = switch_val(len, rcut_smth, rcut);
  const float rq = 1.f / q;
  const float t0 = sw * rq, iq2 = sw * rq * rq;
  const float* av = davg + static_cast<int64_t>(ct) * 4;
  const float* isd = inv_dstd + static_cast<int64_t>(ct) * 4;
  basis_out[0] = (t0 - av[0]) * isd[0];
  basis_out[1] = (x * iq2 - av[1]) * isd[1];
  basis_out[2] = (y * iq2 - av[2]) * isd[2];
  basis_out[3] = (z * iq2 - av[3]) * isd[3];
  sw_out = sw;
  pair_out = one_side ? nt : ct * ntypes + nt;
}

std::vector<int> cpu_build_order(int64_t n_edge, const int64_t* edge_index,
    const char* edge_mask, int n_node) {
  std::vector<int> head(n_node, -1), next(n_edge, -1), order(n_edge, -1);
  for (int64_t i = 0; i < n_edge; ++i) {
    if (edge_mask && !edge_mask[i]) continue;
    int dst = edge_index[n_edge + i];
    if (head[dst] == -1) { head[dst] = i; }
    else { next[i] = next[head[dst]]; next[head[dst]] = i; }
  }
  int pos = 0;
  for (int n = 0; n < n_node; ++n)
    for (int e = head[n]; e != -1; e = next[e]) order[pos++] = e;
  return order;
}

template <int N1, int N2, int NG, int ACT, int STRIP, int BASIS_DIM>
void cpu_fwd(
    int64_t n_edge, int ntypes, int one_side, int resnet2, int resnet3,
    int smooth, float rcut, float rcut_smth, float protection, float inv_nnei,
    const float* edge_vec, const int64_t* edge_index, const char* edge_mask,
    const int64_t* atype, const float* davg, const float* inv_dstd,
    const float* w1, const float* w2, const float* b2, const float* idt1,
    const float* idt2, const float* w3, const float* b3, const float* idt3,
    const float* pair_table, const float* gate_table, const int* order,
    float* gr, float* pre2_saved, float* g_saved, int64_t e_pad) {
  for (int64_t e_idx = 0; e_idx < n_edge; ++e_idx) {
    const int e = order[e_idx];
    float basis[BASIS_DIM]; float sw; int pair_idx, dst; bool valid;
    cpu_stage_edge<BASIS_DIM>(e, n_edge, ntypes, one_side, rcut, rcut_smth,
                              protection, edge_vec, edge_index, edge_mask,
                              atype, davg, inv_dstd, basis, sw, pair_idx, dst, valid);
    if (!valid) continue;
    const float mm = inv_nnei;
    float radial = basis[0];

    float h1[N1];
    for (int c = 0; c < N1; ++c) {
      int64_t row = static_cast<int64_t>(pair_idx);
      float pp = pair_table[row * N1 + c];
      float it1 = idt1 ? idt1[c] : 1.f;
      h1[c] = (radial * w1[c] + pp) * it1;
    }
    float h2[N2];
    for (int c = 0; c < N2; ++c) {
      float acc = b2 ? b2[c] : 0.f;
      for (int k = 0; k < N1; ++k) acc += h1[k] * w2[k * N2 + c];
      float pre = acc;
      float it2 = idt2 ? idt2[c] : 1.f;
      float val = pre * it2;
      if (resnet2) val += h1[c % N1];
      h2[c] = val;
      pre2_saved[static_cast<int64_t>(c) * e_pad + e_idx] = pre;
    }
    float g[NG];
    for (int c = 0; c < NG; ++c) {
      float acc = b3 ? b3[c] : 0.f;
      for (int k = 0; k < N2; ++k) acc += h2[k] * w3[k * NG + c];
      float pre = acc;
      float it3 = idt3 ? idt3[c] : 1.f;
      float val = pre * it3;
      if (resnet3) val += h2[c % N2];
      g[c] = val;
      g_saved[static_cast<int64_t>(c) * e_pad + e_idx] = val;
      if (STRIP) {
        float gate = gate_table[static_cast<int64_t>(pair_idx) * NG + c];
        float geff = smooth ? gate * sw : gate;
        g[c] *= 1.f + geff;
      }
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
  const int act = 0, strip = 0, ept = 4, resnet2 = 0, resnet3 = 0;
  int64_t n_edge = 32, n_node = 8, ntypes = 2;
  int one_side = 0, smooth = 0;
  float rcut = 5.0f, rcut_smth = 0.5f, protection = 1.0f;
  float inv_nnei = 1.0f / 4.0f;

  std::vector<float> edge_vec(n_edge * 3);
  std::vector<int64_t> edge_idx(n_edge * 2);
  std::vector<char> edge_mask(n_edge, 1);
  std::vector<int64_t> atype(n_node);
  std::vector<float> davg(ntypes * 4, 0.f), inv_dstd(ntypes * 4, 1.f);
  std::vector<float> w1(N1), w2(N1 * N2), b2(N2), w3(N2 * NG), b3(NG);
  std::vector<float> pair_table(ntypes * ntypes * N1, 0.f);
  std::vector<int> order(n_edge);

  auto rf = [](std::vector<float>& v, int s) { srand(s); for(auto& x:v) x=(float)rand()/RAND_MAX; };
  rf(edge_vec, 42);
  rf(w1, 43);
  rf(w2, 44);
  rf(b2, 45);
  rf(w3, 46);
  rf(b3, 47);
  srand(42); // consume random for edge_idx (same state as test)
  for (int i = 0; i < n_node; ++i) atype[i] = i % ntypes;
  for (int64_t i = 0; i < n_edge; ++i) {
    edge_idx[i] = rand() % n_node;
    edge_idx[n_edge + i] = rand() % n_node;
  }
  order = cpu_build_order(n_edge, edge_idx.data(), edge_mask.data(), n_node);
  rf(pair_table, 48);

  int64_t e_pad = n_edge + 4;
  std::vector<float> gr_cpu(n_node * BASIS_DIM * NG, 0.f);
  std::vector<float> pre2_cpu(N2 * e_pad, 0.f);
  std::vector<float> g_saved_cpu(NG * e_pad, 0.f);

  cpu_fwd<N1,N2,NG,0,0,BASIS_DIM>(
      n_edge, ntypes, one_side, resnet2, resnet3, smooth, rcut, rcut_smth,
      protection, inv_nnei, edge_vec.data(), edge_idx.data(), edge_mask.data(),
      atype.data(), davg.data(), inv_dstd.data(), w1.data(), w2.data(), b2.data(),
      nullptr, nullptr, w3.data(), b3.data(), nullptr, pair_table.data(), nullptr,
      order.data(), gr_cpu.data(), pre2_cpu.data(), g_saved_cpu.data(), e_pad);

  // Print order
  printf("Order:\n");
  for(int64_t i=0;i<n_edge;++i) printf("  [%lld] e=%d dst=%lld\n", i, order[i], edge_idx[n_edge+order[i]]);

  // Print CPU gr
  printf("\nCPU gr:\n");
  for(int n=0;n<n_node;++n) {
    printf("  n%d:", n);
    for(int k=0;k<BASIS_DIM;++k) { printf(" k%d=%.4f/%.4f/%.4f/%.4f",k,gr_cpu[n*64+k*16+0],gr_cpu[n*64+k*16+1],gr_cpu[n*64+k*16+2],gr_cpu[n*64+k*16+3]); }
    printf("\n");
  }

  // Print CPU g_saved for first few edges
  printf("\nCPU g (first 4 edges):\n");
  for(int64_t i=0;i<4;++i) {
    printf("  e_idx=%lld:", i);
    for(int c=0;c<4;++c) printf(" c%d=%.4f", c, g_saved_cpu[c*e_pad+i]);
    printf("\n");
  }

  // Now SYCL
  sycl::queue q;
  std::vector<float> gr_sycl(n_node * BASIS_DIM * NG, 0.f);
  std::vector<float> pre2_sycl(N2 * e_pad, 0.f);
  std::vector<float> g_saved_sycl(NG * e_pad, 0.f);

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

  printf("\nSYCL gr:\n");
  for(int n=0;n<n_node;++n) {
    printf("  n%d:", n);
    for(int k=0;k<BASIS_DIM;++k) { printf(" k%d=%.4f/%.4f/%.4f/%.4f",k,gr_sycl[n*64+k*16+0],gr_sycl[n*64+k*16+1],gr_sycl[n*64+k*16+2],gr_sycl[n*64+k*16+3]); }
    printf("\n");
  }

  printf("\nSYCL g_saved (first 4 edges):\n");
  for(int64_t i=0;i<4;++i) {
    printf("  e_idx=%lld:", i);
    for(int c=0;c<4;++c) printf(" c%d=%.4f", c, g_saved_sycl[c*e_pad+i]);
    printf("\n");
  }

  printf("\nSYCL pre2 (first 4 edges, first 4 channels):\n");
  for(int c=0;c<4;++c) {
    printf("  c%d:", c);
    for(int64_t i=0;i<4;++i) printf(" %.4f", pre2_sycl[c*e_pad+i]);
    printf("\n");
  }

  // Compare
  bool ok = true;
  for(int n=0;n<n_node;++n){
    for(int k=0;k<BASIS_DIM;++k){
      for(int c=0;c<NG;++c){
        int idx = n*BASIS_DIM*NG + k*NG + c;
        float diff = std::abs(gr_sycl[idx] - gr_cpu[idx]);
        if(diff > 1e-4f) { printf("MISMATCH gr[%d,%d,%d]: cpu=%.6f sycl=%.6f diff=%.6f\n",n,k,c,gr_cpu[idx],gr_sycl[idx],diff); ok=false; }
      }
    }
  }
  if(ok) printf("ALL gr MATCH!\n");

  sycl::free(d_ev,q); sycl::free(d_ei,q); sycl::free(d_em,q); sycl::free(d_at,q);
  sycl::free(d_da,q); sycl::free(d_id,q); sycl::free(d_w1,q); sycl::free(d_w2,q);
  sycl::free(d_b2,q); sycl::free(d_w3,q); sycl::free(d_b3,q); sycl::free(d_pt,q);
  sycl::free(d_od,q); sycl::free(d_gr,q); sycl::free(d_p2,q); sycl::free(d_gs,q);
  return ok ? 0 : 1;
}
