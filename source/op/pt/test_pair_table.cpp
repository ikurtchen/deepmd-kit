// Standalone test for pair_table_sycl.cpp
// CPU oracle vs SYCL kernel on random seeded data.
#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
#include <cstring>

#include <sycl/sycl.hpp>

void pair_table_sycl(sycl::queue&, int, int, int, int, int,
                     const float*, const float*, const float*, float*);

static void pair_table_cpu(int n_pairs, int ntypes, int tebd_dim, int n1,
                           int one_side, const float* tebd, const float* w1,
                           const float* b1, float* out) {
  for (int p = 0; p < n_pairs; ++p) {
    const int nt = one_side ? p : p % ntypes;
    const int ct = one_side ? 0 : p / ntypes;
    for (int o = 0; o < n1; ++o) {
      float acc = b1 ? b1[o] : 0.f;
      for (int t = 0; t < tebd_dim; ++t)
        acc = std::fma(tebd[nt * tebd_dim + t], w1[(1 + t) * n1 + o], acc);
      if (!one_side) {
        for (int t = 0; t < tebd_dim; ++t)
          acc = std::fma(tebd[ct * tebd_dim + t],
                         w1[(1 + tebd_dim + t) * n1 + o], acc);
      }
      out[(long)p * n1 + o] = acc;
    }
  }
}

static bool allclose(const std::vector<float>& a, const std::vector<float>& b,
                     float rtol = 1e-4f, float atol = 1e-6f) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    float diff = std::fabs(a[i] - b[i]);
    float ref = std::fabs(b[i]);
    if (diff > atol + rtol * ref) {
      std::printf("MISMATCH [%zu]: got %g expected %g (diff %g)\n",
                  i, a[i], b[i], diff);
      return false;
    }
  }
  return true;
}

int main() {
  sycl::queue q{sycl::gpu_selector_v};
  std::printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

  const int ntypes = 4, tebd_dim = 8, n1 = 32;
  const int n_pairs = ntypes * ntypes;  // two-side
  const int total = n_pairs * n1;

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);

  // Inputs: tebd (ntypes x tebd_dim), w1 ((1 + 2*tebd_dim) x n1), b1 (n1)
  std::vector<float> h_tebd(ntypes * tebd_dim);
  int w1_rows = 1 + 2 * tebd_dim;
  std::vector<float> h_w1(w1_rows * n1);
  std::vector<float> h_b1(n1);
  for (auto& v : h_tebd) v = dist(rng);
  for (auto& v : h_w1) v = dist(rng);
  for (auto& v : h_b1) v = dist(rng);

  // CPU oracle
  std::vector<float> h_golden(total);
  pair_table_cpu(n_pairs, ntypes, tebd_dim, n1, 0,
                 h_tebd.data(), h_w1.data(), h_b1.data(), h_golden.data());

  // SYCL
  float *d_tebd = sycl::malloc_device<float>(h_tebd.size(), q);
  float *d_w1 = sycl::malloc_device<float>(h_w1.size(), q);
  float *d_b1 = sycl::malloc_device<float>(h_b1.size(), q);
  float *d_out = sycl::malloc_device<float>(total, q);
  q.memcpy(d_tebd, h_tebd.data(), h_tebd.size() * sizeof(float));
  q.memcpy(d_w1, h_w1.data(), h_w1.size() * sizeof(float));
  q.memcpy(d_b1, h_b1.data(), h_b1.size() * sizeof(float));
  q.wait();

  pair_table_sycl(q, n_pairs, ntypes, tebd_dim, n1, 0, d_tebd, d_w1, d_b1, d_out);

  std::vector<float> h_out(total);
  q.memcpy(h_out.data(), d_out, total * sizeof(float)).wait();

  sycl::free(d_tebd, q);
  sycl::free(d_w1, q);
  sycl::free(d_b1, q);
  sycl::free(d_out, q);

  if (!allclose(h_out, h_golden)) { std::printf("FAIL\n"); return 1; }
  std::printf("PASS\n");
  return 0;
}