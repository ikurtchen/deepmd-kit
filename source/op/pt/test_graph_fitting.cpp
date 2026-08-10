// Standalone test for graph_fitting_sycl.cpp
// CPU oracle vs SYCL kernels: layer_epilogue, head, seed, backward_epilogue.

#include <cstdio>
#include <cmath>
#include <vector>
#include <random>

#include <sycl/sycl.hpp>

template <int ACT>
void fitting_epilogue_sycl(sycl::queue&, long, int, const float*, const float*,
    const float*, const float*, int, float*, float*);
void fitting_head_sycl(sycl::queue&, long, int, const float*, const float*,
    const float*, const double*, const long*, double*);
void fitting_seed_sycl(sycl::queue&, long, int, const double*, const float*, float*);
void fitting_bwd_epilogue_sycl(sycl::queue&, long, const float*, const float*, float*);

// ---- CPU oracles ----

template <int ACT>
inline float act_val(float z) {
  if constexpr (ACT == 0) return std::tanh(z);
  const float s = 0.5f * (1.f + std::tanh(0.5f * z));
  return z * s;
}
template <int ACT>
inline float act_deriv(float z) {
  if constexpr (ACT == 0) { float a = std::tanh(z); return 1.f - a * a; }
  const float s = 0.5f * (1.f + std::tanh(0.5f * z));
  return s * (1.f + z * (1.f - s));
}

template <int ACT>
void layer_epilogue_cpu(long total4, int dout, const float* pre, const float* b,
                        const float* idt, const float* x, int residual,
                        float* y, float* adot) {
  for (long t4 = 0; t4 < total4; ++t4) {
    long t = t4 * 4;
    int c = (int)(t % dout);
    for (int j = 0; j < 4; ++j) {
      float p = pre[t + j];
      float bb = b ? b[c + j] : 0.f;
      float ii = idt ? idt[c + j] : 1.f;
      float v = act_val<ACT>(p + bb) * ii;
      if (residual) v += x[t + j];
      y[t + j] = v;
      adot[t + j] = act_deriv<ACT>(p + bb) * ii;
    }
  }
}

void head_cpu(long n_node, int width, const float* h, const float* w_head,
              const float* b_head, const double* bias_atom_e, const long* atype,
              double* e) {
  for (long n = 0; n < n_node; ++n) {
    const float* row = h + n * width;
    float acc = 0.f;
    for (int k = 0; k < width; ++k)
      acc += row[k] * w_head[k];
    e[n] = (double)(acc + (b_head ? b_head[0] : 0.f)) + bias_atom_e[atype[n]];
  }
}

void seed_cpu(long total4, int dout, const double* d_e, const float* w_head, float* dh) {
  for (long t4 = 0; t4 < total4; ++t4) {
    long t = t4 * 4;
    long n = t / dout;
    int c = (int)(t % dout);
    float de = (float)d_e[n];
    dh[t + 0] = de * w_head[c + 0];
    dh[t + 1] = de * w_head[c + 1];
    dh[t + 2] = de * w_head[c + 2];
    dh[t + 3] = de * w_head[c + 3];
  }
}

void bwd_epilogue_cpu(long total4, const float* dh, const float* adot, float* dpre) {
  for (long t4 = 0; t4 < total4; ++t4) {
    long t = t4 * 4;
    dpre[t+0] = dh[t+0] * adot[t+0];
    dpre[t+1] = dh[t+1] * adot[t+1];
    dpre[t+2] = dh[t+2] * adot[t+2];
    dpre[t+3] = dh[t+3] * adot[t+3];
  }
}

// ---- Checker ----
static bool allclose(const std::vector<float>& a, const std::vector<float>& b,
                     float rtol = 1e-4f, float atol = 1e-6f) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    float diff = std::fabs(a[i] - b[i]);
    if (diff > atol + rtol * std::fabs(b[i])) {
      std::printf("MISMATCH [%zu]: %g vs %g (diff %g)\n", i, a[i], b[i], diff);
      return false;
    }
  }
  return true;
}
static bool allclose_d(const std::vector<double>& a, const std::vector<double>& b,
                       double rtol = 1e-10, double atol = 1e-12) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    double diff = std::fabs(a[i] - b[i]);
    if (diff > atol + rtol * std::fabs(b[i])) {
      std::printf("MISMATCH [%zu]: %g vs %g (diff %g)\n", i, a[i], b[i], diff);
      return false;
    }
  }
  return true;
}

int main() {
  sycl::queue q{sycl::gpu_selector_v};
  std::printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  std::uniform_real_distribution<double> dist_d(-1.0, 1.0);
  int fail = 0;

  // ---- Test 1: layer_epilogue ----
  {
    const long N = 100, C = 64;
    const long total4 = N * C / 4;
    std::vector<float> pre(N * C), b_v(C), idt_v(C), x_v(N * C), y(N * C), adot(N * C);
    std::vector<float> y_g(N * C), adot_g(N * C);
    for (auto& v : pre) v = dist(rng);
    for (auto& v : b_v) v = dist(rng);
    for (auto& v : idt_v) v = dist(rng);
    for (auto& v : x_v) v = dist(rng);

    layer_epilogue_cpu<1>(total4, C, pre.data(), b_v.data(), idt_v.data(),
                          x_v.data(), 1, y_g.data(), adot_g.data());

    float *dp=sycl::malloc_device<float>(N*C,q), *db=sycl::malloc_device<float>(C,q);
    float *di=sycl::malloc_device<float>(C,q), *dx=sycl::malloc_device<float>(N*C,q);
    float *dy=sycl::malloc_device<float>(N*C,q), *da=sycl::malloc_device<float>(N*C,q);
    q.memcpy(dp, pre.data(), N*C*sizeof(float));
    q.memcpy(db, b_v.data(), C*sizeof(float));
    q.memcpy(di, idt_v.data(), C*sizeof(float));
    q.memcpy(dx, x_v.data(), N*C*sizeof(float));
    q.wait();

    fitting_epilogue_sycl<1>(q, total4, C, dp, db, di, dx, 1, dy, da);
    q.memcpy(y.data(), dy, N*C*sizeof(float)).wait();
    q.memcpy(adot.data(), da, N*C*sizeof(float)).wait();
    sycl::free(dp,q); sycl::free(db,q); sycl::free(di,q);
    sycl::free(dx,q); sycl::free(dy,q); sycl::free(da,q);

    if (!allclose(y, y_g) || !allclose(adot, adot_g)) {
      std::printf("FAIL: layer_epilogue\n"); fail++;
    } else std::printf("PASS: layer_epilogue\n");
  }

  // ---- Test 2: head ----
  {
    const long N = 50, C = 128;
    std::vector<float> h(N*C), w_head(C), b_head(1);
    std::vector<double> bias(N), e(N), e_g(N);
    std::vector<long> atype(N);
    for (auto& v : h) v = dist(rng);
    for (auto& v : w_head) v = dist(rng);
    b_head[0] = dist(rng);
    for (auto& v : bias) v = dist_d(rng);
    for (int i = 0; i < N; ++i) atype[i] = i % 3;

    head_cpu(N, C, h.data(), w_head.data(), b_head.data(), bias.data(), atype.data(), e_g.data());

    float *dh = sycl::malloc_device<float>(N*C, q);
    float *dw = sycl::malloc_device<float>(C, q);
    float *dbh = sycl::malloc_device<float>(1, q);
    double *dbias = sycl::malloc_device<double>(N, q);
    double *de = sycl::malloc_device<double>(N, q);
    long *dat = sycl::malloc_device<long>(N, q);
    q.memcpy(dh, h.data(), N*C*sizeof(float));
    q.memcpy(dw, w_head.data(), C*sizeof(float));
    q.memcpy(dbh, b_head.data(), sizeof(float));
    q.memcpy(dbias, bias.data(), N*sizeof(double));
    q.memcpy(dat, atype.data(), N*sizeof(long));
    q.wait();

    fitting_head_sycl(q, N, C, dh, dw, dbh, dbias, dat, de);
    q.memcpy(e.data(), de, N*sizeof(double)).wait();
    sycl::free(dh,q); sycl::free(dw,q); sycl::free(dbh,q);
    sycl::free(dbias,q); sycl::free(de,q); sycl::free(dat,q);

    // head kernel accumulates fp32 dot product, so double comparison needs relaxed tol
    if (!allclose_d(e, e_g, 1e-8, 1e-6)) { std::printf("FAIL: head\n"); fail++; }
    else std::printf("PASS: head\n");
  }

  // ---- Test 3: seed ----
  {
    const long N = 50, C = 64;
    const long total4 = N * C / 4;
    std::vector<double> d_e(N);
    std::vector<float> w_head(C), dh(N*C), dh_g(N*C);
    for (auto& v : d_e) v = dist_d(rng);
    for (auto& v : w_head) v = dist(rng);

    seed_cpu(total4, C, d_e.data(), w_head.data(), dh_g.data());

    double *dde = sycl::malloc_device<double>(N, q);
    float *dw = sycl::malloc_device<float>(C, q);
    float *ddh = sycl::malloc_device<float>(N*C, q);
    q.memcpy(dde, d_e.data(), N*sizeof(double));
    q.memcpy(dw, w_head.data(), C*sizeof(float));
    q.wait();

    fitting_seed_sycl(q, total4, C, dde, dw, ddh);
    q.memcpy(dh.data(), ddh, N*C*sizeof(float)).wait();
    sycl::free(dde,q); sycl::free(dw,q); sycl::free(ddh,q);

    if (!allclose(dh, dh_g, 1e-6f, 1e-5f)) { std::printf("FAIL: seed\n"); fail++; }
    else std::printf("PASS: seed\n");
  }

  // ---- Test 4: backward_epilogue ----
  {
    const long N = 100, C = 64;
    const long total4 = N * C / 4;
    std::vector<float> dh(N*C), adot(N*C), dpre(N*C), dpre_g(N*C);
    for (auto& v : dh) v = dist(rng);
    for (auto& v : adot) v = dist(rng);

    bwd_epilogue_cpu(total4, dh.data(), adot.data(), dpre_g.data());

    float *ddh = sycl::malloc_device<float>(N*C, q);
    float *da = sycl::malloc_device<float>(N*C, q);
    float *ddp = sycl::malloc_device<float>(N*C, q);
    q.memcpy(ddh, dh.data(), N*C*sizeof(float));
    q.memcpy(da, adot.data(), N*C*sizeof(float));
    q.wait();

    fitting_bwd_epilogue_sycl(q, total4, ddh, da, ddp);
    q.memcpy(dpre.data(), ddp, N*C*sizeof(float)).wait();
    sycl::free(ddh,q); sycl::free(da,q); sycl::free(ddp,q);

    if (!allclose(dpre, dpre_g)) { std::printf("FAIL: bwd_epilogue\n"); fail++; }
    else std::printf("PASS: bwd_epilogue\n");
  }

  if (fail) { std::printf("OVERALL: FAIL (%d failures)\n", fail); return 1; }
  std::printf("OVERALL: PASS\n");
  return 0;
}