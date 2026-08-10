// Standalone test for gram_sycl.cpp
// CPU oracle vs SYCL: gram_fwd and gram_bwd.

#include <cstdio>
#include <cmath>
#include <vector>
#include <random>

#include <sycl/sycl.hpp>

template <int BASIS_DIM>
void gram_fwd_sycl(sycl::queue&, int, int, int, int, int, const float*,
    const float*, const float*, const long*, float*, float*);
template <int BASIS_DIM>
void gram_bwd_sycl(sycl::queue&, int, int, int, int, const float*, const float*,
    const float*, const float*, float*);

// ---- CPU oracles ----

static inline float moment_row_weight(int row, const float* degree_gain_raw) {
  if (row < 4) return 1.0f;
  float gain = degree_gain_raw ? degree_gain_raw[0] : 1.0f;
  return gain * gain;
}

template <int BASIS_DIM>
void gram_fwd_cpu(int n_node, int ng, int axis, int tebd_dim, int concat_tebd,
                  const float* gr, const float* degree_gain_raw,
                  const float* type_embedding, const long* atype,
                  float* grrg, float* rot_mat) {
  int out_dim = ng * axis + (concat_tebd ? tebd_dim : 0);
  for (int n = 0; n < n_node; ++n) {
    const float* node_gr = gr + (long)n * BASIS_DIM * ng;
    float* out = grrg + (long)n * out_dim;
    for (int i = 0; i < ng; ++i) {
      for (int j = 0; j < axis; ++j) {
        float value = 0.f;
        for (int k = 0; k < BASIS_DIM; ++k) {
          float weight = BASIS_DIM == 4 ? 1.0f : moment_row_weight(k, degree_gain_raw);
          value = std::fma(node_gr[k * ng + i] * weight, node_gr[k * ng + j], value);
        }
        out[i * axis + j] = value;
      }
      if (rot_mat) {
        rot_mat[((long)n * ng + i) * 3 + 0] = node_gr[1 * ng + i];
        rot_mat[((long)n * ng + i) * 3 + 1] = node_gr[2 * ng + i];
        rot_mat[((long)n * ng + i) * 3 + 2] = node_gr[3 * ng + i];
      }
    }
    if (concat_tebd) {
      const float* te = type_embedding + atype[n] * tebd_dim;
      for (int t = 0; t < tebd_dim; ++t)
        out[ng * axis + t] = te[t];
    }
  }
}

template <int BASIS_DIM>
void gram_bwd_cpu(int n_node, int ng, int axis, int grrg_stride,
                  const float* d_grrg, const float* d_rot, const float* gr,
                  const float* degree_gain_raw, float* dgr) {
  for (int n = 0; n < n_node; ++n) {
    const float* node_gr = gr + (long)n * BASIS_DIM * ng;
    const float* node_dg = d_grrg + (long)n * grrg_stride;
    float* node_dgr = dgr + (long)n * BASIS_DIM * ng;
    for (int c = 0; c < ng; ++c) {
      float acc[BASIS_DIM] = {};
      for (int j = 0; j < axis; ++j) {
        float d = node_dg[c * axis + j];
        for (int k = 0; k < BASIS_DIM; ++k)
          acc[k] = std::fma(d, node_gr[k * ng + j], acc[k]);
      }
      if (c < axis) {
        for (int i = 0; i < ng; ++i) {
          float d = node_dg[i * axis + c];
          for (int k = 0; k < BASIS_DIM; ++k)
            acc[k] = std::fma(d, node_gr[k * ng + i], acc[k]);
        }
      }
      if constexpr (BASIS_DIM > 4) {
        for (int k = 0; k < BASIS_DIM; ++k)
          acc[k] *= moment_row_weight(k, degree_gain_raw);
      }
      if (d_rot) {
        acc[1] += d_rot[((long)n * ng + c) * 3 + 0];
        acc[2] += d_rot[((long)n * ng + c) * 3 + 1];
        acc[3] += d_rot[((long)n * ng + c) * 3 + 2];
      }
      for (int k = 0; k < BASIS_DIM; ++k)
        node_dgr[k * ng + c] = acc[k];
    }
  }
}

// ---- Checker ----
static bool allclose(const std::vector<float>& a, const std::vector<float>& b,
                     float rtol = 1e-4f, float atol = 1e-6f) {
  for (size_t i = 0; i < a.size(); ++i) {
    float diff = std::fabs(a[i] - b[i]);
    if (diff > atol + rtol * std::fabs(b[i])) {
      std::printf("MISMATCH [%zu]: %g vs %g (diff %g)\n", i, a[i], b[i], diff);
      return false;
    }
  }
  return true;
}

template <int BASIS_DIM>
int test_gram(sycl::queue& q, int ng, int axis, int n_node) {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);

  int tebd_dim = 4;
  float deg_gain_val = 0.5f;
  long gr_stride = (long)n_node * BASIS_DIM * ng;
  int grrg_stride = ng * axis;

  // ---- gram_fwd ----
  std::vector<float> gr(gr_stride);
  std::vector<float> type_embedding(4 * tebd_dim);
  std::vector<long> atype(n_node);
  std::vector<float> grrg(n_node * (ng * axis + tebd_dim));
  std::vector<float> rot_mat(n_node * ng * 3);
  std::vector<float> grrg_g(n_node * (ng * axis + tebd_dim));
  std::vector<float> rot_mat_g(n_node * ng * 3);

  for (auto& v : gr) v = dist(rng);
  for (auto& v : type_embedding) v = dist(rng);
  for (int i = 0; i < n_node; ++i) atype[i] = i % 4;

  gram_fwd_cpu<BASIS_DIM>(n_node, ng, axis, tebd_dim, 1,
      gr.data(), &deg_gain_val, type_embedding.data(), atype.data(),
      grrg_g.data(), rot_mat_g.data());

  float *dgr = sycl::malloc_device<float>(gr_stride, q);
  float *ddg = sycl::malloc_device<float>(1, q);
  float *dte = sycl::malloc_device<float>(4 * tebd_dim, q);
  long *dat = sycl::malloc_device<long>(n_node, q);
  float *dgrrg = sycl::malloc_device<float>(n_node * (ng * axis + tebd_dim), q);
  float *drot = sycl::malloc_device<float>(n_node * ng * 3, q);

  q.memcpy(dgr, gr.data(), gr_stride * sizeof(float));
  q.memcpy(ddg, &deg_gain_val, sizeof(float));
  q.memcpy(dte, type_embedding.data(), 4 * tebd_dim * sizeof(float));
  q.memcpy(dat, atype.data(), n_node * sizeof(long));
  q.wait();

  gram_fwd_sycl<BASIS_DIM>(q, n_node, ng, axis, tebd_dim, 1,
      dgr, ddg, dte, dat, dgrrg, drot);
  q.memcpy(grrg.data(), dgrrg, n_node * (ng * axis + tebd_dim) * sizeof(float));
  q.memcpy(rot_mat.data(), drot, n_node * ng * 3 * sizeof(float));
  q.wait();

  sycl::free(dgr, q); sycl::free(ddg, q); sycl::free(dte, q);
  sycl::free(dat, q); sycl::free(dgrrg, q);

  int fail = 0;
  if (!allclose(grrg, grrg_g, 1e-3f) || !allclose(rot_mat, rot_mat_g)) {
    std::printf("FAIL: gram_fwd (BASIS_DIM=%d)\n", BASIS_DIM); fail++;
  } else std::printf("PASS: gram_fwd (BASIS_DIM=%d)\n", BASIS_DIM);

  // ---- gram_bwd ----
  std::vector<float> d_grrg(n_node * grrg_stride);
  std::vector<float> d_rot(n_node * ng * 3);
  std::vector<float> dgr_out(n_node * BASIS_DIM * ng);
  std::vector<float> dgr_out_g(n_node * BASIS_DIM * ng);

  for (auto& v : d_grrg) v = dist(rng);
  for (auto& v : d_rot) v = dist(rng);

  gram_bwd_cpu<BASIS_DIM>(n_node, ng, axis, grrg_stride,
      d_grrg.data(), d_rot.data(), gr.data(), &deg_gain_val, dgr_out_g.data());

  float *ddgrrg = sycl::malloc_device<float>(n_node * grrg_stride, q);
  float *ddrot = sycl::malloc_device<float>(n_node * ng * 3, q);
  float *dgr2 = sycl::malloc_device<float>(gr_stride, q);
  float *ddg2 = sycl::malloc_device<float>(1, q);
  float *ddgr_out = sycl::malloc_device<float>(n_node * BASIS_DIM * ng, q);

  q.memcpy(dgr2, gr.data(), gr_stride * sizeof(float));
  q.memcpy(ddg2, &deg_gain_val, sizeof(float));
  q.memcpy(ddgrrg, d_grrg.data(), n_node * grrg_stride * sizeof(float));
  q.memcpy(ddrot, d_rot.data(), n_node * ng * 3 * sizeof(float));
  q.wait();

  gram_bwd_sycl<BASIS_DIM>(q, n_node, ng, axis, grrg_stride,
      ddgrrg, ddrot, dgr2, ddg2, ddgr_out);
  q.memcpy(dgr_out.data(), ddgr_out, n_node * BASIS_DIM * ng * sizeof(float));
  q.wait();

  sycl::free(ddgrrg, q); sycl::free(ddrot, q); sycl::free(dgr2, q);
  sycl::free(ddg2, q); sycl::free(ddgr_out, q);
  sycl::free(drot, q);

  if (!allclose(dgr_out, dgr_out_g, 1e-3f)) {
    std::printf("FAIL: gram_bwd (BASIS_DIM=%d)\n", BASIS_DIM); fail++;
  } else std::printf("PASS: gram_bwd (BASIS_DIM=%d)\n", BASIS_DIM);

  return fail;
}

int main() {
  sycl::queue q{sycl::gpu_selector_v};
  std::printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

  int fail = 0;
  fail += test_gram<4>(q, 64, 4, 10);
  fail += test_gram<9>(q, 32, 4, 5);

  if (fail) { std::printf("OVERALL: FAIL (%d failures)\n", fail); return 1; }
  std::printf("OVERALL: PASS\n");
  return 0;
}