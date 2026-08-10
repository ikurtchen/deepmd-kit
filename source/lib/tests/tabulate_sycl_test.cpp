#include <sycl/sycl.hpp>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

using FPTYPE = float;

static bool allclose(const std::vector<FPTYPE>& a, const std::vector<FPTYPE>& b,
                     float rtol = 1e-5f, float atol = 1e-6f) {
  if (a.size() != b.size()) {
    std::printf("FAIL: size mismatch %zu vs %zu\n", a.size(), b.size());
    return false;
  }
  float max_re = 0.0f, max_ae = 0.0f;
  int n_bad = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    float diff = std::fabs(a[i] - b[i]);
    float thresh = atol + rtol * std::fabs(b[i]);
    if (diff > max_ae) max_ae = diff;
    if (std::fabs(b[i]) > 0 && diff / std::fabs(b[i]) > max_re)
      max_re = diff / std::fabs(b[i]);
    if (diff > thresh) {
      if (n_bad < 5) {
        std::printf("  mismatch[%zu]: got=%g expect=%g diff=%g thresh=%g\n",
                    i, a[i], b[i], diff, thresh);
      }
      n_bad++;
    }
  }
  if (n_bad > 0) {
    std::printf("FAIL: %d mismatches, max_ae=%g max_re=%g (rtol=%g atol=%g)\n",
                n_bad, max_ae, max_re, rtol, atol);
    return false;
  }
  std::printf("PASS: max_ae=%g max_re=%g\n", max_ae, max_re);
  return true;
}

// Generate small random floats in range [0, 10)
static void rand_fill(std::vector<FPTYPE>& v) {
  for (size_t i = 0; i < v.size(); ++i) {
    v[i] = (FPTYPE)((double)rand() / RAND_MAX * 10.0);
  }
}

// ============================================================================
// SYCL kernel declarations (from tabulate_sycl.cpp)
// ============================================================================

template <typename FPTYPE>
void tabulate_fusion_se_r_sycl(
    FPTYPE* out, const FPTYPE* table, const FPTYPE* em, FPTYPE lower,
    FPTYPE upper, FPTYPE max, FPTYPE stride0, FPTYPE stride1, int nnei,
    int last_layer_size, int nloc, sycl::queue& q);

template <typename FPTYPE>
void tabulate_fusion_se_r_grad_sycl(
    FPTYPE* dy_dem, const FPTYPE* table, const FPTYPE* em, const FPTYPE* dy,
    FPTYPE lower, FPTYPE upper, FPTYPE max, FPTYPE stride0, FPTYPE stride1,
    int nnei, int last_layer_size, int nloc, sycl::queue& q);

template <typename FPTYPE>
void tabulate_fusion_se_r_grad_grad_sycl(
    FPTYPE* dz_dy, const FPTYPE* table, const FPTYPE* em,
    const FPTYPE* dz_dy_dem, FPTYPE lower, FPTYPE upper, FPTYPE max,
    FPTYPE stride0, FPTYPE stride1, int nnei, int last_layer_size, int nloc,
    sycl::queue& q);

template <typename FPTYPE, int MTILE>
void tabulate_fusion_se_a_sycl(
    FPTYPE* out, const FPTYPE* table, const FPTYPE* em_x, const FPTYPE* em,
    const FPTYPE* two_embed, FPTYPE lower, FPTYPE upper, FPTYPE max,
    FPTYPE stride0, FPTYPE stride1, int nnei, int last_layer_size,
    bool is_sorted, int nloc, sycl::queue& q);

template <typename FPTYPE, int MTILE>
void tabulate_fusion_se_a_grad_sycl(
    FPTYPE* dy_dem_x, FPTYPE* dy_dem, FPTYPE* dy_dtwo, const FPTYPE* table,
    const FPTYPE* em_x, const FPTYPE* em, const FPTYPE* two_embed,
    const FPTYPE* dy, FPTYPE lower, FPTYPE upper, FPTYPE max, FPTYPE stride0,
    FPTYPE stride1, int nnei, int last_layer_size, bool is_sorted, int nloc,
    sycl::queue& q);

template <typename FPTYPE, int MTILE>
void tabulate_fusion_se_a_grad_grad_sycl(
    FPTYPE* dz_dy, const FPTYPE* table, const FPTYPE* em_x, const FPTYPE* em,
    const FPTYPE* two_embed, const FPTYPE* dz_dy_dem_x,
    const FPTYPE* dz_dy_dem, const FPTYPE* dz_dy_dtwo, FPTYPE lower,
    FPTYPE upper, FPTYPE max, FPTYPE stride0, FPTYPE stride1, int nnei,
    int last_layer_size, bool is_sorted, int nloc, sycl::queue& q);

template <typename FPTYPE>
void tabulate_fusion_se_t_sycl(
    FPTYPE* out, const FPTYPE* table, const FPTYPE* em_x, const FPTYPE* em,
    FPTYPE lower, FPTYPE upper, FPTYPE max, FPTYPE stride0, FPTYPE stride1,
    int nnei_i, int nnei_j, int last_layer_size, int nloc, sycl::queue& q);

template <typename FPTYPE>
void tabulate_fusion_se_t_grad_sycl(
    FPTYPE* dy_dem_x, FPTYPE* dy_dem, const FPTYPE* table, const FPTYPE* em_x,
    const FPTYPE* em, const FPTYPE* dy, FPTYPE lower, FPTYPE upper, FPTYPE max,
    FPTYPE stride0, FPTYPE stride1, int nnei_i, int nnei_j, int last_layer_size,
    int nloc, sycl::queue& q);

template <typename FPTYPE>
void tabulate_fusion_se_t_grad_grad_sycl(
    FPTYPE* dz_dy, const FPTYPE* table, const FPTYPE* em_x, const FPTYPE* em,
    const FPTYPE* dz_dy_dem_x, const FPTYPE* dz_dy_dem, FPTYPE lower,
    FPTYPE upper, FPTYPE max, FPTYPE stride0, FPTYPE stride1, int nnei_i,
    int nnei_j, int last_layer_size, int nloc, sycl::queue& q);

template <typename FPTYPE>
void tabulate_fusion_se_t_tebd_sycl(
    FPTYPE* out, const FPTYPE* table, const FPTYPE* em_x, const FPTYPE* em,
    FPTYPE lower, FPTYPE upper, FPTYPE max, FPTYPE stride0, FPTYPE stride1,
    int nnei_i, int nnei_j, int last_layer_size, int nloc, sycl::queue& q);

template <typename FPTYPE>
void tabulate_fusion_se_t_tebd_grad_sycl(
    FPTYPE* dy_dem_x, const FPTYPE* table, const FPTYPE* em_x,
    const FPTYPE* em, const FPTYPE* dy, FPTYPE lower, FPTYPE upper, FPTYPE max,
    FPTYPE stride0, FPTYPE stride1, int nnei_i, int nnei_j, int last_layer_size,
    int nloc, sycl::queue& q);

template <typename FPTYPE>
void tabulate_fusion_se_t_tebd_grad_grad_sycl(
    FPTYPE* dz_dy, const FPTYPE* table, const FPTYPE* em_x, const FPTYPE* em,
    const FPTYPE* dz_dy_dem_x, FPTYPE lower, FPTYPE upper, FPTYPE max,
    FPTYPE stride0, FPTYPE stride1, int nnei_i, int nnei_j, int last_layer_size,
    int nloc, sycl::queue& q);

// CPU reference declarations
template <typename FPTYPE>
void tabulate_fusion_se_r_cpu_ref(FPTYPE* out, const FPTYPE* table,
                                   const FPTYPE* em, FPTYPE lower, FPTYPE upper,
                                   FPTYPE max, FPTYPE stride0, FPTYPE stride1,
                                   int nloc, int nnei, int last_layer_size);

template <typename FPTYPE>
void tabulate_fusion_se_r_grad_cpu_ref(FPTYPE* dy_dem, const FPTYPE* table,
                                        const FPTYPE* em, const FPTYPE* dy,
                                        FPTYPE lower, FPTYPE upper, FPTYPE max,
                                        FPTYPE stride0, FPTYPE stride1,
                                        int nloc, int nnei, int last_layer_size);

template <typename FPTYPE>
void tabulate_fusion_se_r_grad_grad_cpu_ref(
    FPTYPE* dz_dy, const FPTYPE* table, const FPTYPE* em,
    const FPTYPE* dz_dy_dem, FPTYPE lower, FPTYPE upper, FPTYPE max,
    FPTYPE stride0, FPTYPE stride1, int nloc, int nnei, int last_layer_size);

template <typename FPTYPE>
void tabulate_fusion_se_a_cpu_ref(FPTYPE* out, const FPTYPE* table,
                                   const FPTYPE* em_x, const FPTYPE* em,
                                   const FPTYPE* two_embed, FPTYPE lower,
                                   FPTYPE upper, FPTYPE max, FPTYPE stride0,
                                   FPTYPE stride1, int nloc, int nnei,
                                   int last_layer_size, bool is_sorted,
                                   int ndescrpt);

template <typename FPTYPE>
void tabulate_fusion_se_a_grad_cpu_ref(
    FPTYPE* dy_dem_x, FPTYPE* dy_dem, FPTYPE* dy_dtwo, const FPTYPE* table,
    const FPTYPE* em_x, const FPTYPE* em, const FPTYPE* two_embed,
    const FPTYPE* dy, FPTYPE lower, FPTYPE upper, FPTYPE max, FPTYPE stride0,
    FPTYPE stride1, int nloc, int nnei, int last_layer_size, bool is_sorted,
    int ndescrpt);

template <typename FPTYPE>
void tabulate_fusion_se_a_grad_grad_cpu_ref(
    FPTYPE* dz_dy, const FPTYPE* table, const FPTYPE* em_x, const FPTYPE* em,
    const FPTYPE* two_embed, const FPTYPE* dz_dy_dem_x,
    const FPTYPE* dz_dy_dem, const FPTYPE* dz_dy_dtwo, FPTYPE lower,
    FPTYPE upper, FPTYPE max, FPTYPE stride0, FPTYPE stride1, int nloc,
    int nnei, int last_layer_size, bool is_sorted, int ndescrpt);

template <typename FPTYPE>
void tabulate_fusion_se_t_cpu_ref(FPTYPE* out, const FPTYPE* table,
                                   const FPTYPE* em_x, const FPTYPE* em,
                                   FPTYPE lower, FPTYPE upper, FPTYPE max,
                                   FPTYPE stride0, FPTYPE stride1, int nloc,
                                   int nnei_i, int nnei_j, int last_layer_size);

template <typename FPTYPE>
void tabulate_fusion_se_t_grad_cpu_ref(
    FPTYPE* dy_dem_x, FPTYPE* dy_dem, const FPTYPE* table, const FPTYPE* em_x,
    const FPTYPE* em, const FPTYPE* dy, FPTYPE lower, FPTYPE upper, FPTYPE max,
    FPTYPE stride0, FPTYPE stride1, int nloc, int nnei_i, int nnei_j,
    int last_layer_size);

template <typename FPTYPE>
void tabulate_fusion_se_t_grad_grad_cpu_ref(
    FPTYPE* dz_dy, const FPTYPE* table, const FPTYPE* em_x, const FPTYPE* em,
    const FPTYPE* dz_dy_dem_x, const FPTYPE* dz_dy_dem, FPTYPE lower,
    FPTYPE upper, FPTYPE max, FPTYPE stride0, FPTYPE stride1, int nloc,
    int nnei_i, int nnei_j, int last_layer_size);

template <typename FPTYPE>
void tabulate_fusion_se_t_tebd_cpu_ref(FPTYPE* out, const FPTYPE* table,
                                        const FPTYPE* em_x, const FPTYPE* em,
                                        FPTYPE lower, FPTYPE upper, FPTYPE max,
                                        FPTYPE stride0, FPTYPE stride1,
                                        int nloc, int nnei_i, int nnei_j,
                                        int last_layer_size);

template <typename FPTYPE>
void tabulate_fusion_se_t_tebd_grad_cpu_ref(
    FPTYPE* dy_dem_x, const FPTYPE* table, const FPTYPE* em_x,
    const FPTYPE* em, const FPTYPE* dy, FPTYPE lower, FPTYPE upper, FPTYPE max,
    FPTYPE stride0, FPTYPE stride1, int nloc, int nnei_i, int nnei_j,
    int last_layer_size);

template <typename FPTYPE>
void tabulate_fusion_se_t_tebd_grad_grad_cpu_ref(
    FPTYPE* dz_dy, const FPTYPE* table, const FPTYPE* em_x, const FPTYPE* em,
    const FPTYPE* dz_dy_dem_x, FPTYPE lower, FPTYPE upper, FPTYPE max,
    FPTYPE stride0, FPTYPE stride1, int nloc, int nnei_i, int nnei_j,
    int last_layer_size);

// ============================================================================
// Test harness
// ============================================================================

int main() {
  srand(42);

  try {
    sycl::queue q{sycl::gpu_selector_v};
    std::printf("device: %s\n",
                q.get_device().get_info<sycl::info::device::name>().c_str());
    std::printf(
        "sub_group_sizes: ");
    auto sgs = q.get_device()
                   .get_info<sycl::info::device::sub_group_sizes>();
    for (auto s : sgs) std::printf("%d ", (int)s);
    std::printf("\n");
    std::printf(
        "max_work_group_size: %zu\n",
        q.get_device().get_info<sycl::info::device::max_work_group_size>());

    int passed = 0, failed = 0;

    // ================================================================
    // Test 1: se_r — forward
    // ================================================================
    {
      std::printf("\n=== test_se_r_forward ===\n");
      const int nloc = 2, nnei = 4, last_layer_size = 8;
      const int n_table = 100;
      std::vector<FPTYPE> table(n_table * last_layer_size * 6), em(nloc * nnei),
          out_sycl(nloc * nnei * last_layer_size),
          out_ref(nloc * nnei * last_layer_size);
      rand_fill(table);
      rand_fill(em);
      FPTYPE lower = 0.0f, upper = 2.0f, max = 5.0f, stride0 = 0.25f,
             stride1 = 0.5f;

      FPTYPE *d_out = sycl::malloc_device<FPTYPE>(out_sycl.size(), q),
             *d_table = sycl::malloc_device<FPTYPE>(table.size(), q),
             *d_em = sycl::malloc_device<FPTYPE>(em.size(), q);
      q.memcpy(d_table, table.data(), table.size() * sizeof(FPTYPE));
      q.memcpy(d_em, em.data(), em.size() * sizeof(FPTYPE));
      q.memset(d_out, 0, out_sycl.size() * sizeof(FPTYPE)).wait();

      tabulate_fusion_se_r_sycl(d_out, d_table, d_em, lower, upper, max, stride0,
                                stride1, nnei, last_layer_size, nloc, q);
      q.memcpy(out_sycl.data(), d_out, out_sycl.size() * sizeof(FPTYPE))
          .wait();

      tabulate_fusion_se_r_cpu_ref(
          out_ref.data(), table.data(), em.data(), lower, upper, max, stride0,
          stride1, nloc, nnei, last_layer_size);

      if (allclose(out_sycl, out_ref)) passed++; else failed++;
      sycl::free(d_out, q); sycl::free(d_table, q); sycl::free(d_em, q);
    }

    // ================================================================
    // Test 2: se_r — grad
    // ================================================================
    {
      std::printf("\n=== test_se_r_grad ===\n");
      const int nloc = 2, nnei = 4, last_layer_size = 8;
      const int n_table = 100;
      std::vector<FPTYPE> table(n_table * last_layer_size * 6), em(nloc * nnei),
          dy(nloc * nnei * last_layer_size),
          dy_dem_sycl(nloc * nnei), dy_dem_ref(nloc * nnei);
      rand_fill(table); rand_fill(em); rand_fill(dy);
      FPTYPE lower = 0.0f, upper = 2.0f, max = 5.0f, stride0 = 0.25f,
             stride1 = 0.5f;

      FPTYPE *d_dy_dem = sycl::malloc_device<FPTYPE>(dy_dem_sycl.size(), q),
             *d_table = sycl::malloc_device<FPTYPE>(table.size(), q),
             *d_em = sycl::malloc_device<FPTYPE>(em.size(), q),
             *d_dy = sycl::malloc_device<FPTYPE>(dy.size(), q);
      q.memcpy(d_table, table.data(), table.size() * sizeof(FPTYPE));
      q.memcpy(d_em, em.data(), em.size() * sizeof(FPTYPE));
      q.memcpy(d_dy, dy.data(), dy.size() * sizeof(FPTYPE));
      q.memset(d_dy_dem, 0, dy_dem_sycl.size() * sizeof(FPTYPE)).wait();

      tabulate_fusion_se_r_grad_sycl(d_dy_dem, d_table, d_em, d_dy, lower,
                                     upper, max, stride0, stride1, nnei,
                                     last_layer_size, nloc, q);
      q.memcpy(dy_dem_sycl.data(), d_dy_dem,
               dy_dem_sycl.size() * sizeof(FPTYPE)).wait();

      tabulate_fusion_se_r_grad_cpu_ref(dy_dem_ref.data(), table.data(),
                                         em.data(), dy.data(), lower, upper, max,
                                         stride0, stride1, nloc, nnei,
                                         last_layer_size);

      if (allclose(dy_dem_sycl, dy_dem_ref)) passed++; else failed++;
      sycl::free(d_dy_dem, q); sycl::free(d_table, q); sycl::free(d_em, q);
      sycl::free(d_dy, q);
    }

    // ================================================================
    // Test 3: se_r — grad_grad
    // ================================================================
    {
      std::printf("\n=== test_se_r_grad_grad ===\n");
      const int nloc = 2, nnei = 4, last_layer_size = 8;
      const int n_table = 100;
      std::vector<FPTYPE> table(n_table * last_layer_size * 6), em(nloc * nnei),
          dz_dy_dem(nloc * nnei),
          dz_dy_sycl(nloc * nnei * last_layer_size),
          dz_dy_ref(nloc * nnei * last_layer_size);
      rand_fill(table); rand_fill(em); rand_fill(dz_dy_dem);
      FPTYPE lower = 0.0f, upper = 2.0f, max = 5.0f, stride0 = 0.25f,
             stride1 = 0.5f;

      FPTYPE *d_dz_dy = sycl::malloc_device<FPTYPE>(dz_dy_sycl.size(), q),
             *d_table = sycl::malloc_device<FPTYPE>(table.size(), q),
             *d_em = sycl::malloc_device<FPTYPE>(em.size(), q),
             *d_dz_dy_dem = sycl::malloc_device<FPTYPE>(dz_dy_dem.size(), q);
      q.memcpy(d_table, table.data(), table.size() * sizeof(FPTYPE));
      q.memcpy(d_em, em.data(), em.size() * sizeof(FPTYPE));
      q.memcpy(d_dz_dy_dem, dz_dy_dem.data(),
               dz_dy_dem.size() * sizeof(FPTYPE));
      q.memset(d_dz_dy, 0, dz_dy_sycl.size() * sizeof(FPTYPE)).wait();

      tabulate_fusion_se_r_grad_grad_sycl(d_dz_dy, d_table, d_em, d_dz_dy_dem,
                                          lower, upper, max, stride0, stride1,
                                          nnei, last_layer_size, nloc, q);
      q.memcpy(dz_dy_sycl.data(), d_dz_dy,
               dz_dy_sycl.size() * sizeof(FPTYPE)).wait();

      tabulate_fusion_se_r_grad_grad_cpu_ref(
          dz_dy_ref.data(), table.data(), em.data(), dz_dy_dem.data(), lower,
          upper, max, stride0, stride1, nloc, nnei, last_layer_size);

      if (allclose(dz_dy_sycl, dz_dy_ref)) passed++; else failed++;
      sycl::free(d_dz_dy, q); sycl::free(d_table, q); sycl::free(d_em, q);
      sycl::free(d_dz_dy_dem, q);
    }

    // ================================================================
    // Test 4: se_a — forward (ndescrpt=4, without atten)
    // ================================================================
    {
      std::printf("\n=== test_se_a_forward_nd4 ===\n");
      const int nloc = 2, nnei = 4, last_layer_size = 8, ndescrpt = 4;
      const int n_table = 100;
      std::vector<FPTYPE> table(n_table * last_layer_size * 6),
          em_x(nloc * nnei), em(nloc * nnei * ndescrpt),
          out_sycl(nloc * ndescrpt * last_layer_size),
          out_ref(nloc * ndescrpt * last_layer_size);
      rand_fill(table); rand_fill(em_x); rand_fill(em);
      bool is_sorted = false;
      FPTYPE lower = 0.0f, upper = 2.0f, max = 5.0f, stride0 = 0.25f,
             stride1 = 0.5f;

      FPTYPE *d_out = sycl::malloc_device<FPTYPE>(out_sycl.size(), q),
             *d_table = sycl::malloc_device<FPTYPE>(table.size(), q),
             *d_em_x = sycl::malloc_device<FPTYPE>(em_x.size(), q),
             *d_em = sycl::malloc_device<FPTYPE>(em.size(), q);
      q.memcpy(d_table, table.data(), table.size() * sizeof(FPTYPE));
      q.memcpy(d_em_x, em_x.data(), em_x.size() * sizeof(FPTYPE));
      q.memcpy(d_em, em.data(), em.size() * sizeof(FPTYPE));
      q.memset(d_out, 0, out_sycl.size() * sizeof(FPTYPE)).wait();

      tabulate_fusion_se_a_sycl<FPTYPE, 4>(
          d_out, d_table, d_em_x, d_em, nullptr, lower, upper, max, stride0,
          stride1, nnei, last_layer_size, is_sorted, nloc, q);
      q.memcpy(out_sycl.data(), d_out, out_sycl.size() * sizeof(FPTYPE))
          .wait();

      tabulate_fusion_se_a_cpu_ref<FPTYPE>(out_ref.data(), table.data(),
                                            em_x.data(), em.data(), nullptr,
                                            lower, upper, max, stride0, stride1,
                                            nloc, nnei, last_layer_size,
                                            is_sorted, ndescrpt);

      if (allclose(out_sycl, out_ref)) passed++; else failed++;
      sycl::free(d_out, q); sycl::free(d_table, q); sycl::free(d_em_x, q);
      sycl::free(d_em, q);
    }

    // ================================================================
    // Test 5: se_t — forward
    // ================================================================
    {
      std::printf("\n=== test_se_t_forward ===\n");
      const int nloc = 2, nnei_i = 2, nnei_j = 3, last_layer_size = 8;
      const int n_table = 100;
      std::vector<FPTYPE> table(n_table * last_layer_size * 6),
          em_x(nloc * nnei_i * nnei_j),
          em(nloc * nnei_i * nnei_j),
          out_sycl(nloc * last_layer_size),
          out_ref(nloc * last_layer_size);
      rand_fill(table); rand_fill(em_x); rand_fill(em);
      FPTYPE lower = 0.0f, upper = 2.0f, max = 5.0f, stride0 = 0.25f,
             stride1 = 0.5f;

      FPTYPE *d_out = sycl::malloc_device<FPTYPE>(out_sycl.size(), q),
             *d_table = sycl::malloc_device<FPTYPE>(table.size(), q),
             *d_em_x = sycl::malloc_device<FPTYPE>(em_x.size(), q),
             *d_em = sycl::malloc_device<FPTYPE>(em.size(), q);
      q.memcpy(d_table, table.data(), table.size() * sizeof(FPTYPE));
      q.memcpy(d_em_x, em_x.data(), em_x.size() * sizeof(FPTYPE));
      q.memcpy(d_em, em.data(), em.size() * sizeof(FPTYPE));
      q.memset(d_out, 0, out_sycl.size() * sizeof(FPTYPE)).wait();

      tabulate_fusion_se_t_sycl(d_out, d_table, d_em_x, d_em, lower, upper, max,
                                stride0, stride1, nnei_i, nnei_j,
                                last_layer_size, nloc, q);
      q.memcpy(out_sycl.data(), d_out, out_sycl.size() * sizeof(FPTYPE))
          .wait();

      tabulate_fusion_se_t_cpu_ref(out_ref.data(), table.data(), em_x.data(),
                                    em.data(), lower, upper, max, stride0,
                                    stride1, nloc, nnei_i, nnei_j,
                                    last_layer_size);

      if (allclose(out_sycl, out_ref)) passed++; else failed++;
      sycl::free(d_out, q); sycl::free(d_table, q); sycl::free(d_em_x, q);
      sycl::free(d_em, q);
    }

    // ================================================================
    // Test 6: se_t_tebd — forward
    // ================================================================
    {
      std::printf("\n=== test_se_t_tebd_forward ===\n");
      const int nloc = 2, nnei_i = 2, nnei_j = 3, last_layer_size = 8;
      const int n_table = 100;
      int64_t total_work = (int64_t)nloc * nnei_i * nnei_j;
      std::vector<FPTYPE> table(n_table * last_layer_size * 6),
          em_x(total_work),
          em(total_work),
          out_sycl(total_work * last_layer_size),
          out_ref(total_work * last_layer_size);
      rand_fill(table); rand_fill(em_x); rand_fill(em);
      FPTYPE lower = 0.0f, upper = 2.0f, max = 5.0f, stride0 = 0.25f,
             stride1 = 0.5f;

      FPTYPE *d_out = sycl::malloc_device<FPTYPE>(out_sycl.size(), q),
             *d_table = sycl::malloc_device<FPTYPE>(table.size(), q),
             *d_em_x = sycl::malloc_device<FPTYPE>(em_x.size(), q),
             *d_em = sycl::malloc_device<FPTYPE>(em.size(), q);
      q.memcpy(d_table, table.data(), table.size() * sizeof(FPTYPE));
      q.memcpy(d_em_x, em_x.data(), em_x.size() * sizeof(FPTYPE));
      q.memcpy(d_em, em.data(), em.size() * sizeof(FPTYPE));
      q.memset(d_out, 0, out_sycl.size() * sizeof(FPTYPE)).wait();

      tabulate_fusion_se_t_tebd_sycl(d_out, d_table, d_em_x, d_em, lower, upper,
                                     max, stride0, stride1, nnei_i, nnei_j,
                                     last_layer_size, nloc, q);
      q.memcpy(out_sycl.data(), d_out, out_sycl.size() * sizeof(FPTYPE))
          .wait();

      tabulate_fusion_se_t_tebd_cpu_ref(out_ref.data(), table.data(), em_x.data(),
                                         em.data(), lower, upper, max, stride0,
                                         stride1, nloc, nnei_i, nnei_j,
                                         last_layer_size);

      if (allclose(out_sycl, out_ref)) passed++; else failed++;
      sycl::free(d_out, q); sycl::free(d_table, q); sycl::free(d_em_x, q);
      sycl::free(d_em, q);
    }

    // ================================================================
    // Test 7: se_t_tebd — grad
    // ================================================================
    {
      std::printf("\n=== test_se_t_tebd_grad ===\n");
      const int nloc = 2, nnei_i = 2, nnei_j = 3, last_layer_size = 8;
      const int n_table = 100;
      int64_t total_work = (int64_t)nloc * nnei_i * nnei_j;
      std::vector<FPTYPE> table(n_table * last_layer_size * 6),
          em_x(total_work), em(total_work),
          dy(total_work * last_layer_size),
          dy_dem_x_sycl(total_work), dy_dem_x_ref(total_work);
      rand_fill(table); rand_fill(em_x); rand_fill(em); rand_fill(dy);
      FPTYPE lower = 0.0f, upper = 2.0f, max = 5.0f, stride0 = 0.25f,
             stride1 = 0.5f;

      FPTYPE *d_dy_dem_x = sycl::malloc_device<FPTYPE>(dy_dem_x_sycl.size(), q),
             *d_table = sycl::malloc_device<FPTYPE>(table.size(), q),
             *d_em_x = sycl::malloc_device<FPTYPE>(em_x.size(), q),
             *d_em = sycl::malloc_device<FPTYPE>(em.size(), q),
             *d_dy = sycl::malloc_device<FPTYPE>(dy.size(), q);
      q.memcpy(d_table, table.data(), table.size() * sizeof(FPTYPE));
      q.memcpy(d_em_x, em_x.data(), em_x.size() * sizeof(FPTYPE));
      q.memcpy(d_em, em.data(), em.size() * sizeof(FPTYPE));
      q.memcpy(d_dy, dy.data(), dy.size() * sizeof(FPTYPE));
      q.memset(d_dy_dem_x, 0, dy_dem_x_sycl.size() * sizeof(FPTYPE)).wait();

      tabulate_fusion_se_t_tebd_grad_sycl(
          d_dy_dem_x, d_table, d_em_x, d_em, d_dy, lower, upper, max, stride0,
          stride1, nnei_i, nnei_j, last_layer_size, nloc, q);
      q.memcpy(dy_dem_x_sycl.data(), d_dy_dem_x,
               dy_dem_x_sycl.size() * sizeof(FPTYPE)).wait();

      tabulate_fusion_se_t_tebd_grad_cpu_ref(
          dy_dem_x_ref.data(), table.data(), em_x.data(), em.data(), dy.data(),
          lower, upper, max, stride0, stride1, nloc, nnei_i, nnei_j,
          last_layer_size);

      if (allclose(dy_dem_x_sycl, dy_dem_x_ref)) passed++; else failed++;
      sycl::free(d_dy_dem_x, q); sycl::free(d_table, q); sycl::free(d_em_x, q);
      sycl::free(d_em, q); sycl::free(d_dy, q);
    }

    // ================================================================
    // Test 8: se_t_tebd — grad_grad
    // ================================================================
    {
      std::printf("\n=== test_se_t_tebd_grad_grad ===\n");
      const int nloc = 2, nnei_i = 2, nnei_j = 3, last_layer_size = 8;
      const int n_table = 100;
      int64_t total_work = (int64_t)nloc * nnei_i * nnei_j;
      std::vector<FPTYPE> table(n_table * last_layer_size * 6),
          em_x(total_work), em(total_work),
          dz_dy_dem_x(total_work),
          dz_dy_sycl(total_work * last_layer_size),
          dz_dy_ref(total_work * last_layer_size);
      rand_fill(table); rand_fill(em_x); rand_fill(em); rand_fill(dz_dy_dem_x);
      FPTYPE lower = 0.0f, upper = 2.0f, max = 5.0f, stride0 = 0.25f,
             stride1 = 0.5f;

      FPTYPE *d_dz_dy = sycl::malloc_device<FPTYPE>(dz_dy_sycl.size(), q),
             *d_table = sycl::malloc_device<FPTYPE>(table.size(), q),
             *d_em_x = sycl::malloc_device<FPTYPE>(em_x.size(), q),
             *d_em = sycl::malloc_device<FPTYPE>(em.size(), q),
             *d_dz_dy_dem_x =
                 sycl::malloc_device<FPTYPE>(dz_dy_dem_x.size(), q);
      q.memcpy(d_table, table.data(), table.size() * sizeof(FPTYPE));
      q.memcpy(d_em_x, em_x.data(), em_x.size() * sizeof(FPTYPE));
      q.memcpy(d_em, em.data(), em.size() * sizeof(FPTYPE));
      q.memcpy(d_dz_dy_dem_x, dz_dy_dem_x.data(),
               dz_dy_dem_x.size() * sizeof(FPTYPE));
      q.memset(d_dz_dy, 0, dz_dy_sycl.size() * sizeof(FPTYPE)).wait();

      tabulate_fusion_se_t_tebd_grad_grad_sycl(
          d_dz_dy, d_table, d_em_x, d_em, d_dz_dy_dem_x, lower, upper, max,
          stride0, stride1, nnei_i, nnei_j, last_layer_size, nloc, q);
      q.memcpy(dz_dy_sycl.data(), d_dz_dy,
               dz_dy_sycl.size() * sizeof(FPTYPE)).wait();

      tabulate_fusion_se_t_tebd_grad_grad_cpu_ref(
          dz_dy_ref.data(), table.data(), em_x.data(), em.data(),
          dz_dy_dem_x.data(), lower, upper, max, stride0, stride1, nloc, nnei_i,
          nnei_j, last_layer_size);

      if (allclose(dz_dy_sycl, dz_dy_ref)) passed++; else failed++;
      sycl::free(d_dz_dy, q); sycl::free(d_table, q); sycl::free(d_em_x, q);
      sycl::free(d_em, q); sycl::free(d_dz_dy_dem_x, q);
    }

    // ================================================================
    // Summary
    // ================================================================
    std::printf("\n=== SUMMARY: %d passed, %d failed ===\n", passed, failed);
    return failed > 0 ? 1 : 0;
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "SYCL exception: %s\n", e.what());
    return 2;
  }
}