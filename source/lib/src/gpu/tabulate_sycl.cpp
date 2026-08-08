#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#define MM 4
#define KK 4
#define WARP_SIZE 32

template <typename FPTYPE>
inline FPTYPE nextafter_device(const FPTYPE& from, const FPTYPE& to);

template <>
inline float nextafter_device<float>(const float& from, const float& to) {
  return nextafterf(from, to);
}
template <>
inline double nextafter_device<double>(const double& from, const double& to) {
  return nextafter(from, to);
}

template <typename FPTYPE>
inline int locate_high_tail_xx(const FPTYPE& lower, const FPTYPE& upper,
                                const FPTYPE& max, const FPTYPE& stride0,
                                const FPTYPE& stride1) {
  const FPTYPE boundary_xx = nextafter_device(max, lower);
  const int first_stride = int((upper - lower) / stride0);
  return first_stride + int((boundary_xx - upper) / stride1);
}

template <typename FPTYPE>
inline int locate_high_tail_xx_se_t(const FPTYPE& lower, const FPTYPE& upper,
                                     const FPTYPE& min, const FPTYPE& max,
                                     const FPTYPE& stride0,
                                     const FPTYPE& stride1) {
  const FPTYPE boundary_xx = nextafter_device(max, min);
  const int first_stride =
      int((lower - min) / stride1) + int((upper - lower) / stride0);
  return first_stride + int((boundary_xx - upper) / stride1);
}

template <typename FPTYPE>
inline void locate_xx_se_a(FPTYPE& xx, int& table_idx, const FPTYPE& lower,
                            const FPTYPE& upper, const FPTYPE& max,
                            const FPTYPE& stride0, const FPTYPE& stride1,
                            FPTYPE& extrapolate_delta) {
  const FPTYPE orig_xx = xx;
  extrapolate_delta = (FPTYPE)0.;
  if (xx < lower) {
    table_idx = 0;
    xx = (FPTYPE)0.;
    extrapolate_delta = orig_xx - lower;
  } else if (xx < upper) {
    table_idx = (int)((xx - lower) / stride0);
    xx -= (table_idx * stride0 + lower);
  } else if (xx < max) {
    int first_stride = int((upper - lower) / stride0);
    table_idx = first_stride + (int)((xx - upper) / stride1);
    xx -= ((table_idx - first_stride) * stride1 + upper);
  } else {
    int first_stride = int((upper - lower) / stride0);
    table_idx = locate_high_tail_xx(lower, upper, max, stride0, stride1);
    xx = max - ((table_idx - first_stride) * stride1 + upper);
    extrapolate_delta = orig_xx - max;
  }
}

template <typename FPTYPE>
inline void locate_xx_se_t(FPTYPE& xx, int& table_idx, const FPTYPE& lower,
                            const FPTYPE& upper, const FPTYPE& min,
                            const FPTYPE& max, const FPTYPE& stride0,
                            const FPTYPE& stride1, FPTYPE& extrapolate_delta) {
  const FPTYPE orig_xx = xx;
  extrapolate_delta = (FPTYPE)0.;
  if (xx < min) {
    table_idx = 0;
    xx = (FPTYPE)0.;
    extrapolate_delta = orig_xx - min;
  } else if (xx < lower) {
    table_idx = (int)((xx - min) / stride1);
    xx -= (table_idx * stride1 + min);
  } else if (xx < upper) {
    int first_stride = int((lower - min) / stride1);
    table_idx = first_stride + (int)((xx - lower) / stride0);
    xx -= ((table_idx - first_stride) * stride0 + lower);
  } else if (xx < max) {
    int first_stride =
        int((lower - min) / stride1) + int((upper - lower) / stride0);
    table_idx = first_stride + (int)((xx - upper) / stride1);
    xx -= ((table_idx - first_stride) * stride1 + upper);
  } else {
    int first_stride =
        int((lower - min) / stride1) + int((upper - lower) / stride0);
    table_idx =
        locate_high_tail_xx_se_t(lower, upper, min, max, stride0, stride1);
    xx = max - ((table_idx - first_stride) * stride1 + upper);
    extrapolate_delta = orig_xx - max;
  }
}

template <typename FPTYPE>
inline void locate_xx_se_t_tebd(FPTYPE& xx, int& table_idx,
                                 const FPTYPE& lower, const FPTYPE& upper,
                                 const FPTYPE& min, const FPTYPE& max,
                                 const FPTYPE& stride0, const FPTYPE& stride1,
                                 FPTYPE& extrapolate_delta) {
  locate_xx_se_t(xx, table_idx, lower, upper, min, max, stride0, stride1,
                 extrapolate_delta);
}

template <typename FPTYPE>
inline void locate_xx_se_r(FPTYPE& xx, int& table_idx, const FPTYPE& lower,
                            const FPTYPE& upper, const FPTYPE& max,
                            const FPTYPE& stride0, const FPTYPE& stride1,
                            FPTYPE& extrapolate_delta) {
  const FPTYPE orig_xx = xx;
  extrapolate_delta = (FPTYPE)0.;
  if (xx < lower) {
    table_idx = 0;
    xx = (FPTYPE)0.;
    extrapolate_delta = orig_xx - lower;
  } else if (xx < upper) {
    table_idx = (int)((xx - lower) / stride0);
    xx -= (table_idx * stride0 + lower);
  } else if (xx < max) {
    int first_stride = int((upper - lower) / stride0);
    table_idx = first_stride + (int)((xx - upper) / stride1);
    xx -= ((table_idx - first_stride) * stride1 + upper);
  } else {
    int first_stride = int((upper - lower) / stride0);
    table_idx = locate_high_tail_xx(lower, upper, max, stride0, stride1);
    xx = max - ((table_idx - first_stride) * stride1 + upper);
    extrapolate_delta = orig_xx - max;
  }
}

template <typename FPTYPE>
inline void load_polynomial_params(FPTYPE var[6], const FPTYPE* table,
                                    const int& table_idx, const int& idx,
                                    const int& last_layer_size) {
  var[0] = table[table_idx * last_layer_size * 6 + idx * 6 + 0];
  var[1] = table[table_idx * last_layer_size * 6 + idx * 6 + 1];
  var[2] = table[table_idx * last_layer_size * 6 + idx * 6 + 2];
  var[3] = table[table_idx * last_layer_size * 6 + idx * 6 + 3];
  var[4] = table[table_idx * last_layer_size * 6 + idx * 6 + 4];
  var[5] = table[table_idx * last_layer_size * 6 + idx * 6 + 5];
}

template <typename FPTYPE>
inline FPTYPE polynomial5(const FPTYPE var[6], const FPTYPE& xx) {
  return var[0] + (var[1] + (var[2] + (var[3] + (var[4] + var[5] * xx) * xx) *
                                             xx) *
                                xx) *
                      xx;
}

template <typename FPTYPE>
inline FPTYPE polynomial5_grad(const FPTYPE var[6], const FPTYPE& xx) {
  return var[1] +
         ((FPTYPE)2. * var[2] +
          ((FPTYPE)3. * var[3] +
           ((FPTYPE)4. * var[4] + (FPTYPE)5. * var[5] * xx) * xx) *
              xx) *
             xx;
}

template <typename FPTYPE>
inline FPTYPE extrapolated_polynomial5(const FPTYPE var[6], const FPTYPE& xx,
                                        const FPTYPE& extrapolate_delta) {
  const FPTYPE grad = polynomial5_grad(var, xx);
  return polynomial5(var, xx) + grad * extrapolate_delta;
}

// ============================================================================
// SYCL Kernels — mirroring CUDA structure exactly
// ============================================================================

// Kernel 1: tabulate_fusion_se_a_fifth_order_polynomial
template <typename FPTYPE, int MTILE>
void tabulate_fusion_se_a_sycl(FPTYPE* out, const FPTYPE* table,
                                const FPTYPE* em_x, const FPTYPE* em,
                                const FPTYPE* two_embed, const FPTYPE lower,
                                const FPTYPE upper, const FPTYPE max,
                                const FPTYPE stride0, const FPTYPE stride1,
                                const int nnei, const int last_layer_size,
                                const bool is_sorted, const int nloc,
                                sycl::queue& q) {
  bool enable_se_atten = (two_embed != nullptr);
  q.parallel_for(sycl::nd_range<1>(nloc * last_layer_size, last_layer_size),
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                   const int block_idx = it.get_group(0);
                   const int thread_idx = it.get_local_id(0);
                   auto sg = it.get_sub_group();
                   int lane_id = sg.get_local_id()[0];
                   FPTYPE ago = sycl::group_broadcast(
                       sg, em_x[block_idx * nnei + nnei - 1], 0);
                   bool unloop = false;
                   int breakpoint = nnei - 1;
                   FPTYPE sum[MTILE];
                   for (int kk = 0; kk < MTILE; kk++) sum[kk] = (FPTYPE)0.;
                   int mark_table_idx = -1;
                   FPTYPE var[6];
                   for (int ii = 0; ii < nnei; ii++) {
                     FPTYPE xx = em_x[block_idx * nnei + ii];
                     const int em_base = block_idx * nnei * MTILE + ii * MTILE;
                     if (xx == ago && em[em_base + 1] == 0. &&
                         em[em_base + 2] == 0. && em[em_base + 3] == 0. &&
                         is_sorted) {
                       unloop = true;
                       breakpoint = ii;
                     }
                     int table_idx = 0;
                     FPTYPE extrapolate_delta = (FPTYPE)0.;
                     locate_xx_se_a(xx, table_idx, lower, upper, max, stride0,
                                    stride1, extrapolate_delta);
                     if (table_idx != mark_table_idx) {
                       load_polynomial_params(var, table, table_idx, thread_idx,
                                              last_layer_size);
                     }
                     FPTYPE res =
                         extrapolated_polynomial5(var, xx, extrapolate_delta);
                     if (enable_se_atten) {
                       FPTYPE t = two_embed[block_idx * nnei * last_layer_size +
                                            ii * last_layer_size + thread_idx];
                       res = res * t + res;
                     }
                     for (int kk = 0; kk < MTILE; kk++) {
                       sum[kk] +=
                           (nnei - breakpoint) * em[em_base + kk] * res;
                     }
                     if (unloop) break;
                     mark_table_idx = table_idx;
                   }
                   for (int ii = 0; ii < MTILE; ii++) {
                     out[block_idx * MTILE * last_layer_size +
                         ii * last_layer_size + thread_idx] = sum[ii];
                   }
                 }).wait();
}

// Kernel 2: tabulate_fusion_se_a_grad_fifth_order_polynomial
template <typename FPTYPE, int MTILE>
void tabulate_fusion_se_a_grad_sycl(
    FPTYPE* dy_dem_x, FPTYPE* dy_dem, FPTYPE* dy_dtwo, const FPTYPE* table,
    const FPTYPE* em_x, const FPTYPE* em, const FPTYPE* two_embed,
    const FPTYPE* dy, const FPTYPE lower, const FPTYPE upper, const FPTYPE max,
    const FPTYPE stride0, const FPTYPE stride1, const int nnei,
    const int last_layer_size, const bool is_sorted, const int nloc,
    sycl::queue& q) {
  bool enable_se_atten = (two_embed != nullptr);
  const int threads = KK * WARP_SIZE;
  const size_t shared_size = sizeof(FPTYPE) * MTILE * last_layer_size;

  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<FPTYPE, 1> _data(sycl::range<1>(shared_size / sizeof(FPTYPE)), cgh);
    cgh.parallel_for(sycl::nd_range<1>(nloc * threads, threads),
                     [=](sycl::nd_item<1> it) {
      const int block_idx = it.get_group(0);
      const int thread_idx = it.get_local_id(0);
      auto sg = it.get_sub_group();
      int warp_idx = thread_idx / WARP_SIZE;
      int lane_idx = thread_idx % WARP_SIZE;
      const FPTYPE* iteratorA = dy + block_idx * MTILE * last_layer_size;
      // Cache dy in SLM
      FPTYPE* shared_dy =
          _data.template get_multi_ptr<sycl::access::decorated::no>()
              .get_raw();
      for (int ii_local = 0; ii_local < MTILE; ii_local++) {
        for (int jj = thread_idx; jj < last_layer_size; jj += threads) {
          shared_dy[ii_local * last_layer_size + jj] =
              iteratorA[ii_local * last_layer_size + jj];
        }
      }
      sycl::group_barrier(it.get_group());
      iteratorA = shared_dy;

      int breakpoint = nnei;
      if (thread_idx == 0) {
        if (is_sorted) {
          const FPTYPE ago = em_x[block_idx * nnei + nnei - 1];
          for (int ii = 0; ii < nnei; ++ii) {
            const int em_base = block_idx * nnei * MTILE + ii * MTILE;
            if (ago == em_x[block_idx * nnei + ii] &&
                em[em_base + 1] == 0. && em[em_base + 2] == 0. &&
                em[em_base + 3] == 0.) {
              breakpoint = ii;
              break;
            }
          }
        }
      }
      sycl::group_barrier(it.get_group());

      for (int tile = 0; tile < nnei && tile <= breakpoint; tile += KK) {
        const int ii = tile + warp_idx;
        const bool active = ii < nnei && ii <= breakpoint;
        const int em_base = block_idx * nnei * MTILE + ii * MTILE;
        FPTYPE Csub = (FPTYPE)0.;
        FPTYPE sum[MTILE];
        for (int kk = 0; kk < MTILE; kk++) sum[kk] = (FPTYPE)0.;
        if (active) {
          const int repeat_count = ii == breakpoint ? nnei - breakpoint : 1;
          FPTYPE xx = em_x[block_idx * nnei + ii];
          int table_idx = 0;
          FPTYPE reg_em[MTILE];
          for (int kk = 0; kk < MTILE; ++kk)
            reg_em[kk] = em[em_base + kk];
          FPTYPE extrapolate_delta = (FPTYPE)0.;
          locate_xx_se_a(xx, table_idx, lower, upper, max, stride0, stride1,
                         extrapolate_delta);

          FPTYPE var[6];
          for (int jj = lane_idx; jj < last_layer_size; jj += WARP_SIZE) {
            load_polynomial_params(var, table, table_idx, jj, last_layer_size);
            FPTYPE res_grad = polynomial5_grad(var, xx);
            FPTYPE res = polynomial5(var, xx) + res_grad * extrapolate_delta;
            FPTYPE oldres = res;
            FPTYPE t;
            if (enable_se_atten) {
              t = two_embed[block_idx * nnei * last_layer_size +
                            ii * last_layer_size + jj];
              res = res * t + res;
            }
            for (int kk = 0; kk < MTILE; kk++) {
              sum[kk] +=
                  repeat_count * iteratorA[kk * last_layer_size + jj] * res;
            }
            res = (FPTYPE)0.;
            for (int kk = 0; kk < MTILE; ++kk) {
              res += reg_em[kk] * iteratorA[kk * last_layer_size + jj];
            }
            Csub += repeat_count * res_grad *
                    (enable_se_atten ? res * t + res : res);
            if (enable_se_atten) {
              dy_dtwo[block_idx * nnei * last_layer_size +
                      ii * last_layer_size + jj] = repeat_count * oldres * res;
            }
          }
        }
        sycl::group_barrier(it.get_group());
        if (active) {
          for (int kk = 0; kk < MTILE; kk++) {
            sum[kk] = sycl::reduce_over_group(sg, sum[kk], sycl::plus<FPTYPE>());
          }
          Csub = sycl::reduce_over_group(sg, Csub, sycl::plus<FPTYPE>());
          if (lane_idx == 0) {
            for (int kk = 0; kk < MTILE; kk++) {
              dy_dem[em_base + kk] = sum[kk];
            }
            dy_dem_x[block_idx * nnei + ii] = Csub;
          }
        }
      }
    });
  }).wait();
}

// Kernel 3: tabulate_fusion_se_a_grad_grad_fifth_order_polynomial
template <typename FPTYPE, int MTILE>
void tabulate_fusion_se_a_grad_grad_sycl(
    FPTYPE* dz_dy, const FPTYPE* table, const FPTYPE* em_x, const FPTYPE* em,
    const FPTYPE* two_embed, const FPTYPE* dz_dy_dem_x,
    const FPTYPE* dz_dy_dem, const FPTYPE* dz_dy_dtwo, const FPTYPE lower,
    const FPTYPE upper, const FPTYPE max, const FPTYPE stride0,
    const FPTYPE stride1, const int nnei, const int last_layer_size,
    const bool is_sorted, const int nloc, sycl::queue& q) {
  bool enable_se_atten = (two_embed != nullptr);
  q.parallel_for(sycl::nd_range<1>(nloc * last_layer_size, last_layer_size),
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const int block_idx = it.get_group(0);
    const int thread_idx = it.get_local_id(0);
    auto sg = it.get_sub_group();
    FPTYPE ago = sycl::group_broadcast(
        sg, em_x[block_idx * nnei + nnei - 1], 0);
    bool unloop = false;
    int breakpoint = nnei - 1;
    FPTYPE sum[MTILE];
    for (int kk = 0; kk < MTILE; kk++) sum[kk] = (FPTYPE)0.;
    int mark_table_idx = -1;
    FPTYPE var[6];
    for (int ii = 0; ii < nnei; ii++) {
      FPTYPE xx = em_x[block_idx * nnei + ii];
      FPTYPE dz_xx = dz_dy_dem_x[block_idx * nnei + ii];
      const int em_base = block_idx * nnei * MTILE + ii * MTILE;
      if (xx == ago && em[em_base + 1] == 0. && em[em_base + 2] == 0. &&
          em[em_base + 3] == 0. && is_sorted) {
        unloop = true;
        breakpoint = ii;
      }
      int table_idx = 0;
      FPTYPE extrapolate_delta = (FPTYPE)0.;
      locate_xx_se_a(xx, table_idx, lower, upper, max, stride0, stride1,
                     extrapolate_delta);
      if (table_idx != mark_table_idx) {
        load_polynomial_params(var, table, table_idx, thread_idx,
                               last_layer_size);
      }
      FPTYPE res_grad = polynomial5_grad(var, xx);
      FPTYPE res = polynomial5(var, xx) + res_grad * extrapolate_delta;
      FPTYPE two_grad = 0.;
      if (enable_se_atten) {
        FPTYPE t = two_embed[block_idx * nnei * last_layer_size +
                             ii * last_layer_size + thread_idx];
        two_grad = dz_dy_dtwo[block_idx * nnei * last_layer_size +
                              ii * last_layer_size + thread_idx] * res;
        res += res * t;
        res_grad += res_grad * t;
      }
      for (int kk = 0; kk < MTILE; kk++) {
        int em_index = block_idx * nnei * MTILE + ii * MTILE + kk;
        sum[kk] +=
            (nnei - breakpoint) *
            (em[em_index] * (res_grad * dz_xx + two_grad) +
             dz_dy_dem[em_index] * res);
      }
      mark_table_idx = table_idx;
      if (unloop) break;
    }
    for (int ii = 0; ii < MTILE; ii++) {
      dz_dy[block_idx * MTILE * last_layer_size + ii * last_layer_size +
            thread_idx] = sum[ii];
    }
  }).wait();
}

// Kernel 4: tabulate_fusion_se_r_fifth_order_polynomial
template <typename FPTYPE>
void tabulate_fusion_se_r_sycl(FPTYPE* out, const FPTYPE* table,
                                const FPTYPE* em, const FPTYPE lower,
                                const FPTYPE upper, const FPTYPE max,
                                const FPTYPE stride0, const FPTYPE stride1,
                                const int nnei, const int last_layer_size,
                                const int nloc, sycl::queue& q) {
  q.parallel_for(sycl::nd_range<1>(nloc * last_layer_size, last_layer_size),
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const int block_idx = it.get_group(0);
    const int thread_idx = it.get_local_id(0);
    int mark_table_idx = -1;
    FPTYPE var[6];
    for (int ii = 0; ii < nnei; ii++) {
      FPTYPE xx = em[block_idx * nnei + ii];
      int table_idx = 0;
      FPTYPE extrapolate_delta = (FPTYPE)0.;
      locate_xx_se_r(xx, table_idx, lower, upper, max, stride0, stride1,
                     extrapolate_delta);
      if (table_idx != mark_table_idx) {
        load_polynomial_params(var, table, table_idx, thread_idx,
                               last_layer_size);
      }
      out[block_idx * nnei * last_layer_size + ii * last_layer_size +
          thread_idx] =
          extrapolated_polynomial5(var, xx, extrapolate_delta);
      mark_table_idx = table_idx;
    }
  }).wait();
}

// Kernel 5: tabulate_fusion_se_r_grad_fifth_order_polynomial (warp_reduce)
template <typename FPTYPE>
void tabulate_fusion_se_r_grad_sycl(FPTYPE* dy_dem, const FPTYPE* table,
                                     const FPTYPE* em, const FPTYPE* dy,
                                     const FPTYPE lower, const FPTYPE upper,
                                     const FPTYPE max, const FPTYPE stride0,
                                     const FPTYPE stride1, const int nnei,
                                     const int last_layer_size, const int nloc,
                                     sycl::queue& q) {
  const int threads = KK * WARP_SIZE;
  q.parallel_for(sycl::nd_range<1>(nloc * threads, threads),
                 [=](sycl::nd_item<1> it) {
    const int block_idx = it.get_group(0);
    const int thread_idx = it.get_local_id(0);
    auto sg = it.get_sub_group();
    int warp_idx = thread_idx / WARP_SIZE;
    int lane_idx = thread_idx % WARP_SIZE;
    sycl::group_barrier(it.get_group());
    for (int tile = 0; tile < nnei; tile += KK) {
      const int ii = tile + warp_idx;
      const bool active = ii < nnei;
      FPTYPE Csub = (FPTYPE)0.;
      if (active) {
        FPTYPE xx = em[block_idx * nnei + ii];
        int table_idx = 0;
        FPTYPE extrapolate_delta = (FPTYPE)0.;
        locate_xx_se_r(xx, table_idx, lower, upper, max, stride0, stride1,
                       extrapolate_delta);
        FPTYPE var[6];
        for (int jj = lane_idx; jj < last_layer_size; jj += WARP_SIZE) {
          load_polynomial_params(var, table, table_idx, jj, last_layer_size);
          Csub +=
              polynomial5_grad(var, xx) *
              dy[block_idx * nnei * last_layer_size + ii * last_layer_size +
                 jj];
        }
      }
      sycl::group_barrier(it.get_group());
      if (active) {
        Csub = sycl::reduce_over_group(sg, Csub, sycl::plus<FPTYPE>());
        if (lane_idx == 0) {
          dy_dem[block_idx * nnei + ii] = Csub;
        }
      }
    }
  }).wait();
}

// Kernel 6: tabulate_fusion_se_r_grad_grad_fifth_order_polynomial
template <typename FPTYPE>
void tabulate_fusion_se_r_grad_grad_sycl(
    FPTYPE* dz_dy, const FPTYPE* table, const FPTYPE* em,
    const FPTYPE* dz_dy_dem, const FPTYPE lower, const FPTYPE upper,
    const FPTYPE max, const FPTYPE stride0, const FPTYPE stride1,
    const int nnei, const int last_layer_size, const int nloc,
    sycl::queue& q) {
  q.parallel_for(sycl::nd_range<1>(nloc * last_layer_size, last_layer_size),
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const int block_idx = it.get_group(0);
    const int thread_idx = it.get_local_id(0);
    int mark_table_idx = -1;
    FPTYPE var[6];
    for (int ii = 0; ii < nnei; ii++) {
      FPTYPE xx = em[block_idx * nnei + ii];
      int table_idx = 0;
      FPTYPE extrapolate_delta = (FPTYPE)0.;
      locate_xx_se_r(xx, table_idx, lower, upper, max, stride0, stride1,
                     extrapolate_delta);
      if (table_idx != mark_table_idx) {
        load_polynomial_params(var, table, table_idx, thread_idx,
                               last_layer_size);
      }
      FPTYPE res_grad = polynomial5_grad(var, xx);
      mark_table_idx = table_idx;
      dz_dy[block_idx * nnei * last_layer_size + ii * last_layer_size +
            thread_idx] = dz_dy_dem[block_idx * nnei + ii] * res_grad;
    }
  }).wait();
}

// Kernel 7: tabulate_fusion_se_t_fifth_order_polynomial
template <typename FPTYPE>
void tabulate_fusion_se_t_sycl(FPTYPE* out, const FPTYPE* table,
                                const FPTYPE* em_x, const FPTYPE* em,
                                const FPTYPE lower, const FPTYPE upper,
                                const FPTYPE max, const FPTYPE stride0,
                                const FPTYPE stride1, const int nnei_i,
                                const int nnei_j, const int last_layer_size,
                                const int nloc, sycl::queue& q) {
  q.parallel_for(sycl::nd_range<1>(nloc * last_layer_size, last_layer_size),
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const int block_idx = it.get_group(0);
    const int thread_idx = it.get_local_id(0);
    FPTYPE sum = (FPTYPE)0.;
    for (int ii = 0; ii < nnei_i; ii++) {
      FPTYPE var[6];
      int mark_table_idx = -1;
      for (int jj = 0; jj < nnei_j; jj++) {
        FPTYPE xx = em_x[block_idx * nnei_i * nnei_j + ii * nnei_j + jj];
        FPTYPE tmp = xx;
        int table_idx = 0;
        FPTYPE extrapolate_delta = (FPTYPE)0.;
        locate_xx_se_t(xx, table_idx, lower, upper, -max, max, stride0, stride1,
                       extrapolate_delta);
        if (table_idx != mark_table_idx) {
          load_polynomial_params(var, table, table_idx, thread_idx,
                                 last_layer_size);
        }
        FPTYPE res = extrapolated_polynomial5(var, xx, extrapolate_delta);
        sum += tmp * res;
        mark_table_idx = table_idx;
      }
    }
    out[block_idx * last_layer_size + thread_idx] = sum;
  }).wait();
}

// Kernel 8: tabulate_fusion_se_t_grad_fifth_order_polynomial (warp_reduce)
template <typename FPTYPE>
void tabulate_fusion_se_t_grad_sycl(
    FPTYPE* dy_dem_x, FPTYPE* dy_dem, const FPTYPE* table, const FPTYPE* em_x,
    const FPTYPE* em, const FPTYPE* dy, const FPTYPE lower, const FPTYPE upper,
    const FPTYPE max, const FPTYPE stride0, const FPTYPE stride1,
    const int nnei_i, const int nnei_j, const int last_layer_size,
    const int nloc, sycl::queue& q) {
  const int threads = KK * WARP_SIZE;
  const size_t shared_size = sizeof(FPTYPE) * last_layer_size;
  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<FPTYPE, 1> _data(sycl::range<1>(shared_size / sizeof(FPTYPE)), cgh);
    cgh.parallel_for(sycl::nd_range<1>(nloc * threads, threads),
                     [=](sycl::nd_item<1> it) {
      const int block_idx = it.get_group(0);
      const int thread_idx = it.get_local_id(0);
      auto sg = it.get_sub_group();
      int warp_idx = thread_idx / WARP_SIZE;
      int lane_idx = thread_idx % WARP_SIZE;
      FPTYPE* iteratorA =
          _data.template get_multi_ptr<sycl::access::decorated::no>()
              .get_raw();
      for (int ii = thread_idx; ii < last_layer_size; ii += threads) {
        iteratorA[ii] = dy[block_idx * last_layer_size + ii];
      }
      sycl::group_barrier(it.get_group());
      for (int ii = 0; ii < nnei_i; ii++) {
        for (int tile = 0; tile < nnei_j; tile += KK) {
          const int jj = tile + warp_idx;
          const bool active = jj < nnei_j;
          FPTYPE sum = (FPTYPE)0.;
          FPTYPE Csub = (FPTYPE)0.;
          if (active) {
            FPTYPE xx =
                em_x[block_idx * nnei_i * nnei_j + ii * nnei_j + jj];
            FPTYPE tmp = xx;
            int table_idx = 0;
            FPTYPE extrapolate_delta = (FPTYPE)0.;
            locate_xx_se_t(xx, table_idx, lower, upper, -max, max, stride0,
                           stride1, extrapolate_delta);
            for (int kk = lane_idx; kk < last_layer_size; kk += WARP_SIZE) {
              FPTYPE var[6];
              load_polynomial_params(var, table, table_idx, kk,
                                     last_layer_size);
              FPTYPE res_grad = polynomial5_grad(var, xx);
              FPTYPE res =
                  polynomial5(var, xx) + res_grad * extrapolate_delta;
              sum += iteratorA[kk] * res;
              Csub += iteratorA[kk] * tmp * res_grad;
            }
          }
          sycl::group_barrier(it.get_group());
          if (active) {
            sum = sycl::reduce_over_group(sg, sum, sycl::plus<FPTYPE>());
            Csub = sycl::reduce_over_group(sg, Csub, sycl::plus<FPTYPE>());
            if (lane_idx == 0) {
              dy_dem[block_idx * nnei_i * nnei_j + ii * nnei_j + jj] = sum;
              dy_dem_x[block_idx * nnei_i * nnei_j + ii * nnei_j + jj] = Csub;
            }
          }
        }
      }
    });
  }).wait();
}

// Kernel 9: tabulate_fusion_se_t_grad_grad_fifth_order_polynomial
template <typename FPTYPE>
void tabulate_fusion_se_t_grad_grad_sycl(
    FPTYPE* dz_dy, const FPTYPE* table, const FPTYPE* em_x, const FPTYPE* em,
    const FPTYPE* dz_dy_dem_x, const FPTYPE* dz_dy_dem, const FPTYPE lower,
    const FPTYPE upper, const FPTYPE max, const FPTYPE stride0,
    const FPTYPE stride1, const int nnei_i, const int nnei_j,
    const int last_layer_size, const int nloc, sycl::queue& q) {
  q.parallel_for(sycl::nd_range<1>(nloc * last_layer_size, last_layer_size),
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const int block_idx = it.get_group(0);
    const int thread_idx = it.get_local_id(0);
    FPTYPE sum = (FPTYPE)0.;
    for (int ii = 0; ii < nnei_i; ii++) {
      int mark_table_idx = -1;
      FPTYPE var[6];
      for (int jj = 0; jj < nnei_j; jj++) {
        FPTYPE xx = em_x[block_idx * nnei_i * nnei_j + ii * nnei_j + jj];
        FPTYPE tmp = xx;
        FPTYPE dz_xx =
            dz_dy_dem_x[block_idx * nnei_i * nnei_j + ii * nnei_j + jj];
        FPTYPE dz_em =
            dz_dy_dem[block_idx * nnei_i * nnei_j + ii * nnei_j + jj];
        int table_idx = 0;
        FPTYPE extrapolate_delta = (FPTYPE)0.;
        locate_xx_se_t(xx, table_idx, lower, upper, -max, max, stride0, stride1,
                       extrapolate_delta);
        if (table_idx != mark_table_idx) {
          load_polynomial_params(var, table, table_idx, thread_idx,
                                 last_layer_size);
        }
        FPTYPE res_grad = polynomial5_grad(var, xx);
        FPTYPE res = polynomial5(var, xx) + res_grad * extrapolate_delta;
        sum += (tmp * res_grad * dz_xx + dz_em * res);
        mark_table_idx = table_idx;
      }
    }
    dz_dy[block_idx * last_layer_size + thread_idx] = sum;
  }).wait();
}

// Kernel 10: tabulate_fusion_se_t_tebd_fifth_order_polynomial (grid-stride loop)
template <typename FPTYPE>
void tabulate_fusion_se_t_tebd_sycl(FPTYPE* out, const FPTYPE* table,
                                     const FPTYPE* em_x, const FPTYPE* em,
                                     const FPTYPE lower, const FPTYPE upper,
                                     const FPTYPE max, const FPTYPE stride0,
                                     const FPTYPE stride1, const int nnei_i,
                                     const int nnei_j,
                                     const int last_layer_size, const int nloc,
                                     sycl::queue& q) {
  const int TPB = 256;
  const int64_t total_work = (int64_t)nloc * nnei_i * nnei_j;
  const int num_blocks = (total_work + TPB - 1) / TPB;
  q.parallel_for(sycl::nd_range<1>(num_blocks * TPB, TPB),
                 [=](sycl::nd_item<1> it) {
    const int64_t idx = it.get_global_id(0);
    if (idx >= total_work) return;
    const int64_t block_idx = idx / (nnei_i * nnei_j);
    const int64_t local_idx = idx % (nnei_i * nnei_j);
    const int64_t ii = local_idx / nnei_j;
    const int64_t jj = local_idx % nnei_j;
    FPTYPE xx = em_x[idx];
    int table_idx = 0;
    FPTYPE extrapolate_delta = (FPTYPE)0.;
    locate_xx_se_t_tebd(xx, table_idx, lower, upper, -max, max, stride0, stride1,
                        extrapolate_delta);
    for (int lidx = 0; lidx < last_layer_size; lidx++) {
      FPTYPE var[6];
      load_polynomial_params(var, table, table_idx, lidx, last_layer_size);
      FPTYPE res = extrapolated_polynomial5(var, xx, extrapolate_delta);
      const int64_t out_idx =
          (int64_t)block_idx * nnei_i * nnei_j * last_layer_size +
          (int64_t)ii * nnei_j * last_layer_size + (int64_t)jj * last_layer_size +
          lidx;
      out[out_idx] = res;
    }
  }).wait();
}

// Kernel 11: tabulate_fusion_se_t_tebd_grad_fifth_order_polynomial (grid-stride loop)
template <typename FPTYPE>
void tabulate_fusion_se_t_tebd_grad_sycl(
    FPTYPE* dy_dem_x, const FPTYPE* table, const FPTYPE* em_x,
    const FPTYPE* em, const FPTYPE* dy, const FPTYPE lower, const FPTYPE upper,
    const FPTYPE max, const FPTYPE stride0, const FPTYPE stride1,
    const int nnei_i, const int nnei_j, const int last_layer_size,
    const int nloc, sycl::queue& q) {
  const int TPB = 256;
  const int64_t total_work = (int64_t)nloc * nnei_i * nnei_j;
  const int num_blocks = (total_work + TPB - 1) / TPB;
  q.parallel_for(sycl::nd_range<1>(num_blocks * TPB, TPB),
                 [=](sycl::nd_item<1> it) {
    const int64_t idx = it.get_global_id(0);
    if (idx >= total_work) return;
    const int64_t block_idx = idx / (nnei_i * nnei_j);
    const int64_t local_idx = idx % (nnei_i * nnei_j);
    const int ii = local_idx / nnei_j;
    const int jj = local_idx % nnei_j;
    FPTYPE xx = em_x[idx];
    int table_idx = 0;
    FPTYPE extrapolate_delta = (FPTYPE)0.;
    locate_xx_se_t_tebd(xx, table_idx, lower, upper, -max, max, stride0, stride1,
                        extrapolate_delta);
    FPTYPE grad_sum = 0.0;
    for (int lidx = 0; lidx < last_layer_size; lidx++) {
      FPTYPE var[6];
      load_polynomial_params(var, table, table_idx, lidx, last_layer_size);
      FPTYPE dres_dxx = polynomial5_grad(var, xx);
      const int64_t dy_idx =
          (int64_t)block_idx * nnei_i * nnei_j * last_layer_size +
          (int64_t)ii * nnei_j * last_layer_size + (int64_t)jj * last_layer_size +
          lidx;
      FPTYPE dy_val = dy[dy_idx];
      grad_sum += dy_val * dres_dxx;
    }
    dy_dem_x[idx] = grad_sum;
  }).wait();
}

// Kernel 12: tabulate_fusion_se_t_tebd_grad_grad_fifth_order_polynomial (grid-stride loop)
template <typename FPTYPE>
void tabulate_fusion_se_t_tebd_grad_grad_sycl(
    FPTYPE* dz_dy, const FPTYPE* table, const FPTYPE* em_x, const FPTYPE* em,
    const FPTYPE* dz_dy_dem_x, const FPTYPE lower, const FPTYPE upper,
    const FPTYPE max, const FPTYPE stride0, const FPTYPE stride1,
    const int nnei_i, const int nnei_j, const int last_layer_size,
    const int nloc, sycl::queue& q) {
  const int TPB = 256;
  const int64_t total_work = (int64_t)nloc * nnei_i * nnei_j;
  const int num_blocks = (total_work + TPB - 1) / TPB;
  q.parallel_for(sycl::nd_range<1>(num_blocks * TPB, TPB),
                 [=](sycl::nd_item<1> it) {
    const int64_t idx = it.get_global_id(0);
    if (idx >= total_work) return;
    const int64_t block_idx = idx / (nnei_i * nnei_j);
    const int64_t local_idx = idx % (nnei_i * nnei_j);
    const int ii = local_idx / nnei_j;
    const int jj = local_idx % nnei_j;
    FPTYPE xx = em_x[idx];
    const FPTYPE dz_dy_dem_x_val = dz_dy_dem_x[idx];
    int table_idx = 0;
    FPTYPE extrapolate_delta = (FPTYPE)0.;
    locate_xx_se_t_tebd(xx, table_idx, lower, upper, -max, max, stride0, stride1,
                        extrapolate_delta);
    for (int lidx = 0; lidx < last_layer_size; lidx++) {
      FPTYPE var[6];
      load_polynomial_params(var, table, table_idx, lidx, last_layer_size);
      FPTYPE dres_dxx = polynomial5_grad(var, xx);
      FPTYPE out_grad = dz_dy_dem_x_val * dres_dxx;
      const int64_t out_idx =
          (int64_t)block_idx * nnei_i * nnei_j * last_layer_size +
          (int64_t)ii * nnei_j * last_layer_size + (int64_t)jj * last_layer_size +
          lidx;
      dz_dy[out_idx] = out_grad;
    }
  }).wait();
}

// ============================================================================
// CPU reference implementations (double-precision oracle)
// ============================================================================

template <typename FPTYPE>
void tabulate_fusion_se_a_cpu_ref(FPTYPE* out, const FPTYPE* table,
                                   const FPTYPE* em_x, const FPTYPE* em,
                                   const FPTYPE* two_embed, const FPTYPE lower,
                                   const FPTYPE upper, const FPTYPE max,
                                   const FPTYPE stride0, const FPTYPE stride1,
                                   const int nloc, const int nnei,
                                   const int last_layer_size,
                                   const bool is_sorted, const int ndescrpt) {
  bool enable_se_atten = (two_embed != nullptr);
  for (int loc = 0; loc < nloc; loc++) {
    FPTYPE ago = em_x[loc * nnei + nnei - 1];
    bool unloop = false;
    int breakpoint = nnei - 1;
    for (int idx = 0; idx < last_layer_size; idx++) {
      FPTYPE sum[25];  // max ndescrpt
      for (int kk = 0; kk < ndescrpt; kk++) sum[kk] = (FPTYPE)0.;
      int mark_table_idx = -1;
      FPTYPE var[6];
      for (int ii = 0; ii < nnei; ii++) {
        FPTYPE xx = em_x[loc * nnei + ii];
        const int em_base = loc * nnei * ndescrpt + ii * ndescrpt;
        if (ii == 0) {
          unloop = false;
          breakpoint = nnei - 1;
          if (xx == ago && em[em_base + 1] == 0. && em[em_base + 2] == 0. &&
              em[em_base + 3] == 0. && is_sorted) {
            unloop = true;
            breakpoint = ii;
          }
        }
        int table_idx = 0;
        FPTYPE extrapolate_delta = (FPTYPE)0.;
        locate_xx_se_a(xx, table_idx, lower, upper, max, stride0, stride1,
                       extrapolate_delta);
        if (table_idx != mark_table_idx) {
          load_polynomial_params(var, table, table_idx, idx, last_layer_size);
        }
        FPTYPE res = extrapolated_polynomial5(var, xx, extrapolate_delta);
        if (enable_se_atten) {
          FPTYPE t = two_embed[loc * nnei * last_layer_size +
                               ii * last_layer_size + idx];
          res = res * t + res;
        }
        for (int kk = 0; kk < ndescrpt; kk++) {
          sum[kk] += (nnei - breakpoint) * em[em_base + kk] * res;
        }
        if (unloop) break;
        mark_table_idx = table_idx;
      }
      for (int kk = 0; kk < ndescrpt; kk++) {
        out[loc * ndescrpt * last_layer_size + kk * last_layer_size + idx] =
            sum[kk];
      }
    }
  }
}

template <typename FPTYPE>
void tabulate_fusion_se_a_grad_cpu_ref(
    FPTYPE* dy_dem_x, FPTYPE* dy_dem, FPTYPE* dy_dtwo, const FPTYPE* table,
    const FPTYPE* em_x, const FPTYPE* em, const FPTYPE* two_embed,
    const FPTYPE* dy, const FPTYPE lower, const FPTYPE upper, const FPTYPE max,
    const FPTYPE stride0, const FPTYPE stride1, const int nloc, const int nnei,
    const int last_layer_size, const bool is_sorted, const int ndescrpt) {
  bool enable_se_atten = (two_embed != nullptr);
  for (int loc = 0; loc < nloc; loc++) {
    int breakpoint = nnei;
    const FPTYPE* iteratorA = dy + loc * ndescrpt * last_layer_size;
    if (is_sorted) {
      const FPTYPE ago = em_x[loc * nnei + nnei - 1];
      for (int ii = 0; ii < nnei; ++ii) {
        const int em_base = loc * nnei * ndescrpt + ii * ndescrpt;
        if (ago == em_x[loc * nnei + ii] && em[em_base + 1] == 0. &&
            em[em_base + 2] == 0. && em[em_base + 3] == 0.) {
          breakpoint = ii;
          break;
        }
      }
    }
    for (int ii = 0; ii < nnei && ii <= breakpoint; ii++) {
      const int em_base = loc * nnei * ndescrpt + ii * ndescrpt;
      const int repeat_count = ii == breakpoint ? nnei - breakpoint : 1;
      FPTYPE xx = em_x[loc * nnei + ii];
      int table_idx = 0;
      FPTYPE extrapolate_delta = (FPTYPE)0.;
      locate_xx_se_a(xx, table_idx, lower, upper, max, stride0, stride1,
                     extrapolate_delta);
      FPTYPE Csub = (FPTYPE)0.;
      FPTYPE sum[25];
      for (int kk = 0; kk < ndescrpt; kk++) sum[kk] = (FPTYPE)0.;
      for (int jj = 0; jj < last_layer_size; jj++) {
        FPTYPE var[6];
        load_polynomial_params(var, table, table_idx, jj, last_layer_size);
        FPTYPE res_grad = polynomial5_grad(var, xx);
        FPTYPE res = polynomial5(var, xx) + res_grad * extrapolate_delta;
        FPTYPE oldres = res;
        FPTYPE t;
        if (enable_se_atten) {
          t = two_embed[loc * nnei * last_layer_size + ii * last_layer_size +
                        jj];
          res = res * t + res;
        }
        for (int kk = 0; kk < ndescrpt; kk++) {
          sum[kk] += repeat_count * iteratorA[kk * last_layer_size + jj] * res;
        }
        res = (FPTYPE)0.;
        for (int kk = 0; kk < ndescrpt; ++kk) {
          res += em[em_base + kk] * iteratorA[kk * last_layer_size + jj];
        }
        Csub += repeat_count * res_grad *
                (enable_se_atten ? res * t + res : res);
        if (enable_se_atten) {
          dy_dtwo[loc * nnei * last_layer_size + ii * last_layer_size + jj] =
              repeat_count * oldres * res;
        }
      }
      for (int kk = 0; kk < ndescrpt; kk++) {
        dy_dem[em_base + kk] = sum[kk];
      }
      dy_dem_x[loc * nnei + ii] = Csub;
    }
  }
}

template <typename FPTYPE>
void tabulate_fusion_se_a_grad_grad_cpu_ref(
    FPTYPE* dz_dy, const FPTYPE* table, const FPTYPE* em_x, const FPTYPE* em,
    const FPTYPE* two_embed, const FPTYPE* dz_dy_dem_x,
    const FPTYPE* dz_dy_dem, const FPTYPE* dz_dy_dtwo, const FPTYPE lower,
    const FPTYPE upper, const FPTYPE max, const FPTYPE stride0,
    const FPTYPE stride1, const int nloc, const int nnei,
    const int last_layer_size, const bool is_sorted, const int ndescrpt) {
  bool enable_se_atten = (two_embed != nullptr);
  for (int loc = 0; loc < nloc; loc++) {
    FPTYPE ago = em_x[loc * nnei + nnei - 1];
    for (int idx = 0; idx < last_layer_size; idx++) {
      bool unloop = false;
      int breakpoint = nnei - 1;
      FPTYPE sum[25];
      for (int kk = 0; kk < ndescrpt; kk++) sum[kk] = (FPTYPE)0.;
      int mark_table_idx = -1;
      FPTYPE var[6];
      for (int ii = 0; ii < nnei; ii++) {
        FPTYPE xx = em_x[loc * nnei + ii];
        FPTYPE dz_xx = dz_dy_dem_x[loc * nnei + ii];
        const int em_base = loc * nnei * ndescrpt + ii * ndescrpt;
        if (ii == 0) {
          unloop = false;
          breakpoint = nnei - 1;
          if (xx == ago && em[em_base + 1] == 0. && em[em_base + 2] == 0. &&
              em[em_base + 3] == 0. && is_sorted) {
            unloop = true;
            breakpoint = ii;
          }
        }
        int table_idx = 0;
        FPTYPE extrapolate_delta = (FPTYPE)0.;
        locate_xx_se_a(xx, table_idx, lower, upper, max, stride0, stride1,
                       extrapolate_delta);
        if (table_idx != mark_table_idx) {
          load_polynomial_params(var, table, table_idx, idx, last_layer_size);
        }
        FPTYPE res_grad = polynomial5_grad(var, xx);
        FPTYPE res = polynomial5(var, xx) + res_grad * extrapolate_delta;
        FPTYPE two_grad = 0.;
        if (enable_se_atten) {
          FPTYPE t = two_embed[loc * nnei * last_layer_size +
                               ii * last_layer_size + idx];
          two_grad = dz_dy_dtwo[loc * nnei * last_layer_size +
                                ii * last_layer_size + idx] * res;
          res += res * t;
          res_grad += res_grad * t;
        }
        for (int kk = 0; kk < ndescrpt; kk++) {
          int em_index = loc * nnei * ndescrpt + ii * ndescrpt + kk;
          sum[kk] +=
              (nnei - breakpoint) *
              (em[em_index] * (res_grad * dz_xx + two_grad) +
               dz_dy_dem[em_index] * res);
        }
        mark_table_idx = table_idx;
        if (unloop) break;
      }
      for (int kk = 0; kk < ndescrpt; kk++) {
        dz_dy[loc * ndescrpt * last_layer_size + kk * last_layer_size + idx] =
            sum[kk];
      }
    }
  }
}

template <typename FPTYPE>
void tabulate_fusion_se_r_cpu_ref(FPTYPE* out, const FPTYPE* table,
                                   const FPTYPE* em, const FPTYPE lower,
                                   const FPTYPE upper, const FPTYPE max,
                                   const FPTYPE stride0, const FPTYPE stride1,
                                   const int nloc, const int nnei,
                                   const int last_layer_size) {
  for (int loc = 0; loc < nloc; loc++) {
    for (int idx = 0; idx < last_layer_size; idx++) {
      int mark_table_idx = -1;
      FPTYPE var[6];
      for (int ii = 0; ii < nnei; ii++) {
        FPTYPE xx = em[loc * nnei + ii];
        int table_idx = 0;
        FPTYPE extrapolate_delta = (FPTYPE)0.;
        locate_xx_se_r(xx, table_idx, lower, upper, max, stride0, stride1,
                       extrapolate_delta);
        if (table_idx != mark_table_idx) {
          load_polynomial_params(var, table, table_idx, idx, last_layer_size);
        }
        out[loc * nnei * last_layer_size + ii * last_layer_size + idx] =
            extrapolated_polynomial5(var, xx, extrapolate_delta);
        mark_table_idx = table_idx;
      }
    }
  }
}

template <typename FPTYPE>
void tabulate_fusion_se_r_grad_cpu_ref(FPTYPE* dy_dem, const FPTYPE* table,
                                        const FPTYPE* em, const FPTYPE* dy,
                                        const FPTYPE lower, const FPTYPE upper,
                                        const FPTYPE max, const FPTYPE stride0,
                                        const FPTYPE stride1, const int nloc,
                                        const int nnei,
                                        const int last_layer_size) {
  for (int loc = 0; loc < nloc; loc++) {
    for (int ii = 0; ii < nnei; ii++) {
      FPTYPE xx = em[loc * nnei + ii];
      int table_idx = 0;
      FPTYPE extrapolate_delta = (FPTYPE)0.;
      locate_xx_se_r(xx, table_idx, lower, upper, max, stride0, stride1,
                     extrapolate_delta);
      FPTYPE Csub = (FPTYPE)0.;
      for (int jj = 0; jj < last_layer_size; jj++) {
        FPTYPE var[6];
        load_polynomial_params(var, table, table_idx, jj, last_layer_size);
        Csub +=
            polynomial5_grad(var, xx) *
            dy[loc * nnei * last_layer_size + ii * last_layer_size + jj];
      }
      dy_dem[loc * nnei + ii] = Csub;
    }
  }
}

template <typename FPTYPE>
void tabulate_fusion_se_r_grad_grad_cpu_ref(
    FPTYPE* dz_dy, const FPTYPE* table, const FPTYPE* em,
    const FPTYPE* dz_dy_dem, const FPTYPE lower, const FPTYPE upper,
    const FPTYPE max, const FPTYPE stride0, const FPTYPE stride1,
    const int nloc, const int nnei, const int last_layer_size) {
  for (int loc = 0; loc < nloc; loc++) {
    for (int idx = 0; idx < last_layer_size; idx++) {
      int mark_table_idx = -1;
      FPTYPE var[6];
      for (int ii = 0; ii < nnei; ii++) {
        FPTYPE xx = em[loc * nnei + ii];
        int table_idx = 0;
        FPTYPE extrapolate_delta = (FPTYPE)0.;
        locate_xx_se_r(xx, table_idx, lower, upper, max, stride0, stride1,
                       extrapolate_delta);
        if (table_idx != mark_table_idx) {
          load_polynomial_params(var, table, table_idx, idx, last_layer_size);
        }
        FPTYPE res_grad = polynomial5_grad(var, xx);
        mark_table_idx = table_idx;
        dz_dy[loc * nnei * last_layer_size + ii * last_layer_size + idx] =
            dz_dy_dem[loc * nnei + ii] * res_grad;
      }
    }
  }
}

template <typename FPTYPE>
void tabulate_fusion_se_t_cpu_ref(FPTYPE* out, const FPTYPE* table,
                                   const FPTYPE* em_x, const FPTYPE* em,
                                   const FPTYPE lower, const FPTYPE upper,
                                   const FPTYPE max, const FPTYPE stride0,
                                   const FPTYPE stride1, const int nloc,
                                   const int nnei_i, const int nnei_j,
                                   const int last_layer_size) {
  for (int loc = 0; loc < nloc; loc++) {
    for (int idx = 0; idx < last_layer_size; idx++) {
      FPTYPE sum = (FPTYPE)0.;
      for (int ii = 0; ii < nnei_i; ii++) {
        FPTYPE var[6];
        int mark_table_idx = -1;
        for (int jj = 0; jj < nnei_j; jj++) {
          FPTYPE xx =
              em_x[loc * nnei_i * nnei_j + ii * nnei_j + jj];
          FPTYPE tmp = xx;
          int table_idx = 0;
          FPTYPE extrapolate_delta = (FPTYPE)0.;
          locate_xx_se_t(xx, table_idx, lower, upper, -max, max, stride0,
                         stride1, extrapolate_delta);
          if (table_idx != mark_table_idx) {
            load_polynomial_params(var, table, table_idx, idx, last_layer_size);
          }
          FPTYPE res = extrapolated_polynomial5(var, xx, extrapolate_delta);
          sum += tmp * res;
          mark_table_idx = table_idx;
        }
      }
      out[loc * last_layer_size + idx] = sum;
    }
  }
}

template <typename FPTYPE>
void tabulate_fusion_se_t_grad_cpu_ref(
    FPTYPE* dy_dem_x, FPTYPE* dy_dem, const FPTYPE* table, const FPTYPE* em_x,
    const FPTYPE* em, const FPTYPE* dy, const FPTYPE lower, const FPTYPE upper,
    const FPTYPE max, const FPTYPE stride0, const FPTYPE stride1,
    const int nloc, const int nnei_i, const int nnei_j,
    const int last_layer_size) {
  for (int loc = 0; loc < nloc; loc++) {
    for (int ii = 0; ii < nnei_i; ii++) {
      for (int jj = 0; jj < nnei_j; jj++) {
        FPTYPE xx = em_x[loc * nnei_i * nnei_j + ii * nnei_j + jj];
        FPTYPE tmp = xx;
        int table_idx = 0;
        FPTYPE extrapolate_delta = (FPTYPE)0.;
        locate_xx_se_t(xx, table_idx, lower, upper, -max, max, stride0, stride1,
                       extrapolate_delta);
        FPTYPE sum = (FPTYPE)0.;
        FPTYPE Csub = (FPTYPE)0.;
        for (int kk = 0; kk < last_layer_size; kk++) {
          FPTYPE var[6];
          load_polynomial_params(var, table, table_idx, kk, last_layer_size);
          FPTYPE res_grad = polynomial5_grad(var, xx);
          FPTYPE res = polynomial5(var, xx) + res_grad * extrapolate_delta;
          sum += dy[loc * last_layer_size + kk] * res;
          Csub += dy[loc * last_layer_size + kk] * tmp * res_grad;
        }
        int idx = loc * nnei_i * nnei_j + ii * nnei_j + jj;
        dy_dem[idx] = sum;
        dy_dem_x[idx] = Csub;
      }
    }
  }
}

template <typename FPTYPE>
void tabulate_fusion_se_t_grad_grad_cpu_ref(
    FPTYPE* dz_dy, const FPTYPE* table, const FPTYPE* em_x, const FPTYPE* em,
    const FPTYPE* dz_dy_dem_x, const FPTYPE* dz_dy_dem, const FPTYPE lower,
    const FPTYPE upper, const FPTYPE max, const FPTYPE stride0,
    const FPTYPE stride1, const int nloc, const int nnei_i, const int nnei_j,
    const int last_layer_size) {
  for (int loc = 0; loc < nloc; loc++) {
    for (int idx = 0; idx < last_layer_size; idx++) {
      FPTYPE sum = (FPTYPE)0.;
      for (int ii = 0; ii < nnei_i; ii++) {
        int mark_table_idx = -1;
        FPTYPE var[6];
        for (int jj = 0; jj < nnei_j; jj++) {
          FPTYPE xx =
              em_x[loc * nnei_i * nnei_j + ii * nnei_j + jj];
          FPTYPE tmp = xx;
          int bidx = loc * nnei_i * nnei_j + ii * nnei_j + jj;
          FPTYPE dz_xx = dz_dy_dem_x[bidx];
          FPTYPE dz_em = dz_dy_dem[bidx];
          int table_idx = 0;
          FPTYPE extrapolate_delta = (FPTYPE)0.;
          locate_xx_se_t(xx, table_idx, lower, upper, -max, max, stride0,
                         stride1, extrapolate_delta);
          if (table_idx != mark_table_idx) {
            load_polynomial_params(var, table, table_idx, idx,
                                   last_layer_size);
          }
          FPTYPE res_grad = polynomial5_grad(var, xx);
          FPTYPE res = polynomial5(var, xx) + res_grad * extrapolate_delta;
          sum += (tmp * res_grad * dz_xx + dz_em * res);
          mark_table_idx = table_idx;
        }
      }
      dz_dy[loc * last_layer_size + idx] = sum;
    }
  }
}

template <typename FPTYPE>
void tabulate_fusion_se_t_tebd_cpu_ref(FPTYPE* out, const FPTYPE* table,
                                        const FPTYPE* em_x, const FPTYPE* em,
                                        const FPTYPE lower, const FPTYPE upper,
                                        const FPTYPE max, const FPTYPE stride0,
                                        const FPTYPE stride1, const int nloc,
                                        const int nnei_i, const int nnei_j,
                                        const int last_layer_size) {
  for (int loc = 0; loc < nloc; loc++) {
    for (int ii = 0; ii < nnei_i; ii++) {
      for (int jj = 0; jj < nnei_j; jj++) {
        int idx = loc * nnei_i * nnei_j + ii * nnei_j + jj;
        FPTYPE xx = em_x[idx];
        int table_idx = 0;
        FPTYPE extrapolate_delta = (FPTYPE)0.;
        locate_xx_se_t_tebd(xx, table_idx, lower, upper, -max, max, stride0,
                            stride1, extrapolate_delta);
        for (int lidx = 0; lidx < last_layer_size; lidx++) {
          FPTYPE var[6];
          load_polynomial_params(var, table, table_idx, lidx, last_layer_size);
          FPTYPE res = extrapolated_polynomial5(var, xx, extrapolate_delta);
          int64_t out_idx =
              (int64_t)loc * nnei_i * nnei_j * last_layer_size +
              (int64_t)ii * nnei_j * last_layer_size +
              (int64_t)jj * last_layer_size + lidx;
          out[out_idx] = res;
        }
      }
    }
  }
}

template <typename FPTYPE>
void tabulate_fusion_se_t_tebd_grad_cpu_ref(
    FPTYPE* dy_dem_x, const FPTYPE* table, const FPTYPE* em_x,
    const FPTYPE* em, const FPTYPE* dy, const FPTYPE lower, const FPTYPE upper,
    const FPTYPE max, const FPTYPE stride0, const FPTYPE stride1,
    const int nloc, const int nnei_i, const int nnei_j,
    const int last_layer_size) {
  for (int loc = 0; loc < nloc; loc++) {
    for (int ii = 0; ii < nnei_i; ii++) {
      for (int jj = 0; jj < nnei_j; jj++) {
        int idx = loc * nnei_i * nnei_j + ii * nnei_j + jj;
        FPTYPE xx = em_x[idx];
        int table_idx = 0;
        FPTYPE extrapolate_delta = (FPTYPE)0.;
        locate_xx_se_t_tebd(xx, table_idx, lower, upper, -max, max, stride0,
                            stride1, extrapolate_delta);
        FPTYPE grad_sum = 0.0;
        for (int lidx = 0; lidx < last_layer_size; lidx++) {
          FPTYPE var[6];
          load_polynomial_params(var, table, table_idx, lidx, last_layer_size);
          FPTYPE dres_dxx = polynomial5_grad(var, xx);
          int64_t dy_idx =
              (int64_t)loc * nnei_i * nnei_j * last_layer_size +
              (int64_t)ii * nnei_j * last_layer_size +
              (int64_t)jj * last_layer_size + lidx;
          FPTYPE dy_val = dy[dy_idx];
          grad_sum += dy_val * dres_dxx;
        }
        dy_dem_x[idx] = grad_sum;
      }
    }
  }
}

template <typename FPTYPE>
void tabulate_fusion_se_t_tebd_grad_grad_cpu_ref(
    FPTYPE* dz_dy, const FPTYPE* table, const FPTYPE* em_x, const FPTYPE* em,
    const FPTYPE* dz_dy_dem_x, const FPTYPE lower, const FPTYPE upper,
    const FPTYPE max, const FPTYPE stride0, const FPTYPE stride1,
    const int nloc, const int nnei_i, const int nnei_j,
    const int last_layer_size) {
  for (int loc = 0; loc < nloc; loc++) {
    for (int ii = 0; ii < nnei_i; ii++) {
      for (int jj = 0; jj < nnei_j; jj++) {
        int idx = loc * nnei_i * nnei_j + ii * nnei_j + jj;
        FPTYPE xx = em_x[idx];
        const FPTYPE dz_dy_dem_x_val = dz_dy_dem_x[idx];
        int table_idx = 0;
        FPTYPE extrapolate_delta = (FPTYPE)0.;
        locate_xx_se_t_tebd(xx, table_idx, lower, upper, -max, max, stride0,
                            stride1, extrapolate_delta);
        for (int lidx = 0; lidx < last_layer_size; lidx++) {
          FPTYPE var[6];
          load_polynomial_params(var, table, table_idx, lidx, last_layer_size);
          FPTYPE dres_dxx = polynomial5_grad(var, xx);
          FPTYPE out_grad = dz_dy_dem_x_val * dres_dxx;
          int64_t out_idx =
              (int64_t)loc * nnei_i * nnei_j * last_layer_size +
              (int64_t)ii * nnei_j * last_layer_size +
              (int64_t)jj * last_layer_size + lidx;
          dz_dy[out_idx] = out_grad;
        }
      }
    }
  }
}

// ============================================================================
// Explicit template instantiations for float
// ============================================================================

template void tabulate_fusion_se_a_sycl<float, 4>(
    float*, const float*, const float*, const float*, const float*, float,
    float, float, float, float, int, int, bool, int, sycl::queue&);

template void tabulate_fusion_se_a_grad_sycl<float, 4>(
    float*, float*, float*, const float*, const float*, const float*,
    const float*, const float*, float, float, float, float, float, int, int,
    bool, int, sycl::queue&);

template void tabulate_fusion_se_a_grad_grad_sycl<float, 4>(
    float*, const float*, const float*, const float*, const float*,
    const float*, const float*, const float*, float, float, float, float, float,
    int, int, bool, int, sycl::queue&);

template void tabulate_fusion_se_r_sycl<float>(
    float*, const float*, const float*, float, float, float, float, float, int,
    int, int, sycl::queue&);
template void tabulate_fusion_se_r_grad_sycl<float>(
    float*, const float*, const float*, const float*, float, float, float, float,
    float, int, int, int, sycl::queue&);
template void tabulate_fusion_se_r_grad_grad_sycl<float>(
    float*, const float*, const float*, const float*, float, float, float, float,
    float, int, int, int, sycl::queue&);

template void tabulate_fusion_se_t_sycl<float>(
    float*, const float*, const float*, const float*, float, float, float, float,
    float, int, int, int, int, sycl::queue&);
template void tabulate_fusion_se_t_grad_sycl<float>(
    float*, float*, const float*, const float*, const float*, const float*,
    float, float, float, float, float, int, int, int, int, sycl::queue&);
template void tabulate_fusion_se_t_grad_grad_sycl<float>(
    float*, const float*, const float*, const float*, const float*,
    const float*, float, float, float, float, float, int, int, int, int,
    sycl::queue&);

template void tabulate_fusion_se_t_tebd_sycl<float>(
    float*, const float*, const float*, const float*, float, float, float, float,
    float, int, int, int, int, sycl::queue&);
template void tabulate_fusion_se_t_tebd_grad_sycl<float>(
    float*, const float*, const float*, const float*, const float*, float, float,
    float, float, float, int, int, int, int, sycl::queue&);
template void tabulate_fusion_se_t_tebd_grad_grad_sycl<float>(
    float*, const float*, const float*, const float*, const float*, float, float,
    float, float, float, int, int, int, int, sycl::queue&);

// CPU reference instantiations
template void tabulate_fusion_se_a_cpu_ref<float>(
    float*, const float*, const float*, const float*, const float*, float, float,
    float, float, float, int, int, int, bool, int);

template void tabulate_fusion_se_r_cpu_ref<float>(
    float*, const float*, const float*, float, float, float, float, float, int,
    int, int);
template void tabulate_fusion_se_r_grad_cpu_ref<float>(
    float*, const float*, const float*, const float*, float, float, float, float,
    float, int, int, int);
template void tabulate_fusion_se_r_grad_grad_cpu_ref<float>(
    float*, const float*, const float*, const float*, float, float, float, float,
    float, int, int, int);

template void tabulate_fusion_se_t_cpu_ref<float>(
    float*, const float*, const float*, const float*, float, float, float, float,
    float, int, int, int, int);
template void tabulate_fusion_se_t_grad_cpu_ref<float>(
    float*, float*, const float*, const float*, const float*, const float*,
    float, float, float, float, float, int, int, int, int);
template void tabulate_fusion_se_t_grad_grad_cpu_ref<float>(
    float*, const float*, const float*, const float*, const float*,
    const float*, float, float, float, float, float, int, int, int, int);

template void tabulate_fusion_se_t_tebd_cpu_ref<float>(
    float*, const float*, const float*, const float*, float, float, float, float,
    float, int, int, int, int);
template void tabulate_fusion_se_t_tebd_grad_cpu_ref<float>(
    float*, const float*, const float*, const float*, const float*, float, float,
    float, float, float, int, int, int, int);
template void tabulate_fusion_se_t_tebd_grad_grad_cpu_ref<float>(
    float*, const float*, const float*, const float*, const float*, float, float,
    float, float, float, int, int, int, int);