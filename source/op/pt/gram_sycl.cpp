// SPDX-License-Identifier: LGPL-3.0-or-later
// SYCL migration of gram kernels from dpa1_graph_common.cuh
// gram_fwd: G^T * G contraction (Gram matrix of moments) with shared memory.
// gram_bwd: backward of Gram contraction with shared memory.

#include <sycl/sycl.hpp>

static inline float moment_row_weight(int row, const float* degree_gain_raw) {
  if (row < 4) return 1.0f;
  float gain = degree_gain_raw ? degree_gain_raw[0] : 1.0f;
  return gain * gain;
}

// gram_fwd: one CTA per node. Shared memory staging of gr for fast contraction.
template <int BASIS_DIM>
void gram_fwd_sycl(sycl::queue& q,
                   int n_node,
                   int ng,
                   int axis,
                   int tebd_dim,
                   int concat_tebd,
                   const float* gr,
                   const float* degree_gain_raw,
                   const float* type_embedding,
                   const long* atype,
                   float* grrg,
                   float* rot_mat) {
  constexpr int WG = 256;
  const int out_dim = ng * axis + (concat_tebd ? tebd_dim : 0);
  const size_t smem_bytes = BASIS_DIM * ng * sizeof(float);

  q.submit([&](sycl::handler& h) {
       sycl::local_accessor<float, 1> s_gr(sycl::range<1>(BASIS_DIM * ng), h);
       h.parallel_for(
           sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_node) * WG),
                             sycl::range<1>(WG)),
           [=](sycl::nd_item<1> it) {
             const int n = it.get_group(0);
             if (n >= n_node) return;
             const int tid = it.get_local_id(0);

             for (int t = tid; t < BASIS_DIM * ng; t += WG)
               s_gr[t] = gr[static_cast<long>(n) * BASIS_DIM * ng + t];
             sycl::group_barrier(it.get_group());

             float* out = grrg + static_cast<long>(n) * out_dim;
             for (int i = tid; i < ng; i += WG) {
               for (int j = 0; j < axis; ++j) {
                 float value = 0.f;
                 for (int k = 0; k < BASIS_DIM; ++k) {
                   float weight = (BASIS_DIM == 4)
                       ? 1.0f
                       : moment_row_weight(k, degree_gain_raw);
                   value = sycl::fma(s_gr[k * ng + i] * weight,
                                     s_gr[k * ng + j], value);
                 }
                 out[i * axis + j] = value;
               }
               if (rot_mat) {
                 rot_mat[(static_cast<long>(n) * ng + i) * 3 + 0] =
                     s_gr[1 * ng + i];
                 rot_mat[(static_cast<long>(n) * ng + i) * 3 + 1] =
                     s_gr[2 * ng + i];
                 rot_mat[(static_cast<long>(n) * ng + i) * 3 + 2] =
                     s_gr[3 * ng + i];
               }
             }
             if (concat_tebd) {
               const float* te =
                   type_embedding + atype[n] * static_cast<long>(tebd_dim);
               for (int t = tid; t < tebd_dim; t += WG)
                 out[ng * axis + t] = te[t];
             }
           });
     }).wait();
}

// gram_bwd: one CTA per node. Shared memory staging of gr and d_grrg.
template <int BASIS_DIM>
void gram_bwd_sycl(sycl::queue& q,
                   int n_node,
                   int ng,
                   int axis,
                   int grrg_stride,
                   const float* d_grrg,
                   const float* d_rot,
                   const float* gr,
                   const float* degree_gain_raw,
                   float* dgr) {
  constexpr int WG = 256;
  const size_t smem_bytes =
      (BASIS_DIM * ng + ng * axis) * sizeof(float);

  q.submit([&](sycl::handler& h) {
       sycl::local_accessor<float, 1> sm(
           sycl::range<1>(BASIS_DIM * ng + ng * axis), h);
       h.parallel_for(
           sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_node) * WG),
                             sycl::range<1>(WG)),
           [=](sycl::nd_item<1> it) {
             const int n = it.get_group(0);
             if (n >= n_node) return;
             const int tid = it.get_local_id(0);
             float* s_gr = sm.template get_multi_ptr<sycl::access::decorated::no>().get();
             float* s_dg = s_gr + BASIS_DIM * ng;

             for (int t = tid; t < BASIS_DIM * ng; t += WG)
               s_gr[t] = gr[static_cast<long>(n) * BASIS_DIM * ng + t];
             for (int t = tid; t < ng * axis; t += WG)
               s_dg[t] = d_grrg[static_cast<long>(n) * grrg_stride + t];
             sycl::group_barrier(it.get_group());

             for (int c = tid; c < ng; c += WG) {
               float acc[BASIS_DIM] = {};
               for (int j = 0; j < axis; ++j) {
                 const float d = s_dg[c * axis + j];
                 for (int k = 0; k < BASIS_DIM; ++k)
                   acc[k] = sycl::fma(d, s_gr[k * ng + j], acc[k]);
               }
               if (c < axis) {
                 for (int i = 0; i < ng; ++i) {
                   const float d = s_dg[i * axis + c];
                   for (int k = 0; k < BASIS_DIM; ++k)
                     acc[k] = sycl::fma(d, s_gr[k * ng + i], acc[k]);
                 }
               }
               if constexpr (BASIS_DIM > 4) {
                 for (int k = 0; k < BASIS_DIM; ++k)
                   acc[k] *= moment_row_weight(k, degree_gain_raw);
               }
               if (d_rot) {
                 acc[1] += d_rot[(static_cast<long>(n) * ng + c) * 3 + 0];
                 acc[2] += d_rot[(static_cast<long>(n) * ng + c) * 3 + 1];
                 acc[3] += d_rot[(static_cast<long>(n) * ng + c) * 3 + 2];
               }
               for (int k = 0; k < BASIS_DIM; ++k)
                 dgr[((static_cast<long>(n) * BASIS_DIM) + k) * ng + c] = acc[k];
             }
           });
     }).wait();
}

// Explicit instantiations for common BASIS_DIM sizes
template void gram_fwd_sycl<4>(sycl::queue&, int, int, int, int, int,
    const float*, const float*, const float*, const long*, float*, float*);
template void gram_fwd_sycl<9>(sycl::queue&, int, int, int, int, int,
    const float*, const float*, const float*, const long*, float*, float*);
template void gram_bwd_sycl<4>(sycl::queue&, int, int, int, int,
    const float*, const float*, const float*, const float*, float*);
template void gram_bwd_sycl<9>(sycl::queue&, int, int, int, int,
    const float*, const float*, const float*, const float*, float*);