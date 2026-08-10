// SPDX-License-Identifier: LGPL-3.0-or-later
// SYCL migration of pair_table_kernel from dpa1_graph_descriptor.cu
// Compute per-type-pair L1 pre-activation table: fold type embedding rows of W1 + b1.

#include <sycl/sycl.hpp>

void pair_table_sycl(sycl::queue& q,
                     int n_pairs,
                     int ntypes,
                     int tebd_dim,
                     int n1,
                     int one_side,
                     const float* tebd,
                     const float* w1,
                     const float* b1,
                     float* pair_table) {
  const int total = n_pairs * n1;
  constexpr int WG = 256;
  const int global = ((total + WG - 1) / WG) * WG;
  q.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> it) {
       const int idx = it.get_global_id(0);
       if (idx >= total) return;
       const int p = idx / n1, o = idx % n1;
       const int nt = one_side ? p : p % ntypes;
       const int ct = one_side ? 0 : p / ntypes;
       float acc = b1 ? b1[o] : 0.f;
       for (int t = 0; t < tebd_dim; ++t) {
         acc = sycl::fma(tebd[nt * tebd_dim + t], w1[(1 + t) * n1 + o], acc);
       }
       if (!one_side) {
         for (int t = 0; t < tebd_dim; ++t) {
           acc = sycl::fma(tebd[ct * tebd_dim + t],
                           w1[(1 + tebd_dim + t) * n1 + o], acc);
         }
       }
       pair_table[static_cast<long>(p) * n1 + o] = acc;
     }).wait();
}