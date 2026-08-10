// SPDX-License-Identifier: LGPL-3.0-or-later
// SYCL migration of edge force/virial kernels from edge_force_virial.cu
// Four kernels: build_source_order, edge_force_virial, reduce_node_virial, finalize_virial.

#include <sycl/sycl.hpp>
#include <cmath>

// build_source_order: atomic scatter to construct source_order permutation.
void eforce_build_order_sycl(sycl::queue& q,
                             long valid_edge_count,
                             long edge_count,
                             const long* source,
                             long* cursor,
                             long* source_order) {
  constexpr int WG = 256;
  const long global = ((edge_count + WG - 1) / WG) * WG;
  q.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> it) {
       for (long edge = it.get_global_id(0);
            edge < edge_count;
            edge += it.get_global_range(0)) {
         if (edge < valid_edge_count) {
           auto ref = sycl::atomic_ref<unsigned long long,
               sycl::memory_order::relaxed,
               sycl::memory_scope::device,
               sycl::access::address_space::global_space>(
               *reinterpret_cast<unsigned long long*>(cursor + source[edge]));
           const long pos = static_cast<long>(ref.fetch_add(1ULL));
           source_order[pos] = edge;
         } else {
           source_order[edge] = edge;
         }
       }
     }).wait();
}

// edge_force_virial: warp-per-node reduction over destination and source CSR.
// Uses sub-group collectives (reduce_over_group, shift_group_left) for warp reductions.
void eforce_edge_sycl(sycl::queue& q,
                      long node_count,
                      const float* edge_gradient,
                      const float* edge_vec,
                      const char* edge_mask,
                      const int* destination_order,
                      const long* destination_row_ptr,
                      const long* source_order,
                      const long* source_row_ptr,
                      float* force,
                      float* node_virial) {
  constexpr int kThreads = 256;
  constexpr int kWarpsPerBlock = kThreads / 32;
  const long node_blocks = (node_count + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const sycl::range<1> global(node_blocks * kThreads);
  const sycl::range<1> local(kThreads);

  q.parallel_for(sycl::nd_range<1>(global, local), [=](sycl::nd_item<1> it) {
       const int lane = it.get_local_id(0) & 31;
       const int warp = it.get_local_id(0) >> 5;
       const long node = it.get_group(0) * kWarpsPerBlock + warp;

       float destination_x = 0, destination_y = 0, destination_z = 0;
       float source_x = 0, source_y = 0, source_z = 0;
       float virial[9] = {};

       if (node < node_count) {
         // destination pass
         const long db = destination_row_ptr[node];
         const long de = destination_row_ptr[node + 1];
         for (long pos = db + lane; pos < de; pos += 32) {
           const long edge = destination_order
               ? static_cast<long>(destination_order[pos])
               : pos;
           if (edge_mask && !edge_mask[edge]) continue;
           destination_x += edge_gradient[edge * 3 + 0];
           destination_y += edge_gradient[edge * 3 + 1];
           destination_z += edge_gradient[edge * 3 + 2];
         }

         // source pass with virial
         const long sb = source_row_ptr[node];
         const long se = source_row_ptr[node + 1];
         for (long pos = sb + lane; pos < se; pos += 32) {
           const long edge = static_cast<long>(source_order[pos]);
           if (edge_mask && !edge_mask[edge]) continue;
           const float gx = edge_gradient[edge * 3 + 0];
           const float gy = edge_gradient[edge * 3 + 1];
           const float gz = edge_gradient[edge * 3 + 2];
           const float x = edge_vec[edge * 3 + 0];
           const float y = edge_vec[edge * 3 + 1];
           const float z = edge_vec[edge * 3 + 2];
           source_x += gx; source_y += gy; source_z += gz;
           virial[0] = sycl::fma(-gx, x, virial[0]);
           virial[1] = sycl::fma(-gx, y, virial[1]);
           virial[2] = sycl::fma(-gx, z, virial[2]);
           virial[3] = sycl::fma(-gy, x, virial[3]);
           virial[4] = sycl::fma(-gy, y, virial[4]);
           virial[5] = sycl::fma(-gy, z, virial[5]);
           virial[6] = sycl::fma(-gz, x, virial[6]);
           virial[7] = sycl::fma(-gz, y, virial[7]);
           virial[8] = sycl::fma(-gz, z, virial[8]);
         }
       }

       // sub-group reduction (warp shuffle equivalent)
       auto sg = it.get_sub_group();
       for (int offset = 16; offset > 0; offset >>= 1) {
         destination_x += sycl::shift_group_left(sg, destination_x, offset);
         destination_y += sycl::shift_group_left(sg, destination_y, offset);
         destination_z += sycl::shift_group_left(sg, destination_z, offset);
         source_x += sycl::shift_group_left(sg, source_x, offset);
         source_y += sycl::shift_group_left(sg, source_y, offset);
         source_z += sycl::shift_group_left(sg, source_z, offset);
         for (int comp = 0; comp < 9; ++comp)
           virial[comp] += sycl::shift_group_left(sg, virial[comp], offset);
       }

       if (lane == 0 && node < node_count) {
         force[node * 3 + 0] = destination_x - source_x;
         force[node * 3 + 1] = destination_y - source_y;
         force[node * 3 + 2] = destination_z - source_z;
         float* out = node_virial + node * 9;
         for (int comp = 0; comp < 9; ++comp) out[comp] = virial[comp];
       }
     }).wait();
}

// reduce_node_virial: shared memory reduction of per-node virial to per-frame partials.
void eforce_reduce_node_sycl(sycl::queue& q,
                             long frame_count,
                             int partial_count,
                             const long* frame_row_ptr,
                             const float* node_virial,
                             double* partial) {
  constexpr int kThreads = 256;
  const long task_count = frame_count * 9 * partial_count;
  const long blocks = std::min(task_count, 65535L);
  const sycl::range<1> global(blocks * kThreads);
  const sycl::range<1> local(kThreads);

  q.submit([&](sycl::handler& h) {
       sycl::local_accessor<double, 1> values(sycl::range<1>(kThreads), h);
       h.parallel_for(sycl::nd_range<1>(global, local), [=](sycl::nd_item<1> it) {
            const long task = it.get_group(0);
            if (task >= task_count) return;
            const int pi = static_cast<int>(task % partial_count);
            const long output = task / partial_count;
            const long frame = output / 9;
            const int comp = static_cast<int>(output % 9);
            const long begin = frame_row_ptr[frame];
            const long end = frame_row_ptr[frame + 1];
            const int lid = it.get_local_id(0);
            double sum = 0.0;
            for (long node = begin + pi * kThreads + lid;
                 node < end; node += partial_count * kThreads) {
              sum += static_cast<double>(node_virial[node * 9 + comp]);
            }
            values[lid] = sum;
            sycl::group_barrier(it.get_group());
            for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
              if (lid < stride) values[lid] += values[lid + stride];
              sycl::group_barrier(it.get_group());
            }
            if (lid == 0) partial[output * partial_count + pi] = values[0];
          });
     }).wait();
}

// finalize_virial: sum per-frame partials, cast to scalar_t.
void eforce_finalize_sycl(sycl::queue& q,
                          long output_count,
                          int partial_count,
                          const double* partial,
                          float* virial) {
  constexpr int kThreads = 256;
  const long blocks = std::min(output_count, 65535L);
  const sycl::range<1> global(blocks * kThreads);
  const sycl::range<1> local(kThreads);

  q.submit([&](sycl::handler& h) {
       sycl::local_accessor<double, 1> values(sycl::range<1>(kThreads), h);
       h.parallel_for(sycl::nd_range<1>(global, local), [=](sycl::nd_item<1> it) {
            const long output = it.get_group(0);
            if (output >= output_count) return;
            const int lid = it.get_local_id(0);
            double sum = 0.0;
            for (int idx = lid; idx < partial_count; idx += kThreads)
              sum += partial[output * partial_count + idx];
            values[lid] = sum;
            sycl::group_barrier(it.get_group());
            for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
              if (lid < stride) values[lid] += values[lid + stride];
              sycl::group_barrier(it.get_group());
            }
            if (lid == 0) virial[output] = static_cast<float>(values[0]);
          });
     }).wait();
}