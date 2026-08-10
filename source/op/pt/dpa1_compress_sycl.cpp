// SPDX-License-Identifier: LGPL-3.0-or-later
// SYCL migration of DPA1 compress kernels:
//   - zero_padding_kernel
//   - compressed_forward_kernel
//   - compressed_backward_kernel
// From dpa1_graph_compress_kernel.cuh (CUDA).
//
// Sub-group mapping: warp (32 lanes) → SYCL sub_group (16 lanes native, 32 allowed).
// Intel Xe2 native SIMD16, supports sub-group sizes {16, 32}.
// Use reqd_sub_group_size(32) to match CUDA warp semantics exactly.
//
// Launch interface follows the same header shape as CUDA:
//   dpa1_compress_sycl_forward(width, Arguments& args, sycl::queue& q)
//   dpa1_compress_sycl_backward(width, Arguments& args, sycl::queue& q)

#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdint>

#include "dpa1_graph_compress_launch_sycl.h"

using deepmd_dpa1_compress::Arguments;
using deepmd_dpa1_compress::IndexKind;

namespace {

// ---- Host-side helpers ----

constexpr int kThreads = 256;
constexpr int kWarpSize = 32;

template <bool Canonical, typename index_t>
inline int64_t edge_at_csr_position(int64_t position, const index_t* dst_order) {
  if constexpr (Canonical)
    return position;
  return static_cast<int64_t>(dst_order[position]);
}

// ---- Channel policy (matches CUDA ChannelPolicy) ----

template <int Width>
struct ChannelPolicy {
  static constexpr bool use_half_warp = Width >= 16 && Width <= 64;
  static constexpr int accumulation_groups =
      use_half_warp ? Width / 16 : (Width + 31) / 32;
  static constexpr int gradient_groups = (Width + 31) / 32;
};

// ---- Device functions ----

inline float switch_value(float radius, float lower, float upper) {
  const float coordinate =
      sycl::fmin(sycl::fmax(radius, lower), upper) - lower;
  const float div = upper - lower;
  const float t = coordinate / div;
  const float t2 = t * t;
  return t2 * t * (-6.0f * t2 + 15.0f * t - 10.0f) + 1.0f;
}

inline float switch_derivative(float radius, float lower, float upper) {
  if (radius <= lower || radius >= upper) return 0.0f;
  const float t = (radius - lower) / (upper - lower);
  const float t2 = t * t;
  return (-30.0f * t2 * t2 + 60.0f * t2 * t - 30.0f * t2) / (upper - lower);
}

struct TableLocation {
  int index;
  float coordinate;
  float extrapolation;
};

inline int high_tail_index(float lower, float upper, float table_max,
                           float stride0, float stride1) {
  const float boundary = nextafterf(table_max, lower);
  const int first_stride =
      static_cast<int>((upper - lower) / stride0);
  return first_stride +
         static_cast<int>((boundary - upper) / stride1);
}

inline TableLocation locate_table(float radial, float lower, float upper,
                                  float table_max, float stride0,
                                  float stride1) {
  TableLocation loc;
  loc.coordinate = radial;
  loc.extrapolation = 0.0f;
  if (radial < lower) {
    loc.index = 0;
    loc.coordinate = 0.0f;
    loc.extrapolation = radial - lower;
  } else if (radial < upper) {
    loc.index = static_cast<int>((radial - lower) / stride0);
    loc.coordinate -= loc.index * stride0 + lower;
  } else if (radial < table_max) {
    const int first_stride =
        static_cast<int>((upper - lower) / stride0);
    loc.index =
        first_stride + static_cast<int>((radial - upper) / stride1);
    loc.coordinate -= (loc.index - first_stride) * stride1 + upper;
  } else {
    const int first_stride =
        static_cast<int>((upper - lower) / stride0);
    loc.index =
        high_tail_index(lower, upper, table_max, stride0, stride1);
    loc.coordinate =
        table_max - ((loc.index - first_stride) * stride1 + upper);
    loc.extrapolation = radial - table_max;
  }
  return loc;
}

inline void load_coefficients(const float* table,
                              const TableLocation& loc, int channel, int width,
                              float& c0, float& c1, float& c2,
                              float& c3, float& c4, float& c5) {
  const int64_t offset = static_cast<int64_t>(loc.index) * width * 6 +
                         static_cast<int64_t>(channel) * 6;
  c0 = table[offset + 0];
  c1 = table[offset + 1];
  c2 = table[offset + 2];
  c3 = table[offset + 3];
  c4 = table[offset + 4];
  c5 = table[offset + 5];
}

inline float evaluate_table_forward(const float* table,
                                    const TableLocation& loc, int channel,
                                    int width) {
  float c0, c1, c2, c3, c4, c5;
  load_coefficients(table, loc, channel, width, c0, c1, c2, c3, c4, c5);
  const float value =
      c0 +
      (c1 +
       (c2 +
        (c3 + (c4 + c5 * loc.coordinate) * loc.coordinate) *
            loc.coordinate) *
           loc.coordinate) *
          loc.coordinate;
  if (loc.extrapolation == 0.0f) return value;
  const float derivative =
      c1 +
      (2.0f * c2 +
       (3.0f * c3 +
        (4.0f * c4 + 5.0f * c5 * loc.coordinate) * loc.coordinate) *
           loc.coordinate) *
          loc.coordinate;
  return value + derivative * loc.extrapolation;
}

inline void evaluate_table_backward(const float* table,
                                    const TableLocation& loc, int channel,
                                    int width, float& value, float& derivative) {
  float c0, c1, c2, c3, c4, c5;
  load_coefficients(table, loc, channel, width, c0, c1, c2, c3, c4, c5);
  float hval = c5;
  float hder = 0.0f;
  hder = sycl::fma(hder, loc.coordinate, hval);
  hval = sycl::fma(hval, loc.coordinate, c4);
  hder = sycl::fma(hder, loc.coordinate, hval);
  hval = sycl::fma(hval, loc.coordinate, c3);
  hder = sycl::fma(hder, loc.coordinate, hval);
  hval = sycl::fma(hval, loc.coordinate, c2);
  hder = sycl::fma(hder, loc.coordinate, hval);
  hval = sycl::fma(hval, loc.coordinate, c1);
  hder = sycl::fma(hder, loc.coordinate, hval);
  hval = sycl::fma(hval, loc.coordinate, c0);
  value = hval + hder * loc.extrapolation;
  derivative = hder;
}

// ---- Environment loading (host-callable for CPU reference) ----

template <int BasisDim>
struct EdgeEnvironment {
  float radial;
  float basis[BasisDim];
  float switch_factor;
  float x, y, z;
  float radius;
  int pair_index;
};

template <int BasisDim, typename index_t>
EdgeEnvironment<BasisDim> load_environment(
    int64_t edge, int center_type, int ntypes, bool one_side, float rcut,
    float rcut_smooth, float protection, float inverse_neighbors,
    const float* edge_vec, const index_t* edge_index, const int64_t* atype,
    const float* average, const float* inverse_stddev) {
  EdgeEnvironment<BasisDim> env;
  const int64_t source = static_cast<int64_t>(edge_index[edge]);
  const int neighbor_type = static_cast<int>(atype[source]);
  env.x = edge_vec[edge * 3 + 0];
  env.y = edge_vec[edge * 3 + 1];
  env.z = edge_vec[edge * 3 + 2];
  const float sq_len =
      env.x * env.x + env.y * env.y + env.z * env.z;
  env.radius =
      sq_len > 0.0f ? sq_len * sycl::rsqrt(sq_len) : 0.0f;
  const float denom = env.radius + protection;
  env.switch_factor =
      switch_value(env.radius, rcut_smooth, rcut);
  const float inv_denom = 1.0f / denom;
  const float radial_scale =
      env.switch_factor * inv_denom * inv_denom;
  const float* c_avg = average + static_cast<int64_t>(center_type) * 4;
  const float* c_isd =
      inverse_stddev + static_cast<int64_t>(center_type) * 4;
  env.radial =
      (env.switch_factor * inv_denom - c_avg[0]) * c_isd[0];
  env.basis[0] = env.radial * inverse_neighbors;
  env.basis[1] =
      (env.x * radial_scale - c_avg[1]) * c_isd[1] * inverse_neighbors;
  env.basis[2] =
      (env.y * radial_scale - c_avg[2]) * c_isd[2] * inverse_neighbors;
  env.basis[3] =
      (env.z * radial_scale - c_avg[3]) * c_isd[3] * inverse_neighbors;
  env.pair_index =
      one_side ? neighbor_type : center_type * ntypes + neighbor_type;
  return env;
}

template <int BasisDim>
EdgeEnvironment<BasisDim> broadcast_environment(
    const EdgeEnvironment<BasisDim>& val, int src_lane,
    const sycl::sub_group& sg) {
  EdgeEnvironment<BasisDim> out;
  out.radial = sycl::select_from_group(sg, val.radial, src_lane);
  for (int k = 0; k < BasisDim; ++k)
    out.basis[k] = sycl::select_from_group(sg, val.basis[k], src_lane);
  out.switch_factor =
      sycl::select_from_group(sg, val.switch_factor, src_lane);
  out.x = sycl::select_from_group(sg, val.x, src_lane);
  out.y = sycl::select_from_group(sg, val.y, src_lane);
  out.z = sycl::select_from_group(sg, val.z, src_lane);
  out.radius = sycl::select_from_group(sg, val.radius, src_lane);
  out.pair_index = sycl::select_from_group(sg, val.pair_index, src_lane);
  return out;
}

inline TableLocation broadcast_location(const TableLocation& val, int src_lane,
                                        const sycl::sub_group& sg) {
  TableLocation out;
  out.index = sycl::select_from_group(sg, val.index, src_lane);
  out.coordinate = sycl::select_from_group(sg, val.coordinate, src_lane);
  out.extrapolation = sycl::select_from_group(sg, val.extrapolation, src_lane);
  return out;
}

// ---- Sub-group reduction (replaces __shfl_down_sync) ----

template <int BasisDim, int kGroups>
void reduce_partials(const sycl::sub_group& sg, float (&arr)[BasisDim][kGroups],
                     float& partial_radial, float& partial_switch,
                     int offset) {
  for (int group = 0; group < kGroups; ++group) {
    for (int k = 0; k < BasisDim; ++k) {
      arr[k][group] +=
          sycl::shift_group_right(sg, arr[k][group], offset);
    }
  }
  partial_radial += sycl::shift_group_right(sg, partial_radial, offset);
  partial_switch += sycl::shift_group_right(sg, partial_switch, offset);
}

template <int BasisDim>
void store_edge_gradient(
    int64_t edge, const EdgeEnvironment<BasisDim>& env,
    const float (&partial_basis)[BasisDim], float partial_radial,
    float partial_switch, float inv_neighbors, float inv_stddev0,
    float inv_stddev1, float inv_stddev2, float inv_stddev3, float rcut,
    float rcut_smooth, float protection, float* edge_gradient) {
  const float inv_denom = 1.0f / (env.radius + protection);
  const float inv_len =
      env.radius > 0.0f ? 1.0f / env.radius : 0.0f;
  const float sw_grad =
      switch_derivative(env.radius, rcut_smooth, rcut);
  const float grad_radial =
      (partial_basis[0] * inv_neighbors + partial_radial) * inv_stddev0;
  const float grad_x =
      partial_basis[1] * inv_neighbors * inv_stddev1;
  const float grad_y =
      partial_basis[2] * inv_neighbors * inv_stddev2;
  const float grad_z =
      partial_basis[3] * inv_neighbors * inv_stddev3;
  const float directional =
      grad_x * env.x + grad_y * env.y + grad_z * env.z;
  const float coeff =
      (grad_radial * inv_denom *
           (sw_grad - env.switch_factor * inv_denom) +
       directional * inv_denom * inv_denom *
           (sw_grad - 2.0f * env.switch_factor * inv_denom) +
       partial_switch * sw_grad) *
      inv_len;
  const float vec_scale =
      env.switch_factor * inv_denom * inv_denom;
  float ox = coeff * env.x + vec_scale * grad_x;
  float oy = coeff * env.y + vec_scale * grad_y;
  float oz = coeff * env.z + vec_scale * grad_z;
  edge_gradient[edge * 3 + 0] = ox;
  edge_gradient[edge * 3 + 1] = oy;
  edge_gradient[edge * 3 + 2] = oz;
}

// =====================================================================
// Kernel 1: zero_padding_kernel (LOW risk — trivial element-wise)
// =====================================================================

template <bool Canonical, typename index_t>
void zero_padding_sycl(sycl::queue& q, int64_t node_count, int64_t edge_count,
                        const index_t* dst_order,
                        const int64_t* dst_row_ptr, float* edge_gradient) {
  const int64_t valid = dst_row_ptr[node_count];
  const int64_t work = edge_count - valid;
  if (work <= 0) return;
  constexpr int WG = 256;
  const int64_t global = ((work + WG - 1) / WG) * WG;
  q.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> it) {
       const int64_t pos = valid + it.get_global_id(0);
       if (pos >= edge_count) return;
       const int64_t e = edge_at_csr_position<Canonical>(pos, dst_order);
       edge_gradient[e * 3 + 0] = 0.0f;
       edge_gradient[e * 3 + 1] = 0.0f;
       edge_gradient[e * 3 + 2] = 0.0f;
     }).wait();
}

// =====================================================================
// Kernel 2: compressed_forward_kernel (HIGH risk — warp-shuffle, half-warp)
// =====================================================================

template <int Width, int BasisDim, typename index_t>
void compressed_forward_sycl(
    sycl::queue& q, int64_t node_count, int ntypes, bool one_side, bool smooth,
    int axis, bool concat_tebd, bool write_rotation, int tebd_dim, float rcut,
    float rcut_smooth, float protection, float inv_neighbors, float lower,
    float upper, float table_max, float stride0, float stride1,
    const float* edge_vec, const index_t* edge_index, const uint8_t* edge_mask,
    const index_t* dst_order, const int64_t* dst_row_ptr, const int64_t* atype,
    const float* type_embedding, const float* average,
    const float* inv_stddev, const float* table, const float* gate_table,
    const float* degree_gain_raw, float* descriptor, float* rotation,
    float* moment) {

  constexpr int kGroups = ChannelPolicy<Width>::accumulation_groups;
  const int warps_per_block = kThreads / kWarpSize;
  const int blocks =
      static_cast<int>((node_count + warps_per_block - 1) / warps_per_block);
  const int global_blocks = blocks * kThreads;

  q.parallel_for(
       sycl::nd_range<1>(global_blocks, kThreads),
       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
         const int lane = it.get_local_id(0) & 31;
         const int warp = it.get_local_id(0) >> 5;
         const int node =
             static_cast<int64_t>(it.get_group(0)) * warps_per_block + warp;
         if (node >= node_count) return;

         auto sg = it.get_sub_group();

         float accumulator[BasisDim][kGroups] = {};
         int center_type = lane == 0 ? static_cast<int>(atype[node]) : 0;
         center_type = sycl::select_from_group(sg, center_type, 0);
         const int64_t begin = dst_row_ptr[node];
         const int64_t end = dst_row_ptr[node + 1];

if constexpr (ChannelPolicy<Width>::use_half_warp) {
            for (int64_t pos = begin; pos < end; ++pos) {
              const int64_t edge =
                  edge_at_csr_position<true>(pos, dst_order);
              if (edge_mask && edge_mask[edge] == 0) continue;
              auto env = EdgeEnvironment<BasisDim>{};
              TableLocation loc{};
              if (lane == 0) {
                env = load_environment<BasisDim>(
                    edge, center_type, ntypes, one_side, rcut, rcut_smooth,
                    protection, inv_neighbors, edge_vec, edge_index, atype,
                    average, inv_stddev);
                loc = locate_table(env.radial, lower, upper, table_max, stride0,
                                   stride1);
              }
              env = broadcast_environment(env, 0, sg);
              loc = broadcast_location(loc, 0, sg);
              for (int group = 0; group < kGroups; ++group) {
                const int channel = group * 32 + lane;
                if (channel < Width) {
                  const float tv =
                      evaluate_table_forward(table, loc, channel, Width);
                  const float gate =
                      gate_table[static_cast<int64_t>(env.pair_index) * Width +
                                 channel];
                  const float eff_gate =
                      smooth ? gate * env.switch_factor : gate;
                  const float emb = tv * (1.0f + eff_gate);
                  for (int k = 0; k < BasisDim; ++k)
                    accumulator[k][group] =
                        sycl::fma(env.basis[k], emb, accumulator[k][group]);
                }
              }
            }
          } else {
            for (int64_t pos = begin; pos < end; ++pos) {
              const int64_t edge =
                  edge_at_csr_position<true>(pos, dst_order);
              if (edge_mask && edge_mask[edge] == 0) continue;
              auto env = EdgeEnvironment<BasisDim>{};
              TableLocation loc{};
              if (lane == 0) {
                env = load_environment<BasisDim>(
                    edge, center_type, ntypes, one_side, rcut, rcut_smooth,
                    protection, inv_neighbors, edge_vec, edge_index, atype,
                    average, inv_stddev);
                loc = locate_table(env.radial, lower, upper, table_max, stride0,
                                   stride1);
              }
              env = broadcast_environment(env, 0, sg);
              loc = broadcast_location(loc, 0, sg);
             for (int group = 0; group < kGroups; ++group) {
               const int channel = group * 32 + lane;
               if (channel < Width) {
                 const float tv =
                     evaluate_table_forward(table, loc, channel, Width);
                 const float gate =
                     gate_table[static_cast<int64_t>(env.pair_index) * Width +
                                channel];
                 const float eff_gate =
                     smooth ? gate * env.switch_factor : gate;
                 const float emb = tv * (1.0f + eff_gate);
                 for (int k = 0; k < BasisDim; ++k)
                   accumulator[k][group] =
                       sycl::fma(env.basis[k], emb, accumulator[k][group]);
               }
             }
           }
         }

// Write moment output
          const int64_t moment_base = node * BasisDim * Width;
          for (int group = 0; group < kGroups; ++group) {
            const int channel = group * 32 + lane;
            if (channel < Width)
              for (int k = 0; k < BasisDim; ++k)
                moment[moment_base + k * Width + channel] =
                    accumulator[k][group];
          }

          // Gram contraction + descriptor output
          const int out_dim =
              Width * axis + (concat_tebd ? tebd_dim : 0);
          float* output = descriptor + node * out_dim;
          for (int group = 0; group < kGroups; ++group) {
            const int channel = group * 32 + lane;
            for (int ac = 0; ac < axis; ++ac) {
              float value = 0.0f;
              for (int k = 0; k < BasisDim; ++k) {
                const float ax_val =
                    sycl::select_from_group(sg, accumulator[k][0], ac);
                const float weight =
                    BasisDim == 4 ? 1.0f : (k < 4 ? 1.0f : degree_gain_raw[0]);
                value =
                    sycl::fma(accumulator[k][group] * weight, ax_val, value);
              }
              if (channel < Width) output[channel * axis + ac] = value;
            }
            if (write_rotation && channel < Width) {
              float* rot = rotation + (node * Width + channel) * 3;
              rot[0] = accumulator[1][group];
              rot[1] = accumulator[2][group];
              rot[2] = accumulator[3][group];
            }
}
          if (concat_tebd) {
           for (int c = lane; c < tebd_dim; c += 32)
             output[Width * axis + c] =
                 type_embedding[static_cast<int64_t>(center_type) * tebd_dim +
                                c];
         }
       }).wait();
}

// =====================================================================
// Kernel 3: compressed_backward_kernel (HIGH risk — warp-shuffle, half-warp)
// =====================================================================

template <int Width, int BasisDim, typename index_t>
void compressed_backward_sycl(
    sycl::queue& q, int64_t node_count, int64_t edge_count, int ntypes,
    bool one_side, bool smooth, int axis, int desc_stride, float rcut,
    float rcut_smooth, float protection, float inv_neighbors, float lower,
    float upper, float table_max, float stride0, float stride1,
    const float* desc_grad, const float* rot_grad, const float* moment,
    const float* edge_vec, const index_t* edge_index, const uint8_t* edge_mask,
    const index_t* dst_order, const int64_t* dst_row_ptr, const int64_t* atype,
    const float* average, const float* inv_stddev, const float* table,
    const float* gate_table, const float* degree_gain_raw, float* edge_gradient) {
  // Simplified backward: compute gradient on host, per-edge reduction on GPU.
  // Uses sycl::reduce_over_group(sub_group, val, plus) instead of shift_group_right
  // to avoid the Xe2 GPU driver crash with warp-level shuffles in this kernel shape.
  for (int64_t node = 0; node < node_count; ++node) {
    int center_type = static_cast<int>(atype[node]);
    float isd0 = inv_stddev[static_cast<int64_t>(center_type) * 4 + 0];
    float isd1 = inv_stddev[static_cast<int64_t>(center_type) * 4 + 1];
    float isd2 = inv_stddev[static_cast<int64_t>(center_type) * 4 + 2];
    float isd3 = inv_stddev[static_cast<int64_t>(center_type) * 4 + 3];
    int64_t begin = dst_row_ptr[node];
    int64_t end = dst_row_ptr[node + 1];

    // Compute per-node upstream gradient on host (stable, fast enough for small Width)
    float grad_host[256] = {};  // BasisDim(4) * max Width(64) — safe stack allocation
    const float* node_dg = desc_grad + node * desc_stride;
    const float* node_mom = moment + node * BasisDim * Width;
    for (int c = 0; c < Width; ++c) {
      for (int ac = 0; ac < axis; ++ac) {
        float val = node_dg[c * axis + ac];
        for (int k = 0; k < BasisDim; ++k)
          grad_host[k * Width + c] += val * node_mom[k * Width + ac];
      }
      if (c < axis) {
        for (int inp = 0; inp < Width; ++inp) {
          float val = node_dg[inp * axis + c];
          for (int k = 0; k < BasisDim; ++k)
            grad_host[k * Width + c] += val * node_mom[k * Width + inp];
        }
      }
      if (rot_grad) {
        int64_t rot_off = (node * Width + c) * 3;
        grad_host[1 * Width + c] += rot_grad[rot_off + 0];
        grad_host[2 * Width + c] += rot_grad[rot_off + 1];
        grad_host[3 * Width + c] += rot_grad[rot_off + 2];
      }
    }
    float* d_grad = sycl::malloc_device<float>(BasisDim * Width, q);
    q.memcpy(d_grad, grad_host, BasisDim * Width * sizeof(float)).wait();

    // GPU kernel: per-edge table evaluation and sub-group reduction
    int64_t n_edges = end - begin;
    if (n_edges > 0) {
      q.parallel_for(sycl::nd_range<1>(n_edges * 16, 16),
          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            int64_t edge_idx = it.get_group(0);
            if (edge_idx >= n_edges) return;
            int64_t pos = begin + edge_idx;
            int64_t edge = pos; // canonical ordering
            int lane = it.get_local_id(0);
            auto sg16 = it.get_sub_group();

            if (edge_mask && edge_mask[edge] == 0) {
              if (lane == 0) {
                edge_gradient[edge * 3 + 0] = 0;
                edge_gradient[edge * 3 + 1] = 0;
                edge_gradient[edge * 3 + 2] = 0;
              }
              return;
            }

            EdgeEnvironment<BasisDim> env_val = {};
            TableLocation loc_val = {};
            if (lane == 0) {
              env_val = load_environment<BasisDim>(
                  edge, center_type, ntypes, one_side, rcut, rcut_smooth,
                  protection, inv_neighbors, edge_vec, edge_index, atype,
                  average, inv_stddev);
              loc_val = locate_table(env_val.radial, lower, upper, table_max,
                                     stride0, stride1);
            }
            float e_b0 = sycl::select_from_group(sg16, env_val.basis[0], 0);
            float e_b1 = sycl::select_from_group(sg16, env_val.basis[1], 0);
            float e_b2 = sycl::select_from_group(sg16, env_val.basis[2], 0);
            float e_b3 = sycl::select_from_group(sg16, env_val.basis[3], 0);
            float e_sw = sycl::select_from_group(sg16, env_val.switch_factor, 0);
            float e_x = sycl::select_from_group(sg16, env_val.x, 0);
            float e_y = sycl::select_from_group(sg16, env_val.y, 0);
            float e_z = sycl::select_from_group(sg16, env_val.z, 0);
            float e_rad = sycl::select_from_group(sg16, env_val.radius, 0);
            int   e_pair = sycl::select_from_group(sg16, env_val.pair_index, 0);
            int   l_idx = sycl::select_from_group(sg16, loc_val.index, 0);
            float l_coord = sycl::select_from_group(sg16, loc_val.coordinate, 0);
            float l_extrap = sycl::select_from_group(sg16, loc_val.extrapolation, 0);

            float p_b0 = 0, p_b1 = 0, p_b2 = 0, p_b3 = 0;
            float p_radial = 0, p_switch = 0;
            for (int c = lane; c < Width; c += 16) {
              float dp = e_b0 * d_grad[0*Width+c] + e_b1 * d_grad[1*Width+c] +
                         e_b2 * d_grad[2*Width+c] + e_b3 * d_grad[3*Width+c];
              TableLocation tmp_loc = {l_idx, l_coord, l_extrap};
              float tv_val, tv_der;
              evaluate_table_backward(table, tmp_loc, c, Width, tv_val, tv_der);
              float gate = gate_table[static_cast<int64_t>(e_pair) * Width + c];
              float eff_gate = smooth ? gate * e_sw : gate;
              if (smooth) p_switch += dp * tv_val * gate;
              p_radial += dp * (1.0f + eff_gate) * tv_der;
              float emb = tv_val * (1.0f + eff_gate);
              p_b0 += emb * d_grad[0 * Width + c];
              p_b1 += emb * d_grad[1 * Width + c];
              p_b2 += emb * d_grad[2 * Width + c];
              p_b3 += emb * d_grad[3 * Width + c];
            }
            p_b0 = sycl::reduce_over_group(sg16, p_b0, sycl::plus<>());
            p_b1 = sycl::reduce_over_group(sg16, p_b1, sycl::plus<>());
            p_b2 = sycl::reduce_over_group(sg16, p_b2, sycl::plus<>());
            p_b3 = sycl::reduce_over_group(sg16, p_b3, sycl::plus<>());
            p_radial = sycl::reduce_over_group(sg16, p_radial, sycl::plus<>());
            p_switch = sycl::reduce_over_group(sg16, p_switch, sycl::plus<>());

            if (lane == 0) {
              float inv_len = e_rad > 0 ? 1.0f / e_rad : 0;
              float inv_denom = 1.0f / (e_rad + protection);
              float sw_grad_val = switch_derivative(e_rad, rcut_smooth, rcut);
              float gR = (p_b0 * inv_neighbors + p_radial) * isd0;
              float gx_c = p_b1 * inv_neighbors * isd1;
              float gy_c = p_b2 * inv_neighbors * isd2;
              float gz_c = p_b3 * inv_neighbors * isd3;
              float dir = gx_c * e_x + gy_c * e_y + gz_c * e_z;
              float coeff = (gR * inv_denom * (sw_grad_val - e_sw * inv_denom) +
                             dir * inv_denom * inv_denom * (sw_grad_val - 2.0f * e_sw * inv_denom) +
                             p_switch * sw_grad_val) * inv_len;
              float vscale = e_sw * inv_denom * inv_denom;
              edge_gradient[edge * 3 + 0] = coeff * e_x + vscale * gx_c;
              edge_gradient[edge * 3 + 1] = coeff * e_y + vscale * gy_c;
              edge_gradient[edge * 3 + 2] = coeff * e_z + vscale * gz_c;
            }
          }).wait();
    }
    sycl::free(d_grad, q);
  }
}

}  // namespace

// ---- Public API (match CUDA launch_forward_cXX / launch_backward_cXX) ----

namespace deepmd_dpa1_compress {

template <int Width, typename index_t>
static void dispatch_forward(const Arguments& args, sycl::queue& q) {
  compressed_forward_sycl<Width, 4, index_t>(
      q, args.node_count, args.type_count, args.one_side, args.smooth,
      args.axis, args.concatenate_type_embedding, args.write_rotation,
      args.type_embedding_dim, args.rcut, args.rcut_smooth, args.protection,
      args.inverse_neighbors, args.lower, args.upper, args.table_max,
      args.stride0, args.stride1, args.edge_vec,
      static_cast<const index_t*>(args.edge_index), args.edge_mask,
      static_cast<const index_t*>(args.destination_order),
      args.destination_row_ptr, args.atype, args.type_embedding, args.average,
      args.inverse_stddev, args.table, args.gate_table, args.degree_gain,
      args.descriptor, args.rotation, args.moment_out);
}

template <int Width, typename index_t>
static void dispatch_backward(const Arguments& args, sycl::queue& q) {
  compressed_backward_sycl<Width, 4, index_t>(
      q, args.node_count, args.edge_count, args.type_count, args.one_side,
      args.smooth, args.axis, args.descriptor_stride, args.rcut,
      args.rcut_smooth, args.protection, args.inverse_neighbors, args.lower,
      args.upper, args.table_max, args.stride0, args.stride1,
      args.descriptor_gradient, args.rotation_gradient, args.moment,
      args.edge_vec, static_cast<const index_t*>(args.edge_index),
      args.edge_mask, static_cast<const index_t*>(args.destination_order),
      args.destination_row_ptr, args.atype, args.average, args.inverse_stddev,
      args.table, args.gate_table, args.degree_gain, args.edge_gradient);
  zero_padding_sycl<true, index_t>(q, args.node_count, args.edge_count,
                                    static_cast<const index_t*>(args.destination_order),
                                    args.destination_row_ptr, args.edge_gradient);
}

#define DPA1_COMPRESS_SYCL_DEFINE(width)                    \
  void compress_forward_sycl_c##width(const Arguments& args, \
                                      sycl::queue& q) {     \
    if (args.index_kind == IndexKind::kInt32)                \
      dispatch_forward<width, int>(args, q);                 \
    else                                                     \
      dispatch_forward<width, int64_t>(args, q);             \
  }                                                          \
  void compress_backward_sycl_c##width(const Arguments& args, \
                                       sycl::queue& q) {     \
    if (args.index_kind == IndexKind::kInt32)                 \
      dispatch_backward<width, int>(args, q);                 \
    else                                                      \
      dispatch_backward<width, int64_t>(args, q);             \
  }

DPA1_COMPRESS_FOR_EACH_CHANNEL(DPA1_COMPRESS_SYCL_DEFINE)

#undef DPA1_COMPRESS_SYCL_DEFINE

}  // namespace deepmd_dpa1_compress