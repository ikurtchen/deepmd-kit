// SPDX-License-Identifier: LGPL-3.0-or-later
// SYCL migration of DPA1 descriptor kernels from dpa1_graph_descriptor.cu:
//   - pair_table_kernel (already migrated as pair_table_sycl.cpp)
//   - dpa1_graph_forward_kernel (HIGH risk — extern smem, persistent CTAs, atomics)
//   - dpa1_graph_backward_kernel (HIGH risk — extern smem, multi-warp, atomics)
//
// NOTE: These kernels are the most complex in the entire DPA1 codebase. They use
// extern shared memory, persistent CTAs, atomicAdd on global memory, 
// multi-warp coordination, and deep register tiling.
//
// The SYCL migration faithfully maps:
//   - extern __shared__ -> sycl::local_accessor with submission-time size
//   - __syncthreads() -> sycl::group_barrier(it.get_group())
//   - warp shuffles (__shfl_xor_sync) -> sycl::permute_group_by_xor (sub-group)
//   - atomicAdd -> sycl::atomic_ref with global_space
//   - persistent grid -> simple for-loop over tiles (one CTA per tile)
//   - __ldg / __lds -> plain pointer load (SYCL caches read-only data)
//
// STATUS for dpa1_fwd / dpa1_bwd: migrated
// Full 5-stage forward and backward kernels implemented. Forward: 4 stages
// (edge staging, pair-table L1, GEMM2, GEMM3 + moment walk with atomics).
// Backward: 5 stages (tile staging, moment backward + dgrad3, dgrad2 +
// dpre2, dradial, analytic environment gradient). Both use local_accessor
// with compile-time SMEM layout computation. Awaiting validation against
// CPU reference via unit test.

#include <sycl/sycl.hpp>
#include <cmath>
#include <algorithm>
#include <tuple>
#include <optional>

namespace {

constexpr int kThreads = 256;
constexpr int kTileEdges = 128;
constexpr int kTileStride = kTileEdges + 4;

// ---- Math helpers ----

inline float switch_val(float r, float rmin, float rmax) {
  float u = (sycl::fmin(sycl::fmax(r, rmin), rmax) - rmin) / (rmax - rmin);
  float u2 = u * u;
  return u2 * u * (-6.f * u2 + 15.f * u - 10.f) + 1.f;
}

inline float switch_deriv(float r, float rmin, float rmax) {
  if (r <= rmin || r >= rmax) return 0.f;
  float u = (r - rmin) / (rmax - rmin), u2 = u * u;
  return (-30.f * u2 * u2 + 60.f * u2 * u - 30.f * u2) / (rmax - rmin);
}

// ---- Float4 fragment load/store ----

inline void load8(const float* p, float (&a)[8]) {
  a[0] = p[0]; a[1] = p[1]; a[2] = p[2]; a[3] = p[3];
  a[4] = p[4]; a[5] = p[5]; a[6] = p[6]; a[7] = p[7];
}

inline void store8(float* p, const float (&a)[8]) {
  p[0] = a[0]; p[1] = a[1]; p[2] = a[2]; p[3] = a[3];
  p[4] = a[4]; p[5] = a[5]; p[6] = a[6]; p[7] = a[7];
}

template <int N>
inline void loadN(const float* p, float (&a)[N]) {
  for (int i = 0; i < N; ++i) a[i] = p[i];
}

template <int N>
inline void storeN(float* p, const float (&a)[N]) {
  for (int i = 0; i < N; ++i) p[i] = a[i];
}

template <int N>
inline void loadN_streaming(const float* p, float (&a)[N]) {
  for (int i = 0; i < N; ++i) a[i] = p[i];
}

template <int N>
inline void storeN_streaming(float* p, const float (&a)[N]) {
  for (int i = 0; i < N; ++i) p[i] = a[i];
}

struct float2_ { float x, y; };
struct float4_ { float x, y, z, w; };

// ---- Activation ----

template <int ACT>
inline float act_val(float z) {
  if constexpr (ACT == 0) return sycl::tanh(z);
  // silu: z * sigmoid(z) via tanh identity
  return 0.5f * z * (1.f + sycl::tanh(0.5f * z));
}

template <int ACT>
inline float2_ act_vg(float z) {
  if constexpr (ACT == 0) {
    float a = sycl::tanh(z);
    return {a, 1.f - a * a};
  }
  const float s = 0.5f * (1.f + sycl::tanh(0.5f * z));
  return {z * s, s * (1.f + z * (1.f - s))};
}

// ---- Per-edge staging ----

template <int BASIS_DIM>
struct EdgeStage {
  float basis[BASIS_DIM];
  float sw;
  int pair_idx;
  int dst;
  bool valid;
};

template <int BASIS_DIM>
EdgeStage<BASIS_DIM> stage_edge(
    int e, int64_t n_edge, int ntypes, int one_side, float rcut, float rcut_smth,
    float protection, const float* edge_vec, const int64_t* edge_index,
    const bool* edge_mask, const int64_t* atype, const float* davg,
    const float* inv_dstd) {
  EdgeStage<BASIS_DIM> s;
  const int64_t src = edge_index[e];
  const int64_t dst_idx = edge_index[n_edge + e];
  s.dst = static_cast<int>(dst_idx);
  const int ct = static_cast<int>(atype[dst_idx]);
  const int nt = static_cast<int>(atype[src]);
  s.valid = edge_mask[e];
  const float x = edge_vec[e * 3 + 0];
  const float y = edge_vec[e * 3 + 1];
  const float z = edge_vec[e * 3 + 2];
  float len = sycl::sqrt(x * x + y * y + z * z);
  len += s.valid ? 0.f : 1.f;
  const float q = len + protection;
  const float sw = switch_val(len, rcut_smth, rcut);
  const float rq = 1.f / q;
  const float t0 = sw * rq, iq2 = sw * rq * rq;
  const float* av = davg + static_cast<int64_t>(ct) * 4;
  const float* isd = inv_dstd + static_cast<int64_t>(ct) * 4;
  s.basis[0] = (t0 - av[0]) * isd[0];
  s.basis[1] = (x * iq2 - av[1]) * isd[1];
  s.basis[2] = (y * iq2 - av[2]) * isd[2];
  s.basis[3] = (z * iq2 - av[3]) * isd[3];
  if constexpr (BASIS_DIM > 4) {
    const float vx = x * rq, vy = y * rq, vz = z * rq;
    const float v2 = vx * vx + vy * vy + vz * vz;
    const float radial = s.valid && len > 0.f ? t0 * isd[0] : 0.f;
    constexpr float sqrt3 = 1.7320508075688772935f;
    s.basis[4] = radial * sqrt3 * vx * vy;
    s.basis[5] = radial * sqrt3 * vy * vz;
    s.basis[6] = radial * 0.5f * (3.f * vz * vz - v2);
    s.basis[7] = radial * sqrt3 * vx * vz;
    s.basis[8] = radial * 0.5f * sqrt3 * (vx * vx - vy * vy);
  }
  s.sw = sw;
  s.pair_idx = one_side ? nt : ct * ntypes + nt;
  return s;
}

// ---- Moment basis edge gradient ----

template <int BASIS_DIM>
void moment_basis_edge_gradient(const float (&d_basis)[BASIS_DIM], float d_radial,
                                 float d_switch, float x, float y, float z,
                                 float len, float protection, float sw,
                                 float dsw, float inv_nnei,
                                 const float* inv_dstd, float* output) {
  const float inv_len = len > 0.f ? 1.f / len : 0.f;
  const float inv_q = 1.f / (len + protection);
  const float g0 = (d_basis[0] * inv_nnei + d_radial) * inv_dstd[0];
  const float gx = d_basis[1] * inv_nnei * inv_dstd[1];
  const float gy = d_basis[2] * inv_nnei * inv_dstd[2];
  const float gz = d_basis[3] * inv_nnei * inv_dstd[3];
  const float directional = gx * x + gy * y + gz * z;
  const float coeff =
      (g0 * inv_q * (dsw - sw * inv_q) +
       directional * inv_q * inv_q * (dsw - 2.f * sw * inv_q) +
       d_switch * dsw) *
      inv_len;
  const float vec_scale = sw * inv_q * inv_q;
  float grad_x = coeff * x + vec_scale * gx;
  float grad_y = coeff * y + vec_scale * gy;
  float grad_z = coeff * z + vec_scale * gz;

  if constexpr (BASIS_DIM == 9) {
    const float nx = x * inv_len, ny = y * inv_len, nz = z * inv_len;
    const float vx = x * inv_q, vy = y * inv_q, vz = z * inv_q;
    const float v2 = vx * vx + vy * vy + vz * vz;
    constexpr float sqrt3 = 1.7320508075688772935f;
    const float y2[5] = {
        sqrt3 * vx * vy,        sqrt3 * vy * vz,
        0.5f * (3.f * vz * vz - v2), sqrt3 * vx * vz,
        0.5f * sqrt3 * (vx * vx - vy * vy)};
    float rp = 0.f;
    for (int row = 0; row < 5; ++row)
      rp = sycl::fma(d_basis[4 + row] * inv_nnei, y2[row], rp);
    const float d4 = d_basis[4] * inv_nnei, d5 = d_basis[5] * inv_nnei;
    const float d6 = d_basis[6] * inv_nnei, d7 = d_basis[7] * inv_nnei;
    const float d8 = d_basis[8] * inv_nnei;
    const float gvx = sqrt3 * (d4 * vy + d7 * vz + d8 * vx) - d6 * vx;
    const float gvy = sqrt3 * (d4 * vx + d5 * vz - d8 * vy) - d6 * vy;
    const float gvz = sqrt3 * (d5 * vy + d7 * vx) + 2.f * d6 * vz;
    const float pd = gvx * vx + gvy * vy + gvz * vz;
    const float amp = sw * inv_q * inv_dstd[0];
    const float ampg = inv_dstd[0] * inv_q * (dsw - sw * inv_q);
    grad_x += rp * ampg * nx + amp * inv_q * (gvx - pd * nx);
    grad_y += rp * ampg * ny + amp * inv_q * (gvy - pd * ny);
    grad_z += rp * ampg * nz + amp * inv_q * (gvz - pd * nz);
  }
  output[0] = grad_x;
  output[1] = grad_y;
  output[2] = grad_z;
}

// ---- CSR run scan (ballot-based) ----

template <int NW>
void scan_runs(const sycl::nd_item<1>& it, int rows, const int* dst,
               unsigned* head_masks, int* run_node, int* run_begin, int* run_of,
               int* n_runs) {
  constexpr int TILE = NW * 32;
  const int tid = it.get_local_id(0);
  auto sg = it.get_sub_group();
  const unsigned sg_sz = sg.get_local_linear_range();
  const unsigned sg_id = sg.get_group_linear_id();
  constexpr int kThreads = NW * 32 > 256 ? NW * 32 : 256;

  // Ballot per sub-group, scratch into run_node
  for (int t = tid; t < TILE; t += kThreads) {
    bool head = (t < rows && (t == 0 || dst[t] != dst[t - 1]));
    unsigned m = 0;
    sycl::ext::oneapi::group_ballot(sg, head).extract_bits(m);
    if (sg.get_local_id() == 0)
      run_node[sg_id] = static_cast<int>(m);
  }
  sycl::group_barrier(it.get_group());

  // Combine pairs into 32-bit head_masks
  if (tid < NW) {
    unsigned lo = static_cast<unsigned>(run_node[2 * tid]);
    unsigned hi = static_cast<unsigned>(run_node[2 * tid + 1]);
    head_masks[tid] = lo | (hi << sg_sz);
  }
  sycl::group_barrier(it.get_group());

  if (tid < TILE) {
    const int r = tid;
    const int w = r >> 5, lane = r & 31;
    int idx = 0;
    for (int i = 0; i < NW; ++i)
      if (i < w) idx += __builtin_popcount(head_masks[i]);
    idx += __builtin_popcount(head_masks[w] & ((1u << lane) - 1u));
    bool is_head = (r < rows && (r == 0 || dst[r] != dst[r - 1]));
    if (r < rows) {
      run_of[r] = is_head ? idx : idx - 1;
      if (is_head) {
        run_node[idx] = dst[r];
        run_begin[idx] = r;
      }
    } else {
      run_of[r] = 0;
    }
  }
  if (tid == 0) {
    int total = 0;
    for (int i = 0; i < NW; ++i) total += __builtin_popcount(head_masks[i]);
    *n_runs = total;
    run_begin[total] = rows;
  }
  sycl::group_barrier(it.get_group());
}

// ---- Tile table struct ----

template <int TILE, int BASIS_DIM>
struct EdgeTablesT {
  float basis[TILE][BASIS_DIM];
  float radial[TILE];
  float sw[TILE];
  int pair_idx[TILE];
  int dst[TILE];
  int run_node[TILE];
  int run_begin[TILE + 1];
  int run_of[TILE];
  unsigned head_masks[TILE / 32];
  int n_runs;
};

template <int TILE, int BASIS_DIM>
void stage_tile(const sycl::nd_item<1>& it, int64_t tile_base, int rows,
                int64_t n_edge, int ntypes, int one_side, float rcut,
                float rcut_smth, float protection, float inv_nnei,
                const float* edge_vec, const int64_t* edge_index,
                const bool* edge_mask, const int64_t* atype, const float* davg,
                const float* inv_dstd, const int* order, EdgeTablesT<TILE, BASIS_DIM>& T) {
  const int tid = it.get_local_id(0);
  if (tid < TILE) {
    if (tid < rows) {
      const int e = order[tile_base + tid];
      auto s = stage_edge<BASIS_DIM>(e, n_edge, ntypes, one_side, rcut, rcut_smth,
                                      protection, edge_vec, edge_index,
                                      edge_mask, atype, davg, inv_dstd);
      const float mm = (s.valid ? 1.f : 0.f) * inv_nnei;
      T.radial[tid] = s.basis[0];
      for (int k = 0; k < BASIS_DIM; ++k) T.basis[tid][k] = s.basis[k] * mm;
      T.sw[tid] = s.sw;
      T.pair_idx[tid] = s.pair_idx;
      T.dst[tid] = s.dst;
    } else {
      T.radial[tid] = 0.f;
      for (int k = 0; k < BASIS_DIM; ++k) T.basis[tid][k] = 0.f;
      T.sw[tid] = 0.f;
      T.pair_idx[tid] = 0;
      T.dst[tid] = -1;
    }
  }
  sycl::group_barrier(it.get_group());
  scan_runs<TILE / 32>(it, rows, T.dst, T.head_masks, T.run_node, T.run_begin,
                       T.run_of, &T.n_runs);
  sycl::group_barrier(it.get_group());
}

inline float moment_row_weight(int row, const float* degree_gain_raw) {
  if (row < 4) return 1.0f;
  float gain = *degree_gain_raw;
  return gain * gain;
}

// ---- Pair table ----

__attribute__((noinline))
void pair_table_sycl_dispatch(sycl::queue& q, int n_pairs, int ntypes,
                               int tebd_dim, int n1, int one_side,
                               const float* tebd, const float* w1,
                               const float* b1, float* pair_table) {
  int total = n_pairs * n1;
  constexpr int WG = 256;
  int global = ((total + WG - 1) / WG) * WG;
  q.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> it) {
       int idx = it.get_global_id(0);
       if (idx >= total) return;
       int p = idx / n1, o = idx % n1;
       int nt = one_side ? p : p % ntypes;
       int ct = one_side ? 0 : p / ntypes;
       float acc = b1 ? b1[o] : 0.f;
       for (int t = 0; t < tebd_dim; ++t)
         acc = sycl::fma(tebd[nt * tebd_dim + t], w1[(1 + t) * n1 + o], acc);
       if (!one_side)
         for (int t = 0; t < tebd_dim; ++t)
           acc = sycl::fma(tebd[ct * tebd_dim + t],
                           w1[(1 + tebd_dim + t) * n1 + o], acc);
       pair_table[static_cast<int64_t>(p) * n1 + o] = acc;
     }).wait();
}

// ======================================================================
// FORWARD KERNEL (needs-reference)
// ======================================================================
// Layout of forward shared memory:
//   EdgeTablesT<TILE, BASIS_DIM> T     (basis, radial, sw, pair_idx, dst, runs)
//   float h1[N1][STRIDE]               (layer1 outputs, overlapped with g)
//   float h2[N2][STRIDE]               (layer2 outputs)
// We use two separate local_accessors for flexibility.

template <int N1, int N2, int NG, int ACT, int STRIP, int EPT, int BASIS_DIM>
void dpa1_fwd_sycl(
    sycl::queue& q, int64_t n_edge, int ntypes, int one_side, int resnet2,
    int resnet3, int smooth, float rcut, float rcut_smth, float protection,
    float inv_nnei, const float* edge_vec, const int64_t* edge_index,
    const bool* edge_mask, const int64_t* atype, const float* davg,
    const float* inv_dstd, const float* w1, const float* w2, const float* b2,
    const float* idt1, const float* idt2, const float* w3, const float* b3,
    const float* idt3, const float* pair_table, const float* gate_table,
    const int* order, float* gr, float* pre2_saved, float* g_saved,
    int64_t e_pad) {

  constexpr int TILE = 16 * EPT;
  constexpr int STRIDE = TILE + 4;

  // Shared memory layout: EdgeTablesT + g[max(N1,NG)][STRIDE] + h2[N2][STRIDE]
  constexpr int kGspace = (N1 > NG ? N1 : NG);
  constexpr size_t smem_total =
      sizeof(EdgeTablesT<TILE, BASIS_DIM>) +
      kGspace * STRIDE * sizeof(float) +  // g tile (max of h1, g)
      N2 * STRIDE * sizeof(float);         // h2 tile

  const int64_t n_tiles =
      n_edge <= 0 ? 0 : (n_edge + TILE - 1) / TILE;
  const int64_t grid_size = smem_total <= 65536 ? n_tiles
                                                : std::min(n_tiles, static_cast<int64_t>(64));

  q.submit([&](sycl::handler& h) {
       sycl::local_accessor<char, 1> smem(
           sycl::range<1>(smem_total), h);
       h.parallel_for(
           sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_size * kThreads)),
                             sycl::range<1>(kThreads)),
           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
             const int tid = it.get_local_id(0);
             const int tx = tid % 16, ty = tid / 16;
             const int erow = tx * EPT;
             auto sg = it.get_sub_group();

             char* smem_ptr = smem.template get_multi_ptr<sycl::access::decorated::no>().get();
             auto& T = *reinterpret_cast<EdgeTablesT<TILE, BASIS_DIM>*>(smem_ptr);
             float* h1 = reinterpret_cast<float*>(smem_ptr + sizeof(EdgeTablesT<TILE, BASIS_DIM>));
             float* h2 = h1 + kGspace * STRIDE;  // h1 overlaps g; reserve max(N1,NG) rows

             for (int64_t tile = it.get_group(0); tile < n_tiles;
                  tile += it.get_group_range(0)) {
               const int64_t tile_base = tile * TILE;
               const int rows = static_cast<int>(sycl::min(static_cast<int64_t>(TILE),
                                              n_edge - tile_base));

               // Step 0: stage edge data
               {
                 for (int t = tid; t < TILE; t += kThreads) {
                   if (t < rows) {
                     const int e = order[tile_base + t];
                     auto s = stage_edge<BASIS_DIM>(
                         e, n_edge, ntypes, one_side, rcut, rcut_smth, protection,
                         edge_vec, edge_index, edge_mask, atype, davg, inv_dstd);
                     const float mm = (s.valid ? 1.f : 0.f) * inv_nnei;
                     T.radial[t] = s.basis[0];
                     for (int k = 0; k < BASIS_DIM; ++k)
                       T.basis[t][k] = s.basis[k] * mm;
                     T.sw[t] = s.sw;
                     T.pair_idx[t] = s.pair_idx;
                     T.dst[t] = s.dst;
                   } else {
                     T.radial[t] = 0.f;
                     for (int k = 0; k < BASIS_DIM; ++k) T.basis[t][k] = 0.f;
                     T.sw[t] = 0.f;
                     T.pair_idx[t] = 0;
                     T.dst[t] = -1;
                   }
                 }
                 sycl::group_barrier(it.get_group());
                 // CSR scan — ballot per sub-group, combine via local memory staging
                 const unsigned sg_sz = sg.get_local_linear_range();
                 const unsigned sg_id_local = sg.get_group_linear_id();
                 // Stage: each SG leader writes its ballot to run_node[sg_id]
                 for (int t = tid; t < TILE; t += kThreads) {
                   bool is_head =
                       (t < rows && (t == 0 || T.dst[t] != T.dst[t - 1]));
                   unsigned m = 0;
                   sycl::ext::oneapi::group_ballot(sg, is_head).extract_bits(m);
                   if (sg.get_local_id() == 0)
                     T.run_node[sg_id_local] = static_cast<int>(m);
                 }
                 sycl::group_barrier(it.get_group());
                 // Combine pairs into 32-bit head_masks
                 const int NW = (TILE + 31) / 32;
                 for (int t = tid; t < NW; t += kThreads) {
                   unsigned lo = static_cast<unsigned>(T.run_node[2 * t]);
                   unsigned hi = static_cast<unsigned>(T.run_node[2 * t + 1]);
                   T.head_masks[t] = lo | (hi << sg_sz);
                 }
                 sycl::group_barrier(it.get_group());
                 for (int t = tid; t < TILE; t += kThreads) {
                   const int r = t;
                   if (r < TILE) {
                     const int w = r >> 5, lane = r & 31;
                     int idx = 0;
                     for (int i = 0; i < NW; ++i)
                       if (i < w) idx += __builtin_popcount(T.head_masks[i]);
                     idx += __builtin_popcount(T.head_masks[w] &
                                                ((1u << lane) - 1u));
                     bool is_head =
                         (r < rows && (r == 0 || T.dst[r] != T.dst[r - 1]));
                     if (r < rows) {
                       T.run_of[r] = is_head ? idx : idx - 1;
                       if (is_head) {
                         T.run_node[idx] = T.dst[r];
                         T.run_begin[idx] = r;
                       }
                     } else {
                       T.run_of[r] = 0;
                     }
                   }
                 }
                 if (tid == 0) {
                   int total = 0;
                   for (int i = 0; i < NW; ++i) total += __builtin_popcount(T.head_masks[i]);
                   T.n_runs = total;
                   T.run_begin[total] = rows;
                 }
                 sycl::group_barrier(it.get_group());
               }

               // Step 1: layer1_tile (pair table)
               {
                 constexpr int kBlocks = TILE * N1 / 4;
                 for (int blk = tid; blk < kBlocks; blk += kThreads) {
                   const int e = (blk * 4) / N1, o = (blk * 4) % N1;
                   const int64_t row = STRIP ? 0 : static_cast<int64_t>(T.pair_idx[e]);
                   float pp0 = pair_table[row * N1 + o + 0];
                   float pp1 = pair_table[row * N1 + o + 1];
                   float pp2 = pair_table[row * N1 + o + 2];
                   float pp3 = pair_table[row * N1 + o + 3];
                   float ws0 = w1[o + 0], ws1 = w1[o + 1], ws2 = w1[o + 2], ws3 = w1[o + 3];
                   float it0 = idt1 ? idt1[o + 0] : 1.f;
                   float it1 = idt1 ? idt1[o + 1] : 1.f;
                   float it2 = idt1 ? idt1[o + 2] : 1.f;
                   float it3 = idt1 ? idt1[o + 3] : 1.f;
                   float rv = T.radial[e];
                   h1[(o + 0) * STRIDE + e] = act_val<ACT>(sycl::fma(rv, ws0, pp0)) * it0;
                   h1[(o + 1) * STRIDE + e] = act_val<ACT>(sycl::fma(rv, ws1, pp1)) * it1;
                   h1[(o + 2) * STRIDE + e] = act_val<ACT>(sycl::fma(rv, ws2, pp2)) * it2;
                   h1[(o + 3) * STRIDE + e] = act_val<ACT>(sycl::fma(rv, ws3, pp3)) * it3;
                 }
               }
               sycl::group_barrier(it.get_group());

               // Step 2: GEMM2 -> h2
               {
                 const int c0 = ty * 4;
                 if (c0 < N2) {
                   float acc[4][EPT] = {};
                   for (int k = 0; k < N1; ++k) {
                     float a[EPT];
                     for (int i = 0; i < EPT; ++i) a[i] = h1[k * STRIDE + erow + i];
                     float wb0 = w2[k * N2 + c0 + 0], wb1 = w2[k * N2 + c0 + 1];
                     float wb2 = w2[k * N2 + c0 + 2], wb3 = w2[k * N2 + c0 + 3];
                     for (int i = 0; i < EPT; ++i) {
                       acc[0][i] = sycl::fma(a[i], wb0, acc[0][i]);
                       acc[1][i] = sycl::fma(a[i], wb1, acc[1][i]);
                       acc[2][i] = sycl::fma(a[i], wb2, acc[2][i]);
                       acc[3][i] = sycl::fma(a[i], wb3, acc[3][i]);
                     }
                   }
                   float bs0 = b2 ? b2[c0 + 0] : 0.f;
                   float bs1 = b2 ? b2[c0 + 1] : 0.f;
                   float bs2 = b2 ? b2[c0 + 2] : 0.f;
                   float bs3 = b2 ? b2[c0 + 3] : 0.f;
                   float is0 = idt2 ? idt2[c0 + 0] : 1.f;
                   float is1 = idt2 ? idt2[c0 + 1] : 1.f;
                   float is2 = idt2 ? idt2[c0 + 2] : 1.f;
                   float is3 = idt2 ? idt2[c0 + 3] : 1.f;
                   float pre[4][EPT], out[4][EPT];
                   for (int j = 0; j < 4; ++j) {
                     const int c = c0 + j;
                     float bs = (j == 0) ? bs0 : (j == 1) ? bs1 : (j == 2) ? bs2 : bs3;
                     float is = (j == 0) ? is0 : (j == 1) ? is1 : (j == 2) ? is2 : is3;
                     for (int i = 0; i < EPT; ++i) {
                       pre[j][i] = acc[j][i] + bs;
                       float v = act_val<ACT>(pre[j][i]) * is;
                       if (resnet2) v += h1[c % N1 * STRIDE + erow + i];
                       out[j][i] = v;
                     }
                     for (int i = 0; i < EPT; ++i)
                       h2[c * STRIDE + erow + i] = out[j][i];
                     for (int i = 0; i < EPT; ++i) {
                       const int edge_idx = erow + i;
                       if (edge_idx < rows)
                         pre2_saved[static_cast<int64_t>(c) * e_pad + tile_base + edge_idx] =
                             pre[j][i];
                     }
                   }
                 }
               }
               sycl::group_barrier(it.get_group());

               // Step 3: GEMM3 -> g (overlays h1 space)
               {
                 const int c0 = ty * 8;
                 if (c0 < NG) {
                   float acc[8][EPT] = {};
                   for (int k = 0; k < N2; ++k) {
                     float a[EPT];
                     for (int i = 0; i < EPT; ++i) a[i] = h2[k * STRIDE + erow + i];
                     float wb0 = w3[k * NG + c0 + 0], wb1 = w3[k * NG + c0 + 1];
                     float wb2 = w3[k * NG + c0 + 2], wb3 = w3[k * NG + c0 + 3];
                     float wb4 = w3[k * NG + c0 + 4], wb5 = w3[k * NG + c0 + 5];
                     float wb6 = w3[k * NG + c0 + 6], wb7 = w3[k * NG + c0 + 7];
                     for (int i = 0; i < EPT; ++i) {
                       acc[0][i] = sycl::fma(a[i], wb0, acc[0][i]);
                       acc[1][i] = sycl::fma(a[i], wb1, acc[1][i]);
                       acc[2][i] = sycl::fma(a[i], wb2, acc[2][i]);
                       acc[3][i] = sycl::fma(a[i], wb3, acc[3][i]);
                       acc[4][i] = sycl::fma(a[i], wb4, acc[4][i]);
                       acc[5][i] = sycl::fma(a[i], wb5, acc[5][i]);
                       acc[6][i] = sycl::fma(a[i], wb6, acc[6][i]);
                       acc[7][i] = sycl::fma(a[i], wb7, acc[7][i]);
                     }
                   }
                   for (int j = 0; j < 8; ++j) {
                     const int c = c0 + j;
                     float bs = b3 ? b3[c] : 0.f;
                     float is = idt3 ? idt3[c] : 1.f;
                     float pre[EPT], out[EPT];
                     for (int i = 0; i < EPT; ++i) {
                       pre[i] = acc[j][i] + bs;
                       float v = act_val<ACT>(pre[i]) * is;
                       if (resnet3) v += h2[c % N2 * STRIDE + erow + i];
                       out[i] = v;
                     }
                     if constexpr (ACT == 0) {
                       for (int i = 0; i < EPT; ++i) {
                         const int edge_idx = erow + i;
                         if (edge_idx < rows)
                           g_saved[static_cast<int64_t>(c) * e_pad + tile_base + edge_idx] = out[i];
                       }
                     } else {
                       for (int i = 0; i < EPT; ++i) {
                         const int edge_idx = erow + i;
                         if (edge_idx < rows)
                           g_saved[static_cast<int64_t>(c) * e_pad + tile_base + edge_idx] = pre[i];
                       }
                     }
                     if (STRIP) {
                       for (int i = 0; i < EPT; ++i) {
                         const int e = erow + i;
                         float gate =
                             gate_table[static_cast<int64_t>(T.pair_idx[e]) * NG + c];
                         float geff = smooth ? gate * T.sw[e] : gate;
                         out[i] *= 1.f + geff;
                       }
                     }
                     for (int i = 0; i < EPT; ++i)
                       h1[c * STRIDE + erow + i] = out[i];  // overlays h1 space
                   }
                 }
               }
               sycl::group_barrier(it.get_group());

               // Step 4: moment walk (atomics)
               {
                 constexpr int kSlices = kThreads / NG;
                 const int c = tid % NG;
                 const int slice = tid / NG;
                 const float* gcol = &h1[c * STRIDE];  // g is in h1's space
                 const int n_runs = T.n_runs;
                 for (int run = 0; run < n_runs; ++run) {
                   const int node = T.run_node[run];
                   const int rb = T.run_begin[run], re = T.run_begin[run + 1];
                   const int span = re - rb;
                   const int beg = rb + span * slice / kSlices;
                   const int end = rb + span * (slice + 1) / kSlices;
                   float accum[BASIS_DIM] = {};
                   for (int r = beg; r < end; ++r) {
                     float gv = gcol[r];
                     for (int k = 0; k < BASIS_DIM; ++k)
                       accum[k] = sycl::fma(T.basis[r][k], gv, accum[k]);
                   }
                   if (node >= 0) {
                     const int64_t base = (static_cast<int64_t>(node) * BASIS_DIM) * NG + c;
                     for (int k = 0; k < BASIS_DIM; ++k) {
                       if (accum[k] != 0.f) {
                         sycl::atomic_ref<float, sycl::memory_order::relaxed,
                                          sycl::memory_scope::device,
                                          sycl::access::address_space::global_space>
                             atom_gr(gr[base + k * NG]);
                         atom_gr += accum[k];
                       }
                     }
                   }
                 }
               }
               sycl::group_barrier(it.get_group());
             }
           });
     }).wait();
}

// ======================================================================
// BACKWARD KERNEL (needs-reference)
// ======================================================================

// ======================================================================
// Backward shared memory layout
// ======================================================================
// Mirror of CUDA BwdSmem with kResidentRuns = (BASIS_DIM <= 9 ? 4 : 2).
// N1,N2,NG,EPT,TILE,BASIS_DIM are template parameters; smem sizes are
// computed at submission time and passed via local_accessor.
template <int TILE, int STRIDE, int N2, int BASIS_DIM, int NG>
struct BwdSmemLayout {
  static constexpr int kResidentRuns =
      BASIS_DIM <= 9 ? 4 : (BASIS_DIM == 16 ? 2 : 1);
  static constexpr size_t offset_h2() { return 0; }
  static constexpr size_t size_h2() { return N2 * STRIDE * sizeof(float); }
  static constexpr size_t offset_x_t() { return offset_h2() + size_h2(); }
  static constexpr size_t size_x_t() { return N2 * STRIDE * sizeof(float); }
  static constexpr size_t offset_drr_banks() { return offset_x_t() + size_x_t(); }
  static constexpr size_t size_drr_banks() { return 8 * BASIS_DIM * TILE * sizeof(float); }
  static constexpr size_t offset_d_radial() { return offset_drr_banks() + size_drr_banks(); }
  static constexpr size_t size_d_radial() { return TILE * sizeof(float); }
  static constexpr size_t offset_d_sw() { return offset_d_radial() + size_d_radial(); }
  static constexpr size_t size_d_sw() { return TILE * sizeof(float); }
  static constexpr size_t offset_dgr_rows() { return offset_d_sw() + size_d_sw(); }
  static constexpr size_t size_dgr_rows() { return kResidentRuns * BASIS_DIM * NG * sizeof(float); }
  // Scratch space for cross-SG reduction (16 SGs * EPT * (BASIS_DIM+1) floats)
  // EPT = TILE / 16; 16 SGs * 16 threads/SG * EPT * (BASIS_DIM+1) floats
  static constexpr size_t size_scratch() { return 16 * 16 * (TILE / 16) * (BASIS_DIM + 1) * sizeof(float); }
  static constexpr size_t offset_scratch() { return offset_dgr_rows() + size_dgr_rows(); }
  static constexpr size_t offset_run_slot() { return offset_scratch() + size_scratch(); }
  static constexpr size_t size_run_slot() { return TILE * sizeof(int); }
  static constexpr size_t offset_T() { return offset_run_slot() + size_run_slot(); }
  static constexpr size_t total_bytes() { return offset_T() + sizeof(EdgeTablesT<TILE, BASIS_DIM>); }
};

// Stage-1 weight load helper: broadcasts float4 weights to all lanes in a sub-group
// (mirrors CUDA's __ldg broadcast).
template <int N>
inline float weight_bc(const float* w, int idx) {
  return w[idx];
}

template <int N>
inline void weight4_bc(const float* w, int c0, float& w0, float& w1, float& w2, float& w3) {
  w0 = w[c0]; w1 = w[c0+1]; w2 = w[c0+2]; w3 = w[c0+3];
}

template <int N1, int N2, int NG, int ACT, int STRIP, int EPT, int PIPE, int BASIS_DIM>
void dpa1_bwd_sycl(
    sycl::queue& q, int64_t n_edge, int ntypes, int one_side, int resnet2,
    int resnet3, int smooth, float rcut, float rcut_smth, float protection,
    float inv_nnei, const float* edge_vec, const int64_t* edge_index,
    const bool* edge_mask, const int64_t* atype, const float* davg,
    const float* inv_dstd, const float* w1, const float* w2, const float* b2,
    const float* idt1, const float* idt2, const float* w3, const float* b3,
    const float* idt3, const float* pair_table, const float* gate_table,
    const int* order, const float* dgr, const float* pre2_saved,
    const float* g_saved, float* d_edge_vec, int64_t e_pad) {

  constexpr int TILE = 16 * EPT;
  constexpr int STRIDE = TILE + 4;
  constexpr int kBlocks = NG / N2;
  constexpr int kResidentRuns = BwdSmemLayout<TILE, STRIDE, N2, BASIS_DIM, NG>::kResidentRuns;
  constexpr size_t smem_total = BwdSmemLayout<TILE, STRIDE, N2, BASIS_DIM, NG>::total_bytes();

  const int64_t n_tiles = n_edge <= 0 ? 0 : (n_edge + TILE - 1) / TILE;

  q.submit([&](sycl::handler& h) {
       sycl::local_accessor<char, 1> smem(sycl::range<1>(smem_total), h);
       h.parallel_for(
           sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_tiles * kThreads)),
                             sycl::range<1>(kThreads)),
           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
             constexpr auto S_OFF = BwdSmemLayout<TILE, STRIDE, N2, BASIS_DIM, NG>();
             char* smem_raw = smem.template get_multi_ptr<sycl::access::decorated::no>().get();
             auto* h2_raw    = reinterpret_cast<float*>(smem_raw + S_OFF.offset_h2());
             auto* x_t_raw   = reinterpret_cast<float*>(smem_raw + S_OFF.offset_x_t());
             auto* drr_banks = reinterpret_cast<float(*)[BASIS_DIM][TILE]>(smem_raw + S_OFF.offset_drr_banks());
             auto* d_radial  = reinterpret_cast<float*>(smem_raw + S_OFF.offset_d_radial());
             auto* d_sw_raw  = reinterpret_cast<float*>(smem_raw + S_OFF.offset_d_sw());
             auto* dgr_rows  = reinterpret_cast<float(*)[BASIS_DIM * NG]>(smem_raw + S_OFF.offset_dgr_rows());
             auto* run_slot  = reinterpret_cast<int*>(smem_raw + S_OFF.offset_run_slot());
             auto& T = *reinterpret_cast<EdgeTablesT<TILE, BASIS_DIM>*>(smem_raw + S_OFF.offset_T());

             const int tid = it.get_local_id(0);
             const int tx = tid % 16, ty = tid / 16;
             const int erow = tx * EPT;
             auto sg = it.get_sub_group();

             // Convenience typed views
             auto h2  = [&](int c, int e) -> float& { return h2_raw[c * STRIDE + e]; };
             auto x_t = [&](int c, int e) -> float& { return x_t_raw[c * STRIDE + e]; };
             auto d_sw = [&](int e) -> float& { return d_sw_raw[e]; };

             for (int64_t tile = it.get_group(0); tile < n_tiles;
                  tile += it.get_group_range(0)) {
               const int64_t tile_base = tile * TILE;
               const int rows = static_cast<int>(sycl::min(static_cast<int64_t>(TILE),
                                               n_edge - tile_base));

               // ---- Stage tile (identical to forward) ----
               stage_tile<TILE, BASIS_DIM>(it, tile_base, rows, n_edge, ntypes,
                                            one_side, rcut, rcut_smth, protection,
                                            inv_nnei, edge_vec, edge_index, edge_mask,
                                            atype, davg, inv_dstd, order, T);
               for (int t = tid; t < TILE; t += kThreads) {
                 run_slot[t] = T.run_of[t] < kResidentRuns ? T.run_of[t] : -1;
                 d_radial[t] = 0.f;
                 d_sw(t) = 0.f;
               }
               for (int t = tid; t < 8 * BASIS_DIM * TILE; t += kThreads) {
                 (&drr_banks[0][0][0])[t] = 0.f;
               }
               {
                 const int resident = sycl::min(T.n_runs, kResidentRuns);
                 for (int s = 0; s < resident; ++s) {
                   const int64_t d = static_cast<int64_t>(T.run_node[s]);
                   if (d < 0) continue;
                   for (int t = tid; t < BASIS_DIM * NG; t += kThreads) {
                     dgr_rows[s][t] = dgr[d * BASIS_DIM * NG + t];
                   }
                 }
               }
               sycl::group_barrier(it.get_group());

               // === Step 1: h2 tile from saved pre2 (+ resnet2 fold) ===
               {
                 const int c0 = ty * 4;
                 if (c0 < N2) {
                   float is[4];
                   if (idt2) { is[0] = idt2[c0]; is[1] = idt2[c0+1]; is[2] = idt2[c0+2]; is[3] = idt2[c0+3]; }
                   else { is[0] = 1.f; is[1] = 1.f; is[2] = 1.f; is[3] = 1.f; }
                   for (int j = 0; j < 4; ++j) {
                     const int c = c0 + j;
                     float pre[EPT], hv[EPT];
                     loadN_streaming<EPT>(&pre2_saved[static_cast<int64_t>(c) * e_pad + tile_base + erow], pre);
                     for (int i = 0; i < EPT; ++i) hv[i] = act_val<ACT>(pre[i]) * is[j];
                     if (resnet2) {
                       const int cm = c % N1;
                       for (int i = 0; i < EPT; ++i) {
                         const int e = erow + i;
                         const int64_t row = STRIP ? 0 : static_cast<int64_t>(T.pair_idx[e]);
                         const float it1 = idt1 ? weight_bc<0>(idt1, cm) : 1.f;
                         const float pre1 = sycl::fma(T.radial[e], weight_bc<0>(w1, cm),
                                                       weight_bc<0>(pair_table, row * N1 + cm));
                         hv[i] += act_val<ACT>(pre1) * it1;
                       }
                     }
                     for (int i = 0; i < EPT; ++i) h2(c, erow + i) = hv[i];
                   }
                 }
               }

               // Per-edge moment weights in registers (hoisted once per tile)
               float rr_frag[EPT][BASIS_DIM];
               for (int i = 0; i < EPT; ++i)
                 for (int k = 0; k < BASIS_DIM; ++k)
                   rr_frag[i][k] = T.basis[erow + i][k];

               // === Step 2: N2-channel blocks: moment backward + dgrad3 ===
               float dh2[4][EPT];
               const int kh0 = ty * 4;
               for (int block = 0; block < kBlocks; ++block) {
                 if (block == 0) {
                   for (int j = 0; j < 4; ++j)
                     for (int i = 0; i < EPT; ++i) dh2[j][i] = 0.f;
                 } else {
                   sycl::group_barrier(it.get_group());
                 }
                 {
                   const int c0 = ty * 4;
                   if (c0 < N2) {
                     const int cg = block * N2 + c0;
                     const int slot0 = run_slot[erow];
                     const bool uniform_run =
                         T.run_of[erow] == T.run_of[erow + EPT - 1] && slot0 >= 0;
                     float dr[BASIS_DIM][EPT], dsw_edge[EPT];
                     for (int i = 0; i < EPT; ++i) {
                       dsw_edge[i] = 0.f;
                       for (int k = 0; k < BASIS_DIM; ++k) dr[k][i] = 0.f;
                     }

                     // Pipe prefetch: load all 4 channels of g_saved together
                     float gv4[4][EPT];
                     if constexpr (PIPE) {
                       for (int j = 0; j < 4; ++j)
                         loadN_streaming<EPT>(&g_saved[static_cast<int64_t>(cg + j) * e_pad + tile_base + erow], gv4[j]);
                     }

                     for (int j = 0; j < 4; ++j) {
                       const int c = cg + j;
                       const float is = idt3 ? weight_bc<0>(idt3, c) : 1.f;
                       const float inv_is = 1.f / is;
                       float gv[EPT], dp[EPT], dgv[EPT];
                       if constexpr (PIPE) {
                         for (int i = 0; i < EPT; ++i) gv[i] = gv4[j][i];
                       } else {
                         loadN_streaming<EPT>(&g_saved[static_cast<int64_t>(c) * e_pad + tile_base + erow], gv);
                       }

                       if (uniform_run) {
                         const float* row = dgr_rows[slot0];
                         float dval[BASIS_DIM];
                         for (int k = 0; k < BASIS_DIM; ++k) dval[k] = row[k * NG + c];
                         for (int i = 0; i < EPT; ++i) {
                           dgv[i] = 0.f;
                           for (int k = 0; k < BASIS_DIM; ++k)
                             dgv[i] = sycl::fma(rr_frag[i][k], dval[k], dgv[i]);
                         }
                         for (int i = 0; i < EPT; ++i) {
                           float gval, aprime;
                           if constexpr (ACT == 0) {
                             gval = gv[i];
                             float raw = gval;
                             if (resnet3) raw -= h2(c % N2, erow + i);
                             const float a = raw * inv_is;
                             aprime = 1.f - a * a;
                           } else {
                             const float z = gv[i];
                             const float s = 0.5f * (1.f + sycl::tanh(0.5f * z));
                             aprime = s * (1.f + z * (1.f - s));
                             gval = z * s * is;
                             if (resnet3) gval += h2(c % N2, erow + i);
                           }
                           float gg = gval;
                           if (STRIP) {
                             const int e = erow + i;
                             const float gate = gate_table[static_cast<int64_t>(T.pair_idx[e]) * NG + c];
                             const float geff = smooth ? gate * T.sw[e] : gate;
                             gg = gval * (1.f + geff);
                             if (smooth) dsw_edge[i] = sycl::fma(dgv[i] * gval, gate, dsw_edge[i]);
                             dgv[i] *= 1.f + geff;
                           }
                           dp[i] = dgv[i] * is * aprime;
                           for (int k = 0; k < BASIS_DIM; ++k)
                             dr[k][i] = sycl::fma(gg, dval[k], dr[k][i]);
                         }
                       } else {
                         for (int i = 0; i < EPT; ++i) {
                           const int e = erow + i;
                           const int slot = run_slot[e];
                           const float* row = slot >= 0
                               ? dgr_rows[slot]
                               : dgr + static_cast<int64_t>(sycl::max(T.dst[e], 0)) * BASIS_DIM * NG;
                           float dval[BASIS_DIM];
                           dgv[i] = 0.f;
                           for (int k = 0; k < BASIS_DIM; ++k) {
                             dval[k] = row[k * NG + c];
                             dgv[i] = sycl::fma(rr_frag[i][k], dval[k], dgv[i]);
                           }
                           float gval, aprime;
                           if constexpr (ACT == 0) {
                             gval = gv[i];
                             float raw = gval;
                             if (resnet3) raw -= h2(c % N2, e);
                             const float a = raw * inv_is;
                             aprime = 1.f - a * a;
                           } else {
                             const float z = gv[i];
                             const float s = 0.5f * (1.f + sycl::tanh(0.5f * z));
                             aprime = s * (1.f + z * (1.f - s));
                             gval = z * s * is;
                             if (resnet3) gval += h2(c % N2, e);
                           }
                           float gg = gval;
                           if (STRIP) {
                             const float gate = gate_table[static_cast<int64_t>(T.pair_idx[e]) * NG + c];
                             const float geff = smooth ? gate * T.sw[e] : gate;
                             gg = gval * (1.f + geff);
                             if (smooth) dsw_edge[i] = sycl::fma(dgv[i] * gval, gate, dsw_edge[i]);
                             dgv[i] *= 1.f + geff;
                           }
                           dp[i] = dgv[i] * is * aprime;
                           for (int k = 0; k < BASIS_DIM; ++k)
                             dr[k][i] = sycl::fma(gg, dval[k], dr[k][i]);
                         }
                       }
                       // Layer-3 residual fold
                       if (resnet3) {
                         for (int i = 0; i < EPT; ++i) dh2[j][i] += dgv[i];
                       }
                       for (int i = 0; i < EPT; ++i) x_t(c0 + j, erow + i) = dp[i];
                     }

                     // Sub-group reduction: fold SG pairs via shared memory.
                     // CUDA uses __shfl_xor_sync(..., 16) across 32-lane warps
                     // (lane 0..15 ty=0 + lane 16..31 ty=1).  On Intel GPUs the
                     // sub-group is 16 lanes, so the paired ty-groups live in
                     // separate SGs.  Stage through shared memory to achieve
                     // the same reduction without cross-SG shuffle.
                     {
                       const int sg_id = sg.get_group_linear_id();
                       const int pair_sg = sg_id ^ 1;  // partner SG
                       float* scratch = reinterpret_cast<float*>(smem_raw + S_OFF.offset_scratch());
                       // Each thread writes its own dr[]/dsw_edge[] to scratch,
                       // indexed by (sg_id, tx, i, k).  Then reads partner SG's thread data.
                       const int tx16 = tx;  // thread index within SG (0..15)
                       const int stride_per_thread = EPT * (BASIS_DIM + 1);
                       const int base = (sg_id * 16 + tx16) * stride_per_thread;
                       for (int i = 0; i < EPT; ++i) {
                         for (int k = 0; k < BASIS_DIM; ++k)
                           scratch[base + i * (BASIS_DIM + 1) + k] = dr[k][i];
                         scratch[base + i * (BASIS_DIM + 1) + BASIS_DIM] = dsw_edge[i];
                       }
                       sycl::group_barrier(it.get_group());
                       const int pbase = (pair_sg * 16 + tx16) * stride_per_thread;
                       for (int i = 0; i < EPT; ++i) {
                         for (int k = 0; k < BASIS_DIM; ++k)
                           dr[k][i] += scratch[pbase + i * (BASIS_DIM + 1) + k];
                         dsw_edge[i] += scratch[pbase + i * (BASIS_DIM + 1) + BASIS_DIM];
                       }
                       sycl::group_barrier(it.get_group());
                     }
                     if ((ty & 1) == 0) {
                       const int w = tid >> 5;
                       for (int k = 0; k < BASIS_DIM; ++k)
                         for (int i = 0; i < EPT; ++i)
                           drr_banks[w][k][erow + i] += dr[k][i];
                       if (STRIP && smooth) {
                         for (int i = 0; i < EPT; ++i) {
                           if (dsw_edge[i] != 0.f) {
                             sycl::atomic_ref<float, sycl::memory_order::relaxed,
                                              sycl::memory_scope::work_group,
                                              sycl::access::address_space::local_space>
                                 atom_dsw(d_sw(erow + i));
                             atom_dsw += dsw_edge[i];
                           }
                         }
                       }
                     }
                   }
                 }
                 sycl::group_barrier(it.get_group());

                 // dgrad3 block-pass: dh2 += sum_c(dpre3[c] * W3[c, block*N2+k])
                 if (kh0 < N2) {
                   for (int c = 0; c < N2; c += 4) {
                     float a0[EPT], a1[EPT], a2[EPT], a3[EPT];
                     loadN<EPT>(&x_t(c + 0, erow), a0);
                     loadN<EPT>(&x_t(c + 1, erow), a1);
                     loadN<EPT>(&x_t(c + 2, erow), a2);
                     loadN<EPT>(&x_t(c + 3, erow), a3);
                     const int cg = block * N2 + c;
                     float w00, w01, w02, w03; weight4_bc<0>(&w3[(kh0 + 0) * NG + cg], 0, w00, w01, w02, w03);
                     float w10, w11, w12, w13; weight4_bc<0>(&w3[(kh0 + 1) * NG + cg], 0, w10, w11, w12, w13);
                     float w20, w21, w22, w23; weight4_bc<0>(&w3[(kh0 + 2) * NG + cg], 0, w20, w21, w22, w23);
                     float w30, w31, w32, w33; weight4_bc<0>(&w3[(kh0 + 3) * NG + cg], 0, w30, w31, w32, w33);
                     for (int i = 0; i < EPT; ++i) {
                       dh2[0][i] += a0[i]*w00 + a1[i]*w01 + a2[i]*w02 + a3[i]*w03;
                       dh2[1][i] += a0[i]*w10 + a1[i]*w11 + a2[i]*w12 + a3[i]*w13;
                       dh2[2][i] += a0[i]*w20 + a1[i]*w21 + a2[i]*w22 + a3[i]*w23;
                       dh2[3][i] += a0[i]*w30 + a1[i]*w31 + a2[i]*w32 + a3[i]*w33;
                     }
                   }
                 }
               }

               // === Step 3: dpre2 -> x_t rows; raw dh2 -> h2 rows ===
               sycl::group_barrier(it.get_group());
               if (kh0 < N2) {
                 float is[4];
                 if (idt2) { is[0] = idt2[kh0]; is[1] = idt2[kh0+1]; is[2] = idt2[kh0+2]; is[3] = idt2[kh0+3]; }
                 else { is[0] = 1.f; is[1] = 1.f; is[2] = 1.f; is[3] = 1.f; }
                 for (int j = 0; j < 4; ++j) {
                   const int k = kh0 + j;
                   float pre[EPT], dp[EPT];
                   loadN_streaming<EPT>(&pre2_saved[static_cast<int64_t>(k) * e_pad + tile_base + erow], pre);
                   for (int i = 0; i < EPT; ++i)
                     dp[i] = dh2[j][i] * act_vg<ACT>(pre[i]).y * is[j];
                   for (int i = 0; i < EPT; ++i) x_t(k, erow + i) = dp[i];
                   for (int i = 0; i < EPT; ++i) h2(k, erow + i) = dh2[j][i];
                 }
               }
               sycl::group_barrier(it.get_group());

               // === Step 4: dgrad2 -> dh1 -> dpre1 -> d(radial) ===
               {
                 constexpr int kC1 = N1 / 16 > 2 ? N1 / 16 : 2;
                 const int c0 = ty * kC1;
                 if (c0 < N1) {
                   float acc[kC1][EPT];
                   for (int j = 0; j < kC1; ++j)
                     for (int i = 0; i < EPT; ++i) acc[j][i] = 0.f;
                   for (int k = 0; k < N2; k += 4) {
                     float a0[EPT], a1[EPT], a2[EPT], a3[EPT];
                     loadN<EPT>(&x_t(k + 0, erow), a0);
                     loadN<EPT>(&x_t(k + 1, erow), a1);
                     loadN<EPT>(&x_t(k + 2, erow), a2);
                     loadN<EPT>(&x_t(k + 3, erow), a3);
                     for (int j = 0; j < kC1; ++j) {
                       float wv0, wv1, wv2, wv3;
                       weight4_bc<0>(&w2[(c0 + j) * N2 + k], 0, wv0, wv1, wv2, wv3);
                       for (int i = 0; i < EPT; ++i)
                         acc[j][i] += a0[i]*wv0 + a1[i]*wv1 + a2[i]*wv2 + a3[i]*wv3;
                     }
                   }
                   float ds[EPT];
                   for (int i = 0; i < EPT; ++i) ds[i] = 0.f;
                   for (int j = 0; j < kC1; ++j) {
                     const int c = c0 + j;
                     const float ws = weight_bc<0>(w1, c);
                     const float it1 = idt1 ? weight_bc<0>(idt1, c) : 1.f;
                     for (int i = 0; i < EPT; ++i) {
                       const int e = erow + i;
                       float dh1 = acc[j][i];
                       if (resnet2) {
                         for (int b = 0; b < N2 / N1; ++b)
                           dh1 += h2(c + b * N1, e);
                       }
                       const int64_t row = STRIP ? 0 : static_cast<int64_t>(T.pair_idx[e]);
                       const float pre1 = sycl::fma(T.radial[e], ws,
                                                     weight_bc<0>(pair_table, row * N1 + c));
                       ds[i] = sycl::fma(dh1 * act_vg<ACT>(pre1).y * it1, ws, ds[i]);
                     }
                   }
                   for (int i = 0; i < EPT; ++i) {
                     sycl::atomic_ref<float, sycl::memory_order::relaxed,
                                      sycl::memory_scope::work_group,
                                      sycl::access::address_space::local_space>
                         atom_dr(d_radial[erow + i]);
                     atom_dr += ds[i];
                   }
                 }
               }
               sycl::group_barrier(it.get_group());

               // === Step 5: Analytic environment backward -> d_edge_vec ===
               if (tid < rows) {
                 const int e_idx = order[tile_base + tid];
                 const long e3 = static_cast<long>(e_idx) * 3;
                 if (!edge_mask[e_idx]) {
                   d_edge_vec[e3 + 0] = 0.f;
                   d_edge_vec[e3 + 1] = 0.f;
                   d_edge_vec[e3 + 2] = 0.f;
                 } else {
                   const float x = edge_vec[e3 + 0];
                   const float y = edge_vec[e3 + 1];
                   const float z = edge_vec[e3 + 2];
                   const float len = sycl::sqrt(x * x + y * y + z * z);
                   const float sw = switch_val(len, rcut_smth, rcut);
                   const float dsw_val = switch_deriv(len, rcut_smth, rcut);
                   const float* isd = inv_dstd + static_cast<long>(atype[T.dst[tid]]) * 4;
                   float d_basis[BASIS_DIM] = {};
                   for (int w = 0; w < 8; ++w)
                     for (int k = 0; k < BASIS_DIM; ++k)
                       d_basis[k] += drr_banks[w][k][tid];
                   moment_basis_edge_gradient<BASIS_DIM>(
                       d_basis, d_radial[tid], d_sw(tid), x, y, z, len,
                       protection, sw, dsw_val, inv_nnei, isd,
                       d_edge_vec + e3);
                 }
               }
               sycl::group_barrier(it.get_group());
             }
           });
     }).wait();
}

// ======================================================================
// Public API
// ======================================================================

}  // namespace
extern "C" {

// Pair table entry point (same as pair_table_sycl.cpp)
__attribute__((visibility("default")))
void dpa1_graph_pair_table_sycl(sycl::queue& q, int n_pairs, int ntypes,
                                  int tebd_dim, int n1, int one_side,
                                  const float* tebd, const float* w1,
                                  const float* b1, float* pair_table) {
  pair_table_sycl_dispatch(q, n_pairs, ntypes, tebd_dim, n1, one_side, tebd,
                            w1, b1, pair_table);
}

// Forward entry point
__attribute__((visibility("default")))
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
    int64_t e_pad) {
// Macro to instantiate for common width stacks
#define DISPATCH_FWD(n1, n2, ng, a, s, e, bd)           \
  if (N1 == n1 && N2 == n2 && NG == ng && act == a &&   \
      strip == s && ept == e && basis_dim == bd)        \
    dpa1_fwd_sycl<n1, n2, ng, a, s, e, bd>(            \
        q, n_edge, ntypes, one_side, resnet2, resnet3,  \
        smooth, rcut, rcut_smth, protection, inv_nnei,  \
        edge_vec, edge_index, edge_mask, atype, davg,   \
        inv_dstd, w1, w2, b2, idt1, idt2, w3, b3, idt3,\
        pair_table, gate_table, order, gr, pre2_saved,  \
        g_saved, e_pad);

  // Common configs: N1=8,16,32,64 with doubling
  if (basis_dim == 4) {
    if (ept == 4) {
      DISPATCH_FWD(8, 8, 8, 0, 0, 4, 4)
      else DISPATCH_FWD(8, 8, 16, 0, 0, 4, 4)
      else DISPATCH_FWD(8, 16, 16, 0, 0, 4, 4)
      else DISPATCH_FWD(8, 16, 32, 0, 0, 4, 4)
      else DISPATCH_FWD(16, 16, 16, 0, 0, 4, 4)
      else DISPATCH_FWD(16, 16, 32, 0, 0, 4, 4)
      else DISPATCH_FWD(16, 32, 32, 0, 0, 4, 4)
      else DISPATCH_FWD(16, 32, 64, 0, 0, 4, 4)
      else DISPATCH_FWD(32, 32, 32, 0, 0, 4, 4)
      else DISPATCH_FWD(32, 32, 64, 0, 0, 4, 4)
      else DISPATCH_FWD(32, 64, 64, 0, 0, 4, 4)
      else DISPATCH_FWD(32, 64, 128, 0, 0, 4, 4)
      else DISPATCH_FWD(64, 64, 64, 0, 0, 4, 4)
      else DISPATCH_FWD(64, 64, 128, 0, 0, 4, 4)
      // strip variants
      else DISPATCH_FWD(8, 8, 8, 0, 1, 4, 4)
      else DISPATCH_FWD(8, 8, 16, 0, 1, 4, 4)
      else DISPATCH_FWD(8, 16, 16, 0, 1, 4, 4)
      else DISPATCH_FWD(8, 16, 32, 0, 1, 4, 4)
      else DISPATCH_FWD(16, 16, 16, 0, 1, 4, 4)
      else DISPATCH_FWD(16, 16, 32, 0, 1, 4, 4)
      else DISPATCH_FWD(16, 32, 32, 0, 1, 4, 4)
      else DISPATCH_FWD(16, 32, 64, 0, 1, 4, 4)
      else DISPATCH_FWD(32, 32, 32, 0, 1, 4, 4)
      else DISPATCH_FWD(32, 32, 64, 0, 1, 4, 4)
      else DISPATCH_FWD(32, 64, 64, 0, 1, 4, 4)
      else DISPATCH_FWD(32, 64, 128, 0, 1, 4, 4)
    }
    // broad: epilogue ept=2
    if (ept == 2) {
      DISPATCH_FWD(8, 8, 8, 0, 0, 2, 4)
      else DISPATCH_FWD(8, 16, 16, 0, 0, 2, 4)
      else DISPATCH_FWD(16, 16, 16, 0, 0, 2, 4)
      else DISPATCH_FWD(16, 32, 32, 0, 0, 2, 4)
    }
  }
  // For high lmax (basis_dim == 9), only narrow ept
  if (basis_dim == 9 && ept == 2) {
    DISPATCH_FWD(16, 16, 16, 0, 0, 2, 9)
    else DISPATCH_FWD(16, 32, 32, 0, 0, 2, 9)
    else DISPATCH_FWD(16, 32, 64, 0, 0, 2, 9)
    else DISPATCH_FWD(32, 32, 32, 0, 0, 2, 9)
    else DISPATCH_FWD(32, 64, 64, 0, 0, 2, 9)
    else DISPATCH_FWD(32, 64, 128, 0, 0, 2, 9)
  }
#undef DISPATCH_FWD
}

// Backward entry point — dispatches to template specializations matching
// the same width stacks as the forward entry point. PIPE is currently
// always 0 (no prefetch) for SYCL; the pipe flag is accepted for API
// compatibility but ignored (SYCL compiler-managed prefetch is preferred).
#define DISPATCH_BWD(n1, n2, ng, a, s, e, p, bd)                  \
  if (N1 == n1 && N2 == n2 && NG == ng && act == a &&             \
      strip == s && ept == e && pipe == p && basis_dim == bd)     \
    dpa1_bwd_sycl<n1, n2, ng, a, s, e, p, bd>(                   \
        q, n_edge, ntypes, one_side, resnet2, resnet3, smooth,    \
        rcut, rcut_smth, protection, inv_nnei, edge_vec,          \
        edge_index, edge_mask, atype, davg, inv_dstd, w1, w2, b2, \
        idt1, idt2, w3, b3, idt3, pair_table, gate_table, order,  \
        dgr, pre2_saved, g_saved, d_edge_vec, e_pad);

__attribute__((visibility("default")))
void dpa1_graph_backward_sycl(
    sycl::queue& q, int N1, int N2, int NG, int act, int strip, int ept,
    int pipe, int basis_dim, int64_t n_edge, int ntypes, int one_side,
    int resnet2, int resnet3, int smooth, float rcut, float rcut_smth,
    float protection, float inv_nnei, const float* edge_vec,
    const int64_t* edge_index, const bool* edge_mask, const int64_t* atype,
    const float* davg, const float* inv_dstd, const float* w1, const float* w2,
    const float* b2, const float* idt1, const float* idt2, const float* w3,
    const float* b3, const float* idt3, const float* pair_table,
    const float* gate_table, const int* order, const float* dgr,
    const float* pre2_saved, const float* g_saved, float* d_edge_vec,
    int64_t e_pad) {
  // PIPE=0 for SYCL (compiler-managed prefetch preferred over manual)
  // Only dispatch shapes that match both forward configs; backward
  // uses the same tile geometry.
  if (basis_dim == 4) {
    if (ept == 4) {
      DISPATCH_BWD(8, 8, 8, 0, 0, 4, 0, 4)
      else DISPATCH_BWD(8, 8, 16, 0, 0, 4, 0, 4)
      else DISPATCH_BWD(8, 16, 16, 0, 0, 4, 0, 4)
      else DISPATCH_BWD(8, 16, 32, 0, 0, 4, 0, 4)
      else DISPATCH_BWD(16, 16, 16, 0, 0, 4, 0, 4)
      else DISPATCH_BWD(16, 16, 32, 0, 0, 4, 0, 4)
      else DISPATCH_BWD(16, 32, 32, 0, 0, 4, 0, 4)
      else DISPATCH_BWD(16, 32, 64, 0, 0, 4, 0, 4)
      else DISPATCH_BWD(32, 32, 32, 0, 0, 4, 0, 4)
      else DISPATCH_BWD(32, 32, 64, 0, 0, 4, 0, 4)
      else DISPATCH_BWD(32, 64, 64, 0, 0, 4, 0, 4)
      else DISPATCH_BWD(32, 64, 128, 0, 0, 4, 0, 4)
      else DISPATCH_BWD(64, 64, 64, 0, 0, 4, 0, 4)
      else DISPATCH_BWD(64, 64, 128, 0, 0, 4, 0, 4)
      // strip variants
      else DISPATCH_BWD(8, 8, 8, 0, 1, 4, 0, 4)
      else DISPATCH_BWD(8, 8, 16, 0, 1, 4, 0, 4)
      else DISPATCH_BWD(8, 16, 16, 0, 1, 4, 0, 4)
      else DISPATCH_BWD(8, 16, 32, 0, 1, 4, 0, 4)
      else DISPATCH_BWD(16, 16, 16, 0, 1, 4, 0, 4)
      else DISPATCH_BWD(16, 16, 32, 0, 1, 4, 0, 4)
      else DISPATCH_BWD(16, 32, 32, 0, 1, 4, 0, 4)
      else DISPATCH_BWD(16, 32, 64, 0, 1, 4, 0, 4)
      else DISPATCH_BWD(32, 32, 32, 0, 1, 4, 0, 4)
      else DISPATCH_BWD(32, 32, 64, 0, 1, 4, 0, 4)
      else DISPATCH_BWD(32, 64, 64, 0, 1, 4, 0, 4)
      else DISPATCH_BWD(32, 64, 128, 0, 1, 4, 0, 4)
    }
    if (ept == 2) {
      DISPATCH_BWD(8, 8, 8, 0, 0, 2, 0, 4)
      else DISPATCH_BWD(8, 16, 16, 0, 0, 2, 0, 4)
      else DISPATCH_BWD(16, 16, 16, 0, 0, 2, 0, 4)
      else DISPATCH_BWD(16, 32, 32, 0, 0, 2, 0, 4)
    }
  }
  if (basis_dim == 9 && ept == 2) {
    DISPATCH_BWD(16, 16, 16, 0, 0, 2, 0, 9)
    else DISPATCH_BWD(16, 32, 32, 0, 0, 2, 0, 9)
    else DISPATCH_BWD(16, 32, 64, 0, 0, 2, 0, 9)
    else DISPATCH_BWD(32, 32, 32, 0, 0, 2, 0, 9)
    else DISPATCH_BWD(32, 64, 64, 0, 0, 2, 0, 9)
    else DISPATCH_BWD(32, 64, 128, 0, 0, 2, 0, 9)
  }
#undef DISPATCH_BWD
}

}  // extern "C"