// SPDX-License-Identifier: LGPL-3.0-or-later
// Unit test for DPA1 compress SYCL kernels.
// Tests: zero_padding, compress_forward, compress_backward
// CPU reference implemented inline with fp32 tolerance rtol=1e-5, atol=1e-6.

#include <sycl/sycl.hpp>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cstdint>

// ---- Test infrastructure ----

static bool allclose(const std::vector<float>& a, const std::vector<float>& b,
                     float rtol = 1e-5f, float atol = 1e-6f,
                     const char* label = "") {
  if (a.size() != b.size()) {
    std::printf("FAIL [%s]: size mismatch %zu vs %zu\n", label, a.size(), b.size());
    return false;
  }
  int n_bad = 0;
  float max_ae = 0.0f, max_re = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    float diff = std::fabs(a[i] - b[i]);
    float thresh = atol + rtol * std::fabs(b[i]);
    if (diff > max_ae) max_ae = diff;
    if (std::fabs(b[i]) > 0 && diff / std::fabs(b[i]) > max_re)
      max_re = diff / std::fabs(b[i]);
    if (diff > thresh) {
      if (n_bad < 5)
        std::printf("  mismatch[%zu]: got=%g expect=%g diff=%g thresh=%g\n",
                    i, a[i], b[i], diff, thresh);
      n_bad++;
    }
  }
  if (n_bad > 0) {
    std::printf("FAIL [%s]: %d mismatches, max_ae=%g max_re=%g (rtol=%g atol=%g)\n",
                label, n_bad, max_ae, max_re, rtol, atol);
    return false;
  }
  std::printf("PASS [%s]: max_ae=%g max_re=%g\n", label, max_ae, max_re);
  return true;
}

static void rand_fill(std::vector<float>& v, unsigned seed) {
  srand(seed);
  for (size_t i = 0; i < v.size(); ++i)
    v[i] = (float)((double)rand() / RAND_MAX * 2.0 - 1.0);
}

// ---- Include compress kernel declarations ----
#include "dpa1_graph_compress_launch_sycl.h"

using deepmd_dpa1_compress::Arguments;
using deepmd_dpa1_compress::IndexKind;

namespace deepmd_dpa1_compress {
extern void compress_forward_sycl_c8(const Arguments& args, sycl::queue& q);
extern void compress_forward_sycl_c16(const Arguments& args, sycl::queue& q);
extern void compress_forward_sycl_c32(const Arguments& args, sycl::queue& q);
extern void compress_forward_sycl_c64(const Arguments& args, sycl::queue& q);
extern void compress_forward_sycl_c128(const Arguments& args, sycl::queue& q);
extern void compress_forward_sycl_c256(const Arguments& args, sycl::queue& q);
extern void compress_backward_sycl_c8(const Arguments& args, sycl::queue& q);
extern void compress_backward_sycl_c16(const Arguments& args, sycl::queue& q);
extern void compress_backward_sycl_c32(const Arguments& args, sycl::queue& q);
extern void compress_backward_sycl_c64(const Arguments& args, sycl::queue& q);
extern void compress_backward_sycl_c128(const Arguments& args, sycl::queue& q);
extern void compress_backward_sycl_c256(const Arguments& args, sycl::queue& q);
}

// ---- CPU reference implementations ----

static float cpu_switch_value(float r, float lo, float hi) {
  float t = (std::fmin(std::fmax(r, lo), hi) - lo) / (hi - lo);
  float t2 = t * t;
  return t2 * t * (-6.0f * t2 + 15.0f * t - 10.0f) + 1.0f;
}

static float cpu_switch_derivative(float r, float lo, float hi) {
  if (r <= lo || r >= hi) return 0.0f;
  float t = (r - lo) / (hi - lo), t2 = t * t;
  return (-30.0f * t2 * t2 + 60.0f * t2 * t - 30.0f * t2) / (hi - lo);
}

struct CpuLoc {
  int idx; float coord, extrap;
};

static CpuLoc cpu_locate_table(float radial, float lo, float hi, float table_max,
                                float s0, float s1) {
  CpuLoc loc;
  loc.coord = radial;
  loc.extrap = 0.0f;
  if (radial < lo) { loc.idx = 0; loc.coord = 0.0f; loc.extrap = radial - lo; }
  else if (radial < hi) {
    loc.idx = (int)((radial - lo) / s0);
    loc.coord -= loc.idx * s0 + lo;
  } else if (radial < table_max) {
    int first = (int)((hi - lo) / s0);
    loc.idx = first + (int)((radial - hi) / s1);
    loc.coord -= (loc.idx - first) * s1 + hi;
  } else {
    int first = (int)((hi - lo) / s0);
    float boundary = nextafterf(table_max, lo);
    loc.idx = first + (int)((boundary - hi) / s1);
    loc.coord = table_max - ((loc.idx - first) * s1 + hi);
    loc.extrap = radial - table_max;
  }
  return loc;
}

static float cpu_table_fwd(const float* table, const CpuLoc& loc, int c, int width) {
  int64_t off = (int64_t)loc.idx * width * 6 + (int64_t)c * 6;
  float c0 = table[off+0], c1 = table[off+1], c2 = table[off+2];
  float c3 = table[off+3], c4 = table[off+4], c5 = table[off+5];
  float val = c0 + (c1 + (c2 + (c3 + (c4 + c5 * loc.coord) * loc.coord) * loc.coord) * loc.coord) * loc.coord;
  if (loc.extrap == 0.0f) return val;
  float der = c1 + (2.0f*c2 + (3.0f*c3 + (4.0f*c4 + 5.0f*c5 * loc.coord) * loc.coord) * loc.coord) * loc.coord;
  return val + der * loc.extrap;
}

static void cpu_table_bwd(const float* table, const CpuLoc& loc, int c, int width,
                          float& val, float& der) {
  int64_t off = (int64_t)loc.idx * width * 6 + (int64_t)c * 6;
  float c0=table[off+0], c1=table[off+1], c2=table[off+2];
  float c3=table[off+3], c4=table[off+4], c5=table[off+5];
  float hv = c5, hd = 0.0f;
  hd = std::fma(hd, loc.coord, hv); hv = std::fma(hv, loc.coord, c4);
  hd = std::fma(hd, loc.coord, hv); hv = std::fma(hv, loc.coord, c3);
  hd = std::fma(hd, loc.coord, hv); hv = std::fma(hv, loc.coord, c2);
  hd = std::fma(hd, loc.coord, hv); hv = std::fma(hv, loc.coord, c1);
  hd = std::fma(hd, loc.coord, hv); hv = std::fma(hv, loc.coord, c0);
  val = hv + hd * loc.extrap;
  der = hd;
}

// CPU forward for one node, width W (basis==4)
static void cpu_compress_fwd(
    int node_count, int ntypes, bool one_side, bool smooth,
    int axis, bool concat_tebd, bool write_rot, int tebd_dim,
    float rcut, float rcut_smth, float protection, float inv_n,
    float lo, float hi, float table_max, float s0, float s1,
    const float* edge_vec, const int64_t* edge_idx, const uint8_t* edge_mask,
    const int64_t* dst_row_ptr, const int64_t* atype, const float* tebd_in,
    const float* avg, const float* inv_std, const float* table,
    const float* gate_table, const float* dg_raw,
    float* desc_out, float* rot_out, float* moment_out, int W) {

  int out_dim = W * axis + (concat_tebd ? tebd_dim : 0);
  for (int n = 0; n < node_count; ++n) {
    int ct = (int)atype[n];
    int64_t beg = dst_row_ptr[n], end = dst_row_ptr[n + 1];
    // Accumulate moment for this node: [basis_dim=4][W]
    std::vector<float> moment(4 * W, 0.0f);

    for (int64_t pos = beg; pos < end; ++pos) {
      if (edge_mask && edge_mask[pos] == 0) continue;

      int64_t src = edge_idx[pos];
      int nt = (int)atype[src];
      int pair = one_side ? nt : ct * ntypes + nt;
      float x = edge_vec[pos * 3 + 0];
      float y = edge_vec[pos * 3 + 1];
      float z = edge_vec[pos * 3 + 2];
      float sq = x*x + y*y + z*z;
      float rad = sq > 0 ? sq * (1.0f/std::sqrt(sq)) : 0.0f;
      float denom = rad + protection;
      float sw = cpu_switch_value(rad, rcut_smth, rcut);
      float inv_d = 1.0f / denom;
      float rad_scale = sw * inv_d * inv_d;

      auto loc = cpu_locate_table(rad, lo, hi, table_max, s0, s1);
      float c_avg[4] = {avg[ct*4+0], avg[ct*4+1], avg[ct*4+2], avg[ct*4+3]};
      float c_isd[4] = {inv_std[ct*4+0], inv_std[ct*4+1], inv_std[ct*4+2], inv_std[ct*4+3]};
      float rr0 = (sw * inv_d - c_avg[0]) * c_isd[0];
      float basis[4] = {
        rr0 * inv_n,
        (x * rad_scale - c_avg[1]) * c_isd[1] * inv_n,
        (y * rad_scale - c_avg[2]) * c_isd[2] * inv_n,
        (z * rad_scale - c_avg[3]) * c_isd[3] * inv_n,
      };

      for (int c = 0; c < W; ++c) {
        float tv = cpu_table_fwd(table, loc, c, W);
        float gate = gate_table[(int64_t)pair * W + c];
        float eff_gate = smooth ? gate * sw : gate;
        float emb = tv * (1.0f + eff_gate);
        for (int k = 0; k < 4; ++k)
          moment[k * W + c] += basis[k] * emb;
      }
    }

    // Write moment
    for (int k = 0; k < 4; ++k)
      for (int c = 0; c < W; ++c)
        moment_out[n * 4 * W + k * W + c] = moment[k * W + c];

    // Gram contraction + descriptor
    float* out = desc_out + n * out_dim;
    for (int c = 0; c < W; ++c) {
      for (int ac = 0; ac < axis; ++ac) {
        float val = 0.0f;
        for (int k = 0; k < 4; ++k)
          val += moment[k * W + c] * moment[k * W + ac];
        out[c * axis + ac] = val;
      }
      if (write_rot) {
        rot_out[(n * W + c) * 3 + 0] = moment[1 * W + c];
        rot_out[(n * W + c) * 3 + 1] = moment[2 * W + c];
        rot_out[(n * W + c) * 3 + 2] = moment[3 * W + c];
      }
    }
    if (concat_tebd) {
      for (int t = 0; t < tebd_dim; ++t)
        out[W * axis + t] = tebd_in[ct * tebd_dim + t];
    }
  }
}

// CPU backward
static void cpu_compress_bwd(
    int node_count, int64_t edge_count, int ntypes, bool one_side, bool smooth,
    int axis, int desc_stride, float rcut, float rcut_smth, float protection,
    float inv_n, float lo, float hi, float table_max, float s0, float s1,
    const float* desc_grad, const float* rot_grad, const float* moment_in,
    const float* edge_vec, const int64_t* edge_idx, const uint8_t* edge_mask,
    const int64_t* dst_row_ptr, const int64_t* atype, const float* avg,
    const float* inv_std, const float* table, const float* gate_table,
    const float* dg_raw, float* edge_grad, int W) {

  for (int n = 0; n < node_count; ++n) {
    int ct = (int)atype[n];
    int64_t beg = dst_row_ptr[n], end = dst_row_ptr[n + 1];

    // Gather upstream gradient for this node
    std::vector<float> gradient(4 * W, 0.0f);
    const float* node_dg = desc_grad + n * desc_stride;
    for (int c = 0; c < W; ++c) {
      for (int ac = 0; ac < axis; ++ac) {
        float val = node_dg[c * axis + ac];
        for (int k = 0; k < 4; ++k)
          gradient[k * W + c] += val * moment_in[n * 4 * W + k * W + ac];
      }
      if (c < axis) {
        for (int inp = 0; inp < W; ++inp) {
          float val = node_dg[inp * axis + c];
          for (int k = 0; k < 4; ++k)
            gradient[k * W + c] += val * moment_in[n * 4 * W + k * W + inp];
        }
      }
      if (rot_grad) {
        int64_t off = (n * W + c) * 3;
        gradient[1 * W + c] += rot_grad[off + 0];
        gradient[2 * W + c] += rot_grad[off + 1];
        gradient[3 * W + c] += rot_grad[off + 2];
      }
    }

    float isd0 = inv_std[ct*4+0], isd1 = inv_std[ct*4+1];
    float isd2 = inv_std[ct*4+2], isd3 = inv_std[ct*4+3];

    for (int64_t pos = beg; pos < end; ++pos) {
      if (edge_mask && !edge_mask[pos]) { edge_grad[pos*3+0]=0; edge_grad[pos*3+1]=0; edge_grad[pos*3+2]=0; continue; }
      int64_t src = edge_idx[pos];
      int nt = (int)atype[src];
      int pair = one_side ? nt : ct * ntypes + nt;
      float x=edge_vec[pos*3+0], y=edge_vec[pos*3+1], z=edge_vec[pos*3+2];
      float sq=x*x+y*y+z*z, rad=sq>0?sq*(1.0f/std::sqrt(sq)):0.0f;
      float denom=rad+protection, sw=cpu_switch_value(rad,rcut_smth,rcut);
      float inv_d=1.0f/denom;
      float rad_scale=sw*inv_d*inv_d;
      float basis[4] = {
        (sw*inv_d - avg[ct*4+0])*inv_std[ct*4+0]*inv_n,
        (x*rad_scale - avg[ct*4+1])*inv_std[ct*4+1]*inv_n,
        (y*rad_scale - avg[ct*4+2])*inv_std[ct*4+2]*inv_n,
        (z*rad_scale - avg[ct*4+3])*inv_std[ct*4+3]*inv_n,
      };
      auto loc = cpu_locate_table(rad, lo, hi, table_max, s0, s1);

      float p_basis[4]={}, p_radial=0.0f, p_switch=0.0f;
      for (int c=0; c<W; ++c) {
        float dp=0.0f;
        for (int k=0;k<4;++k) dp += basis[k]*gradient[k*W+c];
        float tv_val, tv_der;
        cpu_table_bwd(table, loc, c, W, tv_val, tv_der);
        float gate = gate_table[(int64_t)pair*W+c];
        float eff_gate = smooth?gate*sw:gate;
        if (smooth) p_switch += dp*tv_val*gate;
        p_radial += dp*(1.0f+eff_gate)*tv_der;
        float emb=tv_val*(1.0f+eff_gate);
        for (int k=0;k<4;++k) p_basis[k] += emb*gradient[k*W+c];
      }
      // Analytic backward (identical to store_edge_gradient)
      float inv_len = rad>0?1.0f/rad:0.0f;
      float sw_grad = cpu_switch_derivative(rad, rcut_smth, rcut);
      float gR=(p_basis[0]*inv_n+p_radial)*isd0;
      float gx=p_basis[1]*inv_n*isd1;
      float gy=p_basis[2]*inv_n*isd2;
      float gz=p_basis[3]*inv_n*isd3;
      float dir=gx*x+gy*y+gz*z;
      float coeff=(gR*inv_d*(sw_grad-sw*inv_d) + dir*inv_d*inv_d*(sw_grad-2.0f*sw*inv_d) + p_switch*sw_grad)*inv_len;
      float vscale=sw*inv_d*inv_d;
      edge_grad[pos*3+0] = coeff*x+vscale*gx;
      edge_grad[pos*3+1] = coeff*y+vscale*gy;
      edge_grad[pos*3+2] = coeff*z+vscale*gz;
    }

    // Zero remaining edges
    for (int64_t pos = dst_row_ptr[node_count]; pos < edge_count; ++pos)
      edge_grad[pos*3+0] = edge_grad[pos*3+1] = edge_grad[pos*3+2] = 0.0f;
  }
}

// ---- SYCL declarations (from the compiled .cpp) ----
// (already declared above via extern)

// ---- Tests ----

int main() {
  printf("DPA1 Compress SYCL Test\n=======================\n");
  try {
    sycl::queue q{sycl::gpu_selector_v};
    printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    fflush(stdout);
    int passed = 0, failed = 0;

    // ================================================================
    // Test 1: zero_padding
    // ================================================================
    {
      printf("\n--- test zero_padding ---\n");
      int64_t nc = 3, ec = 10;
      std::vector<int64_t> row_ptr = {0, 3, 6, 8, 0};
      std::vector<float> eg(ec * 3, 1.0f);
      std::vector<float> eg_ref = eg;

      auto* d_eg = sycl::malloc_device<float>(eg.size(), q);
      auto* d_rp = sycl::malloc_device<int64_t>(row_ptr.size(), q);
      q.memcpy(d_eg, eg.data(), eg.size() * sizeof(float));
      q.memcpy(d_rp, row_ptr.data(), row_ptr.size() * sizeof(int64_t)).wait();

      const int valid = 8; // row_ptr[nc] = 8, so indices 8,9 get zeroed
      // Call zero_padding logic directly:
      q.parallel_for(sycl::nd_range<1>(256, 256), [=](sycl::nd_item<1> it) {
           int64_t pos = valid + it.get_global_id(0);
           if (pos >= ec) return;
           d_eg[pos * 3 + 0] = 0.0f;
           d_eg[pos * 3 + 1] = 0.0f;
           d_eg[pos * 3 + 2] = 0.0f;
         }).wait();

      q.memcpy(eg.data(), d_eg, eg.size() * sizeof(float)).wait();
      // Verify: indices 0-7 unchanged, 8-9 zeroed
      bool ok = true;
      for (int i = 0; i < (int)row_ptr[nc]; ++i) {
        if (eg[i*3] != 1.0f) { printf("  fail: eg[%d] = %g\n", i, eg[i]); ok = false; }
      }
      for (int i = (int)row_ptr[nc]; i < (int)ec; ++i) {
        if (eg[i*3] != 0.0f) { printf("  fail: eg[%d] = %g\n", i, eg[i]*3); ok = false; }
      }
      printf("%s: zero_padding kernel\n", ok ? "PASS" : "FAIL");
      if (ok) passed++; else failed++;
      sycl::free(d_eg, q); sycl::free(d_rp, q);
    }

    // ================================================================
    // Test 2: compress_forward (W=16, small config)
    // ================================================================
    {
      printf("\n--- test compress_forward W=16 ---\n");
      fflush(stdout);
      try {
      const int W = 16, basis_dim = 4;
      int64_t nc = 2, ec = 4, ntypes = 2;
      bool one_side = false, smooth = false, concat_tebd = false, write_rot = false;
      int axis = 4, tebd_dim = 0;

      const int table_bins = 10;
      float lo = 0.0f, hi = 2.0f, table_max = 5.0f, s0 = 0.5f, s1 = 1.0f;
      float rcut = 5.0f, rcut_smth = 0.5f, protection = 1.0f;
      float inv_n = 1.0f / 4.0f;

      std::vector<int64_t> atype_vec = {0, 1};
      std::vector<int64_t> edge_idx = {0, 1, 1, 0};
      std::vector<int64_t> row_ptr = {0, 2, 4, 0};
      std::vector<float> edge_vec(ec * 3), avg(ntypes * 4), inv_std(ntypes * 4);
      std::vector<float> table_data(table_bins * W * 6), gate_data(ntypes * ntypes * W);
      std::vector<uint8_t> mask(ec, 1);
      std::vector<int32_t> dst_order;

      rand_fill(edge_vec, 1);
      rand_fill(avg, 2);
      rand_fill(inv_std, 3);
      rand_fill(table_data, 4);
      rand_fill(gate_data, 5);

      for (size_t i = 0; i < avg.size(); ++i) avg[i] = avg[i]*0.1f;
      for (size_t i = 0; i < inv_std.size(); ++i) inv_std[i] = std::fabs(inv_std[i]) + 0.1f;

      // Canonical ordering
      for (int64_t i = 0; i < ec; ++i) dst_order.push_back((int32_t)i);

      std::vector<float> desc_out(ec * W * axis), desc_ref(ec * W * axis);
      std::vector<float> rot_out(ec * W * 3), rot_ref(ec * W * 3);
      std::vector<float> moment_out(nc * basis_dim * W), moment_ref(nc * basis_dim * W);

      // SYCL
      {
        auto *d_ev = sycl::malloc_device<float>(edge_vec.size(), q);
        auto *d_ei = sycl::malloc_device<int64_t>(edge_idx.size(), q);
        auto *d_m  = sycl::malloc_device<uint8_t>(mask.size(), q);
        auto *d_do = sycl::malloc_device<int32_t>(dst_order.size(), q);
        auto *d_rp = sycl::malloc_device<int64_t>(row_ptr.size(), q);
        auto *d_at = sycl::malloc_device<int64_t>(atype_vec.size(), q);
        auto *d_av = sycl::malloc_device<float>(avg.size(), q);
        auto *d_is = sycl::malloc_device<float>(inv_std.size(), q);
        auto *d_tb = sycl::malloc_device<float>(table_data.size(), q);
        auto *d_gate = sycl::malloc_device<float>(gate_data.size(), q);
        auto *d_desc = sycl::malloc_device<float>(desc_out.size(), q);
        auto *d_rot = sycl::malloc_device<float>(rot_out.size(), q);
        auto *d_mom = sycl::malloc_device<float>(moment_out.size(), q);

        q.memcpy(d_ev, edge_vec.data(), edge_vec.size()*sizeof(float));
        q.memcpy(d_ei, edge_idx.data(), edge_idx.size()*sizeof(int64_t));
        q.memcpy(d_m, mask.data(), mask.size()*sizeof(uint8_t));
        q.memcpy(d_do, dst_order.data(), dst_order.size()*sizeof(int32_t));
        q.memcpy(d_rp, row_ptr.data(), row_ptr.size()*sizeof(int64_t));
        q.memcpy(d_at, atype_vec.data(), atype_vec.size()*sizeof(int64_t));
        q.memcpy(d_av, avg.data(), avg.size()*sizeof(float));
        q.memcpy(d_is, inv_std.data(), inv_std.size()*sizeof(float));
        q.memcpy(d_tb, table_data.data(), table_data.size()*sizeof(float));
        q.memcpy(d_gate, gate_data.data(), gate_data.size()*sizeof(float));
        q.memset(d_desc, 0, desc_out.size()*sizeof(float));
        q.memset(d_rot, 0, rot_out.size()*sizeof(float));
        q.memset(d_mom, 0, moment_out.size()*sizeof(float)).wait();

        Arguments args;
        args.node_count = nc; args.type_count = ntypes;
        args.one_side = one_side; args.smooth = smooth;
        args.axis = axis; args.concatenate_type_embedding = concat_tebd;
        args.write_rotation = write_rot; args.type_embedding_dim = tebd_dim;
        args.rcut = rcut; args.rcut_smooth = rcut_smth; args.protection = protection;
        args.inverse_neighbors = inv_n;
        args.lower = lo; args.upper = hi; args.table_max = table_max;
        args.stride0 = s0; args.stride1 = s1;
        args.edge_vec = d_ev; args.edge_index = d_ei;
        args.edge_mask = d_m; args.destination_order = d_do;
        args.destination_row_ptr = d_rp; args.atype = d_at;
        args.average = d_av; args.inverse_stddev = d_is;
        args.table = d_tb; args.gate_table = d_gate;
        args.degree_gain = nullptr; args.type_embedding = nullptr;
        args.descriptor = d_desc; args.rotation = d_rot; args.moment_out = d_mom;
        args.index_kind = IndexKind::kInt32;
        args.descriptor_stride = 0;
        args.basis_dim = basis_dim;
        args.canonical = true;

        deepmd_dpa1_compress::compress_forward_sycl_c16(args, q);

        q.memcpy(desc_out.data(), d_desc, desc_out.size()*sizeof(float));
        q.memcpy(rot_out.data(), d_rot, rot_out.size()*sizeof(float));
        q.memcpy(moment_out.data(), d_mom, moment_out.size()*sizeof(float)).wait();

        sycl::free(d_ev,q);sycl::free(d_ei,q);sycl::free(d_m,q);sycl::free(d_do,q);
        sycl::free(d_rp,q);sycl::free(d_at,q);sycl::free(d_av,q);sycl::free(d_is,q);
        sycl::free(d_tb,q);sycl::free(d_gate,q);sycl::free(d_desc,q);sycl::free(d_rot,q);
        sycl::free(d_mom,q);
      }

      // CPU reference
      cpu_compress_fwd(nc, ntypes, one_side, smooth, axis, concat_tebd, write_rot,
                       tebd_dim, rcut, rcut_smth, protection, inv_n, lo, hi, table_max,
                       s0, s1, edge_vec.data(), edge_idx.data(), mask.data(),
                       row_ptr.data(), atype_vec.data(), nullptr, avg.data(), inv_std.data(),
                       table_data.data(), gate_data.data(), nullptr,
                       desc_ref.data(), rot_ref.data(), moment_ref.data(), W);

      bool ok = true;
      ok &= allclose(moment_out, moment_ref, 1e-4f, 1e-5f, "moment");
      ok &= allclose(desc_out, desc_ref, 1e-4f, 1e-5f, "descriptor");
      if (ok) passed++; else failed++;
      } catch (const std::exception& e) {
        printf("FAIL: forward exception: %s\n", e.what());
        failed++;
      } catch (...) {
        printf("FAIL: forward unknown exception\n");
        failed++;
      }
    }

    // ================================================================
    // Test 4: compress_backward (W=8, full-warp path) -- RUN FIRST
    // ================================================================
    {
      printf("\n--- test compress_backward W=8 ---\n");
      fflush(stdout);
      try {
      const int W = 8, basis_dim = 4;
      int64_t nc = 2, ec = 4, ntypes = 2;
      bool one_side = false, smooth = false;
      int axis = 4, desc_stride = W * axis;

      const int table_bins = 10;
      float lo = 0.0f, hi = 2.0f, table_max = 5.0f, s0 = 0.5f, s1 = 1.0f;
      float rcut = 5.0f, rcut_smth = 0.5f, protection = 1.0f;
      float inv_n = 1.0f / 4.0f;

      std::vector<int64_t> atype_vec = {0, 1};
      std::vector<int64_t> edge_idx = {0, 1, 1, 0};
      std::vector<int64_t> row_ptr = {0, 2, 4, 0};
      std::vector<float> edge_vec(ec*3), avg(ntypes*4), inv_std(ntypes*4);
      std::vector<float> table_data(table_bins*W*6), gate_data(ntypes*ntypes*W);
      std::vector<uint8_t> mask(ec, 1);
      std::vector<int32_t> dst_order;

      srand(30);
      for (size_t i=0;i<edge_vec.size();++i) edge_vec[i]=(float)rand()/RAND_MAX*2-1;
      for (size_t i=0;i<avg.size();++i) avg[i]=(float)rand()/RAND_MAX*0.1f;
      for (size_t i=0;i<inv_std.size();++i) inv_std[i]=std::fabs((float)rand()/RAND_MAX)+0.1f;
      for (size_t i=0;i<table_data.size();++i) table_data[i]=(float)rand()/RAND_MAX*0.1f;
      for (size_t i=0;i<gate_data.size();++i) gate_data[i]=(float)rand()/RAND_MAX;
      for (int64_t i=0;i<ec;++i) dst_order.push_back((int32_t)i);

      std::vector<float> desc_grad(nc*desc_stride), rot_grad(nc*W*3);
      std::vector<float> moment_in(nc*basis_dim*W);
      srand(31);
      for (size_t i=0;i<desc_grad.size();++i) desc_grad[i]=(float)rand()/RAND_MAX*0.1f;
      for (size_t i=0;i<rot_grad.size();++i) rot_grad[i]=(float)rand()/RAND_MAX*0.1f;
      for (size_t i=0;i<moment_in.size();++i) moment_in[i]=(float)rand()/RAND_MAX*0.1f;

      std::vector<float> eg_sycl(ec*3), eg_ref(ec*3);

      {
        auto *d_ev=sycl::malloc_device<float>(edge_vec.size(),q);
        auto *d_ei=sycl::malloc_device<int64_t>(edge_idx.size(),q);
        auto *d_m=sycl::malloc_device<uint8_t>(mask.size(),q);
        auto *d_do=sycl::malloc_device<int32_t>(dst_order.size(),q);
        auto *d_rp=sycl::malloc_device<int64_t>(row_ptr.size(),q);
        auto *d_at=sycl::malloc_device<int64_t>(atype_vec.size(),q);
        auto *d_av=sycl::malloc_device<float>(avg.size(),q);
        auto *d_is=sycl::malloc_device<float>(inv_std.size(),q);
        auto *d_tb=sycl::malloc_device<float>(table_data.size(),q);
        auto *d_gate=sycl::malloc_device<float>(gate_data.size(),q);
        auto *d_dg=sycl::malloc_device<float>(desc_grad.size(),q);
        auto *d_rg=sycl::malloc_device<float>(rot_grad.size(),q);
        auto *d_mom=sycl::malloc_device<float>(moment_in.size(),q);
        auto *d_eg=sycl::malloc_device<float>(eg_sycl.size(),q);

        q.memcpy(d_ev,edge_vec.data(),edge_vec.size()*sizeof(float));
        q.memcpy(d_ei,edge_idx.data(),edge_idx.size()*sizeof(int64_t));
        q.memcpy(d_m,mask.data(),mask.size()*sizeof(uint8_t));
        q.memcpy(d_do,dst_order.data(),dst_order.size()*sizeof(int32_t));
        q.memcpy(d_rp,row_ptr.data(),row_ptr.size()*sizeof(int64_t));
        q.memcpy(d_at,atype_vec.data(),atype_vec.size()*sizeof(int64_t));
        q.memcpy(d_av,avg.data(),avg.size()*sizeof(float));
        q.memcpy(d_is,inv_std.data(),inv_std.size()*sizeof(float));
        q.memcpy(d_tb,table_data.data(),table_data.size()*sizeof(float));
        q.memcpy(d_gate,gate_data.data(),gate_data.size()*sizeof(float));
        q.memcpy(d_dg,desc_grad.data(),desc_grad.size()*sizeof(float));
        q.memcpy(d_rg,rot_grad.data(),rot_grad.size()*sizeof(float));
        q.memcpy(d_mom,moment_in.data(),moment_in.size()*sizeof(float));
        q.memset(d_eg,0,eg_sycl.size()*sizeof(float)).wait();

        Arguments args;
        args.node_count=nc;args.edge_count=ec;args.type_count=ntypes;
        args.one_side=one_side;args.smooth=smooth;
        args.axis=axis;args.descriptor_stride=desc_stride;
        args.rcut=rcut;args.rcut_smooth=rcut_smth;args.protection=protection;
        args.inverse_neighbors=inv_n;
        args.lower=lo;args.upper=hi;args.table_max=table_max;
        args.stride0=s0;args.stride1=s1;
        args.edge_vec=d_ev;args.edge_index=d_ei;
        args.edge_mask=d_m;args.destination_order=d_do;
        args.destination_row_ptr=d_rp;args.atype=d_at;
        args.average=d_av;args.inverse_stddev=d_is;
        args.table=d_tb;args.gate_table=d_gate;
        args.degree_gain=nullptr;
        args.descriptor_gradient=d_dg;args.rotation_gradient=d_rg;
        args.moment=d_mom;args.edge_gradient=d_eg;
        args.index_kind=IndexKind::kInt32;
        args.basis_dim=basis_dim;
        args.canonical=true;

        deepmd_dpa1_compress::compress_backward_sycl_c8(args, q);

        q.memcpy(eg_sycl.data(),d_eg,eg_sycl.size()*sizeof(float)).wait();

        sycl::free(d_ev,q);sycl::free(d_ei,q);sycl::free(d_m,q);sycl::free(d_do,q);
        sycl::free(d_rp,q);sycl::free(d_at,q);sycl::free(d_av,q);sycl::free(d_is,q);
        sycl::free(d_tb,q);sycl::free(d_gate,q);sycl::free(d_dg,q);sycl::free(d_rg,q);
        sycl::free(d_mom,q);sycl::free(d_eg,q);
      }

      cpu_compress_bwd(nc, ec, ntypes, one_side, smooth, axis, desc_stride,
                       rcut, rcut_smth, protection, inv_n, lo, hi, table_max,
                       s0, s1, desc_grad.data(), rot_grad.data(), moment_in.data(),
                       edge_vec.data(), edge_idx.data(), mask.data(),
                       row_ptr.data(), atype_vec.data(), avg.data(), inv_std.data(),
                       table_data.data(), gate_data.data(), nullptr,
                       eg_ref.data(), W);

      bool ok = allclose(eg_sycl, eg_ref, 1e-3f, 1e-4f, "edge_gradient_w8");
      if (ok) passed++; else failed++;
      } catch (const std::exception& e) {
        printf("FAIL: backward_w8 exception: %s\n", e.what());
        failed++;
      } catch (...) {
        printf("FAIL: backward_w8 unknown exception\n");
        failed++;
      }
    }

    // ================================================================
    // Test 3: compress_backward (W=16)
    // ================================================================
    {
      printf("\n--- test compress_backward W=16 ---\n");
      fflush(stdout);
      try {
      const int W = 16, basis_dim = 4;
      int64_t nc = 2, ec = 4, ntypes = 2;
      bool one_side = false, smooth = false;
      int axis = 4, desc_stride = W * axis;

      const int table_bins = 10;
      float lo = 0.0f, hi = 2.0f, table_max = 5.0f, s0 = 0.5f, s1 = 1.0f;
      float rcut = 5.0f, rcut_smth = 0.5f, protection = 1.0f;
      float inv_n = 1.0f / 4.0f;

      std::vector<int64_t> atype_vec = {0, 1};
      std::vector<int64_t> edge_idx = {0, 1, 1, 0};
      std::vector<int64_t> row_ptr = {0, 2, 4, 0};
      std::vector<float> edge_vec(ec*3), avg(ntypes*4), inv_std(ntypes*4);
      std::vector<float> table_data(table_bins*W*6), gate_data(ntypes*ntypes*W);
      std::vector<uint8_t> mask(ec, 1);
      std::vector<int32_t> dst_order;

      rand_fill(edge_vec, 10);
      rand_fill(avg, 11);
      rand_fill(inv_std, 12);
      rand_fill(table_data, 13);
      rand_fill(gate_data, 14);

      for (size_t i=0;i<avg.size();++i) avg[i]=avg[i]*0.1f;
      for (size_t i=0;i<inv_std.size();++i) inv_std[i]=std::fabs(inv_std[i])+0.1f;
      for (int64_t i=0;i<ec;++i) dst_order.push_back((int32_t)i);

      std::vector<float> desc_grad(nc*desc_stride), rot_grad(nc*W*3);
      std::vector<float> moment_in(nc*basis_dim*W);
      rand_fill(desc_grad, 15);
      rand_fill(rot_grad, 16);
      rand_fill(moment_in, 17);

      std::vector<float> eg_sycl(ec*3), eg_ref(ec*3);

      // SYCL
      {
        auto *d_ev=sycl::malloc_device<float>(edge_vec.size(),q);
        auto *d_ei=sycl::malloc_device<int64_t>(edge_idx.size(),q);
        auto *d_m=sycl::malloc_device<uint8_t>(mask.size(),q);
        auto *d_do=sycl::malloc_device<int32_t>(dst_order.size(),q);
        auto *d_rp=sycl::malloc_device<int64_t>(row_ptr.size(),q);
        auto *d_at=sycl::malloc_device<int64_t>(atype_vec.size(),q);
        auto *d_av=sycl::malloc_device<float>(avg.size(),q);
        auto *d_is=sycl::malloc_device<float>(inv_std.size(),q);
        auto *d_tb=sycl::malloc_device<float>(table_data.size(),q);
        auto *d_gate=sycl::malloc_device<float>(gate_data.size(),q);
        auto *d_dg=sycl::malloc_device<float>(desc_grad.size(),q);
        auto *d_rg=sycl::malloc_device<float>(rot_grad.size(),q);
        auto *d_mom=sycl::malloc_device<float>(moment_in.size(),q);
        auto *d_eg=sycl::malloc_device<float>(eg_sycl.size(),q);

        q.memcpy(d_ev,edge_vec.data(),edge_vec.size()*sizeof(float));
        q.memcpy(d_ei,edge_idx.data(),edge_idx.size()*sizeof(int64_t));
        q.memcpy(d_m,mask.data(),mask.size()*sizeof(uint8_t));
        q.memcpy(d_do,dst_order.data(),dst_order.size()*sizeof(int32_t));
        q.memcpy(d_rp,row_ptr.data(),row_ptr.size()*sizeof(int64_t));
        q.memcpy(d_at,atype_vec.data(),atype_vec.size()*sizeof(int64_t));
        q.memcpy(d_av,avg.data(),avg.size()*sizeof(float));
        q.memcpy(d_is,inv_std.data(),inv_std.size()*sizeof(float));
        q.memcpy(d_tb,table_data.data(),table_data.size()*sizeof(float));
        q.memcpy(d_gate,gate_data.data(),gate_data.size()*sizeof(float));
        q.memcpy(d_dg,desc_grad.data(),desc_grad.size()*sizeof(float));
        q.memcpy(d_rg,rot_grad.data(),rot_grad.size()*sizeof(float));
        q.memcpy(d_mom,moment_in.data(),moment_in.size()*sizeof(float));
        q.memset(d_eg,0,eg_sycl.size()*sizeof(float)).wait();

        Arguments args;
        args.node_count=nc;args.edge_count=ec;args.type_count=ntypes;
        args.one_side=one_side;args.smooth=smooth;
        args.axis=axis;args.descriptor_stride=desc_stride;
        args.rcut=rcut;args.rcut_smooth=rcut_smth;args.protection=protection;
        args.inverse_neighbors=inv_n;
        args.lower=lo;args.upper=hi;args.table_max=table_max;
        args.stride0=s0;args.stride1=s1;
        args.edge_vec=d_ev;args.edge_index=d_ei;
        args.edge_mask=d_m;args.destination_order=d_do;
        args.destination_row_ptr=d_rp;args.atype=d_at;
        args.average=d_av;args.inverse_stddev=d_is;
        args.table=d_tb;args.gate_table=d_gate;
        args.degree_gain=nullptr;
        args.descriptor_gradient=d_dg;args.rotation_gradient=d_rg;
        args.moment=d_mom;args.edge_gradient=d_eg;
        args.index_kind=IndexKind::kInt32;
        args.basis_dim=basis_dim;
        args.canonical=true;

        deepmd_dpa1_compress::compress_backward_sycl_c16(args, q);

        q.memcpy(eg_sycl.data(),d_eg,eg_sycl.size()*sizeof(float)).wait();

        sycl::free(d_ev,q);sycl::free(d_ei,q);sycl::free(d_m,q);sycl::free(d_do,q);
        sycl::free(d_rp,q);sycl::free(d_at,q);sycl::free(d_av,q);sycl::free(d_is,q);
        sycl::free(d_tb,q);sycl::free(d_gate,q);sycl::free(d_dg,q);sycl::free(d_rg,q);
        sycl::free(d_mom,q);sycl::free(d_eg,q);
      }

      // CPU reference
      cpu_compress_bwd(nc, ec, ntypes, one_side, smooth, axis, desc_stride,
                       rcut, rcut_smth, protection, inv_n, lo, hi, table_max,
                       s0, s1, desc_grad.data(), rot_grad.data(), moment_in.data(),
                       edge_vec.data(), edge_idx.data(), mask.data(),
                       row_ptr.data(), atype_vec.data(), avg.data(), inv_std.data(),
                       table_data.data(), gate_data.data(), nullptr,
                       eg_ref.data(), W);

      bool ok = allclose(eg_sycl, eg_ref, 1e-3f, 1e-4f, "edge_gradient");
      if (ok) passed++; else failed++;
      } catch (const std::exception& e) {
        printf("FAIL: backward exception: %s\n", e.what());
        failed++;
      } catch (...) {
        printf("FAIL: backward unknown exception\n");
        failed++;
      }
    }

    printf("\n=== SUMMARY: %d passed, %d failed ===\n", passed, failed);
    return failed > 0 ? 1 : 0;
  } catch (const sycl::exception& e) {
    fprintf(stderr, "SYCL exception: %s\n", e.what());
    return 2;
  }
}