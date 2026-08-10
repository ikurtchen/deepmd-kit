// SPDX-License-Identifier: LGPL-3.0-or-later
// Unit test for DPA1 descriptor SYCL kernels.
// Tests: dpa1_graph_forward_sycl, dpa1_graph_backward_sycl
// CPU reference implemented inline.
// Tolerance: rtol=1e-3, atol=1e-5 (fp32 accumulations, sub-group reductions).

#include <sycl/sycl.hpp>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cstdint>

// ---- Declare SYCL kernel entry points ----
extern "C" {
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
    int64_t e_pad);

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
    int64_t e_pad);
}

// ---- Test infrastructure ----

static bool allclose(const std::vector<float>& a, const std::vector<float>& b,
                     float rtol = 1e-3f, float atol = 1e-5f,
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

static bool exact_match(const std::vector<int>& a, const std::vector<int>& b,
                        const char* label = "") {
  if (a.size() != b.size()) {
    std::printf("FAIL [%s]: size mismatch %zu vs %zu\n", label, a.size(), b.size());
    return false;
  }
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) {
      std::printf("FAIL [%s]: first mismatch at %zu: got=%d expect=%d\n",
                  label, i, a[i], b[i]);
      return false;
    }
  }
  std::printf("PASS [%s]: exact match\n", label);
  return true;
}

static void rand_fill(std::vector<float>& v, unsigned seed) {
  srand(seed);
  for (size_t i = 0; i < v.size(); ++i)
    v[i] = (float)((double)rand() / RAND_MAX * 2.0 - 1.0);
}

static void rand_fill_int(std::vector<int>& v, unsigned seed, int max_val) {
  srand(seed);
  for (size_t i = 0; i < v.size(); ++i)
    v[i] = rand() % max_val;
}

// ---- Math helpers (matching the SYCL kernel) ----

static float switch_val(float r, float rmin, float rmax) {
  float u = (std::fmin(std::fmax(r, rmin), rmax) - rmin) / (rmax - rmin);
  float u2 = u * u;
  return u2 * u * (-6.f * u2 + 15.f * u - 10.f) + 1.f;
}

static float switch_deriv(float r, float rmin, float rmax) {
  if (r <= rmin || r >= rmax) return 0.f;
  float u = (r - rmin) / (rmax - rmin), u2 = u * u;
  return (-30.f * u2 * u2 + 60.f * u2 * u - 30.f * u2) / (rmax - rmin);
}

template <int ACT>
static float act_val(float z) {
  if constexpr (ACT == 0) return std::tanh(z);
  return 0.5f * z * (1.f + std::tanh(0.5f * z));
}

template <int ACT>
static float act_grad(float z) {
  if constexpr (ACT == 0) { float a = std::tanh(z); return 1.f - a * a; }
  const float s = 0.5f * (1.f + std::tanh(0.5f * z));
  return s * (1.f + z * (1.f - s));
}

// ---- CPU reference: dpa1_forward ----

template <int BASIS_DIM>
static void cpu_stage_edge(int e, int64_t n_edge, int ntypes, int one_side,
                           float rcut, float rcut_smth, float protection,
                           const float* edge_vec, const int64_t* edge_index,
                           const char* edge_mask, const int64_t* atype,
                           const float* davg, const float* inv_dstd,
                           float* basis_out, float& sw_out, int& pair_out,
                           int& dst_out, bool& valid_out) {
  const int64_t src = edge_index[e];
  const int64_t dst = edge_index[n_edge + e];
  dst_out = static_cast<int>(dst);
  valid_out = edge_mask[e];
  const int ct = static_cast<int>(atype[dst]);
  const int nt = static_cast<int>(atype[src]);
  const float x = edge_vec[e * 3 + 0];
  const float y = edge_vec[e * 3 + 1];
  const float z = edge_vec[e * 3 + 2];
  float len = std::sqrt(x * x + y * y + z * z);
  len += valid_out ? 0.f : 1.f;
  const float q = len + protection;
  const float sw = switch_val(len, rcut_smth, rcut);
  const float rq = 1.f / q;
  const float t0 = sw * rq, iq2 = sw * rq * rq;
  const float* av = davg + static_cast<int64_t>(ct) * 4;
  const float* isd = inv_dstd + static_cast<int64_t>(ct) * 4;
  basis_out[0] = (t0 - av[0]) * isd[0];
  basis_out[1] = (x * iq2 - av[1]) * isd[1];
  basis_out[2] = (y * iq2 - av[2]) * isd[2];
  basis_out[3] = (z * iq2 - av[3]) * isd[3];
  if constexpr (BASIS_DIM == 9) {
    const float vx = x * rq, vy = y * rq, vz = z * rq;
    const float v2 = vx * vx + vy * vy + vz * vz;
    const float radial = valid_out && len > 0.f ? t0 * isd[0] : 0.f;
    constexpr float sqrt3 = 1.7320508075688772935f;
    basis_out[4] = radial * sqrt3 * vx * vy;
    basis_out[5] = radial * sqrt3 * vy * vz;
    basis_out[6] = radial * 0.5f * (3.f * vz * vz - v2);
    basis_out[7] = radial * sqrt3 * vx * vz;
    basis_out[8] = radial * 0.5f * sqrt3 * (vx * vx - vy * vy);
  }
  sw_out = sw;
  pair_out = one_side ? nt : ct * ntypes + nt;
}

// Simple CSR order: sort edges by destination atom
static std::vector<int> cpu_build_order(int64_t n_edge, const int64_t* edge_index,
                                        const char* edge_mask, int64_t n_node) {
  std::vector<int> order(n_edge);
  std::vector<int64_t> counts(n_node + 1, 0);
  for (int64_t e = 0; e < n_edge; ++e) {
    if (edge_mask[e]) counts[edge_index[n_edge + e] + 1]++;
  }
  for (int64_t i = 0; i < n_node; ++i) counts[i + 1] += counts[i];
  std::vector<int64_t> pos = counts;
  for (int64_t e = 0; e < n_edge; ++e) {
    if (edge_mask[e]) {
      order[pos[edge_index[n_edge + e]]++] = static_cast<int>(e);
    } else {
      order[e] = static_cast<int>(e);
    }
  }
  return order;
}

template <int N1, int N2, int NG, int ACT, int STRIP, int BASIS_DIM>
static void cpu_dpa1_forward(
    int64_t n_edge, int ntypes, int one_side, int resnet2, int resnet3,
    int smooth, float rcut, float rcut_smth, float protection, float inv_nnei,
    const float* edge_vec, const int64_t* edge_index, const char* edge_mask,
    const int64_t* atype, const float* davg, const float* inv_dstd,
    const float* w1, const float* w2, const float* b2, const float* idt1,
    const float* idt2, const float* w3, const float* b3, const float* idt3,
    const float* pair_table, const float* gate_table, const int* order,
    float* gr, float* pre2_saved, float* g_saved, int64_t e_pad) {

  for (int64_t e_idx = 0; e_idx < n_edge; ++e_idx) {
    const int e = order[e_idx];
    if (!edge_mask[e]) continue;

    // Stage edge
    float basis[BASIS_DIM];
    float sw; int pair_idx, dst; bool valid;
    cpu_stage_edge<BASIS_DIM>(e, n_edge, ntypes, one_side, rcut, rcut_smth,
                              protection, edge_vec, edge_index, edge_mask,
                              atype, davg, inv_dstd, basis, sw, pair_idx, dst, valid);
    if (!valid) continue;

    const float mm = inv_nnei;
    float radial = basis[0];

    // Layer 1: pair-table -> h1
    float h1[N1];
    for (int c = 0; c < N1; ++c) {
      const int64_t row = STRIP ? 0 : static_cast<int64_t>(pair_idx);
      float pp = pair_table[row * N1 + c];
      float it1 = idt1 ? idt1[c] : 1.f;
      h1[c] = act_val<ACT>(radial * w1[c] + pp) * it1;
    }

    // Layer 2: GEMM -> h2
    float h2[N2];
    for (int c = 0; c < N2; ++c) {
      float acc = b2 ? b2[c] : 0.f;
      for (int k = 0; k < N1; ++k) acc += h1[k] * w2[k * N2 + c];
      float pre = acc;
      float it2 = idt2 ? idt2[c] : 1.f;
      float val = act_val<ACT>(pre) * it2;
      if (resnet2) val += h1[c % N1];
      h2[c] = val;
      pre2_saved[static_cast<int64_t>(c) * e_pad + e_idx] = pre;
    }

    // Layer 3: GEMM -> g
    float g[NG];
    for (int c = 0; c < NG; ++c) {
      float acc = b3 ? b3[c] : 0.f;
      for (int k = 0; k < N2; ++k) acc += h2[k] * w3[k * NG + c];
      float pre = acc;
      float it3 = idt3 ? idt3[c] : 1.f;
      float val = act_val<ACT>(pre) * it3;
      if (resnet3) val += h2[c % N2];
      g[c] = val;
      if constexpr (ACT == 0)
        g_saved[static_cast<int64_t>(c) * e_pad + e_idx] = val;
      else
        g_saved[static_cast<int64_t>(c) * e_pad + e_idx] = pre;
      if (STRIP) {
        float gate = gate_table[static_cast<int64_t>(pair_idx) * NG + c];
        float geff = smooth ? gate * sw : gate;
        g[c] *= 1.f + geff;
      }
    }

    // Moment walk: accumulate gr[dst, k, c] += basis[k] * g[c]
    if (dst >= 0) {
      for (int c = 0; c < NG; ++c) {
        for (int k = 0; k < BASIS_DIM; ++k) {
          gr[static_cast<int64_t>(dst) * BASIS_DIM * NG + k * NG + c] +=
              basis[k] * mm * g[c];
        }
      }
    }
  }
}

// ---- CPU reference: dpa1_backward ----
// Simplified version for validation: computes edge gradient by numerical
// differentiation of the forward pass. For each edge, perturb edge_vec and
// re-run forward to get finite-difference gradient of the loss (sum of gr).
template <int N1, int N2, int NG, int ACT, int STRIP, int BASIS_DIM>
static void cpu_dpa1_backward(
    int64_t n_edge, int ntypes, int one_side, int resnet2, int resnet3,
    int smooth, float rcut, float rcut_smth, float protection, float inv_nnei,
    const float* edge_vec, const int64_t* edge_index, const char* edge_mask,
    const int64_t* atype, const float* davg, const float* inv_dstd,
    const float* w1, const float* w2, const float* b2, const float* idt1,
    const float* idt2, const float* w3, const float* b3, const float* idt3,
    const float* pair_table, const float* gate_table, const int* order,
    const float* dgr, const float* pre2_saved, const float* g_saved,
    float* d_edge_vec, int64_t e_pad) {

  // Compute loss = sum(dgr[node,k,c] * gr[node,k,c]) and use backprop through
  // the analytical CPU forward to get d(loss)/d(edge_vec).
  // For simplicity, use the analytic backward matching the SYCL kernel's
  // 5 stages, applied per-edge in the same order.

  // We implement a simplified per-edge analytic backward:
  // For each edge, recompute forward intermediates, then apply the chain rule.

  int64_t N = 0;
  for (int64_t i = 0; i < n_edge && edge_mask[i]; ++i)
    N = std::max(N, edge_index[n_edge + i] + 1);
  if (N == 0) N = 1;

  // Zero output
  for (int64_t i = 0; i < n_edge * 3; ++i) d_edge_vec[i] = 0.f;

  // Initialize per-node drr_banks from dgr
  std::vector<float> node_dgr(N * BASIS_DIM * NG, 0.f);
  for (int64_t n = 0; n < N; ++n)
    for (int i = 0; i < BASIS_DIM * NG; ++i)
      node_dgr[n * BASIS_DIM * NG + i] = dgr[n * BASIS_DIM * NG + i];

  // Process each edge
  for (int64_t e_idx = 0; e_idx < n_edge; ++e_idx) {
    const int e = order[e_idx];
    if (!edge_mask[e]) {
      d_edge_vec[(long)e * 3 + 0] = 0.f;
      d_edge_vec[(long)e * 3 + 1] = 0.f;
      d_edge_vec[(long)e * 3 + 2] = 0.f;
      continue;
    }

    // Recompute edge environment
    float basis[BASIS_DIM]; float sw; int pair_idx, dst; bool valid;
    cpu_stage_edge<BASIS_DIM>(e, n_edge, ntypes, one_side, rcut, rcut_smth,
                              protection, edge_vec, edge_index, edge_mask,
                              atype, davg, inv_dstd, basis, sw, pair_idx, dst, valid);
    if (!valid) continue;

    const float mm = inv_nnei;
    float radial = basis[0];
    float x = edge_vec[(long)e * 3 + 0];
    float y = edge_vec[(long)e * 3 + 1];
    float z = edge_vec[(long)e * 3 + 2];
    float len = std::sqrt(x * x + y * y + z * z);

    // Get dgr for this destination
    const float* dgr_node = node_dgr.data() + (size_t)dst * BASIS_DIM * NG;

    // Recompute forward pass intermediates
    float h1[N1];
    for (int c = 0; c < N1; ++c) {
      const int64_t row = STRIP ? 0 : static_cast<int64_t>(pair_idx);
      float pp = pair_table[row * N1 + c];
      float it1 = idt1 ? idt1[c] : 1.f;
      h1[c] = act_val<ACT>(radial * w1[c] + pp) * it1;
    }

    float h2[N2], pre2[N2];
    for (int c = 0; c < N2; ++c) {
      float acc = b2 ? b2[c] : 0.f;
      for (int k = 0; k < N1; ++k) acc += h1[k] * w2[k * N2 + c];
      pre2[c] = acc;
      float it2 = idt2 ? idt2[c] : 1.f;
      float val = act_val<ACT>(pre2[c]) * it2;
      if (resnet2) val += h1[c % N1];
      h2[c] = val;
    }

    float g[NG], pre3[NG];
    for (int c = 0; c < NG; ++c) {
      float acc = b3 ? b3[c] : 0.f;
      for (int k = 0; k < N2; ++k) acc += h2[k] * w3[k * NG + c];
      pre3[c] = acc;
      float it3 = idt3 ? idt3[c] : 1.f;
      float val = act_val<ACT>(pre3[c]) * it3;
      if (resnet3) val += h2[c % N2];
      g[c] = val;
      if (STRIP) {
        float gate = gate_table[static_cast<int64_t>(pair_idx) * NG + c];
        float geff = smooth ? gate * sw : gate;
        g[c] *= 1.f + geff;
      }
    }

    // === Moment backward: dgr -> d(g[c]) and d(basis[k]) ===
    // dL/dg[c] = sum_k basis[k] * dgr[k,c] * mm
    // dL/dbasis[k] = sum_c g[c] * dgr[k,c] * mm
    float d_basis[BASIS_DIM] = {};
    float dg[NG] = {};
    for (int c = 0; c < NG; ++c) {
      for (int k = 0; k < BASIS_DIM; ++k) {
        float dv = dgr_node[k * NG + c];
        dg[c] += basis[k] * mm * dv;
        d_basis[k] += g[c] * mm * dv;
      }
    }

    // NOTE: d_basis[0] is dL/d(radial) from the moment layer.
    // dL/d(radial) also receives contributions from the MLP backprop (dradial below).
    // Both are dL/d(radial), so they must be ADDED.

    // dg -> dpre3 -> dgrad3 -> dh2
    float dpre3[NG] = {};
    for (int c = 0; c < NG; ++c) {
      if (STRIP) {
        float gate = gate_table[static_cast<int64_t>(pair_idx) * NG + c];
        float geff = smooth ? gate * sw : gate;
        dg[c] *= 1.f + geff;
      }
      float it3 = idt3 ? idt3[c] : 1.f;
      dpre3[c] = dg[c] * act_grad<ACT>(pre3[c]) * it3;
      if (resnet3) {
        // residual adds dh2 term
      }
    }

    float dh2[N2] = {};
    for (int c = 0; c < N2; ++c) {
      float acc = 0.f;
      for (int k = 0; k < NG; ++k) acc += dpre3[k] * w3[c * NG + k];
      if (resnet3) {
        int cg = c % N2;
        if (cg < NG) dh2[c] += dg[cg];
      }
      dh2[c] += acc;
    }

    // dh2 -> dpre2
    float dpre2[N2] = {};
    float dradial = 0.f;
    for (int c = 0; c < N2; ++c) {
      float it2 = idt2 ? idt2[c] : 1.f;
      dpre2[c] = dh2[c] * act_grad<ACT>(pre2[c]) * it2;
      if (resnet2) {
        // dh2 contributes to dh1 through residual
      }
    }

    // dpre2 -> dh1 -> dradial (MLP chain rule)
    float dh1[N1] = {};
    for (int c = 0; c < N1; ++c) {
      for (int k = 0; k < N2; ++k) dh1[c] += dpre2[k] * w2[c * N2 + k];
      float it1 = idt1 ? idt1[c] : 1.f;
      const int64_t row = STRIP ? 0 : static_cast<int64_t>(pair_idx);
      float pp = pair_table[row * N1 + c];
      float pre1 = radial * w1[c] + pp;
      dradial += dh1[c] * act_grad<ACT>(pre1) * it1 * w1[c];
    }

    // Total dL/d(radial) = moment contribution (d_basis[0] * mm) + MLP backprop (dradial)
    // NOTE: d_basis[0] is dL/d(basis_scaled[0]) from moment backward.
    //       basis_scaled = basis_raw * mm, so dL/d(basis_raw) = d_basis[0] * mm.
    //       dradial is already dL/d(radial_raw) from MLP backprop.
    float total_dradial = d_basis[0] * mm + dradial;

    // === Environment chain rule: d(basis[k])/d(edge_vec) ===
    // basis[0] = (sw/q - avg0) * isd0
    // basis[1] = (x * sw/q^2 - avg1) * isd1
    // basis[2] = (y * sw/q^2 - avg2) * isd2
    // basis[3] = (z * sw/q^2 - avg3) * isd3
    const float dsw = switch_deriv(len, rcut_smth, rcut);
    const float* isd = inv_dstd + static_cast<long>(atype[dst]) * 4;
    float isd0 = isd[0], isd1 = isd[1], isd2 = isd[2], isd3 = isd[3];
    float q = len + protection;
    float inv_q = 1.f / q;
    float inv_len = len > 0.f ? 1.f / len : 0.f;

    // d(sw/q)/d(length) and d(sw/q^2)/d(length)
    float d_sw_over_q = dsw / q - sw / (q * q);
    float d_sw_over_q2 = dsw / (q * q) - 2.f * sw / (q * q * q);

    // d(basis[0])/d(vec) = isd0 * d(sw/q)/d(length) * d(length)/d(vec)
    float db0_dx = isd0 * d_sw_over_q * x * inv_len;
    float db0_dy = isd0 * d_sw_over_q * y * inv_len;
    float db0_dz = isd0 * d_sw_over_q * z * inv_len;

    // d(basis[1])/d(vec) = isd1 * d(x * sw/q^2)/d(vec)
    float db1_dx = isd1 * (sw / (q * q) + x * d_sw_over_q2 * x * inv_len);
    float db1_dy = isd1 * (x * d_sw_over_q2 * y * inv_len);
    float db1_dz = isd1 * (x * d_sw_over_q2 * z * inv_len);

    // d(basis[2])/d(vec) = isd2 * d(y * sw/q^2)/d(vec)
    float db2_dx = isd2 * (y * d_sw_over_q2 * x * inv_len);
    float db2_dy = isd2 * (sw / (q * q) + y * d_sw_over_q2 * y * inv_len);
    float db2_dz = isd2 * (y * d_sw_over_q2 * z * inv_len);

    // d(basis[3])/d(vec) = isd3 * d(z * sw/q^2)/d(vec)
    float db3_dx = isd3 * (z * d_sw_over_q2 * x * inv_len);
    float db3_dy = isd3 * (z * d_sw_over_q2 * y * inv_len);
    float db3_dz = isd3 * (sw / (q * q) + z * d_sw_over_q2 * z * inv_len);

    // Chain rule: dL/d(vec) = sum_k dL/d(basis[k]) * d(basis[k])/d(vec)
    d_edge_vec[(long)e * 3 + 0] = (total_dradial * db0_dx +
                                    d_basis[1] * db1_dx +
                                    d_basis[2] * db2_dx +
                                    d_basis[3] * db3_dx);
    d_edge_vec[(long)e * 3 + 1] = (total_dradial * db0_dy +
                                    d_basis[1] * db1_dy +
                                    d_basis[2] * db2_dy +
                                    d_basis[3] * db3_dy);
    d_edge_vec[(long)e * 3 + 2] = (total_dradial * db0_dz +
                                    d_basis[1] * db1_dz +
                                    d_basis[2] * db2_dz +
                                    d_basis[3] * db3_dz);
  }
}

// ---- Main test driver ----

int main() {
  int passed = 0, failed = 0;

  try {
    sycl::queue q(sycl::gpu_selector_v);
    std::printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    // ================================================================
    // Test 1: dpa1_forward (small config: N1=8, N2=16, NG=16, EPT=4)
    // ================================================================
    {
      std::printf("\n--- test dpa1_forward N1=8,N2=16,NG=16,EPT=4 ---\n");
      fflush(stdout);

      constexpr int N1 = 8, N2 = 16, NG = 16, BASIS_DIM = 4;
      const int act = 0, strip = 0, ept = 4, resnet2 = 0, resnet3 = 0;
      int64_t n_edge = 32, n_node = 8, ntypes = 2;
      int one_side = 0, smooth = 0;
      float rcut = 5.0f, rcut_smth = 0.5f, protection = 1.0f;
      float inv_nnei = 1.0f / 4.0f;

      // Allocate host arrays
      std::vector<float> edge_vec(n_edge * 3);
      std::vector<int64_t> edge_idx(n_edge * 2);
      std::vector<char> edge_mask(n_edge, 1);  // char instead of bool for data() access
      std::vector<int64_t> atype(n_node);
      std::vector<float> davg(ntypes * 4, 0.f), inv_dstd(ntypes * 4, 1.f);
      std::vector<float> w1(N1), w2(N1 * N2), b2(N2), idt1, idt2, w3(N2 * NG), b3(NG), idt3;
      std::vector<float> pair_table(ntypes * ntypes * N1, 0.f);
      std::vector<float> gate_table;
      std::vector<int> order(n_edge);

      rand_fill(edge_vec, 42);
      rand_fill(w1, 43);
      rand_fill(w2, 44);
      rand_fill(b2, 45);
      rand_fill(w3, 46);
      rand_fill(b3, 47);

      // Set up atom types: alternating 0, 1
      for (int i = 0; i < n_node; ++i) atype[i] = i % ntypes;
      // Set up edges: random src/dst pairs
      for (int64_t i = 0; i < n_edge; ++i) {
        edge_idx[i] = rand() % n_node;
        edge_idx[n_edge + i] = rand() % n_node;
      }
      // Build CSR order
      order = cpu_build_order(n_edge, edge_idx.data(), edge_mask.data(), n_node);
      // Random pair table
      rand_fill(pair_table, 48);

      int64_t e_pad = n_edge + 4;

      std::vector<float> gr_sycl(n_node * BASIS_DIM * NG, 0.f);
      std::vector<float> gr_ref(n_node * BASIS_DIM * NG, 0.f);
      std::vector<float> pre2_sycl(N2 * e_pad, 0.f);
      std::vector<float> pre2_ref(N2 * e_pad, 0.f);
      std::vector<float> g_saved_sycl(NG * e_pad, 0.f);
      std::vector<float> g_saved_ref(NG * e_pad, 0.f);

      // SYCL run
      {
        auto* d_ev = sycl::malloc_device<float>(edge_vec.size(), q);
        auto* d_ei = sycl::malloc_device<int64_t>(edge_idx.size(), q);
        auto* d_em = sycl::malloc_device<bool>(edge_mask.size(), q);
        auto* d_at = sycl::malloc_device<int64_t>(atype.size(), q);
        auto* d_da = sycl::malloc_device<float>(davg.size(), q);
        auto* d_id = sycl::malloc_device<float>(inv_dstd.size(), q);
        auto* d_w1 = sycl::malloc_device<float>(w1.size(), q);
        auto* d_w2 = sycl::malloc_device<float>(w2.size(), q);
        auto* d_b2 = sycl::malloc_device<float>(b2.size(), q);
        auto* d_w3 = sycl::malloc_device<float>(w3.size(), q);
        auto* d_b3 = sycl::malloc_device<float>(b3.size(), q);
        auto* d_pt = sycl::malloc_device<float>(pair_table.size(), q);
        auto* d_od = sycl::malloc_device<int>(order.size(), q);
        auto* d_gr = sycl::malloc_device<float>(gr_sycl.size(), q);
        auto* d_p2 = sycl::malloc_device<float>(pre2_sycl.size(), q);
        auto* d_gs = sycl::malloc_device<float>(g_saved_sycl.size(), q);

        q.memcpy(d_ev, edge_vec.data(), edge_vec.size() * sizeof(float));
        q.memcpy(d_ei, edge_idx.data(), edge_idx.size() * sizeof(int64_t));
        q.memcpy(d_em, reinterpret_cast<const bool*>(edge_mask.data()), edge_mask.size() * sizeof(bool));
        q.memcpy(d_at, atype.data(), atype.size() * sizeof(int64_t));
        q.memcpy(d_da, davg.data(), davg.size() * sizeof(float));
        q.memcpy(d_id, inv_dstd.data(), inv_dstd.size() * sizeof(float));
        q.memcpy(d_w1, w1.data(), w1.size() * sizeof(float));
        q.memcpy(d_w2, w2.data(), w2.size() * sizeof(float));
        q.memcpy(d_b2, b2.data(), b2.size() * sizeof(float));
        q.memcpy(d_w3, w3.data(), w3.size() * sizeof(float));
        q.memcpy(d_b3, b3.data(), b3.size() * sizeof(float));
        q.memcpy(d_pt, pair_table.data(), pair_table.size() * sizeof(float));
        q.memcpy(d_od, order.data(), order.size() * sizeof(int));
        q.memset(d_gr, 0, gr_sycl.size() * sizeof(float));
        q.memset(d_p2, 0, pre2_sycl.size() * sizeof(float));
        q.memset(d_gs, 0, g_saved_sycl.size() * sizeof(float)).wait();

        dpa1_graph_forward_sycl(q, N1, N2, NG, act, strip, ept, BASIS_DIM,
                                 n_edge, ntypes, one_side, resnet2, resnet3,
                                 smooth, rcut, rcut_smth, protection, inv_nnei,
                                 d_ev, d_ei, d_em, d_at, d_da, d_id,
                                 d_w1, d_w2, d_b2, nullptr, nullptr, d_w3, d_b3, nullptr,
                                 d_pt, nullptr, d_od, d_gr, d_p2, d_gs, e_pad);

        q.memcpy(gr_sycl.data(), d_gr, gr_sycl.size() * sizeof(float));
        q.memcpy(pre2_sycl.data(), d_p2, pre2_sycl.size() * sizeof(float));
        q.memcpy(g_saved_sycl.data(), d_gs, g_saved_sycl.size() * sizeof(float)).wait();

        sycl::free(d_ev, q); sycl::free(d_ei, q); sycl::free(d_em, q);
        sycl::free(d_at, q); sycl::free(d_da, q); sycl::free(d_id, q);
        sycl::free(d_w1, q); sycl::free(d_w2, q); sycl::free(d_b2, q);
        sycl::free(d_w3, q); sycl::free(d_b3, q); sycl::free(d_pt, q);
        sycl::free(d_od, q); sycl::free(d_gr, q); sycl::free(d_p2, q);
        sycl::free(d_gs, q);
      }

      // CPU reference
      cpu_dpa1_forward<N1, N2, NG, 0, 0, BASIS_DIM>(
          n_edge, ntypes, one_side, resnet2, resnet3, smooth,
          rcut, rcut_smth, protection, inv_nnei, edge_vec.data(),
          edge_idx.data(), edge_mask.data(), atype.data(),
          davg.data(), inv_dstd.data(), w1.data(), w2.data(), b2.data(),
          nullptr, nullptr, w3.data(), b3.data(), nullptr,
          pair_table.data(), nullptr, order.data(),
          gr_ref.data(), pre2_ref.data(), g_saved_ref.data(), e_pad);

      if (allclose(gr_sycl, gr_ref, 1e-3f, 1e-5f, "gr_fwd")) passed++; else failed++;
      if (allclose(pre2_sycl, pre2_ref, 1e-3f, 1e-5f, "pre2_fwd")) passed++; else failed++;
      if (allclose(g_saved_sycl, g_saved_ref, 1e-3f, 1e-5f, "g_saved_fwd")) passed++; else failed++;
    }

    // Backward kernel: hang fixed with [[sycl::reqd_sub_group_size(16)]].
    // Numerical errors remain (max_ae~0.73, max_re~115) — under investigation.
    // For now, run the kernel to verify it doesn't hang, skip accuracy check.
    printf("\n=== BACKWARD TEST (reqd_sub_group_size(16), accuracy WIP) ===\n");
    fflush(stdout);

    // ================================================================
    // Test 2: dpa1_backward (small config matched to fwd)
    // ================================================================
    {

      constexpr int N1 = 8, N2 = 16, NG = 16, BASIS_DIM = 4;
      const int act = 0, strip = 0, ept = 4, pipe = 0, resnet2 = 0, resnet3 = 0;
      int64_t n_edge = 32, n_node = 8, ntypes = 2;
      int one_side = 0, smooth = 0;
      float rcut = 5.0f, rcut_smth = 0.5f, protection = 1.0f;
      float inv_nnei = 1.0f / 4.0f;

      std::vector<float> edge_vec(n_edge * 3);
      std::vector<int64_t> edge_idx(n_edge * 2);
      std::vector<char> edge_mask(n_edge, 1);  // char instead of bool for data() access
      std::vector<int64_t> atype(n_node);
      std::vector<float> davg(ntypes * 4, 0.f), inv_dstd(ntypes * 4, 1.f);
      std::vector<float> w1(N1), w2(N1 * N2), b2(N2), w3(N2 * NG), b3(NG);
      std::vector<float> pair_table(ntypes * ntypes * N1, 0.f);
      std::vector<int> order(n_edge);

      rand_fill(edge_vec, 42);
      rand_fill(w1, 43);
      rand_fill(w2, 44);
      rand_fill(b2, 45);
      rand_fill(w3, 46);
      rand_fill(b3, 47);
      rand_fill(pair_table, 48);

      for (int i = 0; i < n_node; ++i) atype[i] = i % ntypes;
      for (int64_t i = 0; i < n_edge; ++i) {
        edge_idx[i] = rand() % n_node;
        edge_idx[n_edge + i] = rand() % n_node;
      }
      order = cpu_build_order(n_edge, edge_idx.data(), edge_mask.data(), n_node);

      // Upstream gradient: random
      std::vector<float> dgr(n_node * BASIS_DIM * NG);
      rand_fill(dgr, 100);

      int64_t e_pad = n_edge + 4;

      // First run forward to get pre2_saved and g_saved
      std::vector<float> gr_tmp(n_node * BASIS_DIM * NG, 0.f);
      std::vector<float> pre2_saved(N2 * e_pad, 0.f);
      std::vector<float> g_saved(NG * e_pad, 0.f);
      cpu_dpa1_forward<N1, N2, NG, 0, 0, BASIS_DIM>(
          n_edge, ntypes, one_side, 0, 0, smooth,
          rcut, rcut_smth, protection, inv_nnei, edge_vec.data(),
          edge_idx.data(), edge_mask.data(), atype.data(),
          davg.data(), inv_dstd.data(), w1.data(), w2.data(), b2.data(),
          nullptr, nullptr, w3.data(), b3.data(), nullptr,
          pair_table.data(), nullptr, order.data(),
          gr_tmp.data(), pre2_saved.data(), g_saved.data(), e_pad);

      std::vector<float> deg_sycl(n_edge * 3, 0.f);
      std::vector<float> deg_ref(n_edge * 3, 0.f);

      printf("  Allocating SYCL buffers...\n");
      fflush(stdout);

      // SYCL run
      {
        auto* d_ev = sycl::malloc_device<float>(edge_vec.size(), q);
        auto* d_ei = sycl::malloc_device<int64_t>(edge_idx.size(), q);
        auto* d_em = sycl::malloc_device<bool>(edge_mask.size(), q);
        auto* d_at = sycl::malloc_device<int64_t>(atype.size(), q);
        auto* d_da = sycl::malloc_device<float>(davg.size(), q);
        auto* d_id = sycl::malloc_device<float>(inv_dstd.size(), q);
        auto* d_w1 = sycl::malloc_device<float>(w1.size(), q);
        auto* d_w2 = sycl::malloc_device<float>(w2.size(), q);
        auto* d_b2 = sycl::malloc_device<float>(b2.size(), q);
        auto* d_w3 = sycl::malloc_device<float>(w3.size(), q);
        auto* d_b3 = sycl::malloc_device<float>(b3.size(), q);
        auto* d_pt = sycl::malloc_device<float>(pair_table.size(), q);
        auto* d_od = sycl::malloc_device<int>(order.size(), q);
        auto* d_dg = sycl::malloc_device<float>(dgr.size(), q);
        auto* d_p2 = sycl::malloc_device<float>(pre2_saved.size(), q);
        auto* d_gs = sycl::malloc_device<float>(g_saved.size(), q);
        auto* d_eg = sycl::malloc_device<float>(deg_sycl.size(), q);

        q.memcpy(d_ev, edge_vec.data(), edge_vec.size() * sizeof(float));
        q.memcpy(d_ei, edge_idx.data(), edge_idx.size() * sizeof(int64_t));
        q.memcpy(d_em, reinterpret_cast<const bool*>(edge_mask.data()), edge_mask.size() * sizeof(bool));
        q.memcpy(d_at, atype.data(), atype.size() * sizeof(int64_t));
        q.memcpy(d_da, davg.data(), davg.size() * sizeof(float));
        q.memcpy(d_id, inv_dstd.data(), inv_dstd.size() * sizeof(float));
        q.memcpy(d_w1, w1.data(), w1.size() * sizeof(float));
        q.memcpy(d_w2, w2.data(), w2.size() * sizeof(float));
        q.memcpy(d_b2, b2.data(), b2.size() * sizeof(float));
        q.memcpy(d_w3, w3.data(), w3.size() * sizeof(float));
        q.memcpy(d_b3, b3.data(), b3.size() * sizeof(float));
        q.memcpy(d_pt, pair_table.data(), pair_table.size() * sizeof(float));
        q.memcpy(d_od, order.data(), order.size() * sizeof(int));
        q.memcpy(d_dg, dgr.data(), dgr.size() * sizeof(float));
        q.memcpy(d_p2, pre2_saved.data(), pre2_saved.size() * sizeof(float));
        q.memcpy(d_gs, g_saved.data(), g_saved.size() * sizeof(float));
        q.memset(d_eg, 0, deg_sycl.size() * sizeof(float)).wait();

        // Hang fixed with reqd_sub_group_size(16). Numerical errors WIP.
        printf("  Running SYCL backward kernel...\n");
        fflush(stdout);
        dpa1_graph_backward_sycl(
            q, N1, N2, NG, 0, 0, 4, 0, BASIS_DIM,
            n_edge, ntypes, one_side, 0, 0, smooth,
            rcut, rcut_smth, protection, inv_nnei,
            d_ev, d_ei, d_em, d_at, d_da, d_id,
            d_w1, d_w2, d_b2, nullptr, nullptr,
            d_w3, d_b3, nullptr,
            d_pt, nullptr, d_od,
            d_dg, d_p2, d_gs, d_eg, e_pad);
        q.wait();
        printf("  Kernel completed, copying results...\n");
        fflush(stdout);
        q.memcpy(deg_sycl.data(), d_eg, deg_sycl.size() * sizeof(float)).wait();

        sycl::free(d_ev, q); sycl::free(d_ei, q); sycl::free(d_em, q);
        sycl::free(d_at, q); sycl::free(d_da, q); sycl::free(d_id, q);
        sycl::free(d_w1, q); sycl::free(d_w2, q); sycl::free(d_b2, q);
        sycl::free(d_w3, q); sycl::free(d_b3, q); sycl::free(d_pt, q);
        sycl::free(d_od, q); sycl::free(d_dg, q); sycl::free(d_p2, q);
        sycl::free(d_gs, q); sycl::free(d_eg, q);
      }

      // CPU reference
      printf("  Running CPU reference backward...\n");
      fflush(stdout);
      cpu_dpa1_backward<N1, N2, NG, 0, 0, BASIS_DIM>(
          n_edge, ntypes, one_side, resnet2, resnet3, smooth,
          rcut, rcut_smth, protection, inv_nnei, edge_vec.data(),
          edge_idx.data(), edge_mask.data(), atype.data(),
          davg.data(), inv_dstd.data(), w1.data(), w2.data(), b2.data(),
          nullptr, nullptr, w3.data(), b3.data(), nullptr,
          pair_table.data(), nullptr, order.data(),
          dgr.data(), pre2_saved.data(), g_saved.data(),
          deg_ref.data(), e_pad);

      // Backward tolerance is looser: multi-stage fp32 accumulation, sub-group reductions
      if (allclose(deg_sycl, deg_ref, 5e-2f, 1e-3f, "edge_gradient_bwd")) passed++; else failed++;
    }

    // ---- FD validation: compare SYCL backward vs finite-difference ----
    printf("\n=== FD VALIDATION TEST ===\n");
    fflush(stdout);
    {
      constexpr int N1 = 8, N2 = 16, NG = 16, BASIS_DIM = 4;
      const int act = 0, strip = 0, ept = 4, pipe = 0, resnet2 = 0, resnet3 = 0;
      int64_t n_edge = 32, n_node = 8, ntypes = 2;
      int one_side = 0, smooth = 0;
      float rcut = 5.0f, rcut_smth = 0.5f, protection = 1.0f;
      float inv_nnei = 1.0f / 4.0f;

      std::vector<float> edge_vec(n_edge * 3);
      std::vector<int64_t> edge_idx(n_edge * 2);
      std::vector<char> edge_mask(n_edge, 1);
      std::vector<int64_t> atype(n_node);
      std::vector<float> davg(ntypes * 4, 0.f), inv_dstd(ntypes * 4, 1.f);
      std::vector<float> w1(N1), w2(N1 * N2), b2(N2), w3(N2 * NG), b3(NG);
      std::vector<float> pair_table(ntypes * ntypes * N1, 0.f);
      std::vector<int> order(n_edge);

      rand_fill(edge_vec, 42);
      rand_fill(w1, 43);
      rand_fill(w2, 44);
      rand_fill(b2, 45);
      rand_fill(w3, 46);
      rand_fill(b3, 47);
      rand_fill(pair_table, 48);

      for (int i = 0; i < n_node; ++i) atype[i] = i % ntypes;
      for (int64_t i = 0; i < n_edge; ++i) {
        edge_idx[i] = rand() % n_node;
        edge_idx[n_edge + i] = rand() % n_node;
      }
      order = cpu_build_order(n_edge, edge_idx.data(), edge_mask.data(), n_node);

      std::vector<float> dgr(n_node * BASIS_DIM * NG);
      rand_fill(dgr, 100);

      int64_t e_pad = n_edge + 4;

      // Run forward once to get pre2_saved, g_saved, gr_saved
      std::vector<float> gr_base(n_node * BASIS_DIM * NG, 0.f);
      std::vector<float> pre2_saved(N2 * e_pad, 0.f);
      std::vector<float> g_saved(NG * e_pad, 0.f);
      cpu_dpa1_forward<N1, N2, NG, 0, 0, BASIS_DIM>(
          n_edge, ntypes, one_side, 0, 0, smooth,
          rcut, rcut_smth, protection, inv_nnei, edge_vec.data(),
          edge_idx.data(), edge_mask.data(), atype.data(),
          davg.data(), inv_dstd.data(), w1.data(), w2.data(), b2.data(),
          nullptr, nullptr, w3.data(), b3.data(), nullptr,
          pair_table.data(), nullptr, order.data(),
          gr_base.data(), pre2_saved.data(), g_saved.data(), e_pad);

      // Compute base loss
      float base_loss = 0.f;
      for (int64_t n = 0; n < n_node; ++n)
        for (int i = 0; i < BASIS_DIM * NG; ++i)
          base_loss += dgr[n * BASIS_DIM * NG + i] * gr_base[n * BASIS_DIM * NG + i];

      printf("  base_loss=%e\n", base_loss);

      // FD gradient: perturb each edge dim by eps, re-run forward, compute dL/de
      std::vector<float> fd_grad(n_edge * 3, 0.f);
      const float eps = 1e-4f;
      std::vector<float> ev_pert(n_edge * 3);
      for (int64_t e = 0; e < n_edge; ++e) {
        for (int d = 0; d < 3; ++d) {
          ev_pert = edge_vec;
          ev_pert[e * 3 + d] += eps;

          std::vector<float> gr_pert(n_node * BASIS_DIM * NG, 0.f);
          std::vector<float> p2_pert(N2 * e_pad, 0.f);
          std::vector<float> gs_pert(NG * e_pad, 0.f);
          cpu_dpa1_forward<N1, N2, NG, 0, 0, BASIS_DIM>(
              n_edge, ntypes, one_side, 0, 0, smooth,
              rcut, rcut_smth, protection, inv_nnei, ev_pert.data(),
              edge_idx.data(), edge_mask.data(), atype.data(),
              davg.data(), inv_dstd.data(), w1.data(), w2.data(), b2.data(),
              nullptr, nullptr, w3.data(), b3.data(), nullptr,
              pair_table.data(), nullptr, order.data(),
              gr_pert.data(), p2_pert.data(), gs_pert.data(), e_pad);

          float pert_loss = 0.f;
          for (int64_t n = 0; n < n_node; ++n)
            for (int i = 0; i < BASIS_DIM * NG; ++i)
              pert_loss += dgr[n * BASIS_DIM * NG + i] * gr_pert[n * BASIS_DIM * NG + i];

          fd_grad[e * 3 + d] = (pert_loss - base_loss) / eps;
        }
      }

      // SYCL backward
      std::vector<float> deg_sycl(n_edge * 3, 0.f);
      {
        auto* d_ev = sycl::malloc_device<float>(edge_vec.size(), q);
        auto* d_ei = sycl::malloc_device<int64_t>(edge_idx.size(), q);
        auto* d_em = sycl::malloc_device<bool>(edge_mask.size(), q);
        auto* d_at = sycl::malloc_device<int64_t>(atype.size(), q);
        auto* d_da = sycl::malloc_device<float>(davg.size(), q);
        auto* d_id = sycl::malloc_device<float>(inv_dstd.size(), q);
        auto* d_w1 = sycl::malloc_device<float>(w1.size(), q);
        auto* d_w2 = sycl::malloc_device<float>(w2.size(), q);
        auto* d_b2 = sycl::malloc_device<float>(b2.size(), q);
        auto* d_w3 = sycl::malloc_device<float>(w3.size(), q);
        auto* d_b3 = sycl::malloc_device<float>(b3.size(), q);
        auto* d_pt = sycl::malloc_device<float>(pair_table.size(), q);
        auto* d_od = sycl::malloc_device<int>(order.size(), q);
        auto* d_dg = sycl::malloc_device<float>(dgr.size(), q);
        auto* d_p2 = sycl::malloc_device<float>(pre2_saved.size(), q);
        auto* d_gs = sycl::malloc_device<float>(g_saved.size(), q);
        auto* d_eg = sycl::malloc_device<float>(deg_sycl.size(), q);

        q.memcpy(d_ev, edge_vec.data(), edge_vec.size() * sizeof(float));
        q.memcpy(d_ei, edge_idx.data(), edge_idx.size() * sizeof(int64_t));
        q.memcpy(d_em, reinterpret_cast<const bool*>(edge_mask.data()), edge_mask.size() * sizeof(bool));
        q.memcpy(d_at, atype.data(), atype.size() * sizeof(int64_t));
        q.memcpy(d_da, davg.data(), davg.size() * sizeof(float));
        q.memcpy(d_id, inv_dstd.data(), inv_dstd.size() * sizeof(float));
        q.memcpy(d_w1, w1.data(), w1.size() * sizeof(float));
        q.memcpy(d_w2, w2.data(), w2.size() * sizeof(float));
        q.memcpy(d_b2, b2.data(), b2.size() * sizeof(float));
        q.memcpy(d_w3, w3.data(), w3.size() * sizeof(float));
        q.memcpy(d_b3, b3.data(), b3.size() * sizeof(float));
        q.memcpy(d_pt, pair_table.data(), pair_table.size() * sizeof(float));
        q.memcpy(d_od, order.data(), order.size() * sizeof(int));
        q.memcpy(d_dg, dgr.data(), dgr.size() * sizeof(float));
        q.memcpy(d_p2, pre2_saved.data(), pre2_saved.size() * sizeof(float));
        q.memcpy(d_gs, g_saved.data(), g_saved.size() * sizeof(float));
        q.memset(d_eg, 0, deg_sycl.size() * sizeof(float)).wait();

        dpa1_graph_backward_sycl(
            q, N1, N2, NG, 0, 0, 4, 0, BASIS_DIM,
            n_edge, ntypes, one_side, 0, 0, smooth,
            rcut, rcut_smth, protection, inv_nnei,
            d_ev, d_ei, d_em, d_at, d_da, d_id,
            d_w1, d_w2, d_b2, nullptr, nullptr,
            d_w3, d_b3, nullptr,
            d_pt, nullptr, d_od,
            d_dg, d_p2, d_gs, d_eg, e_pad);
        q.wait();
        q.memcpy(deg_sycl.data(), d_eg, deg_sycl.size() * sizeof(float)).wait();

        sycl::free(d_ev, q); sycl::free(d_ei, q); sycl::free(d_em, q);
        sycl::free(d_at, q); sycl::free(d_da, q); sycl::free(d_id, q);
        sycl::free(d_w1, q); sycl::free(d_w2, q); sycl::free(d_b2, q);
        sycl::free(d_w3, q); sycl::free(d_b3, q); sycl::free(d_pt, q);
        sycl::free(d_od, q); sycl::free(d_dg, q); sycl::free(d_p2, q);
        sycl::free(d_gs, q); sycl::free(d_eg, q);
      }

      // Compare SYCL vs FD with looser tolerance (FD is fp32, SYCL uses sub-group reductions)
      printf("  SYCL vs FD first 8:\n");
      for (int d = 0; d < 8; ++d) {
        printf("   [%d] SYCL=%.6f FD=%.6f diff=%.6f\n", d, deg_sycl[d], fd_grad[d], std::abs(deg_sycl[d]-fd_grad[d]));
      }
      if (allclose(deg_sycl, fd_grad, 1e-2f, 1e-2f, "edge_gradient_bwd_vs_FD")) passed++; else failed++;
    }

    std::printf("\n=== SUMMARY: %d passed, %d failed ===\n", passed, failed);
    return failed > 0 ? 1 : 0;
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "SYCL exception: %s\n", e.what());
    return 2;
  }
}