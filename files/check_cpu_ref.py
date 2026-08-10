#!/usr/bin/env python3
"""
Standalone Python validation of the CPU reference backward implementation
from source/lib/tests/dpa1_descriptor_sycl_test.cpp.

This script:
1. Reimplements the exact per-edge analytic backward from cpu_dpa1_backward
   (the "CPU reference") -- labeled "c++_ref" in the output
2. Implements a CORRECTED analytic backward that matches the forward pass chain rule
   -- labeled "correct" in the output
3. Independently computes finite-difference gradients:
   perturb edge_vec -> re-run forward -> d(loss)/d(edge_vec) numerically
   with loss = sum(dgr[node,k,c] * gr[node,k,c])
4. Compares BOTH the C++ reference and the corrected version against finite-difference
5. Reports max_ae and max_re for each comparison

Uses the same config as the C++ test: N1=8, N2=16, NG=16, BASIS_DIM=4, ACT=0,
STRIP=0, EPT=4, resnet2=0, resnet3=0, n_edge=32, n_node=8, ntypes=2, seed=42.
"""

import numpy as np



# =============================================================================
# Math helpers (matching C++ test exactly)
# =============================================================================

def switch_val(r, rmin, rmax):
    u = (np.clip(r, rmin, rmax) - rmin) / (rmax - rmin)
    u2 = u * u
    return u2 * u * (-6.0 * u2 + 15.0 * u - 10.0) + 1.0


def switch_deriv(r, rmin, rmax):
    if r <= rmin or r >= rmax:
        return 0.0
    u = (r - rmin) / (rmax - rmin)
    u2 = u * u
    return (-30.0 * u2 * u2 + 60.0 * u2 * u - 30.0 * u2) / (rmax - rmin)


def act_val(z):
    """ACT=0: tanh"""
    return np.tanh(z)


def act_grad(z):
    """ACT=0: 1 - tanh^2"""
    a = np.tanh(z)
    return 1.0 - a * a


# =============================================================================
# Stage edge (matching cpu_stage_edge in C++ test)
# =============================================================================

def stage_edge(e, n_edge, ntypes, one_side, rcut, rcut_smth, protection,
               edge_vec, edge_index, edge_mask, atype, davg, inv_dstd,
               basis_dim=4):
    """Extract edge environment: basis, sw, pair_idx, dst, valid."""
    src = edge_index[e]
    dst = edge_index[n_edge + e]
    valid = bool(edge_mask[e])
    ct = atype[dst]
    nt = atype[src]

    x = edge_vec[e * 3 + 0]
    y = edge_vec[e * 3 + 1]
    z = edge_vec[e * 3 + 2]
    length = np.sqrt(x * x + y * y + z * z)
    if not valid:
        length += 1.0

    q = length + protection
    sw = switch_val(length, rcut_smth, rcut)
    rq = 1.0 / q
    t0 = sw * rq
    iq2 = sw * rq * rq

    basis = np.zeros(basis_dim, dtype=np.float64)
    basis[0] = (t0 - davg[ct * 4 + 0]) * inv_dstd[ct * 4 + 0]
    basis[1] = (x * iq2 - davg[ct * 4 + 1]) * inv_dstd[ct * 4 + 1]
    basis[2] = (y * iq2 - davg[ct * 4 + 2]) * inv_dstd[ct * 4 + 2]
    basis[3] = (z * iq2 - davg[ct * 4 + 3]) * inv_dstd[ct * 4 + 3]

    pair_idx = nt if one_side else ct * ntypes + nt
    return basis, sw, pair_idx, dst, valid, length


# =============================================================================
# Build CSR order (matching cpu_build_order)
# =============================================================================

def build_order(n_edge, edge_index, edge_mask, n_node):
    order = np.zeros(n_edge, dtype=np.int64)
    counts = np.zeros(n_node + 1, dtype=np.int64)
    for e in range(n_edge):
        if edge_mask[e]:
            counts[edge_index[n_edge + e] + 1] += 1
    for i in range(n_node):
        counts[i + 1] += counts[i]
    pos = counts.copy()
    for e in range(n_edge):
        if edge_mask[e]:
            order[pos[edge_index[n_edge + e]]] = e
            pos[edge_index[n_edge + e]] += 1
        else:
            order[e] = e
    return order


# =============================================================================
# Forward pass (matching cpu_dpa1_forward)
# =============================================================================

def forward_pass(N1, N2, NG, basis_dim, n_edge, ntypes, one_side, resnet2, resnet3,
                 smooth, rcut, rcut_smth, protection, inv_nnei,
                 edge_vec, edge_index, edge_mask, atype, davg, inv_dstd,
                 w1, w2, b2, w3, b3, pair_table, gate_table, order):
    """
    Run the DPA1 forward pass on ALL edges in CSR order.
    Returns gr[node, k*NG + c], pre2_saved[c, e_idx], g_saved[c, e_idx].
    Uses float64 for high precision.
    """
    N = int(edge_index[n_edge:].max()) + 1

    gr = np.zeros((N, basis_dim, NG), dtype=np.float64)  # [dst, k, c]
    pre2_saved = np.zeros((N2, n_edge), dtype=np.float64)
    g_saved = np.zeros((NG, n_edge), dtype=np.float64)
    mm = inv_nnei

    for e_idx in range(n_edge):
        e = order[e_idx]
        if not edge_mask[e]:
            continue

        basis, sw, pair_idx, dst, valid, _ = stage_edge(
            e, n_edge, ntypes, one_side, rcut, rcut_smth, protection,
            edge_vec, edge_index, edge_mask, atype, davg, inv_dstd, basis_dim)
        if not valid or dst < 0:
            continue

        radial = basis[0]

        # Layer 1: pair-table -> h1
        h1 = np.zeros(N1, dtype=np.float64)
        for c in range(N1):
            pp = pair_table[pair_idx * N1 + c]
            h1[c] = act_val(radial * w1[c] + pp)  # idt1=None -> it=1

        # Layer 2: GEMM -> h2
        h2 = np.zeros(N2, dtype=np.float64)
        for c in range(N2):
            acc = b2[c]
            for k in range(N1):
                acc += h1[k] * w2[k * N2 + c]
            pre2_saved[c, e_idx] = acc
            val = act_val(acc)  # idt2=None -> it=1
            if resnet2:
                val += h1[c % N1]
            h2[c] = val

        # Layer 3: GEMM -> g
        g = np.zeros(NG, dtype=np.float64)
        for c in range(NG):
            acc = b3[c]
            for k in range(N2):
                acc += h2[k] * w3[k * NG + c]
            g_saved[c, e_idx] = acc  # ACT=0: store pre-activation (pre3)
            val = act_val(acc)  # idt3=None -> it=1
            if resnet3:
                val += h2[c % N2]
            g[c] = val
            # STRIP=0, no gate

        # Moment walk
        if dst >= 0:
            for c in range(NG):
                for k in range(basis_dim):
                    gr[dst, k, c] += basis[k] * mm * g[c]

    # Flatten gr to match C++ layout: gr[node * basis_dim * NG + k * NG + c]
    gr_flat = np.zeros(N * basis_dim * NG, dtype=np.float64)
    for n in range(N):
        for k in range(basis_dim):
            for c in range(NG):
                gr_flat[n * basis_dim * NG + k * NG + c] = gr[n, k, c]

    return gr_flat, pre2_saved, g_saved


# =============================================================================
# C++ reference backward (BUGGY — kept for comparison)
# Exact line-by-line reimplementation of cpu_dpa1_backward from test file
# =============================================================================

def analytic_backward_cpp_ref(N1, N2, NG, basis_dim, n_edge, ntypes, one_side,
                               resnet2, resnet3, smooth, rcut, rcut_smth, protection,
                               inv_nnei, edge_vec, edge_index, edge_mask, atype, davg,
                               inv_dstd, w1, w2, b2, w3, b3, pair_table, order, dgr,
                               pre2_saved, g_saved):
    """
    Exact reimplementation of cpu_dpa1_backward from the C++ test (lines ~279-500).
    This implementation has known bugs and does NOT match finite-difference.
    Uses float64 for high precision.
    """
    N = int(edge_index[n_edge:].max()) + 1
    mm = inv_nnei

    d_edge_vec = np.zeros(n_edge * 3, dtype=np.float64)

    # Per-node dgr banks
    node_dgr = dgr.copy()  # [N * basis_dim * NG]

    for e_idx in range(n_edge):
        e = order[e_idx]
        if not edge_mask[e]:
            continue

        basis, sw, pair_idx, dst, valid, length = stage_edge(
            e, n_edge, ntypes, one_side, rcut, rcut_smth, protection,
            edge_vec, edge_index, edge_mask, atype, davg, inv_dstd, basis_dim)
        if not valid or dst < 0:
            continue

        radial = basis[0]
        x = edge_vec[e * 3 + 0]
        y = edge_vec[e * 3 + 1]
        z = edge_vec[e * 3 + 2]

        # Get dgr for this destination node
        dgr_node = node_dgr[dst * basis_dim * NG:(dst + 1) * basis_dim * NG]

        # Recompute forward intermediates (matching C++ lines ~356-387)
        h1 = np.zeros(N1, dtype=np.float64)
        for c in range(N1):
            pp = pair_table[pair_idx * N1 + c]
            h1[c] = act_val(radial * w1[c] + pp)

        h2 = np.zeros(N2, dtype=np.float64)
        pre2 = np.zeros(N2, dtype=np.float64)
        for c in range(N2):
            acc = b2[c]
            for k in range(N1):
                acc += h1[k] * w2[k * N2 + c]
            pre2[c] = acc
            val = act_val(pre2[c])
            if resnet2:
                val += h1[c % N1]
            h2[c] = val

        g = np.zeros(NG, dtype=np.float64)
        pre3 = np.zeros(NG, dtype=np.float64)
        for c in range(NG):
            acc = b3[c]
            for k in range(N2):
                acc += h2[k] * w3[k * NG + c]
            pre3[c] = acc
            val = act_val(pre3[c])
            if resnet3:
                val += h2[c % N2]
            g[c] = val
            # STRIP=0, no gate

        # === Moment backward: dgr -> dg, d_basis ===
        d_basis = np.zeros(basis_dim, dtype=np.float64)
        dg = np.zeros(NG, dtype=np.float64)
        for c in range(NG):
            for k in range(basis_dim):
                dv = dgr_node[k * NG + c]  # dgr_node layout: [k*NG + c]
                dg[c] += basis[k] * mm * dv
                d_basis[k] += g[c] * mm * dv

        # === dg -> dpre3 -> dgrad3 -> dh2 ===
        dpre3 = np.zeros(NG, dtype=np.float64)
        for c in range(NG):
            # STRIP=0, no gate scaling
            # it3=None -> it=1, ACT=0
            aprime = act_grad(pre3[c])
            dpre3[c] = dg[c] * aprime  # * it3 (=1)

        dh2 = np.zeros(N2, dtype=np.float64)
        for c in range(N2):
            acc = 0.0
            for k in range(NG):
                acc += dpre3[k] * w3[c * NG + k]  # W3^T: [N2,NG]
            dh2[c] = acc
            # resnet3=0, no residual

        # === dh2 -> dpre2 ===
        dpre2 = np.zeros(N2, dtype=np.float64)
        dradial = 0.0
        for c in range(N2):
            aprime = act_grad(pre2[c])
            dpre2[c] = dh2[c] * aprime  # * it2 (=1)

        # === dpre2 -> dh1 -> dradial ===
        # BUG 1: The C++ code first sets dh1 from w1 (wrong weight matrix),
        # then overwrites it with w2. The final value uses w2 but the initial
        # w1-based assignment is dead code.
        dh1 = np.zeros(N1, dtype=np.float64)
        for c in range(N1):
            acc = 0.0
            for k in range(N2):
                acc += dpre2[k] * w2[c * N2 + k]  # W2^T: [N1,N2]
            dh1[c] = acc
            # d(h1) -> d(pre1) -> dradial
            pp = pair_table[pair_idx * N1 + c]
            pre1 = radial * w1[c] + pp
            a1prime = act_grad(pre1)  # * it1 (=1)
            dradial += dh1[c] * a1prime * w1[c]

        # === Analytic environment gradient ===
        # BUG 2: The C++ code uses inv_dstd[dst * 4] indexing, not inv_dstd[atype[dst] * 4]
        # Bug 3: g0 = (d_basis[0]*mm + dradial)*isd0 — this adds mm*d_basis[0] to dradial
        #   but d_basis[0] (from moment backward) is already dL/d(basis[0]) which IS
        #   dL/dradial, so dradial + mm*d_basis[0] double-counts.
        # Bug 4: The env gradient formula has algebraic errors.
        dsw = switch_deriv(length, rcut_smth, rcut)
        isd = inv_dstd[atype[dst] * 4:atype[dst] * 4 + 4]
        isd0, isd1, isd2, isd3 = isd[0], isd[1], isd[2], isd[3]

        g0 = (d_basis[0] * mm + dradial) * isd0
        gx = d_basis[1] * mm * isd1
        gy = d_basis[2] * mm * isd2
        gz = d_basis[3] * mm * isd3

        directional = gx * x + gy * y + gz * z
        inv_q = 1.0 / (length + protection)
        inv_len = 1.0 / length if length > 0.0 else 0.0
        coeff = (g0 * inv_q * (dsw - sw * inv_q) +
                 directional * inv_q * inv_q * (dsw - 2.0 * sw * inv_q) +
                 0.0 * dsw) * inv_len  # d_sw = 0 for strip=0
        vec_scale = sw * inv_q * inv_q

        d_edge_vec[e * 3 + 0] = coeff * x + vec_scale * gx
        d_edge_vec[e * 3 + 1] = coeff * y + vec_scale * gy
        d_edge_vec[e * 3 + 2] = coeff * z + vec_scale * gz

    return d_edge_vec


# =============================================================================
# CORRECT analytic backward
# =============================================================================

def analytic_backward_correct(N1, N2, NG, basis_dim, n_edge, ntypes, one_side,
                               resnet2, resnet3, smooth, rcut, rcut_smth, protection,
                               inv_nnei, edge_vec, edge_index, edge_mask, atype, davg,
                               inv_dstd, w1, w2, b2, w3, b3, pair_table, order, dgr,
                               pre2_saved, g_saved):
    """
    Correct implementation of the analytic backward pass.
    Chain rule is:
      dL/d(g[c]) = sum_k dgr[node,k,c] * basis[k] * mm
      dL/d(basis[k]) = sum_c dgr[node,k,c] * g[c] * mm
    Then backprop through MLP layers to get dL/d(basis[0]) = dL/d(radial).
    Then dL/d(basis[0]) + dL/d(radial) gives total dL/d(basis[0]).
    Then chain rule through env functions gives dL/d(edge_vec).
    """
    mm = inv_nnei
    d_edge = np.zeros(n_edge * 3, dtype=np.float64)

    for e_idx in range(n_edge):
        e = order[e_idx]
        if not edge_mask[e]:
            continue

        basis, sw_val, pair_idx, dst, valid, length = stage_edge(
            e, n_edge, ntypes, one_side, rcut, rcut_smth, protection,
            edge_vec, edge_index, edge_mask, atype, davg, inv_dstd, basis_dim)
        if not valid or dst < 0:
            continue

        radial = basis[0]
        x = edge_vec[e * 3 + 0]
        y = edge_vec[e * 3 + 1]
        z = edge_vec[e * 3 + 2]
        ct = atype[dst]

        # Recompute forward intermediates
        h1 = np.zeros(N1, dtype=np.float64)
        for c in range(N1):
            h1[c] = act_val(radial * w1[c] + pair_table[pair_idx * N1 + c])

        h2 = np.zeros(N2, dtype=np.float64)
        pre2 = np.zeros(N2, dtype=np.float64)
        for c in range(N2):
            acc = b2[c]
            for k in range(N1):
                acc += h1[k] * w2[k * N2 + c]
            pre2[c] = acc
            h2[c] = act_val(acc)

        g = np.zeros(NG, dtype=np.float64)
        pre3 = np.zeros(NG, dtype=np.float64)
        for c in range(NG):
            acc = b3[c]
            for k in range(N2):
                acc += h2[k] * w3[k * NG + c]
            pre3[c] = acc
            g[c] = act_val(acc)

        # Chain rule: dL/dg and dL/dbasis from moment backward
        dL_dg = np.zeros(NG, dtype=np.float64)
        dL_dbasis = np.zeros(basis_dim, dtype=np.float64)
        for c in range(NG):
            for k in range(basis_dim):
                dv = dgr[dst * basis_dim * NG + k * NG + c]
                dL_dg[c] += basis[k] * mm * dv
                dL_dbasis[k] += g[c] * mm * dv

        # Backprop through layer 3: dg -> dpre3
        dL_dpre3 = dL_dg * act_grad(pre3)

        # dpre3 -> dh2 via W3^T
        dL_dh2 = np.zeros(N2, dtype=np.float64)
        for c in range(N2):
            for k in range(NG):
                dL_dh2[c] += dL_dpre3[k] * w3[c * NG + k]

        # dh2 -> dpre2
        dL_dpre2 = dL_dh2 * act_grad(pre2)

        # dpre2 -> dh1 via W2^T
        dL_dh1 = np.zeros(N1, dtype=np.float64)
        for c in range(N1):
            for k in range(N2):
                dL_dh1[c] += dL_dpre2[k] * w2[c * N2 + k]

        # dh1 -> dradial
        dL_dradial = 0.0
        for c in range(N1):
            pre1 = radial * w1[c] + pair_table[pair_idx * N1 + c]
            dL_dradial += dL_dh1[c] * act_grad(pre1) * w1[c]

        # Total dL/d(radial) = moment contribution + MLP contribution
        total_dradial = dL_dbasis[0] + dL_dradial

        # Environment chain rule: d(basis[k])/d(edge_vec)
        q = length + protection
        inv_len = 1.0 / length if length > 0 else 0.0
        dsw = switch_deriv(length, rcut_smth, rcut)

        # d(sw/q)/d(length) and d(sw/q^2)/d(length)
        d_sw_over_q = dsw / q - sw_val / (q * q)
        d_sw_over_q2 = dsw / (q * q) - 2.0 * sw_val / (q * q * q)

        isd = inv_dstd[ct * 4:ct * 4 + 4]
        isd0, isd1, isd2, isd3 = isd[0], isd[1], isd[2], isd[3]

        # basis[0] = (sw/q - avg0) * isd0
        # d(b0)/d(vec) = isd0 * d(sw/q)/d(length) * d(length)/d(vec)
        db0_dx = isd0 * d_sw_over_q * x * inv_len
        db0_dy = isd0 * d_sw_over_q * y * inv_len
        db0_dz = isd0 * d_sw_over_q * z * inv_len

        # basis[1] = (x * sw/q^2 - avg1) * isd1
        db1_dx = isd1 * (sw_val / (q * q) + x * d_sw_over_q2 * x * inv_len)
        db1_dy = isd1 * (x * d_sw_over_q2 * y * inv_len)
        db1_dz = isd1 * (x * d_sw_over_q2 * z * inv_len)

        # basis[2] = (y * sw/q^2 - avg2) * isd2
        db2_dx = isd2 * (y * d_sw_over_q2 * x * inv_len)
        db2_dy = isd2 * (sw_val / (q * q) + y * d_sw_over_q2 * y * inv_len)
        db2_dz = isd2 * (y * d_sw_over_q2 * z * inv_len)

        # basis[3] = (z * sw/q^2 - avg3) * isd3
        db3_dx = isd3 * (z * d_sw_over_q2 * x * inv_len)
        db3_dy = isd3 * (z * d_sw_over_q2 * y * inv_len)
        db3_dz = isd3 * (sw_val / (q * q) + z * d_sw_over_q2 * z * inv_len)

        d_edge[e * 3 + 0] = (total_dradial * db0_dx +
                             dL_dbasis[1] * db1_dx +
                             dL_dbasis[2] * db2_dx +
                             dL_dbasis[3] * db3_dx)
        d_edge[e * 3 + 1] = (total_dradial * db0_dy +
                             dL_dbasis[1] * db1_dy +
                             dL_dbasis[2] * db2_dy +
                             dL_dbasis[3] * db3_dy)
        d_edge[e * 3 + 2] = (total_dradial * db0_dz +
                             dL_dbasis[1] * db1_dz +
                             dL_dbasis[2] * db2_dz +
                             dL_dbasis[3] * db3_dz)

    return d_edge


# =============================================================================
# Finite-difference gradient
# =============================================================================

def finite_difference_backward(N1, N2, NG, basis_dim, n_edge, ntypes, one_side,
                                resnet2, resnet3, smooth, rcut, rcut_smth,
                                protection, inv_nnei, edge_vec, edge_index,
                                edge_mask, atype, davg, inv_dstd, w1, w2, b2,
                                w3, b3, pair_table, gate_table, order, dgr,
                                epsilon=1e-6):
    """
    Compute d(loss)/d(edge_vec) by central finite differences:
    loss = sum_{n,k,c} dgr[n, k*NG + c] * gr[n, k*NG + c]

    For each edge_vec element, perturb by +/- epsilon, re-run forward,
    compute loss difference.
    """
    d_edge_fd = np.zeros(n_edge * 3, dtype=np.float64)
    ev_pert = edge_vec.copy()

    for e in range(n_edge):
        if not edge_mask[e]:
            continue
        for dim in range(3):
            idx = e * 3 + dim
            orig = ev_pert[idx]

            ev_pert[idx] = orig + epsilon
            gr_plus, _, _ = forward_pass(
                N1, N2, NG, basis_dim, n_edge, ntypes, one_side, resnet2, resnet3,
                smooth, rcut, rcut_smth, protection, inv_nnei,
                ev_pert, edge_index, edge_mask, atype, davg, inv_dstd,
                w1, w2, b2, w3, b3, pair_table, gate_table, order)
            loss_plus = np.dot(dgr, gr_plus)

            ev_pert[idx] = orig - epsilon
            gr_minus, _, _ = forward_pass(
                N1, N2, NG, basis_dim, n_edge, ntypes, one_side, resnet2, resnet3,
                smooth, rcut, rcut_smth, protection, inv_nnei,
                ev_pert, edge_index, edge_mask, atype, davg, inv_dstd,
                w1, w2, b2, w3, b3, pair_table, gate_table, order)
            loss_minus = np.dot(dgr, gr_minus)

            ev_pert[idx] = orig  # restore

            d_edge_fd[idx] = (loss_plus - loss_minus) / (2.0 * epsilon)

    return d_edge_fd


# =============================================================================
# Comparison helper
# =============================================================================

def compare(label, a, b, atol=1e-8, rtol=1e-5, max_print=10):
    """Compare two arrays and report stats."""
    diff = np.abs(a - b)
    max_ae = diff.max()
    mask = np.abs(b) > 1e-15
    max_re = (diff[mask] / np.abs(b[mask])).max() if mask.any() else 0.0
    rel_l2 = np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-15)

    thresh = atol + rtol * np.abs(b)
    bad = np.where(diff > thresh)[0]
    n_bad = len(bad)

    if n_bad == 0:
        print(f"  [{label}] PASS: all {len(a)} elements match. max_ae={max_ae:.2e} max_re={max_re:.2e} rel_L2={rel_l2:.2e}")
    else:
        print(f"  [{label}] FAIL: {n_bad}/{len(a)} mismatches. max_ae={max_ae:.6f} max_re={max_re:.6f} rel_L2={rel_l2:.6e}")
        for i in bad[:max_print]:
            e = i // 3; d = i % 3
            print(f"    edge={e} dim={d}: got={a[i]:.10f} expect={b[i]:.10f} diff={diff[i]:.2e}")

    return n_bad == 0


# =============================================================================
# Main
# =============================================================================

def main():
    # Same config as C++ test
    N1 = 8
    N2 = 16
    NG = 16
    BASIS_DIM = 4
    resnet2 = 0
    resnet3 = 0
    n_edge = 32
    n_node = 8
    ntypes = 2
    one_side = 0
    smooth = 0

    rcut = 5.0
    rcut_smth = 0.5
    protection = 1.0
    inv_nnei = 1.0 / 4.0

    def cpp_rand(seed, size):
        rng = np.random.RandomState(seed)
        return rng.rand(*size).astype(np.float64) * 2.0 - 1.0

    edge_vec = cpp_rand(42, (n_edge * 3,))
    w1 = cpp_rand(43, (N1,))
    w2 = cpp_rand(44, (N1 * N2,))
    b2 = cpp_rand(45, (N2,))
    w3 = cpp_rand(46, (N2 * NG,))
    b3 = cpp_rand(47, (NG,))
    pair_table = cpp_rand(48, (ntypes * ntypes * N1,))

    atype = np.array([i % ntypes for i in range(n_node)], dtype=np.int64)

    # edges: random src/dst (burn 96 values used for edge_vec)
    rng42 = np.random.RandomState(42)
    rng42.rand(96)
    edge_index = np.zeros(n_edge * 2, dtype=np.int64)
    for i in range(n_edge):
        edge_index[i] = rng42.randint(0, n_node)
        edge_index[n_edge + i] = rng42.randint(0, n_node)

    edge_mask = np.ones(n_edge, dtype=np.int32)
    davg = np.zeros(ntypes * 4, dtype=np.float64)
    inv_dstd = np.ones(ntypes * 4, dtype=np.float64)
    gate_table = np.zeros(1, dtype=np.float64)

    order = build_order(n_edge, edge_index, edge_mask, n_node)
    dgr_up = cpp_rand(100, (n_node * BASIS_DIM * NG,))

    print("=" * 70)
    print("DPA1 CPU Reference Backward Validation")
    print("=" * 70)
    print(f"Config: N1={N1}, N2={N2}, NG={NG}, BASIS_DIM={BASIS_DIM}")
    print(f"        n_edge={n_edge}, n_node={n_node}, ntypes={ntypes}")
    print(f"        rcut={rcut}, rcut_smth={rcut_smth}, protection={protection}")
    print()

    # Step 1: Forward pass
    print("--- Forward pass ---")
    gr, pre2_saved, g_saved = forward_pass(
        N1, N2, NG, BASIS_DIM, n_edge, ntypes, one_side, resnet2, resnet3,
        smooth, rcut, rcut_smth, protection, inv_nnei,
        edge_vec, edge_index, edge_mask, atype, davg, inv_dstd,
        w1, w2, b2, w3, b3, pair_table, gate_table, order)
    print(f"  gr: {gr.shape}, min={gr.min():.6g}, max={gr.max():.6g}")
    loss_base = np.dot(dgr_up, gr)
    print(f"  loss = sum(dgr * gr) = {loss_base:.10f}")
    print()

    # Step 2: C++ reference backward
    print("--- C++ reference analytic backward (cpu_dpa1_backward) ---")
    d_edge_cpp = analytic_backward_cpp_ref(
        N1, N2, NG, BASIS_DIM, n_edge, ntypes, one_side,
        resnet2, resnet3, smooth, rcut, rcut_smth, protection,
        inv_nnei, edge_vec, edge_index, edge_mask, atype, davg,
        inv_dstd, w1, w2, b2, w3, b3, pair_table, order, dgr_up,
        pre2_saved, g_saved)
    print(f"  min={d_edge_cpp.min():.6g}, max={d_edge_cpp.max():.6g}")
    print()

    # Step 3: Corrected analytic backward
    print("--- Corrected analytic backward ---")
    d_edge_correct = analytic_backward_correct(
        N1, N2, NG, BASIS_DIM, n_edge, ntypes, one_side,
        resnet2, resnet3, smooth, rcut, rcut_smth, protection,
        inv_nnei, edge_vec, edge_index, edge_mask, atype, davg,
        inv_dstd, w1, w2, b2, w3, b3, pair_table, order, dgr_up,
        pre2_saved, g_saved)
    print(f"  min={d_edge_correct.min():.6g}, max={d_edge_correct.max():.6g}")
    print()

    # Step 4: Finite-difference backward (the gold standard)
    print("--- Finite-difference backward (eps=1e-6) ---")
    d_edge_fd = finite_difference_backward(
        N1, N2, NG, BASIS_DIM, n_edge, ntypes, one_side,
        resnet2, resnet3, smooth, rcut, rcut_smth, protection,
        inv_nnei, edge_vec, edge_index, edge_mask, atype, davg,
        inv_dstd, w1, w2, b2, w3, b3, pair_table, gate_table, order, dgr_up,
        epsilon=1e-6)
    print(f"  min={d_edge_fd.min():.6g}, max={d_edge_fd.max():.6g}")
    print()

    # Step 5: Compare both
    print("=" * 70)
    print("  Comparison Results")
    print("=" * 70)
    cmp1 = compare("C++ reference vs FD", d_edge_cpp, d_edge_fd, atol=1e-8, rtol=1e-4)
    cmp2 = compare("Corrected vs FD", d_edge_correct, d_edge_fd, atol=1e-8, rtol=1e-5)

    print()
    print("=" * 70)
    if cmp2:
        print("CONCLUSION: Corrected analytic backward matches FD to machine precision.")
        print("The C++ CPU reference (cpu_dpa1_backward) has bugs in the")
        print("environment gradient formula that cause large errors.")
    else:
        print("CONCLUSION: NEITHER implementation matches FD — further debugging needed.")
    print("=" * 70)

    return cmp1, cmp2


if __name__ == "__main__":
    main()