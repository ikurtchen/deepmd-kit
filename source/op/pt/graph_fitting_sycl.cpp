// SPDX-License-Identifier: LGPL-3.0-or-later
// SYCL migration of fitting kernels from graph_fitting.cu
// Four element-wise/epilogue kernels: layer_epilogue, head, seed, backward_epilogue.

#include <sycl/sycl.hpp>
#include <cmath>

namespace {

// Activation: 0=tanh, 1=silu. value and derivative packed into sycl::float2.
template <int ACT>
inline sycl::float2 act_vg(float z) {
  if constexpr (ACT == 0) {
    float a = sycl::tanh(z);
    return sycl::float2{a, 1.f - a * a};
  }
  const float s = 0.5f * (1.f + sycl::tanh(0.5f * z));
  return sycl::float2{z * s, s * (1.f + z * (1.f - s))};
}

inline sycl::float4 make_float4(float a, float b, float c, float d) {
  sycl::float4 r;
  r.x() = a; r.y() = b; r.z() = c; r.w() = d;
  return r;
}

} // namespace

// y = act(pre + b) * idt (+ x residual); adot = act' * idt. float4 lanes.
template <int ACT>
void fitting_epilogue_sycl(sycl::queue& q,
                           long total4,
                           int dout,
                           const float* pre,
                           const float* b,
                           const float* idt,
                           const float* x,
                           int residual,
                           float* y,
                           float* adot) {
  constexpr int WG = 256;
  const long global = ((total4 + WG - 1) / WG) * WG;
  q.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> it) {
       const long t4 = it.get_global_id(0);
       if (t4 >= total4) return;
       const long t = t4 * 4;
       const int c = static_cast<int>(t % dout);
       const sycl::float4 p = *reinterpret_cast<const sycl::float4*>(pre + t);
       const sycl::float4 bb = b
           ? *reinterpret_cast<const sycl::float4*>(b + c)
           : sycl::float4{0.f, 0.f, 0.f, 0.f};
       const sycl::float4 ii = idt
           ? *reinterpret_cast<const sycl::float4*>(idt + c)
           : sycl::float4{1.f, 1.f, 1.f, 1.f};
       const sycl::float2 v0 = act_vg<ACT>(p.x() + bb.x());
       const sycl::float2 v1 = act_vg<ACT>(p.y() + bb.y());
       const sycl::float2 v2 = act_vg<ACT>(p.z() + bb.z());
       const sycl::float2 v3 = act_vg<ACT>(p.w() + bb.w());
       sycl::float4 yy = sycl::float4{
           v0.x() * ii.x(), v1.x() * ii.y(),
           v2.x() * ii.z(), v3.x() * ii.w()};
       if (residual) {
         const sycl::float4 xx = *reinterpret_cast<const sycl::float4*>(x + t);
         yy.x() += xx.x(); yy.y() += xx.y();
         yy.z() += xx.z(); yy.w() += xx.w();
       }
       *reinterpret_cast<sycl::float4*>(y + t) = yy;
       *reinterpret_cast<sycl::float4*>(adot + t) = sycl::float4{
           v0.y() * ii.x(), v1.y() * ii.y(),
           v2.y() * ii.z(), v3.y() * ii.w()};
     }).wait();
}

// Energy head: e[n] = h[n] @ w_head + b_head + bias_atom_e[atype[n]].
void fitting_head_sycl(sycl::queue& q,
                       long n_node,
                       int width,
                       const float* h,
                       const float* w_head,
                       const float* b_head,
                       const double* bias_atom_e,
                       const long* atype,
                       double* e) {
  constexpr int WG = 256;
  const long global = ((n_node + WG - 1) / WG) * WG;
  q.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> it) {
       const long n = it.get_global_id(0);
       if (n >= n_node) return;
       const float* row = h + n * width;
       float acc = 0.f;
       for (int k = 0; k < width; k += 4) {
         const sycl::float4 hv = *reinterpret_cast<const sycl::float4*>(row + k);
         const sycl::float4 wv = *reinterpret_cast<const sycl::float4*>(w_head + k);
         acc += hv.x() * wv.x() + hv.y() * wv.y() +
                hv.z() * wv.z() + hv.w() * wv.w();
       }
       e[n] = static_cast<double>(acc + (b_head ? b_head[0] : 0.f)) +
              bias_atom_e[atype[n]];
     }).wait();
}

// Backward seed: dh[n, c] = d_e[n] * w_head[c] (fp64 upstream).
void fitting_seed_sycl(sycl::queue& q,
                       long total4,
                       int dout,
                       const double* d_e,
                       const float* w_head,
                       float* dh) {
  constexpr int WG = 256;
  const long global = ((total4 + WG - 1) / WG) * WG;
  q.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> it) {
       const long t4 = it.get_global_id(0);
       if (t4 >= total4) return;
       const long t = t4 * 4;
       const long n = t / dout;
       const int c = static_cast<int>(t % dout);
       const float de = static_cast<float>(d_e[n]);
       const sycl::float4 wv = *reinterpret_cast<const sycl::float4*>(w_head + c);
       *reinterpret_cast<sycl::float4*>(dh + t) = sycl::float4{
           de * wv.x(), de * wv.y(), de * wv.z(), de * wv.w()};
     }).wait();
}

// Convert dh to dpre in place: dh *= adot.
void fitting_bwd_epilogue_sycl(sycl::queue& q,
                               long total4,
                               const float* dh,
                               const float* adot,
                               float* dpre) {
  constexpr int WG = 256;
  const long global = ((total4 + WG - 1) / WG) * WG;
  q.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> it) {
       const long t4 = it.get_global_id(0);
       if (t4 >= total4) return;
       const long t = t4 * 4;
       const sycl::float4 d = *reinterpret_cast<const sycl::float4*>(dh + t);
       const sycl::float4 a = *reinterpret_cast<const sycl::float4*>(adot + t);
       *reinterpret_cast<sycl::float4*>(dpre + t) = sycl::float4{
           d.x() * a.x(), d.y() * a.y(), d.z() * a.z(), d.w() * a.w()};
     }).wait();
}

// Explicit template instantiations for the two activation codes
template void fitting_epilogue_sycl<0>(sycl::queue&, long, int, const float*,
    const float*, const float*, const float*, int, float*, float*);
template void fitting_epilogue_sycl<1>(sycl::queue&, long, int, const float*,
    const float*, const float*, const float*, int, float*, float*);