#include <sycl/sycl.hpp>

#include "device.h"
#include "gelu.h"

template <typename FPTYPE>
void gelu_fwd_sycl_kernel(FPTYPE* out,
                          const FPTYPE* xx,
                          const int_64 size,
                          sycl::nd_item<1> it) {
  const int_64 idx = it.get_global_id(0);
  if (idx >= size) {
    return;
  }
  out[idx] = xx[idx] * (FPTYPE)0.5 *
             ((FPTYPE)1.0 +
              sycl::tanh((FPTYPE)SQRT_2_PI * (xx[idx] + (FPTYPE)0.044715 *
                                                              xx[idx] * xx[idx] *
                                                              xx[idx])));
}

template <typename FPTYPE>
void gelu_fwd_grad_sycl_kernel(FPTYPE* out,
                               const FPTYPE* xx,
                               const FPTYPE* dy,
                               const int_64 size,
                               sycl::nd_item<1> it) {
  const int_64 idx = it.get_global_id(0);
  if (idx >= size) {
    return;
  }
  const FPTYPE var =
      sycl::tanh((FPTYPE)SQRT_2_PI *
                 (xx[idx] +
                  (FPTYPE)0.044715 * xx[idx] * xx[idx] * xx[idx]));
  out[idx] =
      dy[idx] * ((FPTYPE)0.5 * (FPTYPE)SQRT_2_PI * xx[idx] *
                     ((FPTYPE)1. - var * var) *
                     ((FPTYPE)0.134145 * xx[idx] * xx[idx] + (FPTYPE)1.) +
                 (FPTYPE)0.5 * var + (FPTYPE)0.5);
}

template <typename FPTYPE>
void gelu_fwd_grad_grad_sycl_kernel(FPTYPE* out,
                                    const FPTYPE* xx,
                                    const FPTYPE* dy,
                                    const FPTYPE* dy_2,
                                    const int_64 size,
                                    sycl::nd_item<1> it) {
  const int_64 idx = it.get_global_id(0);
  if (idx >= size) {
    return;
  }
  const FPTYPE var1 =
      sycl::tanh((FPTYPE)SQRT_2_PI *
                 (xx[idx] +
                  (FPTYPE)0.044715 * xx[idx] * xx[idx] * xx[idx]));
  const FPTYPE var2 = (FPTYPE)SQRT_2_PI * ((FPTYPE)1. - var1 * var1) *
                      ((FPTYPE)0.134145 * xx[idx] * xx[idx] + (FPTYPE)1.);
  out[idx] = dy[idx] * dy_2[idx] *
             ((FPTYPE)0.134145 * (FPTYPE)SQRT_2_PI * xx[idx] * xx[idx] *
                  ((FPTYPE)1. - var1 * var1) -
              (FPTYPE)SQRT_2_PI * xx[idx] * var2 *
                  ((FPTYPE)0.134145 * xx[idx] * xx[idx] + (FPTYPE)1.) * var1 +
              var2);
}

namespace deepmd {
template <typename FPTYPE>
void gelu_gpu(FPTYPE* out, const FPTYPE* xx, const int_64 size) {
  if (size <= 0) {
    return;
  }
  const int THREAD_ITEMS = 1024;
  const int BLOCK_NUMS = (size + THREAD_ITEMS - 1) / THREAD_ITEMS;
  sycl::range<1> global(BLOCK_NUMS * THREAD_ITEMS);
  sycl::range<1> local(THREAD_ITEMS);
  deepmd::dp_sycl_queue()
      .parallel_for(sycl::nd_range<1>(global, local),
                    [=](sycl::nd_item<1> it) {
                      gelu_fwd_sycl_kernel<FPTYPE>(out, xx, size, it);
                    })
      .wait();
}

template <typename FPTYPE>
void gelu_grad_gpu(FPTYPE* out,
                   const FPTYPE* xx,
                   const FPTYPE* dy,
                   const int_64 size) {
  if (size <= 0) {
    return;
  }
  const int THREAD_ITEMS = 1024;
  const int BLOCK_NUMS = (size + THREAD_ITEMS - 1) / THREAD_ITEMS;
  sycl::range<1> global(BLOCK_NUMS * THREAD_ITEMS);
  sycl::range<1> local(THREAD_ITEMS);
  deepmd::dp_sycl_queue()
      .parallel_for(sycl::nd_range<1>(global, local),
                    [=](sycl::nd_item<1> it) {
                      gelu_fwd_grad_sycl_kernel<FPTYPE>(out, xx, dy, size, it);
                    })
      .wait();
}

template <typename FPTYPE>
void gelu_grad_grad_gpu(FPTYPE* out,
                        const FPTYPE* xx,
                        const FPTYPE* dy,
                        const FPTYPE* dy_2,
                        const int_64 size) {
  if (size <= 0) {
    return;
  }
  const int THREAD_ITEMS = 1024;
  const int BLOCK_NUMS = (size + THREAD_ITEMS - 1) / THREAD_ITEMS;
  sycl::range<1> global(BLOCK_NUMS * THREAD_ITEMS);
  sycl::range<1> local(THREAD_ITEMS);
  deepmd::dp_sycl_queue()
      .parallel_for(
          sycl::nd_range<1>(global, local),
          [=](sycl::nd_item<1> it) {
            gelu_fwd_grad_grad_sycl_kernel<FPTYPE>(out, xx, dy, dy_2, size, it);
          })
      .wait();
}

template void gelu_gpu<float>(float* out, const float* x, const int_64 size);
template void gelu_gpu<double>(double* out, const double* x, const int_64 size);
template void gelu_grad_gpu<float>(float* out,
                                   const float* x,
                                   const float* dy,
                                   const int_64 size);
template void gelu_grad_gpu<double>(double* out,
                                    const double* x,
                                    const double* dy,
                                    const int_64 size);
template void gelu_grad_grad_gpu<float>(float* out,
                                        const float* x,
                                        const float* dy,
                                        const float* dy_2,
                                        const int_64 size);
template void gelu_grad_grad_gpu<double>(double* out,
                                         const double* x,
                                         const double* dy,
                                         const double* dy_2,
                                         const int_64 size);
}  // namespace deepmd