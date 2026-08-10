#include <sycl/sycl.hpp>

#include "device.h"
#include "prod_virial_grad.h"

template <typename FPTYPE>
inline FPTYPE dev_dot9(const FPTYPE* arr1, const FPTYPE* arr2) {
  FPTYPE result = (FPTYPE)0.0;
  for (int ii = 0; ii < 9; ii++) {
    result += arr1[ii] * arr2[ii];
  }
  return result;
}

template <typename FPTYPE>
void virial_grad_wrt_neighbors_a_sycl_kernel(FPTYPE* grad_net,
                                             const FPTYPE* grad,
                                             const FPTYPE* env_deriv,
                                             const FPTYPE* rij,
                                             const int* nlist,
                                             const int nloc,
                                             const int nnei,
                                             sycl::nd_item<2> it,
                                             FPTYPE* grad_one) {
  const unsigned int tid = it.get_local_id(0);
  const int_64 idx =
      it.get_group(0) * it.get_local_range(0) + tid;
  const unsigned int idy = it.get_group(1);
  const unsigned int idw = it.get_local_id(1);
  const int ndescrpt = nnei * 4;
  if (tid < 9) {
    grad_one[tid] = grad[tid];
  }
  it.barrier(sycl::access::fence_space::local_space);
  if (idx >= nloc) {
    return;
  }
  int j_idx = nlist[idx * nnei + idy];
  if (j_idx < 0) {
    return;
  }
  FPTYPE tmp[9];
  for (int dd0 = 0; dd0 < 3; ++dd0) {
    for (int dd1 = 0; dd1 < 3; ++dd1) {
      tmp[dd0 * 3 + dd1] =
          rij[idx * nnei * 3 + idy * 3 + dd1] *
          env_deriv[idx * ndescrpt * 3 + idy * 4 * 3 + idw * 3 + dd0];
    }
  }
  grad_net[idx * ndescrpt + idy * 4 + idw] -=
      (FPTYPE)-1.0 * dev_dot9(grad_one, tmp);
}

template <typename FPTYPE>
void virial_grad_wrt_neighbors_r_sycl_kernel(FPTYPE* grad_net,
                                             const FPTYPE* grad,
                                             const FPTYPE* env_deriv,
                                             const FPTYPE* rij,
                                             const int* nlist,
                                             const int nloc,
                                             const int nnei,
                                             sycl::nd_item<2> it,
                                             FPTYPE* grad_one) {
  const unsigned int tid = it.get_local_id(0);
  const int_64 idx =
      it.get_group(0) * it.get_local_range(0) + tid;
  const unsigned int idy = it.get_group(1);
  const int ndescrpt = nnei;
  if (tid < 9) {
    grad_one[tid] = grad[tid];
  }
  it.barrier(sycl::access::fence_space::local_space);
  if (idx >= nloc) {
    return;
  }
  int j_idx = nlist[idx * nnei + idy];
  if (j_idx < 0) {
    return;
  }
  FPTYPE tmp[9];
  for (int dd0 = 0; dd0 < 3; ++dd0) {
    for (int dd1 = 0; dd1 < 3; ++dd1) {
      tmp[dd0 * 3 + dd1] = rij[idx * nnei * 3 + idy * 3 + dd1] *
                           env_deriv[idx * ndescrpt * 3 + idy * 3 + dd0];
    }
  }
  grad_net[idx * ndescrpt + idy] -= (FPTYPE)-1.0 * dev_dot9(grad_one, tmp);
}

namespace deepmd {
template <typename FPTYPE>
void prod_virial_grad_a_gpu(FPTYPE* grad_net,
                            const FPTYPE* grad,
                            const FPTYPE* env_deriv,
                            const FPTYPE* rij,
                            const int* nlist,
                            const int nloc,
                            const int nnei) {
  const int ndescrpt = nnei * 4;
  dp_sycl_queue()
      .memset(grad_net, 0, sizeof(FPTYPE) * nloc * ndescrpt)
      .wait();

  const int LEN = 128;
  const int nblock = (nloc + LEN - 1) / LEN;
  {
    sycl::range<2> global(nblock * LEN, nnei * 4);
    sycl::range<2> local(LEN, 4);
    dp_sycl_queue()
        .submit([&](sycl::handler& cgh) {
          sycl::local_accessor<FPTYPE, 1> grad_one(sycl::range<1>(9), cgh);
          cgh.parallel_for(sycl::nd_range<2>(global, local),
                           [=](sycl::nd_item<2> it) {
                             virial_grad_wrt_neighbors_a_sycl_kernel<FPTYPE>(
                                 grad_net, grad, env_deriv, rij, nlist, nloc,
                                 nnei, it,
                                 grad_one.template get_multi_ptr<
                                     sycl::access::decorated::no>()
                                     .get());
                           });
        })
        .wait();
  }
}

template <typename FPTYPE>
void prod_virial_grad_r_gpu(FPTYPE* grad_net,
                            const FPTYPE* grad,
                            const FPTYPE* env_deriv,
                            const FPTYPE* rij,
                            const int* nlist,
                            const int nloc,
                            const int nnei) {
  const int ndescrpt = nnei;
  dp_sycl_queue()
      .memset(grad_net, 0, sizeof(FPTYPE) * nloc * ndescrpt)
      .wait();

  const int LEN = 128;
  const int nblock = (nloc + LEN - 1) / LEN;
  {
    sycl::range<2> global(nblock * LEN, nnei * 1);
    sycl::range<2> local(LEN, 1);
    dp_sycl_queue()
        .submit([&](sycl::handler& cgh) {
          sycl::local_accessor<FPTYPE, 1> grad_one(sycl::range<1>(9), cgh);
          cgh.parallel_for(sycl::nd_range<2>(global, local),
                           [=](sycl::nd_item<2> it) {
                             virial_grad_wrt_neighbors_r_sycl_kernel<FPTYPE>(
                                 grad_net, grad, env_deriv, rij, nlist, nloc,
                                 nnei, it,
                                 grad_one.template get_multi_ptr<
                                     sycl::access::decorated::no>()
                                     .get());
                           });
        })
        .wait();
  }
}

template void prod_virial_grad_a_gpu<float>(float* grad_net,
                                             const float* grad,
                                             const float* env_deriv,
                                             const float* rij,
                                             const int* nlist,
                                             const int nloc,
                                             const int nnei);
template void prod_virial_grad_a_gpu<double>(double* grad_net,
                                              const double* grad,
                                              const double* env_deriv,
                                              const double* rij,
                                              const int* nlist,
                                              const int nloc,
                                              const int nnei);
template void prod_virial_grad_r_gpu<float>(float* grad_net,
                                             const float* grad,
                                             const float* env_deriv,
                                             const float* rij,
                                             const int* nlist,
                                             const int nloc,
                                             const int nnei);
template void prod_virial_grad_r_gpu<double>(double* grad_net,
                                              const double* grad,
                                              const double* env_deriv,
                                              const double* rij,
                                              const int* nlist,
                                              const int nloc,
                                              const int nnei);
}  // namespace deepmd