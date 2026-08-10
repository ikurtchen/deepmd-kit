#include <sycl/sycl.hpp>

#include "device.h"
#include "prod_force_grad.h"

template <typename FPTYPE>
inline FPTYPE dev_dot(const FPTYPE* arr1, const FPTYPE* arr2) {
  return arr1[0] * arr2[0] + arr1[1] * arr2[1] + arr1[2] * arr2[2];
}

template <typename FPTYPE>
void force_grad_wrt_center_atom_sycl_kernel(FPTYPE* grad_net,
                                            const FPTYPE* grad,
                                            const FPTYPE* env_deriv,
                                            const int ndescrpt,
                                            sycl::nd_item<2> it,
                                            FPTYPE* grad_one) {
  int_64 center_idx = it.get_group(0);
  unsigned int tid = it.get_local_id(0);
  if (tid < 3) {
    grad_one[tid] = grad[center_idx * 3 + tid];
  }
  it.barrier(sycl::access::fence_space::local_space);
  unsigned int descrpt_idx =
      it.get_group(1) * it.get_local_range(0) + tid;
  if (descrpt_idx < ndescrpt) {
    grad_net[center_idx * ndescrpt + descrpt_idx] -= dev_dot(
        grad_one, env_deriv + center_idx * ndescrpt * 3 + descrpt_idx * 3);
  }
}

template <typename FPTYPE>
void force_grad_wrt_neighbors_a_sycl_kernel(FPTYPE* grad_net,
                                            const FPTYPE* grad,
                                            const FPTYPE* env_deriv,
                                            const int* nlist,
                                            const int nloc,
                                            const int nnei,
                                            const int nframes,
                                            sycl::nd_item<2> it) {
  const int_64 idx =
      it.get_group(0) * it.get_local_range(0) + it.get_local_id(0);
  const unsigned int idy = it.get_group(1);
  const unsigned int idw = it.get_local_id(1);
  if (idx >= nframes * nloc) {
    return;
  }
  int j_idx = nlist[idx * nnei + idy];
  if (j_idx < 0) {
    return;
  }
  if (j_idx >= nloc) {
    j_idx = j_idx % nloc;
  }
  const int kk = idx / nloc;
  grad_net[idx * nnei * 4 + idy * 4 + idw] +=
      dev_dot(grad + kk * nloc * 3 + j_idx * 3,
              env_deriv + idx * nnei * 4 * 3 + idy * 4 * 3 + idw * 3);
}

template <typename FPTYPE>
void force_grad_wrt_neighbors_r_sycl_kernel(FPTYPE* grad_net,
                                            const FPTYPE* grad,
                                            const FPTYPE* env_deriv,
                                            const int* nlist,
                                            const int nloc,
                                            const int nnei,
                                            const int nframes,
                                            sycl::nd_item<2> it) {
  const int_64 idx =
      it.get_group(0) * it.get_local_range(0) + it.get_local_id(0);
  const unsigned int idy = it.get_group(1);
  if (idx >= nframes * nloc) {
    return;
  }
  int j_idx = nlist[idx * nnei + idy];
  if (j_idx < 0) {
    return;
  }
  if (j_idx >= nloc) {
    j_idx = j_idx % nloc;
  }
  const int kk = idx / nloc;
  grad_net[idx * nnei + idy] += dev_dot(grad + kk * nloc * 3 + j_idx * 3,
                                        env_deriv + idx * nnei * 3 + idy * 3);
}

namespace deepmd {
template <typename FPTYPE>
void prod_force_grad_a_gpu(FPTYPE* grad_net,
                           const FPTYPE* grad,
                           const FPTYPE* env_deriv,
                           const int* nlist,
                           const int nloc,
                           const int nnei,
                           const int nframes) {
  const int ndescrpt = nnei * 4;
  dp_sycl_queue()
      .memset(grad_net, 0, sizeof(FPTYPE) * nframes * nloc * ndescrpt)
      .wait();

  const int nblock = (ndescrpt + TPB - 1) / TPB;
  {
    sycl::range<2> global(nframes * nloc * TPB, nblock * 1);
    sycl::range<2> local(TPB, 1);
    dp_sycl_queue()
        .submit([&](sycl::handler& cgh) {
          sycl::local_accessor<FPTYPE, 1> grad_one(sycl::range<1>(3), cgh);
          cgh.parallel_for(sycl::nd_range<2>(global, local),
                           [=](sycl::nd_item<2> it) {
                             force_grad_wrt_center_atom_sycl_kernel<FPTYPE>(
                                 grad_net, grad, env_deriv, ndescrpt, it,
                                 grad_one.template get_multi_ptr<
                                     sycl::access::decorated::no>()
                                     .get());
                           });
        })
        .wait();
  }

  const int LEN = 128;
  const int nblock_ = (nframes * nloc + LEN - 1) / LEN;
  {
    sycl::range<2> global(nblock_ * LEN, nnei * 4);
    sycl::range<2> local(LEN, 4);
    dp_sycl_queue()
        .parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
              force_grad_wrt_neighbors_a_sycl_kernel<FPTYPE>(
                  grad_net, grad, env_deriv, nlist, nloc, nnei, nframes, it);
            })
        .wait();
  }
}

template <typename FPTYPE>
void prod_force_grad_r_gpu(FPTYPE* grad_net,
                           const FPTYPE* grad,
                           const FPTYPE* env_deriv,
                           const int* nlist,
                           const int nloc,
                           const int nnei,
                           const int nframes) {
  const int ndescrpt = nnei * 1;
  dp_sycl_queue()
      .memset(grad_net, 0, sizeof(FPTYPE) * nframes * nloc * ndescrpt)
      .wait();

  const int nblock = (ndescrpt + TPB - 1) / TPB;
  {
    sycl::range<2> global(nframes * nloc * TPB, nblock * 1);
    sycl::range<2> local(TPB, 1);
    dp_sycl_queue()
        .submit([&](sycl::handler& cgh) {
          sycl::local_accessor<FPTYPE, 1> grad_one(sycl::range<1>(3), cgh);
          cgh.parallel_for(sycl::nd_range<2>(global, local),
                           [=](sycl::nd_item<2> it) {
                             force_grad_wrt_center_atom_sycl_kernel<FPTYPE>(
                                 grad_net, grad, env_deriv, ndescrpt, it,
                                 grad_one.template get_multi_ptr<
                                     sycl::access::decorated::no>()
                                     .get());
                           });
        })
        .wait();
  }

  const int LEN = 128;
  const int nblock_ = (nframes * nloc + LEN - 1) / LEN;
  {
    sycl::range<2> global(nblock_ * LEN, nnei * 1);
    sycl::range<2> local(LEN, 1);
    dp_sycl_queue()
        .parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
              force_grad_wrt_neighbors_r_sycl_kernel<FPTYPE>(
                  grad_net, grad, env_deriv, nlist, nloc, nnei, nframes, it);
            })
        .wait();
  }
}

template void prod_force_grad_a_gpu<float>(float* grad_net,
                                           const float* grad,
                                           const float* env_deriv,
                                           const int* nlist,
                                           const int nloc,
                                           const int nnei,
                                           const int nframes);
template void prod_force_grad_a_gpu<double>(double* grad_net,
                                            const double* grad,
                                            const double* env_deriv,
                                            const int* nlist,
                                            const int nloc,
                                            const int nnei,
                                            const int nframes);
template void prod_force_grad_r_gpu<float>(float* grad_net,
                                           const float* grad,
                                           const float* env_deriv,
                                           const int* nlist,
                                           const int nloc,
                                           const int nnei,
                                           const int nframes);
template void prod_force_grad_r_gpu<double>(double* grad_net,
                                            const double* grad,
                                            const double* env_deriv,
                                            const int* nlist,
                                            const int nloc,
                                            const int nnei,
                                            const int nframes);
}  // namespace deepmd