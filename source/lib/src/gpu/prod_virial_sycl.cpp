#include <sycl/sycl.hpp>

#include "device.h"
#include "gpu_sycl.h"
#include "prod_virial.h"

template <typename FPTYPE>
void atom_virial_reduction_sycl_kernel(FPTYPE* virial,
                                       const FPTYPE* atom_virial,
                                       const int nall,
                                       sycl::nd_item<1> it,
                                       FPTYPE* data) {
  unsigned int bid = it.get_group(0);
  unsigned int tid = it.get_local_id(0);
  const unsigned int block_size = it.get_local_range(0);

  data[tid] = (FPTYPE)0.;
  for (int ii = tid; ii < nall; ii += block_size) {
    data[tid] += atom_virial[ii * 9 + bid];
  }
  it.barrier(sycl::access::fence_space::local_space);
  for (int ii = block_size >> 1; ii > 0; ii >>= 1) {
    if (tid < ii) {
      data[tid] += data[tid + ii];
    }
    it.barrier(sycl::access::fence_space::local_space);
  }
  if (tid == 0) {
    virial[bid] = data[0];
  }
}

template <typename FPTYPE>
void virial_deriv_wrt_neighbors_a_sycl_kernel(FPTYPE* virial,
                                              FPTYPE* atom_virial,
                                              const FPTYPE* net_deriv,
                                              const FPTYPE* in_deriv,
                                              const FPTYPE* rij,
                                              const int* nlist,
                                              const int nloc,
                                              const int nnei,
                                              sycl::nd_item<2> it) {
  const int_64 idx = it.get_group(0);
  const unsigned int idy =
      it.get_group(1) * it.get_local_range(0) + it.get_local_id(0);
  const unsigned int idz = it.get_local_id(1);
  const int ndescrpt = nnei * 4;
  if (idy >= nnei) {
    return;
  }
  int j_idx = nlist[idx * nnei + idy];
  if (j_idx < 0) {
    return;
  }
  FPTYPE virial_tmp = (FPTYPE)0.;
  for (int idw = 0; idw < 4; ++idw) {
    virial_tmp += net_deriv[idx * ndescrpt + idy * 4 + idw] *
                  rij[idx * nnei * 3 + idy * 3 + idz / 3] *
                  in_deriv[idx * ndescrpt * 3 + (idy * 4 + idw) * 3 + idz % 3];
  }
  sycl::atomic_ref<FPTYPE, sycl::memory_order::relaxed,
                   sycl::memory_scope::device,
                   sycl::access::address_space::global_space>
      atomic_ref(atom_virial[j_idx * 9 + idz]);
  atomic_ref += virial_tmp;
}

template <typename FPTYPE>
void virial_deriv_wrt_neighbors_r_sycl_kernel(FPTYPE* virial,
                                              FPTYPE* atom_virial,
                                              const FPTYPE* net_deriv,
                                              const FPTYPE* in_deriv,
                                              const FPTYPE* rij,
                                              const int* nlist,
                                              const int nloc,
                                              const int nnei,
                                              sycl::nd_item<2> it) {
  const int_64 idx = it.get_group(0);
  const unsigned int idy =
      it.get_group(1) * it.get_local_range(0) + it.get_local_id(0);
  const unsigned int idz = it.get_local_id(1);
  const int ndescrpt = nnei * 1;
  if (idy >= nnei) {
    return;
  }
  int j_idx = nlist[idx * nnei + idy];
  if (j_idx < 0) {
    return;
  }
  sycl::atomic_ref<FPTYPE, sycl::memory_order::relaxed,
                   sycl::memory_scope::device,
                   sycl::access::address_space::global_space>
      atomic_ref(atom_virial[j_idx * 9 + idz]);
  atomic_ref += net_deriv[idx * ndescrpt + idy] *
                rij[idx * nnei * 3 + idy * 3 + idz / 3] *
                in_deriv[idx * ndescrpt * 3 + idy * 3 + idz % 3];
}

namespace deepmd {
template <typename FPTYPE>
void prod_virial_a_gpu(FPTYPE* virial,
                       FPTYPE* atom_virial,
                       const FPTYPE* net_deriv,
                       const FPTYPE* in_deriv,
                       const FPTYPE* rij,
                       const int* nlist,
                       const int nloc,
                       const int nall,
                       const int nnei) {
  dp_sycl_queue().memset(virial, 0, sizeof(FPTYPE) * 9).wait();
  dp_sycl_queue()
      .memset(atom_virial, 0, sizeof(FPTYPE) * 9 * nall)
      .wait();

  const int LEN = 16;
  int nblock = (nnei + LEN - 1) / LEN;
  {
    sycl::range<2> global(nloc * LEN, nblock * 9);
    sycl::range<2> local(LEN, 9);
    dp_sycl_queue()
        .parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
              virial_deriv_wrt_neighbors_a_sycl_kernel<FPTYPE>(
                  virial, atom_virial, net_deriv, in_deriv, rij, nlist, nloc,
                  nnei, it);
            })
        .wait();
  }

  {
    sycl::range<1> global(9 * TPB);
    sycl::range<1> local(TPB);
    dp_sycl_queue()
        .submit([&](sycl::handler& cgh) {
          sycl::local_accessor<FPTYPE, 1> data(
              sycl::range<1>(TPB), cgh);
          cgh.parallel_for(sycl::nd_range<1>(global, local),
                           [=](sycl::nd_item<1> it) {
                             atom_virial_reduction_sycl_kernel<FPTYPE>(
                                 virial, atom_virial, nall, it,
                                 data.template get_multi_ptr<sycl::access::decorated::no>()
                                     .get());
                           });
        })
        .wait();
  }
}

template <typename FPTYPE>
void prod_virial_r_gpu(FPTYPE* virial,
                       FPTYPE* atom_virial,
                       const FPTYPE* net_deriv,
                       const FPTYPE* in_deriv,
                       const FPTYPE* rij,
                       const int* nlist,
                       const int nloc,
                       const int nall,
                       const int nnei) {
  dp_sycl_queue().memset(virial, 0, sizeof(FPTYPE) * 9).wait();
  dp_sycl_queue()
      .memset(atom_virial, 0, sizeof(FPTYPE) * 9 * nall)
      .wait();

  const int LEN = 16;
  int nblock = (nnei + LEN - 1) / LEN;
  {
    sycl::range<2> global(nloc * LEN, nblock * 9);
    sycl::range<2> local(LEN, 9);
    dp_sycl_queue()
        .parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
              virial_deriv_wrt_neighbors_r_sycl_kernel<FPTYPE>(
                  virial, atom_virial, net_deriv, in_deriv, rij, nlist, nloc,
                  nnei, it);
            })
        .wait();
  }

  {
    sycl::range<1> global(9 * TPB);
    sycl::range<1> local(TPB);
    dp_sycl_queue()
        .submit([&](sycl::handler& cgh) {
          sycl::local_accessor<FPTYPE, 1> data(
              sycl::range<1>(TPB), cgh);
          cgh.parallel_for(sycl::nd_range<1>(global, local),
                           [=](sycl::nd_item<1> it) {
                             atom_virial_reduction_sycl_kernel<FPTYPE>(
                                 virial, atom_virial, nall, it,
                                 data.template get_multi_ptr<sycl::access::decorated::no>()
                                     .get());
                           });
        })
        .wait();
  }
}

template void prod_virial_a_gpu<float>(float* virial,
                                        float* atom_virial,
                                        const float* net_deriv,
                                        const float* env_deriv,
                                        const float* rij,
                                        const int* nlist,
                                        const int nloc,
                                        const int nall,
                                        const int nnei);
template void prod_virial_a_gpu<double>(double* virial,
                                         double* atom_virial,
                                         const double* net_deriv,
                                         const double* env_deriv,
                                         const double* rij,
                                         const int* nlist,
                                         const int nloc,
                                         const int nall,
                                         const int nnei);
template void prod_virial_r_gpu<float>(float* virial,
                                        float* atom_virial,
                                        const float* net_deriv,
                                        const float* env_deriv,
                                        const float* rij,
                                        const int* nlist,
                                        const int nloc,
                                        const int nall,
                                        const int nnei);
template void prod_virial_r_gpu<double>(double* virial,
                                         double* atom_virial,
                                         const double* net_deriv,
                                         const double* env_deriv,
                                         const double* rij,
                                         const int* nlist,
                                         const int nloc,
                                         const int nall,
                                         const int nnei);
}  // namespace deepmd