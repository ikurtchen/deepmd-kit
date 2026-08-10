#include <sycl/sycl.hpp>

#include "device.h"
#include "gpu_sycl.h"

namespace {
template <typename FPTYPE>
void phys2Inter(FPTYPE* inter, const FPTYPE* phys, const FPTYPE* rec_boxt) {
  inter[0] = phys[0] * rec_boxt[0 * 3 + 0] + phys[1] * rec_boxt[0 * 3 + 1] +
             phys[2] * rec_boxt[0 * 3 + 2];
  inter[1] = phys[0] * rec_boxt[1 * 3 + 0] + phys[1] * rec_boxt[1 * 3 + 1] +
             phys[2] * rec_boxt[1 * 3 + 2];
  inter[2] = phys[0] * rec_boxt[2 * 3 + 0] + phys[1] * rec_boxt[2 * 3 + 1] +
             phys[2] * rec_boxt[2 * 3 + 2];
}

template <typename FPTYPE>
void inter2Phys(FPTYPE* phys, const FPTYPE* inter, const FPTYPE* boxt) {
  phys[0] = inter[0] * boxt[0 * 3 + 0] + inter[1] * boxt[1 * 3 + 0] +
            inter[2] * boxt[2 * 3 + 0];
  phys[1] = inter[0] * boxt[0 * 3 + 1] + inter[1] * boxt[1 * 3 + 1] +
            inter[2] * boxt[2 * 3 + 1];
  phys[2] = inter[0] * boxt[0 * 3 + 2] + inter[1] * boxt[1 * 3 + 2] +
            inter[2] * boxt[2 * 3 + 2];
}

template <typename FPTYPE>
FPTYPE compute_volume(const FPTYPE* boxt) {
  return boxt[0 * 3 + 0] * (boxt[1 * 3 + 1] * boxt[2 * 3 + 2] -
                            boxt[2 * 3 + 1] * boxt[1 * 3 + 2]) -
         boxt[0 * 3 + 1] * (boxt[1 * 3 + 0] * boxt[2 * 3 + 2] -
                            boxt[2 * 3 + 0] * boxt[1 * 3 + 2]) +
         boxt[0 * 3 + 2] * (boxt[1 * 3 + 0] * boxt[2 * 3 + 1] -
                            boxt[2 * 3 + 0] * boxt[1 * 3 + 1]);
}
}  // namespace

namespace deepmd {
template <typename FPTYPE>
void convert_to_inter_gpu(FPTYPE* ri,
                          const FPTYPE* rp,
                          const FPTYPE* rec_boxt) {
  sycl::queue& q = dp_sycl_queue();
  q.submit([&](sycl::handler& cgh) {
     cgh.single_task([=]() { phys2Inter(ri, rp, rec_boxt); });
   }).wait();
}

template <typename FPTYPE>
void convert_to_phys_gpu(FPTYPE* rp,
                         const FPTYPE* ri,
                         const FPTYPE* boxt) {
  sycl::queue& q = dp_sycl_queue();
  q.submit([&](sycl::handler& cgh) {
     cgh.single_task([=]() { inter2Phys(rp, ri, boxt); });
   }).wait();
}

template <typename FPTYPE>
void volume_gpu(FPTYPE* volume, const FPTYPE* boxt) {
  sycl::queue& q = dp_sycl_queue();
  q.submit([&](sycl::handler& cgh) {
     cgh.single_task([=]() { volume[0] = compute_volume(boxt); });
   }).wait();
}

template void convert_to_inter_gpu<float>(float* ri,
                                          const float* rp,
                                          const float* rec_boxt);
template void convert_to_inter_gpu<double>(double* ri,
                                           const double* rp,
                                           const double* rec_boxt);
template void convert_to_phys_gpu<float>(float* rp,
                                         const float* ri,
                                         const float* boxt);
template void convert_to_phys_gpu<double>(double* rp,
                                          const double* ri,
                                          const double* boxt);
template void volume_gpu<float>(float* volume,
                                const float* boxt);
template void volume_gpu<double>(double* volume,
                                 const double* boxt);
}  // namespace deepmd