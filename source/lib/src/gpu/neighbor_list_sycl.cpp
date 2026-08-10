#include <sycl/sycl.hpp>

#include "device.h"
#include "gpu_sycl.h"

namespace deepmd {

void nlist_filter_ftype_sycl(int* ftype_out,
                              const int* ftype_in,
                              const int nloc) {
  const int THREAD_ITEMS = 256;
  const int BLOCK_NUMS = (nloc + THREAD_ITEMS - 1) / THREAD_ITEMS;
  sycl::range<1> global(BLOCK_NUMS * THREAD_ITEMS);
  sycl::range<1> local(THREAD_ITEMS);
  deepmd::dp_sycl_queue()
      .parallel_for(sycl::nd_range<1>(global, local),
                    [=](sycl::nd_item<1> it) {
                      int ii = it.get_global_id(0);
                      if (ii < nloc) {
                        ftype_out[ii] = ftype_in[ii] >= 0 ? 0 : -1;
                      }
                    })
      .wait();
}

void nlist_build_sycl(int* ilist,
                       int* temp_nlist,
                       const double* c_cpy,
                       const int* type,
                       const double rcut2,
                       const int nloc,
                       const int nall,
                       const int mem_size,
                       const int nframes) {
  const int kTPB = 256;
  const int nblock = (nall + kTPB - 1) / kTPB;
  const int_64 nrows = int_64(nframes) * nloc;
  sycl::range<2> global(nrows, nblock * kTPB);
  sycl::range<2> local(1, kTPB);
  dp_sycl_queue()
      .parallel_for(sycl::nd_range<2>(global, local),
                    [=](sycl::nd_item<2> it) {
                      const unsigned int row_idx = it.get_global_id(0);
                      const unsigned int atom_idx = row_idx % nloc;
                      const unsigned int frame_idx = row_idx / nloc;
                      const unsigned int neighbor_idx = it.get_global_id(1);
                      if (neighbor_idx >= nall) return;
                      int* neighbor_row = temp_nlist + row_idx * mem_size;
                      if (neighbor_idx == atom_idx) {
                        ilist[row_idx] = atom_idx;
                      } else {
                        const int_64 frame_offset = int_64(frame_idx) * nall;
                        if (type != NULL &&
                            (type[frame_offset + atom_idx] < 0 ||
                             type[frame_offset + neighbor_idx] < 0)) {
                          return;
                        }
                        const double* frame_coord =
                            c_cpy + int_64(frame_idx) * nall * 3;
                        const double* ccoord = frame_coord + atom_idx * 3;
                        const double* ncoord = frame_coord + neighbor_idx * 3;
                        double diff[3];
                        for (int kk = 0; kk < 3; kk++) {
                          diff[kk] = ccoord[kk] - ncoord[kk];
                        }
                        double r2 =
                            diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2];
                        if (r2 < rcut2) {
                          neighbor_row[neighbor_idx] = neighbor_idx;
                        }
                      }
                    })
      .wait();
}

void nlist_build_sycl(int* ilist,
                       int* temp_nlist,
                       const float* c_cpy,
                       const int* type,
                       const float rcut2,
                       const int nloc,
                       const int nall,
                       const int mem_size,
                       const int nframes) {
  const int kTPB = 256;
  const int nblock = (nall + kTPB - 1) / kTPB;
  const int_64 nrows = int_64(nframes) * nloc;
  sycl::range<2> global(nrows, nblock * kTPB);
  sycl::range<2> local(1, kTPB);
  dp_sycl_queue()
      .parallel_for(sycl::nd_range<2>(global, local),
                    [=](sycl::nd_item<2> it) {
                      const unsigned int row_idx = it.get_global_id(0);
                      const unsigned int atom_idx = row_idx % nloc;
                      const unsigned int frame_idx = row_idx / nloc;
                      const unsigned int neighbor_idx = it.get_global_id(1);
                      if (neighbor_idx >= nall) return;
                      int* neighbor_row = temp_nlist + row_idx * mem_size;
                      if (neighbor_idx == atom_idx) {
                        ilist[row_idx] = atom_idx;
                      } else {
                        const int_64 frame_offset = int_64(frame_idx) * nall;
                        if (type != NULL &&
                            (type[frame_offset + atom_idx] < 0 ||
                             type[frame_offset + neighbor_idx] < 0)) {
                          return;
                        }
                        const float* frame_coord =
                            c_cpy + int_64(frame_idx) * nall * 3;
                        const float* ccoord = frame_coord + atom_idx * 3;
                        const float* ncoord = frame_coord + neighbor_idx * 3;
                        float diff[3];
                        for (int kk = 0; kk < 3; kk++) {
                          diff[kk] = ccoord[kk] - ncoord[kk];
                        }
                        float r2 =
                            diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2];
                        if (r2 < rcut2) {
                          neighbor_row[neighbor_idx] = neighbor_idx;
                        }
                      }
                    })
      .wait();
}

void nlist_fill_sycl(int** firstneigh,
                      const int* temp_nlist,
                      const int* nei_order,
                      const int mem_size,
                      const int nall,
                      const int_64 nrows) {
  const int kTPB = 256;
  const int nblock = (nall + kTPB - 1) / kTPB;
  sycl::range<2> global(nrows, nblock * kTPB);
  sycl::range<2> local(1, kTPB);
  dp_sycl_queue()
      .parallel_for(sycl::nd_range<2>(global, local),
                    [=](sycl::nd_item<2> it) {
                      const unsigned int atom_idx = it.get_global_id(0);
                      const unsigned int neighbor_idx = it.get_global_id(1);
                      if (neighbor_idx >= nall) return;
                      const int* in_row = temp_nlist + atom_idx * mem_size;
                      int* out_row = firstneigh[atom_idx];
                      int nei = in_row[neighbor_idx];
                      if (nei != -1) {
                        out_row[nei_order[atom_idx * mem_size + neighbor_idx]] =
                            nei;
                      }
                    })
      .wait();
}

void nlist_map_sycl(int* nlist,
                     const int* nlist_map,
                     const int nloc,
                     const int nnei) {
  const int kTPB = 256;
  const int nblock = (nnei + kTPB - 1) / kTPB;
  sycl::range<2> global(nloc, nblock * kTPB);
  sycl::range<2> local(1, kTPB);
  dp_sycl_queue()
      .parallel_for(sycl::nd_range<2>(global, local),
                    [=](sycl::nd_item<2> it) {
                      int atom_idx = it.get_global_id(0);
                      int nei_idx = it.get_global_id(1);
                      if (nei_idx >= nnei) return;
                      int nlist_idx = atom_idx * nnei + nei_idx;
                      int nlist_item = nlist[nlist_idx];
                      if (nlist_item != -1) {
                        nlist[nlist_idx] = nlist_map[nlist_item];
                      }
                    })
      .wait();
}

void nlist_map_nei_info_sycl(int* nlist,
                              int* ntype,
                              int* nmask,
                              const int* type,
                              const int* nlist_map,
                              const int nloc,
                              const int nnei,
                              const int ntypes) {
  const int kTPB = 256;
  const int nblock = (nnei + kTPB - 1) / kTPB;
  sycl::range<2> global(nloc, nblock * kTPB);
  sycl::range<2> local(1, kTPB);
  dp_sycl_queue()
      .parallel_for(sycl::nd_range<2>(global, local),
                    [=](sycl::nd_item<2> it) {
                      int atom_idx = it.get_global_id(0);
                      int nei_idx = it.get_global_id(1);
                      if (nei_idx >= nnei) return;
                      int nlist_idx = atom_idx * nnei + nei_idx;
                      int nlist_item = nlist[nlist_idx];
                      int temp = 0;
                      if (nlist_item != -1) {
                        temp = nlist_map[nlist_item];
                        nlist[nlist_idx] = temp;
                        ntype[nlist_idx] = type[temp];
                        nmask[nlist_idx] = 1;
                      } else {
                        ntype[nlist_idx] = ntypes;
                      }
                    })
      .wait();
}

void nlist_map_nei_info_nc_sycl(int* nlist,
                                 int* ntype,
                                 int* nmask,
                                 const int* type,
                                 const int nloc,
                                 const int nnei,
                                 const int ntypes) {
  const int kTPB = 256;
  const int nblock = (nnei + kTPB - 1) / kTPB;
  sycl::range<2> global(nloc, nblock * kTPB);
  sycl::range<2> local(1, kTPB);
  dp_sycl_queue()
      .parallel_for(sycl::nd_range<2>(global, local),
                    [=](sycl::nd_item<2> it) {
                      int atom_idx = it.get_global_id(0);
                      int nei_idx = it.get_global_id(1);
                      if (nei_idx >= nnei) return;
                      int nlist_idx = atom_idx * nnei + nei_idx;
                      int nlist_item = nlist[nlist_idx];
                      if (nlist_item != -1) {
                        ntype[nlist_idx] = type[nlist_item];
                        nmask[nlist_idx] = 1;
                      } else {
                        ntype[nlist_idx] = ntypes;
                      }
                    })
      .wait();
}

void nlist_prefix_scan_sycl(int* numneigh,
                              int* nei_order,
                              const int* temp_nlist,
                              const int mem_size,
                              const int nloc,
                              const int nall,
                              const int nrows) {
  const int TPB_SYCL = 256;
  sycl::range<1> global(nrows * TPB_SYCL);
  sycl::range<1> local(TPB_SYCL);
  dp_sycl_queue()
      .parallel_for(sycl::nd_range<1>(global, local),
                    [=](sycl::nd_item<1> it) {
                      const int block_idx = it.get_group(0);
                      const int tid = it.get_local_id(0);
                      const int block_offset = block_idx * mem_size;
                      int running_total = 0;

                      for (int base = 0; base < nall; base += TPB_SYCL) {
                        int ii = base + tid;

                        int i_data = -1;
                        if (ii < nall) {
                          i_data = temp_nlist[block_offset + ii];
                        }

                        int o_data = (i_data == -1) ? 0 : 1;

                        int scan_val = sycl::exclusive_scan_over_group(
                            it.get_group(), o_data, sycl::plus<int>());

                        int block_aggregate = sycl::reduce_over_group(
                            it.get_group(), o_data, sycl::plus<int>());

                        int old_prefix = running_total;
                        if (tid == 0) {
                          running_total += block_aggregate;
                        }
                        running_total =
                            sycl::group_broadcast(it.get_group(), running_total,
                                                  0);

                        o_data = old_prefix + scan_val;

                        sycl::group_barrier(it.get_group());

                        if (ii < nall && i_data != -1) {
                          nei_order[block_offset + ii] = o_data;
                        }

                        if (ii == nall - 1) {
                          o_data += (i_data == -1) ? 0 : 1;
                          numneigh[block_idx] = o_data;
                        }
                      }
                    })
      .wait();
}

}  // namespace deepmd