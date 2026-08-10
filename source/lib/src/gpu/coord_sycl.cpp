#include <sycl/sycl.hpp>

#include <cmath>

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
}  // namespace

namespace deepmd {
template <typename FPTYPE>
void normalize_coord_sycl(FPTYPE* coord,
                          const int natom,
                          const FPTYPE* boxt,
                          const FPTYPE* rec_boxt) {
  const int THREAD_ITEMS = 256;
  const int BLOCK_NUMS = (natom + THREAD_ITEMS - 1) / THREAD_ITEMS;
  sycl::range<1> global(BLOCK_NUMS * THREAD_ITEMS);
  sycl::range<1> local(THREAD_ITEMS);
  dp_sycl_queue()
      .parallel_for(sycl::nd_range<1>(global, local),
                    [=](sycl::nd_item<1> it) {
                      int idx = it.get_global_id(0);
                      if (idx >= natom) return;
                      FPTYPE inter[3];
                      phys2Inter(inter, coord + idx * 3, rec_boxt);
                      for (int dd = 0; dd < 3; ++dd) {
                        inter[dd] = sycl::fmod(inter[dd], (FPTYPE)1.);
                        if (inter[dd] < (FPTYPE)0.) inter[dd] += (FPTYPE)1.;
                      }
                      inter2Phys(coord + idx * 3, inter, boxt);
                    })
      .wait();
}

template <typename FPTYPE>
void copy_coord_sycl(FPTYPE* out_c,
                     int* mapping,
                     const FPTYPE* in_c,
                     const int nall) {
  const int THREAD_ITEMS = 256;
  const int BLOCK_NUMS = (nall + THREAD_ITEMS - 1) / THREAD_ITEMS;
  sycl::range<1> global(BLOCK_NUMS * THREAD_ITEMS);
  sycl::range<1> local(THREAD_ITEMS);
  dp_sycl_queue()
      .parallel_for(sycl::nd_range<1>(global, local),
                    [=](sycl::nd_item<1> it) {
                      int idx = it.get_global_id(0);
                      if (idx >= nall) return;
                      mapping[idx] = idx;
                      for (int dd = 0; dd < 3; dd++) {
                        out_c[idx * 3 + dd] = in_c[idx * 3 + dd];
                      }
                    })
      .wait();
}

template void normalize_coord_sycl<float>(float* coord,
                                           const int natom,
                                           const float* boxt,
                                           const float* rec_boxt);
template void normalize_coord_sycl<double>(double* coord,
                                            const int natom,
                                            const double* boxt,
                                            const double* rec_boxt);
template void copy_coord_sycl<float>(float* out_c,
                                       int* mapping,
                                       const float* in_c,
                                       const int nall);
  template void copy_coord_sycl<double>(double* out_c,
                                        int* mapping,
                                        const double* in_c,
                                        const int nall);

  namespace {

  inline int collapse_index(const int (&idx)[3], const int (&size)[3]) {
    return (idx[0] * size[1] + idx[1]) * size[2] + idx[2];
  }

  inline void index_recover(int in_idx, const int (&size)[3], int (&idx)[3]) {
    idx[2] = in_idx % size[2];
    idx[1] = (in_idx / size[2]) % size[1];
    idx[0] = (in_idx / size[2]) / size[1];
  }

  inline void idx_unshift(int (&idx)[3], const int (&shift)[3]) {
    for (int dd = 0; dd < 3; dd++) {
      idx[dd] -= shift[dd];
    }
  }

  inline int compute_pbc_shift(int idx, int ncell) {
    int shift = 0;
    if (idx < 0) {
      shift = 1;
      while (idx + shift * ncell < 0) {
        shift++;
      }
    } else if (idx >= ncell) {
      shift = -1;
      while (idx + shift * ncell >= ncell) {
        shift--;
      }
    }
    return shift;
  }

  }  // namespace

  template <typename FPTYPE>
  void fill_idx_cellmap_sycl(int* idx_cellmap,
                             int* idx_cellmap_noshift,
                             const FPTYPE* in_c,
                             const FPTYPE* rec_boxt,
                             const int* nat_stt,
                             const int* nat_end,
                             const int* ext_stt,
                             const int* ext_end,
                             const int nloc) {
    const int THREAD_ITEMS = 256;
    const int BLOCK_NUMS = (nloc + THREAD_ITEMS - 1) / THREAD_ITEMS;
    sycl::range<1> global(BLOCK_NUMS * THREAD_ITEMS);
    sycl::range<1> local(THREAD_ITEMS);
    dp_sycl_queue()
        .parallel_for(sycl::nd_range<1>(global, local),
                      [=](sycl::nd_item<1> it) {
                        int idy = it.get_global_id(0);
                        int ext_ncell[3];
                        int global_grid[3];
                        int idx_orig_shift[3];
                        FPTYPE cell_size[3];
                        FPTYPE nat_orig[3];
                        for (int dd = 0; dd < 3; ++dd) {
                          ext_ncell[dd] = ext_end[dd] - ext_stt[dd];
                          global_grid[dd] = nat_end[dd] - nat_stt[dd];
                          idx_orig_shift[dd] = nat_stt[dd] - ext_stt[dd];
                          cell_size[dd] = (FPTYPE)1. / global_grid[dd];
                          nat_orig[dd] = nat_stt[dd] * cell_size[dd];
                        }
                        if (idy < nloc) {
                          int idx_noshift[3];
                          int idx[3];
                          FPTYPE inter[3];
                          phys2Inter(inter, in_c + idy * 3, rec_boxt);
                          for (int dd = 0; dd < 3; ++dd) {
                            idx_noshift[dd] =
                                (inter[dd] - nat_orig[dd]) / cell_size[dd];
                            if (inter[dd] - nat_orig[dd] < (FPTYPE)0.) {
                              idx_noshift[dd]--;
                            }
                            if (idx_noshift[dd] < nat_stt[dd]) {
                              idx_noshift[dd] = nat_stt[dd];
                            } else if (idx_noshift[dd] >= nat_end[dd]) {
                              idx_noshift[dd] = nat_end[dd] - 1;
                            }
                            idx[dd] = idx_noshift[dd] + idx_orig_shift[dd];
                          }
                          idx_cellmap_noshift[idy] =
                              collapse_index(idx_noshift, global_grid);
                          idx_cellmap[idy] = collapse_index(idx, ext_ncell);
                        }
                      })
        .wait();
  }

  void fill_loc_cellnum_map_sycl(int* temp_idx_order,
                                 int* loc_cellnum_map,
                                 const int* idx_cellmap_noshift,
                                 const int nloc,
                                 const int loc_cellnum) {
    const int THREAD_ITEMS = 256;
    const int BLOCK_NUMS = (loc_cellnum + THREAD_ITEMS - 1) / THREAD_ITEMS;
    sycl::range<1> global(BLOCK_NUMS * THREAD_ITEMS);
    sycl::range<1> local(THREAD_ITEMS);
    dp_sycl_queue()
        .parallel_for(sycl::nd_range<1>(global, local),
                      [=](sycl::nd_item<1> it) {
                        int idy = it.get_global_id(0);
                        if (idy < loc_cellnum) {
                          int num = 0;
                          for (int ii = 0; ii < nloc; ii++) {
                            if (idx_cellmap_noshift[ii] == idy) {
                              temp_idx_order[ii] = num;
                              num++;
                            }
                          }
                          loc_cellnum_map[idy] = num;
                        }
                      })
        .wait();
  }

  void fill_total_cellnum_map_sycl(int* total_cellnum_map,
                                   int* mask_cellnum_map,
                                   int* cell_map,
                                   int* cell_shift_map,
                                   const int* nat_stt,
                                   const int* nat_end,
                                   const int* ext_stt,
                                   const int* ext_end,
                                   const int* loc_cellnum_map,
                                   const int total_cellnum) {
    const int THREAD_ITEMS = 256;
    const int BLOCK_NUMS =
        (total_cellnum + THREAD_ITEMS - 1) / THREAD_ITEMS;
    sycl::range<1> global(BLOCK_NUMS * THREAD_ITEMS);
    sycl::range<1> local(THREAD_ITEMS);
    dp_sycl_queue()
        .parallel_for(sycl::nd_range<1>(global, local),
                      [=](sycl::nd_item<1> it) {
                        int idy = it.get_global_id(0);
                        int ext_ncell[3];
                        int global_grid[3];
                        int idx_orig_shift[3];
                        for (int dd = 0; dd < 3; ++dd) {
                          ext_ncell[dd] = ext_end[dd] - ext_stt[dd];
                          global_grid[dd] = nat_end[dd] - nat_stt[dd];
                          idx_orig_shift[dd] = nat_stt[dd] - ext_stt[dd];
                        }
                        if (idy < total_cellnum) {
                          int* shift = cell_shift_map + idy * 3;
                          int idx[3];
                          index_recover(idy, ext_ncell, idx);
                          idx_unshift(idx, idx_orig_shift);
                          shift[0] = compute_pbc_shift(idx[0], global_grid[0]);
                          shift[1] = compute_pbc_shift(idx[1], global_grid[1]);
                          shift[2] = compute_pbc_shift(idx[2], global_grid[2]);
                          bool loc = false;
                          if (shift[0] == 0 && shift[1] == 0 && shift[2] == 0) {
                            loc = true;
                          }
                          for (int dd = 0; dd < 3; dd++) {
                            idx[dd] += shift[dd] * global_grid[dd];
                          }
                          int orig_idy = collapse_index(idx, global_grid);
                          mask_cellnum_map[idy] = loc_cellnum_map[orig_idy];
                          total_cellnum_map[idy] = mask_cellnum_map[idy];
                          if (loc) {
                            mask_cellnum_map[idy] = 0;
                          }
                          cell_map[idy] = orig_idy;
                        }
                      })
        .wait();
  }

  void build_loc_clist_sycl(int* clist,
                            const int* idx_cellmap,
                            const int* idx_order,
                            const int* sec_num_map,
                            const int nloc) {
    const int THREAD_ITEMS = 256;
    const int BLOCK_NUMS = (nloc + THREAD_ITEMS - 1) / THREAD_ITEMS;
    sycl::range<1> global(BLOCK_NUMS * THREAD_ITEMS);
    sycl::range<1> local(THREAD_ITEMS);
    dp_sycl_queue()
        .parallel_for(sycl::nd_range<1>(global, local),
                      [=](sycl::nd_item<1> it) {
                        int idy = it.get_global_id(0);
                        if (idy >= nloc) {
                          return;
                        }
                        int cell_idx = idx_cellmap[idy];
                        int* clist_row = clist + sec_num_map[cell_idx];
                        clist_row[idx_order[idy]] = idy;
                      })
        .wait();
}

  template void fill_idx_cellmap_sycl<float>(int* idx_cellmap,
                                             int* idx_cellmap_noshift,
                                             const float* in_c,
                                             const float* rec_boxt,
                                             const int* nat_stt,
                                             const int* nat_end,
                                             const int* ext_stt,
                                             const int* ext_end,
                                             const int nloc);
  template void fill_idx_cellmap_sycl<double>(int* idx_cellmap,
                                              int* idx_cellmap_noshift,
                                              const double* in_c,
                                              const double* rec_boxt,
                                              const int* nat_stt,
                                              const int* nat_end,
                                              const int* ext_stt,
                                              const int* ext_end,
                                              const int nloc);
}  // namespace deepmd