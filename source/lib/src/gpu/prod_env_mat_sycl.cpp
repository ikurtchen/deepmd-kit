#include <sycl/sycl.hpp>

#include "device.h"
#include "gpu_sycl.h"

namespace {

uint_64 encoding_nbor_info(const int type,
                           const double dist,
                           const int index) {
  return ((uint_64)type << 57) +
         (uint_64)(dist * ((uint_64)1 << 50)) / (1 << 24) * (1 << 24) + index;
}

void decoding_nbor_info(int& type, int& index, const uint_64 key) {
  type = static_cast<int>(key >> 57);
  index = key & 0xFFFFFF;
}

}  // namespace

namespace deepmd {

void env_mat_enc_dec_sycl(uint_64* key,
                           int* out_type,
                           int* out_index,
                           const int* in_type,
                           const double* in_dist,
                           const int* in_index,
                           const int size) {
  const int THREAD_ITEMS = 256;
  const int BLOCK_NUMS = (size + THREAD_ITEMS - 1) / THREAD_ITEMS;
  sycl::range<1> global(BLOCK_NUMS * THREAD_ITEMS);
  sycl::range<1> local(THREAD_ITEMS);
  dp_sycl_queue()
      .parallel_for(sycl::nd_range<1>(global, local),
                    [=](sycl::nd_item<1> it) {
                      int idx = it.get_global_id(0);
                      if (idx >= size) return;
                      key[idx] = encoding_nbor_info(in_type[idx],
                                                    in_dist[idx],
                                                    in_index[idx]);
                      decoding_nbor_info(out_type[idx], out_index[idx],
                                         key[idx]);
                    })
      .wait();
}

void env_mat_i_idx_sycl(int* i_idx,
                         const int nloc,
                         const int nframes,
                         const int* ilist) {
  const int total = nframes * nloc;
  const int THREAD_ITEMS = 256;
  const int BLOCK_NUMS = (total + THREAD_ITEMS - 1) / THREAD_ITEMS;
  sycl::range<1> global(BLOCK_NUMS * THREAD_ITEMS);
  sycl::range<1> local(THREAD_ITEMS);
  dp_sycl_queue()
      .parallel_for(sycl::nd_range<1>(global, local),
                    [=](sycl::nd_item<1> it) {
                      int idx = it.get_global_id(0);
                      if (idx >= total) return;
                      int frame_idx = idx / nloc;
                      i_idx[frame_idx * nloc + ilist[idx]] = idx;
                    })
      .wait();
}

void env_mat_fill_nei_iter_sycl(int* nei_iter_dev,
                                  const uint_64* key,
                                  const int nloc,
                                  const int max_nbor_size,
                                  const int sec_size,
                                  const int nframes) {
  const int LEN = 256;
  const int_64 nrows = int_64(nframes) * nloc;
  const int nblock = (max_nbor_size + LEN - 1) / LEN;
  sycl::range<2> global(nrows, nblock * LEN);
  sycl::range<2> local(1, LEN);
  dp_sycl_queue()
      .parallel_for(sycl::nd_range<2>(global, local),
                    [=](sycl::nd_item<2> it) {
                      int_64 row = it.get_global_id(0);
                      int col = it.get_global_id(1);
                      const uint_64* key_out =
                          key + nrows * max_nbor_size + row * max_nbor_size;
                      int nei_type_cur = -1, nbor_idx_cur = 0;
                      int nei_type_pre = -1, nbor_idx_pre = 0;
                      if (col < max_nbor_size &&
                          key_out[col] != static_cast<uint_64>(-1)) {
                        if (col >= 1) {
                          decoding_nbor_info(nei_type_pre, nbor_idx_pre,
                                             key_out[col - 1]);
                        }
                        decoding_nbor_info(nei_type_cur, nbor_idx_cur,
                                           key_out[col]);
                      }
                      if (nei_type_cur != nei_type_pre) {
                        nei_iter_dev[row * sec_size + nei_type_cur] = col;
                      }
                    })
      .wait();
}

void env_mat_nlist_fill_b_sycl(int* nlist,
                                const int nlist_size,
                                const int nloc,
                                const uint_64* key,
                                const int* sec,
                                const int sec_size,
                                int* nei_iter_dev,
                                const int max_nbor_size,
                                const int nframes) {
  const int LEN = 256;
  const int_64 nrows = int_64(nframes) * nloc;
  const int nblock = (max_nbor_size + LEN - 1) / LEN;
  sycl::range<2> global(nrows, nblock * LEN);
  sycl::range<2> local(1, LEN);
  dp_sycl_queue()
      .parallel_for(sycl::nd_range<2>(global, local),
                    [=](sycl::nd_item<2> it) {
                      int_64 row = it.get_global_id(0);
                      int col = it.get_global_id(1);
                      int* nei_iter = nei_iter_dev + row * sec_size;
                      const uint_64* key_out =
                          key + nrows * max_nbor_size + row * max_nbor_size;
                      int* row_nlist = nlist + row * nlist_size;
                      if (col < max_nbor_size) {
                        if (key_out[col] != static_cast<uint_64>(-1)) {
                          int nei_type = 0, nbor_idx = 0;
                          decoding_nbor_info(nei_type, nbor_idx, key_out[col]);
                          int out_indx =
                              col - nei_iter[nei_type] + sec[nei_type];
                          if (out_indx < sec[nei_type + 1]) {
                            row_nlist[out_indx] = nbor_idx;
                          }
                        }
                      }
                    })
      .wait();
}

void env_mat_nlist_fill_a_sycl(uint_64* key,
                                 const double* coord,
                                 const int* type,
                                 const int* numneigh,
                                 int** firstneigh,
                                 const float rcut,
                                 int* i_idx,
                                 const int max_nbor_size,
                                 const int nloc,
                                 const int nall,
                                 const int nframes) {
  const int LEN = 256;
  const int_64 nrows = int_64(nframes) * nloc;
  const int nblock = (max_nbor_size + LEN - 1) / LEN;
  sycl::range<2> global(nrows, nblock * LEN);
  sycl::range<2> local(1, LEN);
  dp_sycl_queue()
      .parallel_for(sycl::nd_range<2>(global, local),
                    [=](sycl::nd_item<2> it) {
                      const int_64 idx = it.get_global_id(0);
                      const unsigned int idy = it.get_global_id(1);
                      const int frame_idx = idx / nloc;
                      const int atom_idx = idx % nloc;
                      const int nlist_row = i_idx[idx];
                      const int nsize = numneigh[nlist_row];
                      if (idy >= (unsigned int)nsize) return;

                      const int* nei_idx = firstneigh[nlist_row];
                      uint_64* key_in = key + idx * max_nbor_size;
                      const int& j_idx = nei_idx[idy];
                      const int_64 j_idx_nall =
                          int_64(frame_idx) * nall + j_idx;
                      if (type[j_idx_nall] < 0) return;
                      const int_64 i_idx_nall =
                          int_64(frame_idx) * nall + atom_idx;
                      double dx = coord[j_idx_nall * 3 + 0] -
                                  coord[i_idx_nall * 3 + 0];
                      double dy = coord[j_idx_nall * 3 + 1] -
                                  coord[i_idx_nall * 3 + 1];
                      double dz = coord[j_idx_nall * 3 + 2] -
                                  coord[i_idx_nall * 3 + 2];
                      double rr = sycl::sqrt(dx * dx + dy * dy + dz * dz);
                      if (rr <= (double)rcut) {
                        key_in[idy] =
                            ((uint_64)type[j_idx_nall] << 57) +
                            (uint_64)(rr * ((uint_64)1 << 50)) / (1 << 24) *
                                (1 << 24) +
                            j_idx;
                      }
                    })
      .wait();
}

void env_mat_nlist_fill_a_sycl(uint_64* key,
                                const float* coord,
                                const int* type,
                                const int* numneigh,
                                int** firstneigh,
                                const float rcut,
                                int* i_idx,
                                const int max_nbor_size,
                                const int nloc,
                                const int nall,
                                const int nframes) {
  const int LEN = 256;
  const int_64 nrows = int_64(nframes) * nloc;
  const int nblock = (max_nbor_size + LEN - 1) / LEN;
  sycl::range<2> global(nrows, nblock * LEN);
  sycl::range<2> local(1, LEN);
  dp_sycl_queue()
      .parallel_for(sycl::nd_range<2>(global, local),
                    [=](sycl::nd_item<2> it) {
                      const int_64 idx = it.get_global_id(0);
                      const unsigned int idy = it.get_global_id(1);
                      const int frame_idx = idx / nloc;
                      const int atom_idx = idx % nloc;
                      const int nlist_row = i_idx[idx];
                      const int nsize = numneigh[nlist_row];
                      if (idy >= (unsigned int)nsize) return;

                      const int* nei_idx = firstneigh[nlist_row];
                      uint_64* key_in = key + idx * max_nbor_size;
                      const int& j_idx = nei_idx[idy];
                      const int_64 j_idx_nall =
                          int_64(frame_idx) * nall + j_idx;
                      if (type[j_idx_nall] < 0) return;
                      const int_64 i_idx_nall =
                          int_64(frame_idx) * nall + atom_idx;
                      float dx = coord[j_idx_nall * 3 + 0] -
                                 coord[i_idx_nall * 3 + 0];
                      float dy = coord[j_idx_nall * 3 + 1] -
                                 coord[i_idx_nall * 3 + 1];
                      float dz = coord[j_idx_nall * 3 + 2] -
                                 coord[i_idx_nall * 3 + 2];
                      float rr = sycl::sqrt(dx * dx + dy * dy + dz * dz);
                      if (rr <= rcut) {
                        key_in[idy] =
                            ((uint_64)type[j_idx_nall] << 57) +
                            (uint_64)((double)rr * ((uint_64)1 << 50)) /
                                (1 << 24) * (1 << 24) +
                            j_idx;
                      }
                    })
      .wait();
}

constexpr int ITEMS_PER_THREAD_FOR_256 = 4;

void radix_sort_uint64_workgroup(
    const sycl::local_accessor<uint_64, 1>& smem,
    const sycl::local_accessor<uint_64, 1>& smem_alt,
    const int tile_count,
    const int workgroup_size,
    const sycl::nd_item<1>& it,
    uint_64* per_thread_items,
    const int items_per_thread) {

  for (int i = 0; i < items_per_thread; i++) {
    smem[it.get_local_id(0) * items_per_thread + i] = per_thread_items[i];
  }
  sycl::group_barrier(it.get_group());

  for (int bit = 0; bit < 64; bit++) {
    int zero_count = 0;
    for (int i = 0; i < items_per_thread; i++) {
      int idx = it.get_local_id(0) * items_per_thread + i;
      if ((smem[idx] >> bit & 1ULL) == 0) zero_count++;
    }

    int zero_prefix = sycl::exclusive_scan_over_group(
        it.get_group(), zero_count, sycl::plus<int>());
    int total_zeros = sycl::reduce_over_group(
        it.get_group(), zero_count, sycl::plus<int>());

    sycl::group_barrier(it.get_group());

    int zero_idx = zero_prefix;
    int one_idx = total_zeros + (it.get_local_id(0) * items_per_thread -
                                  zero_prefix);

    for (int i = 0; i < items_per_thread; i++) {
      int idx = it.get_local_id(0) * items_per_thread + i;
      if ((smem[idx] >> bit & 1ULL) == 0) {
        smem_alt[zero_idx] = smem[idx];
        zero_idx++;
      } else {
        smem_alt[one_idx] = smem[idx];
        one_idx++;
      }
    }
    sycl::group_barrier(it.get_group());

    for (int i = 0; i < items_per_thread; i++) {
      int idx = it.get_local_id(0) * items_per_thread + i;
      smem[idx] = smem_alt[idx];
    }
    sycl::group_barrier(it.get_group());
  }

  for (int i = 0; i < items_per_thread; i++) {
    per_thread_items[i] =
        smem[it.get_local_id(0) * items_per_thread + i];
  }
}

void launch_env_mat_sort(uint_64* key,
                          const int_64 nrows,
                          const int max_nbor_size,
                          const int items_per_thread,
                          const int block_threads) {
  auto& q = dp_sycl_queue();
  const int tile_count = max_nbor_size;
  sycl::range<1> global(nrows * block_threads);
  sycl::range<1> local(block_threads);

  uint_64* d_in = key;
  uint_64* d_out = key + nrows * max_nbor_size;

  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint_64, 1> smem(
        sycl::range<1>(tile_count), h);
    sycl::local_accessor<uint_64, 1> smem_alt(
        sycl::range<1>(tile_count), h);

    h.parallel_for(sycl::nd_range<1>(global, local),
                   [=](sycl::nd_item<1> it) {
                     const int_64 block_idx = it.get_group(0);
                     const int lid = it.get_local_id(0);
                     const int_64 base_off = block_idx * max_nbor_size;

                     uint_64 my_items[16];
                     for (int i = 0; i < items_per_thread; i++) {
                       my_items[i] = d_in[base_off + lid * items_per_thread + i];
                     }

                     radix_sort_uint64_workgroup(smem, smem_alt, tile_count,
                                                 block_threads, it, my_items,
                                                 items_per_thread);

                     for (int i = 0; i < items_per_thread; i++) {
                       d_out[base_off + lid * items_per_thread + i] = my_items[i];
                     }
                   });
  }).wait();
}

void env_mat_sort_sycl(uint_64* key, const int_64 nrows, const int max_nbor_size) {
  if (max_nbor_size == 256) {
    launch_env_mat_sort(key, nrows, 256, 4, 64);
  } else if (max_nbor_size == 512) {
    launch_env_mat_sort(key, nrows, 512, 4, 128);
  } else if (max_nbor_size == 1024) {
    launch_env_mat_sort(key, nrows, 1024, 8, 128);
  } else if (max_nbor_size == 2048) {
    launch_env_mat_sort(key, nrows, 2048, 8, 256);
  } else if (max_nbor_size == 4096) {
    launch_env_mat_sort(key, nrows, 4096, 16, 256);
  }
}

void env_mat_a_sycl(double* em,
                     double* em_deriv,
                     double* rij,
                     const double* coord,
                     const double* avg,
                     const double* std,
                     const int* type,
                     const int* nlist,
                     const int nnei,
                     const double rmin,
                     const double rmax,
                     const int nloc,
                     const int nall,
                     const int nframes) {
  const int TPB_SYCL = 256;
  const int_64 nblocks = int_64(nframes) * nloc;
  sycl::range<1> global(nblocks * TPB_SYCL);
  sycl::range<1> local(TPB_SYCL);
  dp_sycl_queue()
      .parallel_for(sycl::nd_range<1>(global, local),
                    [=](sycl::nd_item<1> it)
                        [[sycl::reqd_sub_group_size(16)]] {
                      const int_64 bid = it.get_group(0);
                      const unsigned int tid = it.get_local_id(0);
                      const int_64 frame_idx = bid / nloc;
                      const int_64 atom_idx = bid % nloc;
                      const int_64 i_idx_nall = frame_idx * nall + atom_idx;
                      if (type[i_idx_nall] < 0) return;
                      if (tid >= (unsigned int)nnei) return;

                      const int ndescrpt = nnei * 4;
                      const int* row_nlist = nlist + bid * nnei;
                      double* row_rij = rij + bid * nnei * 3;
                      double* row_descript = em + bid * nnei * 4;
                      double* row_descript_deriv = em_deriv + bid * nnei * 12;
                      const int type_idx = type[i_idx_nall];
                      const double* avg_ti = avg + type_idx * ndescrpt;
                      const double* std_ti = std + type_idx * ndescrpt;
                      const double inv_delta_r = 1.0 / (rmax - rmin);

                      for (int ii = tid; ii < nnei; ii += TPB_SYCL) {
                        const int idx_value = ii * 4;
                        const int idx_deriv = ii * 12;

                        if (row_nlist[ii] >= 0) {
                          double rr0, rr1, rr2;
                          const int_64 j_idx =
                              frame_idx * nall + row_nlist[ii];
                          rr0 = coord[j_idx * 3 + 0] -
                                coord[i_idx_nall * 3 + 0];
                          rr1 = coord[j_idx * 3 + 1] -
                                coord[i_idx_nall * 3 + 1];
                          rr2 = coord[j_idx * 3 + 2] -
                                coord[i_idx_nall * 3 + 2];
                          row_rij[ii * 3 + 0] = rr0;
                          row_rij[ii * 3 + 1] = rr1;
                          row_rij[ii * 3 + 2] = rr2;

                          double nr2 = rr0 * rr0 + rr1 * rr1 + rr2 * rr2;
                          double inr = sycl::rsqrt(nr2);
                          double nr = nr2 * inr;
                          double inr2 = inr * inr;
                          double inr4 = inr2 * inr2;
                          double inr3 = inr4 * nr;

                          double sw = 1.0, dsw = 0.0;
                          if (nr < rmin) {
                            dsw = 0.0;
                            sw = 1.0;
                          } else if (nr < rmax) {
                            double uu = (nr - rmin) * inv_delta_r;
                            sw = uu * uu * uu *
                                     (-6.0 * uu * uu + 15.0 * uu - 10.0) +
                                 1.0;
                            dsw = (3.0 * uu * uu *
                                       (-6.0 * uu * uu + 15.0 * uu - 10.0) +
                                   uu * uu * uu * (-12.0 * uu + 15.0)) *
                                  inv_delta_r;
                          } else {
                            dsw = 0.0;
                            sw = 0.0;
                          }

                          double inv_nr = 1.0 / nr;
                          double inv_nr2 = 1.0 / nr2;

                          double dd0 = inv_nr;
                          double dd1 = rr0 * inv_nr2;
                          double dd2 = rr1 * inv_nr2;
                          double dd3 = rr2 * inv_nr2;

                          double vv[12];
                          vv[0] = (rr0 * inr3 * sw - dd0 * dsw * rr0 * inr);
                          vv[1] = (rr1 * inr3 * sw - dd0 * dsw * rr1 * inr);
                          vv[2] = (rr2 * inr3 * sw - dd0 * dsw * rr2 * inr);
                          vv[3] = ((2.0 * rr0 * rr0 * inr4 - inr2) * sw -
                                   dd1 * dsw * rr0 * inr);
                          vv[4] = ((2.0 * rr0 * rr1 * inr4) * sw -
                                   dd1 * dsw * rr1 * inr);
                          vv[5] = ((2.0 * rr0 * rr2 * inr4) * sw -
                                   dd1 * dsw * rr2 * inr);
                          vv[6] = ((2.0 * rr1 * rr0 * inr4) * sw -
                                   dd2 * dsw * rr0 * inr);
                          vv[7] = ((2.0 * rr1 * rr1 * inr4 - inr2) * sw -
                                   dd2 * dsw * rr1 * inr);
                          vv[8] = ((2.0 * rr1 * rr2 * inr4) * sw -
                                   dd2 * dsw * rr2 * inr);
                          vv[9] = ((2.0 * rr2 * rr0 * inr4) * sw -
                                   dd3 * dsw * rr0 * inr);
                          vv[10] = ((2.0 * rr2 * rr1 * inr4) * sw -
                                    dd3 * dsw * rr1 * inr);
                          vv[11] = ((2.0 * rr2 * rr2 * inr4 - inr2) * sw -
                                    dd3 * dsw * rr2 * inr);

                          dd0 *= sw;
                          dd1 *= sw;
                          dd2 *= sw;
                          dd3 *= sw;

                          for (int i = 0; i < 12; i++) {
                            row_descript_deriv[idx_deriv + i] =
                                vv[i] / std_ti[idx_value + i / 3];
                          }
                          row_descript[idx_value + 0] =
                              (dd0 - avg_ti[idx_value + 0]) /
                              std_ti[idx_value + 0];
                          row_descript[idx_value + 1] =
                              (dd1 - avg_ti[idx_value + 1]) /
                              std_ti[idx_value + 1];
                          row_descript[idx_value + 2] =
                              (dd2 - avg_ti[idx_value + 2]) /
                              std_ti[idx_value + 2];
                          row_descript[idx_value + 3] =
                              (dd3 - avg_ti[idx_value + 3]) /
                              std_ti[idx_value + 3];
                        } else {
                          row_descript[idx_value + 0] -=
                              avg_ti[idx_value + 0] / std_ti[idx_value + 0];
                          row_descript[idx_value + 1] -=
                              avg_ti[idx_value + 1] / std_ti[idx_value + 1];
                          row_descript[idx_value + 2] -=
                              avg_ti[idx_value + 2] / std_ti[idx_value + 2];
                          row_descript[idx_value + 3] -=
                              avg_ti[idx_value + 3] / std_ti[idx_value + 3];
                        }
                      }
                    })
      .wait();
}

void env_mat_r_sycl(double* em,
                     double* em_deriv,
                     double* rij,
                     const double* coord,
                     const double* avg,
                     const double* std,
                     const int* type,
                     const int* nlist,
                     const int nnei,
                     const double rmin,
                     const double rmax,
                     const int nloc,
                     const int nall,
                     const int nframes) {
  const int TPB_SYCL = 256;
  const int_64 nblocks = int_64(nframes) * nloc;
  sycl::range<1> global(nblocks * TPB_SYCL);
  sycl::range<1> local(TPB_SYCL);
  dp_sycl_queue()
      .parallel_for(sycl::nd_range<1>(global, local),
                    [=](sycl::nd_item<1> it) {
                      const int_64 bid = it.get_group(0);
                      const unsigned int tid = it.get_local_id(0);
                      if (tid >= (unsigned int)nnei) return;
                      const int_64 frame_idx = bid / nloc;
                      const int_64 atom_idx = bid % nloc;
                      const int_64 i_idx_nall = frame_idx * nall + atom_idx;
                      if (type[i_idx_nall] < 0) return;

                      const int ndescrpt = nnei;
                      const int* row_nlist = nlist + bid * nnei;
                      double* row_rij = rij + bid * nnei * 3;
                      double* row_em = em + bid * nnei;
                      double* row_em_deriv = em_deriv + bid * nnei * 3;

                      for (int ii = tid; ii < nnei; ii += TPB_SYCL) {
                        const int idx_value = ii;
                        const int idx_deriv = ii * 3;

                        if (row_nlist[ii] >= 0) {
                          double rr0, rr1, rr2;
                          const int_64 j_idx =
                              frame_idx * nall + row_nlist[ii];
                          rr0 = coord[j_idx * 3 + 0] -
                                coord[i_idx_nall * 3 + 0];
                          rr1 = coord[j_idx * 3 + 1] -
                                coord[i_idx_nall * 3 + 1];
                          rr2 = coord[j_idx * 3 + 2] -
                                coord[i_idx_nall * 3 + 2];
                          row_rij[ii * 3 + 0] = rr0;
                          row_rij[ii * 3 + 1] = rr1;
                          row_rij[ii * 3 + 2] = rr2;

                          double nr2 = rr0 * rr0 + rr1 * rr1 + rr2 * rr2;
                          double inr = sycl::rsqrt(nr2);
                          double nr = nr2 * inr;
                          double inr2 = inr * inr;
                          double inr4 = inr2 * inr2;
                          double inr3 = inr4 * nr;

                          double sw = 1.0, dsw = 0.0;
                          if (nr < rmin) {
                            dsw = 0.0;
                            sw = 1.0;
                          } else if (nr < rmax) {
                            double uu = (nr - rmin) / (rmax - rmin);
                            double du = 1.0 / (rmax - rmin);
                            sw = uu * uu * uu *
                                     (-6.0 * uu * uu + 15.0 * uu - 10.0) +
                                 1.0;
                            dsw = (3.0 * uu * uu *
                                       (-6.0 * uu * uu + 15.0 * uu - 10.0) +
                                   uu * uu * uu * (-12.0 * uu + 15.0)) *
                                  du;
                          } else {
                            dsw = 0.0;
                            sw = 0.0;
                          }

                          double dd = 1.0 / nr;
                          double vv[3];
                          vv[0] = (rr0 * inr3 * sw - dd * dsw * rr0 * inr);
                          vv[1] = (rr1 * inr3 * sw - dd * dsw * rr1 * inr);
                          vv[2] = (rr2 * inr3 * sw - dd * dsw * rr2 * inr);

                          dd *= sw;

                          int type_idx = type[i_idx_nall];
                          for (int i = 0; i < 3; i++) {
                            row_em_deriv[idx_deriv + i] =
                                vv[i] / std[type_idx * ndescrpt + idx_value + i / 3];
                          }
                          row_em[idx_value] =
                              (dd - avg[type_idx * ndescrpt + idx_value]) /
                              std[type_idx * ndescrpt + idx_value];
                        } else {
                          int type_idx = type[i_idx_nall];
                          row_em[idx_value] -=
                              avg[type_idx * ndescrpt + idx_value] /
                              std[type_idx * ndescrpt + idx_value];
                        }
                      }
                    })
      .wait();
}

}  // namespace deepmd