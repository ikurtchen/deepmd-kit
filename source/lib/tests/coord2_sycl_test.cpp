#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "device.h"
#include "gpu_sycl.h"

namespace deepmd {

template <typename FPTYPE>
void fill_idx_cellmap_sycl(int* idx_cellmap,
                           int* idx_cellmap_noshift,
                           const FPTYPE* in_c,
                           const FPTYPE* rec_boxt,
                           const int* nat_stt,
                           const int* nat_end,
                           const int* ext_stt,
                           const int* ext_end,
                           const int nloc);

void fill_loc_cellnum_map_sycl(int* temp_idx_order,
                               int* loc_cellnum_map,
                               const int* idx_cellmap_noshift,
                               const int nloc,
                               const int loc_cellnum);

void fill_total_cellnum_map_sycl(int* total_cellnum_map,
                                 int* mask_cellnum_map,
                                 int* cell_map,
                                 int* cell_shift_map,
                                 const int* nat_stt,
                                 const int* nat_end,
                                 const int* ext_stt,
                                 const int* ext_end,
                                 const int* loc_cellnum_map,
                                 const int total_cellnum);

void build_loc_clist_sycl(int* clist,
                          const int* idx_cellmap,
                          const int* idx_order,
                          const int* sec_num_map,
                          const int nloc);

}  // namespace deepmd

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
  for (int dd = 0; dd < 3; dd++) idx[dd] -= shift[dd];
}
inline int compute_pbc_shift(int idx, int ncell) {
  int shift = 0;
  if (idx < 0) {
    shift = 1;
    while (idx + shift * ncell < 0) shift++;
  } else if (idx >= ncell) {
    shift = -1;
    while (idx + shift * ncell >= ncell) shift--;
  }
  return shift;
}
}  // namespace

template <typename FPTYPE>
void fill_idx_cellmap_cpu_ref(int* idx_cellmap,
                              int* idx_cellmap_noshift,
                              const FPTYPE* in_c,
                              const FPTYPE* rec_boxt,
                              const int* nat_stt,
                              const int* nat_end,
                              const int* ext_stt,
                              const int* ext_end,
                              const int nloc) {
  int ext_ncell[3], global_grid[3], idx_orig_shift[3];
  FPTYPE cell_size[3], nat_orig[3];
  for (int dd = 0; dd < 3; ++dd) {
    ext_ncell[dd] = ext_end[dd] - ext_stt[dd];
    global_grid[dd] = nat_end[dd] - nat_stt[dd];
    idx_orig_shift[dd] = nat_stt[dd] - ext_stt[dd];
    cell_size[dd] = (FPTYPE)1. / global_grid[dd];
    nat_orig[dd] = nat_stt[dd] * cell_size[dd];
  }
  for (int idy = 0; idy < nloc; idy++) {
    int idx_noshift[3], idx[3];
    FPTYPE inter[3];
    inter[0] = in_c[idy * 3 + 0] * rec_boxt[0] +
               in_c[idy * 3 + 1] * rec_boxt[3] +
               in_c[idy * 3 + 2] * rec_boxt[6];
    inter[1] = in_c[idy * 3 + 0] * rec_boxt[1] +
               in_c[idy * 3 + 1] * rec_boxt[4] +
               in_c[idy * 3 + 2] * rec_boxt[7];
    inter[2] = in_c[idy * 3 + 0] * rec_boxt[2] +
               in_c[idy * 3 + 1] * rec_boxt[5] +
               in_c[idy * 3 + 2] * rec_boxt[8];
    for (int dd = 0; dd < 3; ++dd) {
      idx_noshift[dd] = (inter[dd] - nat_orig[dd]) / cell_size[dd];
      if (inter[dd] - nat_orig[dd] < (FPTYPE)0.) idx_noshift[dd]--;
      if (idx_noshift[dd] < nat_stt[dd])
        idx_noshift[dd] = nat_stt[dd];
      else if (idx_noshift[dd] >= nat_end[dd])
        idx_noshift[dd] = nat_end[dd] - 1;
      idx[dd] = idx_noshift[dd] + idx_orig_shift[dd];
    }
    idx_cellmap_noshift[idy] = collapse_index(idx_noshift, global_grid);
    idx_cellmap[idy] = collapse_index(idx, ext_ncell);
  }
}

void fill_loc_cellnum_map_cpu_ref(int* temp_idx_order,
                                  int* loc_cellnum_map,
                                  const int* idx_cellmap_noshift,
                                  const int nloc,
                                  const int loc_cellnum) {
  memset(temp_idx_order, 0, sizeof(int) * nloc);
  memset(loc_cellnum_map, 0, sizeof(int) * loc_cellnum);
  for (int idy = 0; idy < loc_cellnum; idy++) {
    int num = 0;
    for (int ii = 0; ii < nloc; ii++) {
      if (idx_cellmap_noshift[ii] == idy) {
        temp_idx_order[ii] = num;
        num++;
      }
    }
    loc_cellnum_map[idy] = num;
  }
}

void fill_total_cellnum_map_cpu_ref(int* total_cellnum_map,
                                    int* mask_cellnum_map,
                                    int* cell_map,
                                    int* cell_shift_map,
                                    const int* nat_stt,
                                    const int* nat_end,
                                    const int* ext_stt,
                                    const int* ext_end,
                                    const int* loc_cellnum_map,
                                    const int total_cellnum) {
  int ext_ncell[3], global_grid[3], idx_orig_shift[3];
  for (int dd = 0; dd < 3; ++dd) {
    ext_ncell[dd] = ext_end[dd] - ext_stt[dd];
    global_grid[dd] = nat_end[dd] - nat_stt[dd];
    idx_orig_shift[dd] = nat_stt[dd] - ext_stt[dd];
  }
  for (int idy = 0; idy < total_cellnum; idy++) {
    int* shift = cell_shift_map + idy * 3;
    int idx[3];
    index_recover(idy, ext_ncell, idx);
    idx_unshift(idx, idx_orig_shift);
    shift[0] = compute_pbc_shift(idx[0], global_grid[0]);
    shift[1] = compute_pbc_shift(idx[1], global_grid[1]);
    shift[2] = compute_pbc_shift(idx[2], global_grid[2]);
    bool loc = (shift[0] == 0 && shift[1] == 0 && shift[2] == 0);
    for (int dd = 0; dd < 3; dd++) idx[dd] += shift[dd] * global_grid[dd];
    int orig_idy = collapse_index(idx, global_grid);
    mask_cellnum_map[idy] = loc_cellnum_map[orig_idy];
    total_cellnum_map[idy] = mask_cellnum_map[idy];
    if (loc) mask_cellnum_map[idy] = 0;
    cell_map[idy] = orig_idy;
  }
}

void build_loc_clist_cpu_ref(int* clist,
                             const int* idx_cellmap,
                             const int* idx_order,
                             const int* sec_num_map,
                             const int nloc) {
  for (int idy = 0; idy < nloc; idy++) {
    int cell_idx = idx_cellmap[idy];
    int* clist_row = clist + sec_num_map[cell_idx];
    clist_row[idx_order[idy]] = idy;
  }
}

template <typename FPTYPE>
bool allclose(const std::vector<FPTYPE>& got,
              const std::vector<FPTYPE>& expected,
              double rtol = 1e-5,
              double atol = 1e-7) {
  if (got.size() != expected.size()) return false;
  for (size_t i = 0; i < got.size(); ++i) {
    double diff = std::fabs(double(got[i]) - double(expected[i]));
    if (diff > atol + rtol * std::fabs(double(expected[i]))) {
      std::printf("mismatch at %zu: got %.12g expected %.12g (diff %.12g)\n", i,
                  double(got[i]), double(expected[i]), diff);
      return false;
    }
  }
  return true;
}

bool allclose_int(const std::vector<int>& got,
                  const std::vector<int>& expected) {
  if (got.size() != expected.size()) return false;
  for (size_t i = 0; i < got.size(); ++i) {
    if (got[i] != expected[i]) {
      std::printf("int mismatch at %zu: got %d expected %d\n", i, got[i],
                  expected[i]);
      return false;
    }
  }
  return true;
}

int main() {
  sycl::queue& q = deepmd::dp_sycl_queue();
  std::printf("device: %s\n",
              q.get_device().get_info<sycl::info::device::name>().c_str());

  const int nloc = 10;
  const int nat_stt[3] = {0, 0, 0};
  const int nat_end[3] = {3, 3, 3};
  const int ext_stt[3] = {-1, -1, -1};
  const int ext_end[3] = {4, 4, 4};
  const int loc_cellnum = nat_end[0] * nat_end[1] * nat_end[2];  // 27
  const int total_cellnum =
      (ext_end[0] - ext_stt[0]) * (ext_end[1] - ext_stt[1]) *
      (ext_end[2] - ext_stt[2]);  // 5*5*5=125

  std::vector<double> in_c(nloc * 3);
  std::vector<double> rec_boxt(9);

  // Simple identity box
  for (int i = 0; i < 9; i++) rec_boxt[i] = (i % 4 == 0) ? 1.0 : 0.0;

  std::srand(42);
  for (int i = 0; i < nloc; i++) {
    in_c[i * 3 + 0] = (double)std::rand() / RAND_MAX;
    in_c[i * 3 + 1] = (double)std::rand() / RAND_MAX;
    in_c[i * 3 + 2] = (double)std::rand() / RAND_MAX;
  }

  int passed = 0;
  int failed = 0;

  // Test 1: fill_idx_cellmap
  {
    std::printf("Test 1: fill_idx_cellmap (double, nloc=%d)\n", nloc);

    std::vector<int> idx_cellmap_ref(nloc), idx_cellmap_noshift_ref(nloc);
    fill_idx_cellmap_cpu_ref<double>(
        idx_cellmap_ref.data(), idx_cellmap_noshift_ref.data(), in_c.data(),
        rec_boxt.data(), nat_stt, nat_end, ext_stt, ext_end, nloc);

    int *idx_cellmap_dev = NULL, *idx_cellmap_noshift_dev = NULL;
    double* in_c_dev = NULL;
    double* rec_boxt_dev = NULL;
    int *nat_stt_dev = NULL, *nat_end_dev = NULL, *ext_stt_dev = NULL,
        *ext_end_dev = NULL;

    deepmd::malloc_device_memory(idx_cellmap_dev, nloc);
    deepmd::malloc_device_memory(idx_cellmap_noshift_dev, nloc);
    deepmd::malloc_device_memory_sync(in_c_dev, in_c);
    deepmd::malloc_device_memory_sync(rec_boxt_dev, rec_boxt);
    deepmd::malloc_device_memory_sync(nat_stt_dev, nat_stt, 3);
    deepmd::malloc_device_memory_sync(nat_end_dev, nat_end, 3);
    deepmd::malloc_device_memory_sync(ext_stt_dev, ext_stt, 3);
    deepmd::malloc_device_memory_sync(ext_end_dev, ext_end, 3);

    deepmd::fill_idx_cellmap_sycl<double>(
        idx_cellmap_dev, idx_cellmap_noshift_dev, in_c_dev, rec_boxt_dev,
        nat_stt_dev, nat_end_dev, ext_stt_dev, ext_end_dev, nloc);

    std::vector<int> idx_cellmap_sycl(nloc), idx_cellmap_noshift_sycl(nloc);
    deepmd::memcpy_device_to_host(idx_cellmap_dev, idx_cellmap_sycl);
    deepmd::memcpy_device_to_host(idx_cellmap_noshift_dev,
                                   idx_cellmap_noshift_sycl);

    deepmd::delete_device_memory(idx_cellmap_dev);
    deepmd::delete_device_memory(idx_cellmap_noshift_dev);
    deepmd::delete_device_memory(in_c_dev);
    deepmd::delete_device_memory(rec_boxt_dev);
    deepmd::delete_device_memory(nat_stt_dev);
    deepmd::delete_device_memory(nat_end_dev);
    deepmd::delete_device_memory(ext_stt_dev);
    deepmd::delete_device_memory(ext_end_dev);

    bool ok1 = allclose_int(idx_cellmap_sycl, idx_cellmap_ref);
    bool ok2 = allclose_int(idx_cellmap_noshift_sycl, idx_cellmap_noshift_ref);

    if (ok1 && ok2) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL (idx_cellmap=%d, noshift=%d)\n", ok1 ? 1 : 0,
                  ok2 ? 1 : 0);
      failed++;
    }
  }

  // Test 2: fill_loc_cellnum_map
  {
    std::printf("Test 2: fill_loc_cellnum_map (nloc=%d, loc_cellnum=%d)\n",
                nloc, loc_cellnum);

    // First compute idx_cellmap_noshift on CPU to use as input
    std::vector<int> idx_cellmap_noshift(nloc);
    {
      std::vector<int> idx_cellmap_tmp(nloc);
      fill_idx_cellmap_cpu_ref<double>(idx_cellmap_tmp.data(),
                                       idx_cellmap_noshift.data(), in_c.data(),
                                       rec_boxt.data(), nat_stt, nat_end,
                                       ext_stt, ext_end, nloc);
    }

    std::vector<int> temp_idx_order_ref(nloc);
    std::vector<int> loc_cellnum_map_ref(loc_cellnum);
    fill_loc_cellnum_map_cpu_ref(temp_idx_order_ref.data(),
                                  loc_cellnum_map_ref.data(),
                                  idx_cellmap_noshift.data(), nloc,
                                  loc_cellnum);

    int *temp_idx_order_dev = NULL, *loc_cellnum_map_dev = NULL;
    int* idx_cellmap_noshift_dev = NULL;
    deepmd::malloc_device_memory(temp_idx_order_dev, nloc);
    deepmd::malloc_device_memory(loc_cellnum_map_dev, loc_cellnum);
    deepmd::malloc_device_memory_sync(idx_cellmap_noshift_dev,
                                       idx_cellmap_noshift);

    deepmd::fill_loc_cellnum_map_sycl(temp_idx_order_dev, loc_cellnum_map_dev,
                                       idx_cellmap_noshift_dev, nloc,
                                       loc_cellnum);

    std::vector<int> temp_idx_order_sycl(nloc);
    std::vector<int> loc_cellnum_map_sycl(loc_cellnum);
    deepmd::memcpy_device_to_host(temp_idx_order_dev, temp_idx_order_sycl);
    deepmd::memcpy_device_to_host(loc_cellnum_map_dev, loc_cellnum_map_sycl);

    deepmd::delete_device_memory(temp_idx_order_dev);
    deepmd::delete_device_memory(loc_cellnum_map_dev);
    deepmd::delete_device_memory(idx_cellmap_noshift_dev);

    bool ok1 = allclose_int(temp_idx_order_sycl, temp_idx_order_ref);
    bool ok2 = allclose_int(loc_cellnum_map_sycl, loc_cellnum_map_ref);

    if (ok1 && ok2) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL (temp_idx_order=%d, loc_cellnum_map=%d)\n",
                  ok1 ? 1 : 0, ok2 ? 1 : 0);
      failed++;
    }
  }

  // Test 3: fill_total_cellnum_map
  {
    std::printf(
        "Test 3: fill_total_cellnum_map (loc_cellnum=%d, total_cellnum=%d)\n",
        loc_cellnum, total_cellnum);

    std::vector<int> idx_cellmap_noshift(nloc);
    {
      std::vector<int> idx_cellmap_tmp(nloc);
      fill_idx_cellmap_cpu_ref<double>(idx_cellmap_tmp.data(),
                                       idx_cellmap_noshift.data(), in_c.data(),
                                       rec_boxt.data(), nat_stt, nat_end,
                                       ext_stt, ext_end, nloc);
    }
    std::vector<int> loc_cellnum_map(loc_cellnum);
    {
      std::vector<int> tmp_order(nloc);
      fill_loc_cellnum_map_cpu_ref(tmp_order.data(), loc_cellnum_map.data(),
                                    idx_cellmap_noshift.data(), nloc,
                                    loc_cellnum);
    }

    std::vector<int> total_cellnum_map_ref(total_cellnum);
    std::vector<int> mask_cellnum_map_ref(total_cellnum);
    std::vector<int> cell_map_ref(total_cellnum);
    std::vector<int> cell_shift_map_ref(total_cellnum * 3);
    fill_total_cellnum_map_cpu_ref(
        total_cellnum_map_ref.data(), mask_cellnum_map_ref.data(),
        cell_map_ref.data(), cell_shift_map_ref.data(), nat_stt, nat_end,
        ext_stt, ext_end, loc_cellnum_map.data(), total_cellnum);

    int *total_cellnum_map_dev = NULL, *mask_cellnum_map_dev = NULL;
    int *cell_map_dev = NULL, *cell_shift_map_dev = NULL;
    int *loc_cellnum_map_dev = NULL;
    int *nat_stt_dev = NULL, *nat_end_dev = NULL, *ext_stt_dev = NULL,
        *ext_end_dev = NULL;

    deepmd::malloc_device_memory(total_cellnum_map_dev, total_cellnum);
    deepmd::malloc_device_memory(mask_cellnum_map_dev, total_cellnum);
    deepmd::malloc_device_memory(cell_map_dev, total_cellnum);
    deepmd::malloc_device_memory(cell_shift_map_dev, total_cellnum * 3);
    deepmd::malloc_device_memory_sync(loc_cellnum_map_dev, loc_cellnum_map);
    deepmd::malloc_device_memory_sync(nat_stt_dev, nat_stt, 3);
    deepmd::malloc_device_memory_sync(nat_end_dev, nat_end, 3);
    deepmd::malloc_device_memory_sync(ext_stt_dev, ext_stt, 3);
    deepmd::malloc_device_memory_sync(ext_end_dev, ext_end, 3);

    deepmd::fill_total_cellnum_map_sycl(
        total_cellnum_map_dev, mask_cellnum_map_dev, cell_map_dev,
        cell_shift_map_dev, nat_stt_dev, nat_end_dev, ext_stt_dev, ext_end_dev,
        loc_cellnum_map_dev, total_cellnum);

    std::vector<int> total_cellnum_map_sycl(total_cellnum);
    std::vector<int> mask_cellnum_map_sycl(total_cellnum);
    std::vector<int> cell_map_sycl(total_cellnum);
    std::vector<int> cell_shift_map_sycl(total_cellnum * 3);
    deepmd::memcpy_device_to_host(total_cellnum_map_dev, total_cellnum_map_sycl);
    deepmd::memcpy_device_to_host(mask_cellnum_map_dev, mask_cellnum_map_sycl);
    deepmd::memcpy_device_to_host(cell_map_dev, cell_map_sycl);
    deepmd::memcpy_device_to_host(cell_shift_map_dev, cell_shift_map_sycl);

    deepmd::delete_device_memory(total_cellnum_map_dev);
    deepmd::delete_device_memory(mask_cellnum_map_dev);
    deepmd::delete_device_memory(cell_map_dev);
    deepmd::delete_device_memory(cell_shift_map_dev);
    deepmd::delete_device_memory(loc_cellnum_map_dev);
    deepmd::delete_device_memory(nat_stt_dev);
    deepmd::delete_device_memory(nat_end_dev);
    deepmd::delete_device_memory(ext_stt_dev);
    deepmd::delete_device_memory(ext_end_dev);

    bool ok1 = allclose_int(total_cellnum_map_sycl, total_cellnum_map_ref);
    bool ok2 = allclose_int(mask_cellnum_map_sycl, mask_cellnum_map_ref);
    bool ok3 = allclose_int(cell_map_sycl, cell_map_ref);
    bool ok4 = allclose_int(cell_shift_map_sycl, cell_shift_map_ref);

    if (ok1 && ok2 && ok3 && ok4) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL (total=%d mask=%d cellmap=%d shift=%d)\n",
                  ok1 ? 1 : 0, ok2 ? 1 : 0, ok3 ? 1 : 0, ok4 ? 1 : 0);
      failed++;
    }
  }

  // Test 4: build_loc_clist
  {
    std::printf("Test 4: build_loc_clist (nloc=%d)\n", nloc);

    // Compute inputs on CPU
    std::vector<int> idx_cellmap_noshift(nloc);
    {
      std::vector<int> idx_cellmap_tmp(nloc);
      fill_idx_cellmap_cpu_ref<double>(idx_cellmap_tmp.data(),
                                       idx_cellmap_noshift.data(), in_c.data(),
                                       rec_boxt.data(), nat_stt, nat_end,
                                       ext_stt, ext_end, nloc);
    }
    std::vector<int> idx_order(nloc);
    {
      std::vector<int> lcm(loc_cellnum);
      fill_loc_cellnum_map_cpu_ref(idx_order.data(), lcm.data(),
                                    idx_cellmap_noshift.data(), nloc,
                                    loc_cellnum);
    }
    // Build sec_num_map from loc_cellnum_map
    std::vector<int> sec_num_map(loc_cellnum + 1);
    {
      std::vector<int> loc_cellnum_map(loc_cellnum);
      {
        std::vector<int> tmp_order(nloc);
        fill_loc_cellnum_map_cpu_ref(tmp_order.data(), loc_cellnum_map.data(),
                                      idx_cellmap_noshift.data(), nloc,
                                      loc_cellnum);
      }
      sec_num_map[0] = 0;
      for (int i = 0; i < loc_cellnum; i++) {
        sec_num_map[i + 1] = sec_num_map[i] + loc_cellnum_map[i];
      }
    }
    int total_clist_size = sec_num_map[loc_cellnum];

    std::vector<int> clist_ref(total_clist_size, -1);
    build_loc_clist_cpu_ref(clist_ref.data(), idx_cellmap_noshift.data(),
                             idx_order.data(), sec_num_map.data(), nloc);

    int *clist_dev = NULL, *idx_cellmap_dev = NULL, *idx_order_dev = NULL;
    int* sec_num_map_dev = NULL;
    deepmd::malloc_device_memory(clist_dev, total_clist_size);
    deepmd::malloc_device_memory_sync(idx_cellmap_dev, idx_cellmap_noshift);
    deepmd::malloc_device_memory_sync(idx_order_dev, idx_order);
    deepmd::malloc_device_memory_sync(sec_num_map_dev, sec_num_map);

    deepmd::memset_device_memory(clist_dev, -1, total_clist_size);

    deepmd::build_loc_clist_sycl(clist_dev, idx_cellmap_dev, idx_order_dev,
                                  sec_num_map_dev, nloc);

    std::vector<int> clist_sycl(total_clist_size);
    deepmd::memcpy_device_to_host(clist_dev, clist_sycl);

    deepmd::delete_device_memory(clist_dev);
    deepmd::delete_device_memory(idx_cellmap_dev);
    deepmd::delete_device_memory(idx_order_dev);
    deepmd::delete_device_memory(sec_num_map_dev);

    if (allclose_int(clist_sycl, clist_ref)) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL\n");
      failed++;
    }
  }

  std::printf("\n==========\nResults: %d passed, %d failed\n", passed, failed);
  return (failed > 0) ? 1 : 0;
}