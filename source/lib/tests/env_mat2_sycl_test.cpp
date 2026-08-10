#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "device.h"
#include "gpu_sycl.h"

namespace deepmd {
void env_mat_fill_nei_iter_sycl(int* nei_iter_dev,
                                 const unsigned long long* key,
                                 const int nloc,
                                 const int max_nbor_size,
                                 const int sec_size,
                                 const int nframes);

void env_mat_nlist_fill_b_sycl(int* nlist,
                                const int nlist_size,
                                const int nloc,
                                const unsigned long long* key,
                                const int* sec,
                                const int sec_size,
                                int* nei_iter_dev,
                                const int max_nbor_size,
                                const int nframes);
}

namespace {

unsigned long long encoding_nbor_info(const int type,
                                      const double dist,
                                      const int index) {
  return ((unsigned long long)type << 57) +
         (unsigned long long)(dist * ((unsigned long long)1 << 50)) /
             (1 << 24) * (1 << 24) +
         index;
}

void decoding_nbor_info(int& type, int& index, const unsigned long long key) {
  type = static_cast<int>(key >> 57);
  index = key & 0xFFFFFF;
}

void fill_nei_iter_cpu_ref(int* nei_iter_ref,
                           const unsigned long long* key_sorted,
                           const int nrows,
                           const int max_nbor_size,
                           const int sec_size) {
  memset(nei_iter_ref, 0, sizeof(int) * nrows * sec_size);
  for (int row = 0; row < nrows; row++) {
    const unsigned long long* key_out =
        key_sorted + nrows * max_nbor_size + row * max_nbor_size;
    int nei_type_cur = -1;
    for (int col = 0; col < max_nbor_size; col++) {
      if (key_out[col] == static_cast<unsigned long long>(-1)) continue;
      int nbor_idx_cur = 0;
      decoding_nbor_info(nei_type_cur, nbor_idx_cur, key_out[col]);
      if (col == 0) {
        nei_iter_ref[row * sec_size + nei_type_cur] = col;
      } else {
        int nei_type_pre = -1, nbor_idx_pre = 0;
        decoding_nbor_info(nei_type_pre, nbor_idx_pre, key_out[col - 1]);
        if (nei_type_cur != nei_type_pre) {
          nei_iter_ref[row * sec_size + nei_type_cur] = col;
        }
      }
    }
  }
}

void nlist_fill_b_cpu_ref(int* nlist_ref,
                          const int nlist_size,
                          const int nrows,
                          const unsigned long long* key_sorted,
                          const int* sec,
                          const int sec_size,
                          const int* nei_iter,
                          const int max_nbor_size) {
  memset(nlist_ref, -1, sizeof(int) * nrows * nlist_size);
  for (int row = 0; row < nrows; row++) {
    const unsigned long long* key_out =
        key_sorted + nrows * max_nbor_size + row * max_nbor_size;
    int* row_nlist = nlist_ref + row * nlist_size;
    const int* nei_iter_row = nei_iter + row * sec_size;
    for (int col = 0; col < max_nbor_size; col++) {
      if (key_out[col] == static_cast<unsigned long long>(-1)) continue;
      int nei_type = 0, nbor_idx = 0;
      decoding_nbor_info(nei_type, nbor_idx, key_out[col]);
      int out_indx = col - nei_iter_row[nei_type] + sec[nei_type];
      if (out_indx < sec[nei_type + 1]) {
        row_nlist[out_indx] = nbor_idx;
      }
    }
  }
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

}  // namespace

int main() {
  sycl::queue& q = deepmd::dp_sycl_queue();
  std::printf("device: %s\n",
              q.get_device().get_info<sycl::info::device::name>().c_str());

  int passed = 0;
  int failed = 0;

  const int nloc = 4;
  const int nframes = 1;
  const int nrows = nloc * nframes;
  const int max_nbor_size = 8;
  const int sec_size = 3;
  const std::vector<int> sec = {0, 3, 5, 8};
  const int nnei = sec.back();

  // Build sorted keys CPU reference (simulate after sort)
  std::vector<unsigned long long> key_sorted(nrows * max_nbor_size * 2,
                                              static_cast<unsigned long long>(-1));
  const int ntypes = 3;
  const int nbor_per_type = 3;
  {
    std::srand(456);
    int idx = 0;
    for (int row = 0; row < nrows; row++) {
      int* type_counts = new int[ntypes]();
      unsigned long long* row_keys =
          key_sorted.data() + nrows * max_nbor_size + row * max_nbor_size;
      for (int t = 0; t < ntypes; t++) {
        for (int k = 0; k < nbor_per_type; k++) {
          int nbor_idx = idx * 10 + k;
          double dist = 0.5 + (double)(std::rand() % 100) / 100.0;
          row_keys[t * nbor_per_type + k] =
              encoding_nbor_info(t, dist, nbor_idx);
        }
      }
      idx++;
      delete[] type_counts;
    }
  }

  // Test 1: env_mat_fill_nei_iter
  {
    std::printf("Test 1: env_mat_fill_nei_iter (nrows=%d)\n", nrows);
    std::vector<int> nei_iter_ref(nrows * sec_size);
    fill_nei_iter_cpu_ref(nei_iter_ref.data(), key_sorted.data(), nrows,
                           max_nbor_size, sec_size);

    unsigned long long* key_dev = NULL;
    int* nei_iter_dev = NULL;
    deepmd::malloc_device_memory_sync(key_dev, key_sorted);
    deepmd::malloc_device_memory(nei_iter_dev, nrows * sec_size);

    deepmd::env_mat_fill_nei_iter_sycl(nei_iter_dev, key_dev, nloc,
                                        max_nbor_size, sec_size, nframes);

    std::vector<int> nei_iter_sycl(nrows * sec_size);
    deepmd::memcpy_device_to_host(nei_iter_dev, nei_iter_sycl);

    deepmd::delete_device_memory(key_dev);
    deepmd::delete_device_memory(nei_iter_dev);

    if (allclose_int(nei_iter_sycl, nei_iter_ref)) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL\n");
      failed++;
    }
  }

  // Test 2: env_mat_nlist_fill_b
  {
    std::printf("Test 2: env_mat_nlist_fill_b (nrows=%d, nnei=%d)\n", nrows,
                nnei);
    std::vector<int> nei_iter_ref2(nrows * sec_size);
    fill_nei_iter_cpu_ref(nei_iter_ref2.data(), key_sorted.data(), nrows,
                           max_nbor_size, sec_size);

    std::vector<int> nlist_ref(nrows * nnei);
    nlist_fill_b_cpu_ref(nlist_ref.data(), nnei, nrows, key_sorted.data(),
                         sec.data(), sec_size, nei_iter_ref2.data(),
                         max_nbor_size);

    unsigned long long* key_dev = NULL;
    int *nlist_dev = NULL, *sec_dev = NULL, *nei_iter_dev = NULL;
    deepmd::malloc_device_memory_sync(key_dev, key_sorted);
    deepmd::malloc_device_memory(nlist_dev, nrows * nnei);
    deepmd::malloc_device_memory_sync(sec_dev, sec);
    deepmd::malloc_device_memory_sync(nei_iter_dev, nei_iter_ref2);

    deepmd::memset_device_memory(nlist_dev, -1, nrows * nnei);

    deepmd::env_mat_nlist_fill_b_sycl(nlist_dev, nnei, nloc, key_dev, sec_dev,
                                       sec_size, nei_iter_dev, max_nbor_size,
                                       nframes);

    std::vector<int> nlist_sycl(nrows * nnei);
    deepmd::memcpy_device_to_host(nlist_dev, nlist_sycl);

    deepmd::delete_device_memory(key_dev);
    deepmd::delete_device_memory(nlist_dev);
    deepmd::delete_device_memory(sec_dev);
    deepmd::delete_device_memory(nei_iter_dev);

    if (allclose_int(nlist_sycl, nlist_ref)) {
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