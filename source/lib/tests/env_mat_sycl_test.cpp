#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

#include "device.h"
#include "gpu_sycl.h"

namespace deepmd {
void env_mat_enc_dec_sycl(unsigned long long* key,
                          int* out_type,
                          int* out_index,
                          const int* in_type,
                          const double* in_dist,
                          const int* in_index,
                          const int size);

void env_mat_i_idx_sycl(int* i_idx,
                        const int nloc,
                        const int nframes,
                        const int* ilist);
}

unsigned long long encoding_nbor_info_cpu(const int type,
                                          const double dist,
                                          const int index) {
  return ((unsigned long long)type << 57) +
         (unsigned long long)(dist * ((unsigned long long)1 << 50)) /
             (1 << 24) * (1 << 24) +
         index;
}

void decoding_nbor_info_cpu(int& type,
                            int& index,
                            const unsigned long long key) {
  type = static_cast<int>(key >> 57);
  index = key & 0xFFFFFF;
}

void memcpy_dev_to_host_sycl(const uint_64* device, uint_64* host, int size) {
  deepmd::dp_sycl_queue()
      .memcpy(host, device, sizeof(uint_64) * size)
      .wait();
}

void memcpy_dev_to_host_sycl_int(const int* device, int* host, int size) {
  deepmd::dp_sycl_queue()
      .memcpy(host, device, sizeof(int) * size)
      .wait();
}

int main() {
  sycl::queue& q = deepmd::dp_sycl_queue();
  std::printf("device: %s\n",
              q.get_device().get_info<sycl::info::device::name>().c_str());

  int passed = 0;
  int failed = 0;

  // Test 1: env_mat_enc_dec
  {
    std::printf("Test 1: env_mat_enc_dec (double)\n");
    int n = 10;
    std::vector<int> in_type_cpu = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1};
    std::vector<double> in_dist_cpu = {1.5, 2.3, 3.7, 0.8, 4.2,
                                       5.1, 0.5, 1.9, 2.0, 3.3};
    std::vector<int> in_index_cpu = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100};

    std::vector<unsigned long long> key_ref(n);
    std::vector<int> type_ref(n);
    std::vector<int> index_ref(n);
    for (int i = 0; i < n; i++) {
      key_ref[i] =
          encoding_nbor_info_cpu(in_type_cpu[i], in_dist_cpu[i], in_index_cpu[i]);
      decoding_nbor_info_cpu(type_ref[i], index_ref[i], key_ref[i]);
    }

    uint_64 *key_dev = NULL;
    int *out_type_dev = NULL, *out_index_dev = NULL;
    int *in_type_dev = NULL, *in_index_dev = NULL;
    double* in_dist_dev = NULL;

    key_dev = sycl::malloc_device<uint_64>(n, q);
    out_type_dev = sycl::malloc_device<int>(n, q);
    out_index_dev = sycl::malloc_device<int>(n, q);
    in_type_dev = sycl::malloc_device<int>(n, q);
    in_index_dev = sycl::malloc_device<int>(n, q);
    in_dist_dev = sycl::malloc_device<double>(n, q);
    q.memcpy(in_type_dev, in_type_cpu.data(), sizeof(int) * n).wait();
    q.memcpy(in_dist_dev, in_dist_cpu.data(), sizeof(double) * n).wait();
    q.memcpy(in_index_dev, in_index_cpu.data(), sizeof(int) * n).wait();

    deepmd::env_mat_enc_dec_sycl(key_dev, out_type_dev, out_index_dev,
                                  in_type_dev, in_dist_dev, in_index_dev, n);

    std::vector<uint_64> key_sycl(n);
    std::vector<int> out_type_sycl(n);
    std::vector<int> out_index_sycl(n);
    memcpy_dev_to_host_sycl(key_dev, key_sycl.data(), n);
    memcpy_dev_to_host_sycl_int(out_type_dev, out_type_sycl.data(), n);
    memcpy_dev_to_host_sycl_int(out_index_dev, out_index_sycl.data(), n);

    bool ok = true;
    for (int i = 0; i < n; i++) {
      if (key_sycl[i] != key_ref[i]) {
        std::printf("  key mismatch at %d: got %llu expected %llu\n", i,
                    (unsigned long long)key_sycl[i],
                    (unsigned long long)key_ref[i]);
        ok = false;
      }
      if (out_type_sycl[i] != type_ref[i]) {
        std::printf("  type mismatch at %d: got %d expected %d\n", i,
                    out_type_sycl[i], type_ref[i]);
        ok = false;
      }
      if (out_index_sycl[i] != index_ref[i]) {
        std::printf("  index mismatch at %d: got %d expected %d\n", i,
                    out_index_sycl[i], index_ref[i]);
        ok = false;
      }
    }
    if (ok) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL\n");
      failed++;
    }

    sycl::free(key_dev, q);
    sycl::free(out_type_dev, q);
    sycl::free(out_index_dev, q);
    sycl::free(in_type_dev, q);
    sycl::free(in_index_dev, q);
    sycl::free(in_dist_dev, q);
  }

  // Test 2: env_mat_i_idx
  {
    std::printf("Test 2: env_mat_i_idx\n");
    int nloc = 4;
    int nframes = 2;
    int total = nloc * nframes;
    std::vector<int> ilist_data = {0, 1, 2, 3, 0, 1, 2, 3};
    std::vector<int> i_idx_ref(total);
    for (int i = 0; i < total; i++) {
      int frame_idx = i / nloc;
      i_idx_ref[frame_idx * nloc + ilist_data[i]] = i;
    }

    int *i_idx_dev = NULL, *ilist_dev = NULL;
    i_idx_dev = sycl::malloc_device<int>(total, q);
    ilist_dev = sycl::malloc_device<int>(total, q);
    q.memcpy(ilist_dev, ilist_data.data(), sizeof(int) * total).wait();

    deepmd::env_mat_i_idx_sycl(i_idx_dev, nloc, nframes, ilist_dev);

    std::vector<int> i_idx_sycl(total);
    memcpy_dev_to_host_sycl_int(i_idx_dev, i_idx_sycl.data(), total);

    bool ok = true;
    for (int i = 0; i < total; i++) {
      if (i_idx_sycl[i] != i_idx_ref[i]) {
        std::printf("  mismatch at %d: got %d expected %d\n", i, i_idx_sycl[i],
                    i_idx_ref[i]);
        ok = false;
      }
    }
    if (ok) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL\n");
      failed++;
    }

    sycl::free(i_idx_dev, q);
    sycl::free(ilist_dev, q);
  }

  std::printf("\n==========\nResults: %d passed, %d failed\n", passed, failed);
  return (failed > 0) ? 1 : 0;
}