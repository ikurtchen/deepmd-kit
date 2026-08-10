#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "device.h"
#include "gpu_sycl.h"

namespace deepmd {
void env_mat_sort_sycl(uint_64* key,
                        const int_64 nrows,
                        const int max_nbor_size);
}

namespace {

uint_64 encoding_nbor_info(const int type,
                            const double dist,
                            const int index) {
  return ((uint_64)type << 57) +
         (uint_64)(dist * ((uint_64)1 << 50)) / (1 << 24) * (1 << 24) + index;
}

}  // namespace

static bool check_sorted(const uint_64* data, int ncolumns, int nrows,
                          int max_nbor_size) {
  int errors = 0;
  for (int row = 0; row < nrows; row++) {
    const uint_64* src =
        data + row * max_nbor_size;
    const uint_64* dst =
        data + nrows * max_nbor_size + row * max_nbor_size;

    std::vector<uint_64> row_copy(src, src + ncolumns);
    std::sort(row_copy.begin(), row_copy.end());

    for (int j = 0; j < ncolumns; j++) {
      if (dst[j] != row_copy[j]) {
        if (errors < 10) {
          std::printf(
              "  row %d col %d: got 0x%016llx expected 0x%016llx\n", row, j,
              (unsigned long long)dst[j], (unsigned long long)row_copy[j]);
        }
        errors++;
      }
    }
  }
  if (errors > 0) {
    std::printf("  %d total sort mismatches\n", errors);
    return false;
  }
  return true;
}

int main() {
  sycl::queue& q = deepmd::dp_sycl_queue();
  std::printf("device: %s\n",
              q.get_device().get_info<sycl::info::device::name>().c_str());

  int passed = 0;
  int failed = 0;

  const int nrows = 4;
  const int nframes = 1;
  const int nloc = 4;

  struct TestCase {
    int max_nbor_size;
    const char* name;
  };
  TestCase cases[] = {
      {256, "sort_256"},
      {512, "sort_512"},
      {1024, "sort_1024"},
      {2048, "sort_2048"},
      {4096, "sort_4096"},
  };

  for (const auto& tc : cases) {
    std::printf("Test: env_mat_sort %s (max_nbor=%d, nrows=%d)\n",
                tc.name, tc.max_nbor_size, nrows);

    int total_inputs = nrows * tc.max_nbor_size;
    int total_outputs = nrows * tc.max_nbor_size;
    int total = total_inputs + total_outputs;

    std::vector<uint_64> host_data(total, static_cast<uint_64>(-1));
    std::srand(42);
    int nfill = tc.max_nbor_size / 2;
    for (int row = 0; row < nrows; row++) {
      for (int j = 0; j < nfill; j++) {
        int t = j % 3;
        double dist = 0.5 + (double)(std::rand() % 100) / 100.0;
        int idx = j * 10 + row;
        host_data[row * tc.max_nbor_size + j] =
            encoding_nbor_info(t, dist, idx);
      }
    }

    uint_64* key_dev = sycl::malloc_device<uint_64>(total, q);
    q.memcpy(key_dev, host_data.data(), sizeof(uint_64) * total).wait();

    deepmd::env_mat_sort_sycl(key_dev, nrows, tc.max_nbor_size);
    q.wait();

    std::vector<uint_64> result(total);
    q.memcpy(result.data(), key_dev, sizeof(uint_64) * total).wait();

    bool ok = check_sorted(result.data(), tc.max_nbor_size, nrows,
                           tc.max_nbor_size);
    if (ok) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL\n");
      failed++;
    }

    sycl::free(key_dev, q);
  }

  std::printf("\n==========\nResults: %d passed, %d failed\n", passed, failed);
  return (failed > 0) ? 1 : 0;
}