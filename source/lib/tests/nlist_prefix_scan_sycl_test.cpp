#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

#include "device.h"
#include "gpu_sycl.h"

namespace deepmd {
void nlist_prefix_scan_sycl(int* numneigh,
                             int* nei_order,
                             const int* temp_nlist,
                             const int mem_size,
                             const int nloc,
                             const int nall,
                             const int nrows);
}

static void cpu_prefix_scan(int* numneigh,
                            int* nei_order,
                            const int* temp_nlist,
                            const int mem_size,
                            const int nloc,
                            const int nall,
                            const int nrows) {
  for (int_64 row = 0; row < nrows; row++) {
    int block_offset = row * mem_size;
    int running_total = 0;
    int num_valid = 0;
    for (int ii = 0; ii < nall; ii++) {
      int i_data = temp_nlist[block_offset + ii];
      if (i_data == -1) {
        continue;
      }
      nei_order[block_offset + ii] = running_total;
      running_total++;
      num_valid++;
    }
    numneigh[row] = num_valid;
  }
}

int main() {
  sycl::queue& q = deepmd::dp_sycl_queue();
  std::printf("device: %s\n",
              q.get_device().get_info<sycl::info::device::name>().c_str());

  int passed = 0;
  int failed = 0;

  for (int nframes = 1; nframes <= 2; nframes++) {
    for (int nloc = 2; nloc <= 4; nloc += 2) {
      int nall = 10;
      int_64 nrows = int_64(nframes) * nloc;
      int mem_size = nall + 5;

      std::printf("Test: nframes=%d nloc=%d nrows=%lld\n", nframes, nloc,
                  (long long)nrows);

      std::vector<int> temp_nlist_host(nrows * mem_size, -1);
      for (int_64 row = 0; row < nrows; row++) {
        for (int ii = 0; ii < nall; ii++) {
          if ((ii % 3) == 0) {
            temp_nlist_host[row * mem_size + ii] = ii;
          }
        }
      }

      std::vector<int> numneigh_ref(nrows, 0);
      std::vector<int> nei_order_ref(nrows * mem_size, 0);
      cpu_prefix_scan(numneigh_ref.data(), nei_order_ref.data(),
                      temp_nlist_host.data(), mem_size, nloc, nall, nrows);

      int *numneigh_dev = NULL, *nei_order_dev = NULL, *temp_nlist_dev = NULL;
      numneigh_dev = sycl::malloc_device<int>(nrows, q);
      nei_order_dev = sycl::malloc_device<int>(nrows * mem_size, q);
      temp_nlist_dev = sycl::malloc_device<int>(nrows * mem_size, q);
      q.memcpy(temp_nlist_dev, temp_nlist_host.data(),
               sizeof(int) * nrows * mem_size)
          .wait();
      q.memset(nei_order_dev, 0, sizeof(int) * nrows * mem_size).wait();

      deepmd::nlist_prefix_scan_sycl(numneigh_dev, nei_order_dev,
                                      temp_nlist_dev, mem_size, nloc, nall,
                                      nrows);

      std::vector<int> numneigh_sycl(nrows);
      std::vector<int> nei_order_sycl(nrows * mem_size);
      deepmd::memcpy_device_to_host(numneigh_dev, numneigh_sycl.data(), nrows);
      deepmd::memcpy_device_to_host(nei_order_dev, nei_order_sycl.data(),
                                    nrows * mem_size);

      bool ok = true;
      for (int_64 row = 0; row < nrows; row++) {
        if (numneigh_sycl[row] != numneigh_ref[row]) {
          std::printf("  numneigh mismatch at row %lld: got %d expected %d\n",
                      (long long)row, numneigh_sycl[row], numneigh_ref[row]);
          ok = false;
          break;
        }
        for (int ii = 0; ii < nall; ii++) {
          int_64 idx = row * mem_size + ii;
          if (nei_order_sycl[idx] != nei_order_ref[idx]) {
            std::printf("  nei_order mismatch at (%lld,%d): got %d expected %d\n",
                        (long long)row, ii, nei_order_sycl[idx],
                        nei_order_ref[idx]);
            ok = false;
            break;
          }
        }
        if (!ok) break;
      }
      if (ok) {
        std::printf("  PASS\n");
        passed++;
      } else {
        std::printf("  FAIL\n");
        failed++;
      }

      sycl::free(numneigh_dev, q);
      sycl::free(nei_order_dev, q);
      sycl::free(temp_nlist_dev, q);
    }
  }

  std::printf("\n==========\nResults: %d passed, %d failed\n", passed, failed);
  return (failed > 0) ? 1 : 0;
}