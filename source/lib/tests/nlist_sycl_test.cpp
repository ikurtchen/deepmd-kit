#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

#include "device.h"
#include "gpu_sycl.h"

namespace deepmd {
void nlist_filter_ftype_sycl(int* ftype_out,
                              const int* ftype_in,
                              const int nloc);
}

int main() {
  sycl::queue& q = deepmd::dp_sycl_queue();
  std::printf("device: %s\n",
              q.get_device().get_info<sycl::info::device::name>().c_str());

  int passed = 0;
  int failed = 0;

  const int nloc = 10;
  std::vector<int> ftype_in = {-1, 0, 1, 2, -1, 3, 0, -1, 4, 5};
  std::vector<int> ftype_ref(nloc);
  for (int i = 0; i < nloc; i++) {
    ftype_ref[i] = ftype_in[i] >= 0 ? 0 : -1;
  }

  // Test 1: nlist_filter_ftype
  {
    std::printf("Test 1: nlist_filter_ftype (n=%d)\n", nloc);
    int *ftype_out_dev = NULL, *ftype_in_dev = NULL;
    deepmd::malloc_device_memory(ftype_out_dev, nloc);
    deepmd::malloc_device_memory_sync(ftype_in_dev, ftype_in);

    deepmd::nlist_filter_ftype_sycl(ftype_out_dev, ftype_in_dev, nloc);

    std::vector<int> ftype_sycl(nloc);
    deepmd::memcpy_device_to_host(ftype_out_dev, ftype_sycl);

    bool ok = true;
    for (int i = 0; i < nloc; i++) {
      if (ftype_sycl[i] != ftype_ref[i]) {
        std::printf("  mismatch at %d: got %d expected %d\n", i, ftype_sycl[i],
                    ftype_ref[i]);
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

    deepmd::delete_device_memory(ftype_out_dev);
    deepmd::delete_device_memory(ftype_in_dev);
  }

  std::printf("\n==========\nResults: %d passed, %d failed\n", passed, failed);
  return (failed > 0) ? 1 : 0;
}