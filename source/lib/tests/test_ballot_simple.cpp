// SPDX-License-Identifier: LGPL-3.0-or-later
#include <sycl/sycl.hpp>
#include <cstdio>
#include <vector>
#include <cstdint>

int main() {
  sycl::queue q;
  std::vector<unsigned> results(4, 0xDEADBEEF);
  {
    sycl::buffer<unsigned> buf(results.data(), 4);
    q.submit([&](sycl::handler& h) {
      auto acc = buf.get_access<sycl::access::mode::write>(h);
      h.parallel_for(sycl::nd_range<1>({256}, {256}), [=](sycl::nd_item<1> it) {
        int r = it.get_local_id(0);
        auto sg = it.get_sub_group();
        unsigned sg_id = sg.get_group_linear_id();
        unsigned sg_sz = sg.get_local_linear_range();
        // Predicate: lanes 16-31 are true (simulates heads in SG 1)
        bool pred = (r >= 16 && r < 32);
        auto m = sycl::ext::oneapi::group_ballot(sg, pred);
        unsigned mbits = 0;
        m.extract_bits(mbits);
        if (r == sg_id * sg_sz) {
          acc[sg_id] = mbits;
        }
      });
    });
  }
  q.wait();
  for (int i = 0; i < 4; i++) {
    printf("SG %d leader writes: 0x%08x\n", i, results[i]);
  }
  // Expected:
  // SG 0: lanes 0-15, pred=false for all -> 0x00000000
  // SG 1: lanes 16-31, pred=true for all -> 0x0000FFFF (all 16 bits set)
  // SG 2: lanes 32-47, pred=false -> 0x00000000
  // SG 3: lanes 48-63, pred=false -> 0x00000000
  bool ok = (results[0] == 0x00000000 && results[1] == 0x0000FFFF &&
             results[2] == 0x00000000 && results[3] == 0x00000000);
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
