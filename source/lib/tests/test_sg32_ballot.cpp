#include <sycl/sycl.hpp>
#include <cstdio>
#include <vector>

int main() {
  sycl::queue q;
  // Force sub_group size 32 via kernel attribute
  std::vector<unsigned> results(2, 0xDEAD);
  {
    sycl::buffer<unsigned> buf(results.data(), 2);
    q.submit([&](sycl::handler& h) {
      auto acc = buf.get_access<sycl::access::mode::write>(h);
      // Use reqd_sub_group_size to force 32-lane SG
      h.parallel_for(sycl::nd_range<1>({256}, {256}),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        int r = it.get_local_id(0);
        auto sg = it.get_sub_group();
        unsigned sg_sz = sg.get_local_linear_range();
        // Pred: lanes 0-15 are true in SG 0, lanes 16-31 true in SG 1
        bool pred = (r < 32);
        unsigned mbits = 0;
        {
          auto m = sycl::ext::oneapi::group_ballot(sg, pred);
          m.extract_bits(mbits);
        }
        if (r == 0) {
          acc[0] = mbits;
          acc[1] = sg_sz;
        }
      });
    });
  }
  q.wait();
  printf("SG size: %u\n", results[1]);
  printf("SG 0 ballot: 0x%08x\n", results[0]);
  // Expected: all 32 lanes in SG 0 have pred=true -> 0xFFFFFFFF
  bool ok = (results[0] == 0xFFFFFFFF);
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
