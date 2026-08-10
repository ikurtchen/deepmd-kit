#include <sycl/sycl.hpp>
#include <cstdio>

int main() {
  sycl::queue q;
  std::vector<unsigned> results(4, 0);
  {
    sycl::buffer<unsigned> buf(results.data(), 4);
    q.submit([&](sycl::handler& h) {
      auto acc = buf.get_access<sycl::access::mode::write>(h);
      h.parallel_for(sycl::nd_range<1>({256}, {256}), [=](sycl::nd_item<1> it) {
        int tid = it.get_local_id(0);
        auto sg = it.get_sub_group();
        unsigned sg_sz = sg.get_local_linear_range();
        bool pred = (tid < 32);
        auto mask = sycl::ext::oneapi::group_ballot(sg, pred);
        unsigned mbits = 0;
        mask.extract_bits(mbits);
        unsigned sg_id = sg.get_group_linear_id();
        if (tid == sg_id * sg_sz) {
          if (sg_id < 4) acc[sg_id] = mbits;
        }
      });
    });
  }
  q.wait();
  printf("Sub-group size: %u\n", q.get_device().get_info<sycl::info::device::sub_group_sizes>().front());
  for (int i = 0; i < 4; i++) {
    printf("SG %d mask: 0x%08x\n", i, results[i]);
  }
  return 0;
}
