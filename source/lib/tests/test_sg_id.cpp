#include <sycl/sycl.hpp>
#include <cstdio>
#include <vector>

int main() {
  sycl::queue q;
  std::vector<unsigned> sg_ids(256, 0xDEAD);
  std::vector<unsigned> sg_sizes(256, 0xDEAD);
  {
    sycl::buffer<unsigned> buf_sg(sg_ids.data(), 256);
    sycl::buffer<unsigned> buf_sz(sg_sizes.data(), 256);
    q.submit([&](sycl::handler& h) {
      auto sg = buf_sg.get_access<sycl::access::mode::write>(h);
      auto sz = buf_sz.get_access<sycl::access::mode::write>(h);
      h.parallel_for(sycl::nd_range<1>({256}, {256}), [=](sycl::nd_item<1> it) {
        int tid = it.get_local_id(0);
        auto s = it.get_sub_group();
        sg[tid] = s.get_group_linear_id();
        sz[tid] = s.get_local_linear_range();
      });
    });
  }
  q.wait();
  printf("Sub-group sizes (first 32): ");
  for (int i = 0; i < 32; i++) printf("%u ", sg_sizes[i]);
  printf("\nSub-group IDs (first 32): ");
  for (int i = 0; i < 32; i++) printf("%u ", sg_ids[i]);
  printf("\n");
  return 0;
}
