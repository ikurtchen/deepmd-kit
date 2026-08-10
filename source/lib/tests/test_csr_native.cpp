// SPDX-License-Identifier: LGPL-3.0-or-later
// Test CSR scan with native SYCL group_ballot (32-lane SG)
#include <sycl/sycl.hpp>
#include <cstdio>
#include <vector>
#include <cstdint>

int main() {
  sycl::queue q;
  constexpr int TILE = 64, NW = TILE / 32, kThreads = 256;
  constexpr int rows = 32;
  
  std::vector<int> dst_vec(TILE, -1);
  for (int i = 0; i < rows; i++) dst_vec[i] = i / 4;  // 4 edges per node, 8 nodes
  
  std::vector<int> out_node(TILE), out_begin(TILE+1), out_runof(TILE), out_nruns(1);
  std::vector<unsigned> out_hwm(NW);
  
  {
    sycl::buffer<int> buf_dst(dst_vec.data(), TILE);
    sycl::buffer<int> buf_node(out_node.data(), TILE);
    sycl::buffer<int> buf_begin(out_begin.data(), TILE+1);
    sycl::buffer<int> buf_runof(out_runof.data(), TILE);
    sycl::buffer<int> buf_nruns(out_nruns.data(), 1);
    sycl::buffer<unsigned> buf_hwm(out_hwm.data(), NW);
    
    q.submit([&](sycl::handler& h) {
      auto dst = buf_dst.get_access<sycl::access::mode::read>(h);
      auto node = buf_node.get_access<sycl::access::mode::write>(h);
      auto begin = buf_begin.get_access<sycl::access::mode::write>(h);
      auto runof = buf_runof.get_access<sycl::access::mode::write>(h);
      auto nruns = buf_nruns.get_access<sycl::access::mode::write>(h);
      auto hwm = buf_hwm.get_access<sycl::access::mode::write>(h);
      sycl::local_accessor<unsigned, 1> masks(sycl::range<1>(NW), h);
      
      h.parallel_for(sycl::nd_range<1>({kThreads}, {kThreads}),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        int r = it.get_local_id(0);
        auto sg = it.get_sub_group();
        bool head = (r < rows && (r == 0 || dst[r] != dst[r - 1]));
        unsigned m = sycl::group_ballot(sg, head);
        if ((r & 31) == 0) masks[r >> 5] = m;
        sycl::group_barrier(it.get_group());
        
        if (r < TILE) {
          const int w = r >> 5, lane = r & 31;
          int idx = 0;
          for (int i = 0; i < NW; i++)
            if (i < w) idx += __builtin_popcount(masks[i]);
          idx += __builtin_popcount(masks[w] & ((1u << lane) - 1u));
          if (r < rows) {
            runof[r] = head ? idx : idx - 1;
            if (head) {
              node[idx] = dst[r];
              begin[idx] = r;
            }
          } else {
            runof[r] = 0;
          }
          if (r == 0) {
            int total = 0;
            for (int i = 0; i < NW; i++) total += __builtin_popcount(masks[i]);
            nruns[0] = total;
            begin[total] = rows;
          }
        }
        if (r < NW) hwm[r] = masks[r];
      });
    });
  }
  q.wait();
  
  printf("head_masks[0]=0x%08x head_masks[1]=0x%08x\n", out_hwm[0], out_hwm[1]);
  printf("n_runs=%d\n", out_nruns[0]);
  printf("run_node: "); for (int i = 0; i < out_nruns[0]; i++) printf("%d ", out_node[i]); printf("\n");
  printf("run_of[0..31]: "); for (int i = 0; i < rows; i++) printf("%d ", out_runof[i]); printf("\n");
  
  bool ok = (out_nruns[0] == 8);
  for (int i = 0; i < rows; i++) if (out_runof[i] != i/4) ok = false;
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
