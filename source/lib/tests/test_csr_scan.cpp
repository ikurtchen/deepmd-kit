// SPDX-License-Identifier: LGPL-3.0-or-later
// Debug: test CSR scan on Intel GPU
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <cstdint>

static void rand_fill_int(std::vector<int>& v, unsigned seed, int max_val) {
  srand(seed);
  for (size_t i = 0; i < v.size(); ++i)
    v[i] = rand() % max_val;
}

int main() {
  sycl::queue q;
  
  constexpr int TILE = 64;
  constexpr int NW = (TILE + 31) / 32;
  constexpr int kThreads = 256;
  constexpr int n_edge = 32;
  constexpr int n_node = 8;
  
  // Build edge dst array: 32 edges, dst values 0..7 (4 edges per node)
  std::vector<int> dst_vec(TILE, -1);
  std::vector<int> order(TILE);
  // Simulate: sorted edges by dst
  int e = 0;
  for (int node = 0; node < n_node; node++) {
    for (int k = 0; k < 4; k++) {
      order[e] = e;
      dst_vec[e++] = node;
    }
  }
  // Pad: remaining TILE entries stay -1
  for (int i = e; i < TILE; i++) order[i] = i;
  
  // Output: run_node, run_begin, run_of, n_runs
  std::vector<int> out_node(TILE), out_begin(TILE + 1), out_runof(TILE), out_nruns(1);
  std::vector<unsigned> out_sg(4, 0xDEADBEEF), out_hwm(2, 0xDEADBEEF);
  
  {
    sycl::buffer<int> buf_dst(dst_vec.data(), TILE);
    sycl::buffer<int> buf_node(out_node.data(), TILE);
    sycl::buffer<int> buf_begin(out_begin.data(), TILE + 1);
    sycl::buffer<int> buf_runof(out_runof.data(), TILE);
    sycl::buffer<int> buf_nruns(out_nruns.data(), 1);
    sycl::buffer<unsigned> buf_sg(out_sg.data(), 4);
    sycl::buffer<unsigned> buf_hwm(out_hwm.data(), 2);
    
    q.submit([&](sycl::handler& h) {
      auto dst = buf_dst.get_access<sycl::access::mode::read>(h);
      auto node = buf_node.get_access<sycl::access::mode::write>(h);
      auto begin = buf_begin.get_access<sycl::access::mode::write>(h);
      auto runof = buf_runof.get_access<sycl::access::mode::write>(h);
      auto nruns = buf_nruns.get_access<sycl::access::mode::write>(h);
      auto dbg_sg = buf_sg.get_access<sycl::access::mode::write>(h);
      auto dbg_hwm = buf_hwm.get_access<sycl::access::mode::write>(h);
      sycl::local_accessor<unsigned, 1> sg_sm(sycl::range<1>(2 * NW), h);
      sycl::local_accessor<unsigned, 1> masks(sycl::range<1>(NW), h);
      
      h.parallel_for(sycl::nd_range<1>({kThreads}, {kThreads}), [=](sycl::nd_item<1> it) {
        int tid = it.get_local_id(0);
        int r = tid;
        auto sg = it.get_sub_group();
        const unsigned sg_id = sg.get_group_linear_id();
        const int rows = n_edge;
        
        // Ballot -> per-SG slot (only SG leader writes to avoid races)
        bool head = (r < rows && (r == 0 || dst[r] != dst[r - 1]));
        auto m = sycl::ext::oneapi::group_ballot(sg, head);
        unsigned mbits = 0;
        m.extract_bits(mbits);
        const unsigned sg_sz = sg.get_local_linear_range();
        if (r == sg_id * sg_sz) {
          sg_sm[sg_id] = mbits & 0xFFFFu;
        }
        sycl::group_barrier(it.get_group());
        // Combine into head_masks
        if (r < NW) {
          masks[r] = (sg_sm[2 * r + 1] << 16) | sg_sm[2 * r];
        }
        sycl::group_barrier(it.get_group());
        // DEBUG: write back masks
        if (r < 4) dbg_sg[r] = sg_sm[r];
        if (r < 2) dbg_hwm[r] = masks[r];
        sycl::group_barrier(it.get_group());
        
        // CSR scan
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
      });
    });
  }
  q.wait();
  
  printf("sg_sm[0..3]: 0x%08x 0x%08x 0x%08x 0x%08x\n", out_sg[0], out_sg[1], out_sg[2], out_sg[3]);
  printf("head_masks[0..1]: 0x%08x 0x%08x\n", out_hwm[0], out_hwm[1]);
  
  printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  printf("Sub-group size: %lu\n", q.get_device().get_info<sycl::info::device::sub_group_sizes>().front());
  printf("n_runs = %d\n", out_nruns[0]);
  printf("head_masks[%d]:\n", NW);
  printf("Expected runs: 8 (one per node)\n");
  printf("run_node: ");
  for (int i = 0; i < out_nruns[0]; i++) printf("%d ", out_node[i]);
  printf("\nrun_begin: ");
  for (int i = 0; i <= out_nruns[0]; i++) printf("%d ", out_begin[i]);
  printf("\nrun_of[0..31]: ");
  for (int i = 0; i < n_edge; i++) printf("%d ", out_runof[i]);
  printf("\n");
  
  // Validate
  bool ok = true;
  if (out_nruns[0] != 8) { printf("ERROR: expected 8 runs, got %d\n", out_nruns[0]); ok = false; }
  for (int i = 0; i < out_nruns[0]; i++) {
    if (out_node[i] != i) { printf("ERROR: run_node[%d] = %d, expected %d\n", i, out_node[i], i); ok = false; }
    if (out_begin[i] != i * 4) { printf("ERROR: run_begin[%d] = %d, expected %d\n", i, out_begin[i], i*4); ok = false; }
  }
  for (int i = 0; i < n_edge; i++) {
    int expected = i / 4;  // 4 edges per node
    if (out_runof[i] != expected) { printf("ERROR: run_of[%d] = %d, expected %d\n", i, out_runof[i], expected); ok = false; break; }
  }
  if (ok) printf("PASS: CSR scan correct\n");
  else printf("FAIL: CSR scan incorrect\n");
  
  return ok ? 0 : 1;
}
