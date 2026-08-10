#include <sycl/sycl.hpp>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <cstdint>

// ---- Copied constants ----
constexpr int kThreads = 256;
constexpr int kTileEdges = 128;
constexpr int kTileStride = kTileEdges + 4;

template <int NW>
void scan_runs(const sycl::nd_item<1>& it, int rows, const int* dst,
               unsigned* head_masks, int* run_node, int* run_begin, int* run_of,
               int* n_runs) {
  constexpr int TILE = NW * 32;
  const int r = it.get_local_id(0);
  auto sg = it.get_sub_group();
  bool head = (r < TILE) && (r < rows && (r == 0 || dst[r] != dst[r - 1]));
  unsigned m_uint = 0;
  {
    auto m = sycl::ext::oneapi::group_ballot(sg, head);
    m.extract_bits(m_uint);
    if ((r & 31) == 0) head_masks[r >> 5] = m_uint;
  }
  if ((r & 31) == 0) head_masks[r >> 5] = m_uint;
  sycl::group_barrier(it.get_group());

  if (r < TILE) {
    const int w = r >> 5, lane = r & 31;
    int idx = 0;
    for (int i = 0; i < NW; ++i) {
      if (i < w) idx += __builtin_popcount(head_masks[i]);
    }
    idx += __builtin_popcount(head_masks[w] & ((1u << lane) - 1u));
    if (r < rows) {
      run_of[r] = head ? idx : idx - 1;
      if (head) {
        run_node[idx] = dst[r];
        run_begin[idx] = r;
      }
    } else {
      run_of[r] = 0;
    }
    if (r == 0) {
      int total = 0;
      for (int i = 0; i < NW; ++i) total += __builtin_popcount(head_masks[i]);
      *n_runs = total;
      run_begin[total] = rows;
    }
  }
  sycl::group_barrier(it.get_group());
}

int main() {
  sycl::queue q;
  constexpr int TILE = 64;
  constexpr int NW = TILE / 32;
  
  std::vector<int> h_dst(TILE, -1);
  std::vector<int> h_run_node(TILE), h_run_begin(TILE+1), h_run_of(TILE);
  int h_n_runs = 0;
  
  // Simulate 3 runs: nodes 0, 1, 0 with edges at positions 0-4, 5-9, 10-19
  for (int i = 0; i < 5; i++) h_dst[i] = 0;
  for (int i = 5; i < 10; i++) h_dst[i] = 1;
  for (int i = 10; i < 20; i++) h_dst[i] = 0;
  int rows = 20;
  
  auto* d_dst = sycl::malloc_device<int>(TILE, q);
  auto* d_head_masks = sycl::malloc_device<unsigned>(NW, q);
  auto* d_run_node = sycl::malloc_device<int>(TILE, q);
  auto* d_run_begin = sycl::malloc_device<int>(TILE+1, q);
  auto* d_run_of = sycl::malloc_device<int>(TILE, q);
  auto* d_n_runs = sycl::malloc_device<int>(1, q);
  
  q.memcpy(d_dst, h_dst.data(), TILE * sizeof(int));
  q.memset(d_n_runs, 0, sizeof(int)).wait();
  
  q.submit([&](sycl::handler& h) {
    h.parallel_for(sycl::nd_range<1>(256, 256), [=](sycl::nd_item<1> it) {
      scan_runs<NW>(it, rows, d_dst, d_head_masks, d_run_node, d_run_begin, d_run_of, d_n_runs);
    });
  }).wait();
  
  q.memcpy(h_run_node.data(), d_run_node, TILE * sizeof(int));
  q.memcpy(h_run_begin.data(), d_run_begin, (TILE+1) * sizeof(int));
  q.memcpy(h_run_of.data(), d_run_of, TILE * sizeof(int));
  q.memcpy(&h_n_runs, d_n_runs, sizeof(int)).wait();
  
  printf("n_runs = %d\n", h_n_runs);
  for (int i = 0; i < h_n_runs; i++) {
    printf("  run %d: node=%d begin=%d end=%d\n", i, h_run_node[i], h_run_begin[i], h_run_begin[i+1]);
  }
  
  printf("Expected: n_runs=3, run0: node=0 [0,5), run1: node=1 [5,10), run2: node=0 [10,20)\n");
  
  sycl::free(d_dst, q);
  sycl::free(d_head_masks, q);
  sycl::free(d_run_node, q);
  sycl::free(d_run_begin, q);
  sycl::free(d_run_of, q);
  sycl::free(d_n_runs, q);
  
  return 0;
}
