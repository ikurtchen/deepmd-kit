#include <sycl/sycl.hpp>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <algorithm>

using FPTYPE = float;

template <typename FPTYPE, int MTILE>
void tabulate_fusion_se_a_sycl(
    FPTYPE* out, const FPTYPE* table, const FPTYPE* em_x, const FPTYPE* em,
    const FPTYPE* two_embed, FPTYPE lower, FPTYPE upper, FPTYPE max,
    FPTYPE stride0, FPTYPE stride1, int nnei, int last_layer_size,
    bool is_sorted, int nloc, sycl::queue& q);

void rand_fill(std::vector<FPTYPE>& v) {
  for (size_t i = 0; i < v.size(); ++i)
    v[i] = (FPTYPE)((double)rand() / RAND_MAX * 10.0);
}

struct Shape {
  const char* name;
  const char* cls;
  int nloc, nnei, ndescrpt, last_layer_size;
};

struct BenchmarkResult {
  double median_ms, p90_ms, stddev_ms, min_ms;
  bool valid;
};

BenchmarkResult benchmark_kernel(sycl::queue& q, int nloc, int nnei,
                                  int ndescrpt, int last_layer_size,
                                  int warmup, int iters) {
  constexpr int n_table = 100;
  int MTILE = ndescrpt;

  std::vector<FPTYPE> table_h(n_table * last_layer_size * 6),
      em_x_h(nloc * nnei), em_h(nloc * nnei * MTILE);
  std::vector<FPTYPE> two_embed_h(nloc * nnei * last_layer_size);

  rand_fill(table_h);
  rand_fill(em_x_h);
  rand_fill(em_h);
  rand_fill(two_embed_h);

  FPTYPE lower = 0.0f, upper = 2.0f, max = 5.0f, stride0 = 0.25f, stride1 = 0.5f;
  bool is_sorted = false;

  FPTYPE *d_out = sycl::malloc_device<FPTYPE>(nloc * MTILE * last_layer_size, q);
  FPTYPE *d_table = sycl::malloc_device<FPTYPE>(table_h.size(), q);
  FPTYPE *d_em_x = sycl::malloc_device<FPTYPE>(em_x_h.size(), q);
  FPTYPE *d_em = sycl::malloc_device<FPTYPE>(em_h.size(), q);
  FPTYPE *d_two_embed = sycl::malloc_device<FPTYPE>(two_embed_h.size(), q);
  FPTYPE *d_two = d_two_embed;

  q.memcpy(d_table, table_h.data(), table_h.size() * sizeof(FPTYPE));
  q.memcpy(d_em_x, em_x_h.data(), em_x_h.size() * sizeof(FPTYPE));
  q.memcpy(d_em, em_h.data(), em_h.size() * sizeof(FPTYPE));
  q.memcpy(d_two, two_embed_h.data(), two_embed_h.size() * sizeof(FPTYPE)).wait();

  auto run_kernel = [&]() {
    if (MTILE == 4) {
      tabulate_fusion_se_a_sycl<FPTYPE, 4>(d_out, d_table, d_em_x, d_em, d_two,
                                            lower, upper, max, stride0, stride1,
                                            nnei, last_layer_size, is_sorted,
                                            nloc, q);
    } else {
      std::fprintf(stderr, "unsupported MTILE=%d\n", MTILE);
      std::abort();
    }
  };

  for (int i = 0; i < warmup; i++) {
    run_kernel();
  }

  std::vector<double> times;
  times.reserve(iters);

  for (int i = 0; i < iters; i++) {
    auto start = std::chrono::high_resolution_clock::now();
    run_kernel();
    q.wait();
    auto end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double, std::milli> elapsed = end - start;
    times.push_back(elapsed.count());
  }

  sycl::free(d_out, q);
  sycl::free(d_table, q);
  sycl::free(d_em_x, q);
  sycl::free(d_em, q);
  sycl::free(d_two_embed, q);

  std::sort(times.begin(), times.end());
  BenchmarkResult r;
  r.valid = true;
  r.median_ms = times[iters / 2];
  r.min_ms = times[0];
  r.p90_ms = times[std::min(iters - 1, (int)(iters * 0.9))];

  double sum = 0, sq = 0;
  for (auto t : times) { sum += t; sq += t * t; }
  double mean = sum / iters;
  r.stddev_ms = std::sqrt(sq / iters - mean * mean);

  return r;
}

int main(int argc, char** argv) {
  srand(42);

  bool verbose = false;
  int warmup = 3, iters = 20;
  for (int i = 1; i < argc; i++) {
    std::string a(argv[i]);
    if (a == "-v") verbose = true;
    else if (a == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
    else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
  }

  try {
    sycl::queue q{sycl::gpu_selector_v,
                  sycl::property::queue::enable_profiling{}};
    auto dev = q.get_device();
    std::printf("# device: %s\n", dev.get_info<sycl::info::device::name>().c_str());
    std::printf("# max_work_group_size: %zu\n",
                dev.get_info<sycl::info::device::max_work_group_size>());

    auto sgs = dev.get_info<sycl::info::device::sub_group_sizes>();
    std::printf("# sub_group_sizes: ");
    for (auto s : sgs) std::printf("%d ", (int)s);
    std::printf("\n");

    Shape shapes[] = {
      // Edge cases — small
      {"small_test",   "edge",   2,    4, 4, 8},
      // Medium — typical training sizes
      {"medium_64",    "model",  8,   64, 4, 64},
      {"medium_128",   "model",  8,  128, 4, 128},
      // Large — production-like
      {"large_192_nei", "model", 16, 192, 4, 120},
      // General — saturating
      {"general_512",  "general", 32, 256, 4, 128},
      // Edge — large last_layer_size
      {"edge_large_ls", "edge",   4,  32, 4, 256},
      // Edge — single atom
      {"edge_single",  "edge",   1,  16, 4, 32},
    };
    constexpr int nshapes = sizeof(shapes) / sizeof(shapes[0]);

    std::printf("# warmup=%d iters=%d\n", warmup, iters);
    std::printf("# shape,class,nloc,nnei,ndescrpt,last_layer_size,"
                "median_ms,p90_ms,stddev_ms,min_ms\n");

    for (int si = 0; si < nshapes; si++) {
      auto& s = shapes[si];
      if (verbose) {
        std::fprintf(stderr, "  benchmarking %s (nloc=%d nnei=%d ls=%d MTILE=%d)...\n",
                     s.name, s.nloc, s.nnei, s.last_layer_size, s.ndescrpt);
      }
      auto r = benchmark_kernel(q, s.nloc, s.nnei, s.ndescrpt,
                                s.last_layer_size, warmup, iters);
      if (r.valid) {
        std::printf("%s,%s,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f\n",
                    s.name, s.cls, s.nloc, s.nnei, s.ndescrpt,
                    s.last_layer_size, r.median_ms, r.p90_ms,
                    r.stddev_ms, r.min_ms);
      }
    }

  } catch (sycl::exception& e) {
    std::fprintf(stderr, "SYCL exception: %s\n", e.what());
    return 1;
  }
  return 0;
}