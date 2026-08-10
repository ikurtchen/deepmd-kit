// Standalone test for edge_force_virial_sycl.cpp
// CPU oracle vs SYCL: all 4 kernels.

#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>

#include <sycl/sycl.hpp>

void eforce_build_order_sycl(sycl::queue&, long, long, const long*, long*, long*);
void eforce_edge_sycl(sycl::queue&, long, const float*, const float*,
    const char*, const int*, const long*, const long*, const long*,
    float*, float*);
void eforce_reduce_node_sycl(sycl::queue&, long, int, const long*,
    const float*, double*);
void eforce_finalize_sycl(sycl::queue&, long, int, const double*, float*);

// ---- CPU oracles ----

void build_source_order_cpu(long valid, long edge_count, const long* source,
                            long* cursor, long* order) {
  for (long e = 0; e < edge_count; ++e) {
    if (e < valid) order[cursor[source[e]]++] = e;
    else order[e] = e;
  }
}

void edge_force_virial_cpu(long node_count, const float* edge_grad,
                           const float* edge_vec, const char* edge_mask,
                           const int* dst_order, const long* dst_row_ptr,
                           const long* src_order, const long* src_row_ptr,
                           float* force, float* node_virial) {
  for (long n = 0; n < node_count; ++n) {
    float fx = 0, fy = 0, fz = 0;
    float virial[9] = {};
    // destination
    long db = dst_row_ptr[n], de = dst_row_ptr[n + 1];
    for (long p = db; p < de; ++p) {
      long e = dst_order ? dst_order[p] : p;
      if (edge_mask && !edge_mask[e]) continue;
      fx += edge_grad[e * 3 + 0];
      fy += edge_grad[e * 3 + 1];
      fz += edge_grad[e * 3 + 2];
    }
    // source
    long sb = src_row_ptr[n], se = src_row_ptr[n + 1];
    for (long p = sb; p < se; ++p) {
      long e = src_order[p];
      if (edge_mask && !edge_mask[e]) continue;
      float gx = edge_grad[e * 3 + 0];
      float gy = edge_grad[e * 3 + 1];
      float gz = edge_grad[e * 3 + 2];
      float x = edge_vec[e * 3 + 0];
      float y = edge_vec[e * 3 + 1];
      float z = edge_vec[e * 3 + 2];
      fx -= gx; fy -= gy; fz -= gz;
      virial[0] = std::fma(-gx, x, virial[0]);
      virial[1] = std::fma(-gx, y, virial[1]);
      virial[2] = std::fma(-gx, z, virial[2]);
      virial[3] = std::fma(-gy, x, virial[3]);
      virial[4] = std::fma(-gy, y, virial[4]);
      virial[5] = std::fma(-gy, z, virial[5]);
      virial[6] = std::fma(-gz, x, virial[6]);
      virial[7] = std::fma(-gz, y, virial[7]);
      virial[8] = std::fma(-gz, z, virial[8]);
    }
    force[n * 3 + 0] = fx; force[n * 3 + 1] = fy; force[n * 3 + 2] = fz;
    for (int c = 0; c < 9; ++c) node_virial[n * 9 + c] = virial[c];
  }
}

void reduce_node_virial_cpu(long frame_count, int partial_count,
                            const long* frame_row_ptr, const float* node_virial,
                            double* partial) {
  constexpr int kThreads = 256;
  for (long f = 0; f < frame_count; ++f) {
    long begin = frame_row_ptr[f], end = frame_row_ptr[f + 1];
    for (int c = 0; c < 9; ++c) {
      for (int pi = 0; pi < partial_count; ++pi) {
        double sum = 0.0;
        for (long base = begin + pi * kThreads; base < end;
             base += partial_count * kThreads) {
          for (int lid = 0; lid < kThreads; ++lid) {
            long node = base + lid;
            if (node < end) sum += (double)node_virial[node * 9 + c];
          }
        }
        partial[((f * 9) + c) * partial_count + pi] = sum;
      }
    }
  }
}

void finalize_virial_cpu(long output_count, int partial_count,
                         const double* partial, float* virial) {
  for (long o = 0; o < output_count; ++o) {
    double sum = 0.0;
    for (int p = 0; p < partial_count; ++p)
      sum += partial[o * partial_count + p];
    virial[o] = (float)sum;
  }
}

// ---- Checkers ----
static bool allclose(const std::vector<float>& a, const std::vector<float>& b,
                     float rtol = 1e-4f, float atol = 1e-6f) {
  for (size_t i = 0; i < a.size(); ++i) {
    float diff = std::fabs(a[i] - b[i]);
    if (diff > atol + rtol * std::fabs(b[i])) {
      std::printf("MISMATCH float [%zu]: %g vs %g (diff %g)\n", i, a[i], b[i], diff);
      return false;
    }
  }
  return true;
}
static bool allclose_d(const std::vector<double>& a, const std::vector<double>& b,
                       double rtol = 1e-10, double atol = 1e-12) {
  for (size_t i = 0; i < a.size(); ++i) {
    double diff = std::fabs(a[i] - b[i]);
    if (diff > atol + rtol * std::fabs(b[i])) {
      std::printf("MISMATCH double [%zu]: %.15g vs %.15g (diff %g)\n", i, a[i], b[i], diff);
      return false;
    }
  }
  return true;
}

int main() {
  sycl::queue q{sycl::gpu_selector_v};
  std::printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  std::uniform_int_distribution<long> idx_dist(0, 99);
  int fail = 0;

  // ---- Test 1: build_source_order ----
  {
    const long node_count = 20, valid = 500, edge_count = 600;
    std::vector<long> source(edge_count);
    std::vector<long> cursor(node_count, 0), cursor_g(node_count, 0);
    std::vector<long> order(edge_count), order_g(edge_count);
    for (long e = 0; e < valid; ++e) source[e] = idx_dist(rng) % node_count;
    for (long e = valid; e < edge_count; ++e) source[e] = node_count + 1;

    // compute prefix sums for cursor init
    for (long e = 0; e < valid; ++e) cursor_g[source[e]]++;
    std::vector<long> offsets(node_count + 1);
    for (long i = 0; i < node_count; ++i) offsets[i + 1] = offsets[i] + cursor_g[i];
    for (long i = 0; i < node_count; ++i) cursor_g[i] = cursor[i] = offsets[i];

    build_source_order_cpu(valid, edge_count, source.data(), cursor_g.data(), order_g.data());

    long *dsrc = sycl::malloc_device<long>(edge_count, q);
    long *dcur = sycl::malloc_device<long>(node_count, q);
    long *dord = sycl::malloc_device<long>(edge_count, q);
    q.memcpy(dsrc, source.data(), edge_count * sizeof(long));
    q.memcpy(dcur, cursor.data(), node_count * sizeof(long));
    q.wait();

    eforce_build_order_sycl(q, valid, edge_count, dsrc, dcur, dord);
    q.memcpy(order.data(), dord, edge_count * sizeof(long)).wait();
    sycl::free(dsrc,q); sycl::free(dcur,q); sycl::free(dord,q);

    // sort within per-node groups for comparison (order is non-deterministic)
    std::vector<long> cur2 = cursor; // init offsets
    // For comparison: check that order and order_g contain same elements per node
    bool ok = true;
    for (long n = 0; n < node_count; ++n) {
      long b = offsets[n], e = offsets[n + 1];
      std::sort(order.begin() + b, order.begin() + e);
      std::sort(order_g.begin() + b, order_g.begin() + e);
      for (long i = b; i < e && ok; ++i)
        if (order[i] != order_g[i]) { ok = false; std::printf("order[%ld]=%ld vs %ld\n", i, order[i], order_g[i]); }
    }
    if (!ok) { std::printf("FAIL: build_source_order\n"); fail++; }
    else std::printf("PASS: build_source_order\n");
  }

  // ---- Test 2: edge_force_virial ----
  {
    const long node_count = 30, edge_count = 200;
    std::vector<float> edge_grad(edge_count * 3), edge_vec(edge_count * 3);
    std::vector<char> edge_mask(edge_count);
    std::vector<int> dst_order(edge_count);
    std::vector<long> dst_row_ptr(node_count + 1);
    std::vector<long> src_order(edge_count);
    std::vector<long> src_row_ptr(node_count + 1);
    std::vector<float> force(3 * node_count), force_g(3 * node_count);
    std::vector<float> node_virial(9 * node_count), node_virial_g(9 * node_count);

    for (auto& v : edge_grad) v = dist(rng);
    for (auto& v : edge_vec) v = dist(rng);
    for (int i = 0; i < edge_count; ++i) edge_mask[i] = true;

    // Build simple CSR: round-robin assignment
    long epn = edge_count / node_count;
    for (long n = 0; n <= node_count; ++n) dst_row_ptr[n] = n * epn;
    dst_row_ptr[node_count] = edge_count;
    for (long n = 0; n <= node_count; ++n) src_row_ptr[n] = n * epn;
    src_row_ptr[node_count] = edge_count;
    for (long e = 0; e < edge_count; ++e) {
      dst_order[e] = static_cast<int>(e);
      src_order[e] = e;
    }

    edge_force_virial_cpu(node_count, edge_grad.data(), edge_vec.data(),
                          edge_mask.data(), dst_order.data(), dst_row_ptr.data(),
                          src_order.data(), src_row_ptr.data(),
                          force_g.data(), node_virial_g.data());

    float *deg = sycl::malloc_device<float>(edge_count * 3, q);
    float *dev = sycl::malloc_device<float>(edge_count * 3, q);
    char *dem = sycl::malloc_device<char>(edge_count, q);
    int *ddo = sycl::malloc_device<int>(edge_count, q);
    long *ddrp = sycl::malloc_device<long>(node_count + 1, q);
    long *dso = sycl::malloc_device<long>(edge_count, q);
    long *dsrp = sycl::malloc_device<long>(node_count + 1, q);
    float *df = sycl::malloc_device<float>(3 * node_count, q);
    float *dnv = sycl::malloc_device<float>(9 * node_count, q);

    q.memcpy(deg, edge_grad.data(), edge_count * 3 * sizeof(float));
    q.memcpy(dev, edge_vec.data(), edge_count * 3 * sizeof(float));
    q.memcpy(dem, edge_mask.data(), edge_count * sizeof(char));
    q.memcpy(ddo, dst_order.data(), edge_count * sizeof(int));
    q.memcpy(ddrp, dst_row_ptr.data(), (node_count + 1) * sizeof(long));
    q.memcpy(dso, src_order.data(), edge_count * sizeof(long));
    q.memcpy(dsrp, src_row_ptr.data(), (node_count + 1) * sizeof(long));
    q.wait();

    eforce_edge_sycl(q, node_count, deg, dev, dem, ddo, ddrp, dso, dsrp, df, dnv);
    q.memcpy(force.data(), df, 3 * node_count * sizeof(float));
    q.memcpy(node_virial.data(), dnv, 9 * node_count * sizeof(float));
    q.wait();

    sycl::free(deg,q); sycl::free(dev,q); sycl::free(dem,q); sycl::free(ddo,q);
    sycl::free(ddrp,q); sycl::free(dso,q); sycl::free(dsrp,q); sycl::free(df,q); sycl::free(dnv,q);

    if (!allclose(force, force_g, 1e-3f) || !allclose(node_virial, node_virial_g, 1e-3f)) {
      std::printf("FAIL: edge_force_virial\n"); fail++;
    } else std::printf("PASS: edge_force_virial\n");
  }

  // ---- Test 3: reduce_node_virial + finalize_virial ----
  {
    const long frame_count = 2, node_count = 200;
    const int partial_count = 4;
    std::vector<long> frame_row_ptr(frame_count + 1);
    frame_row_ptr[0] = 0; frame_row_ptr[1] = 100; frame_row_ptr[2] = node_count;
    std::vector<float> node_virial(node_count * 9);
    for (auto& v : node_virial) v = dist(rng);
    std::vector<double> partial(frame_count * 9 * partial_count);
    std::vector<double> partial_g(frame_count * 9 * partial_count);
    std::vector<float> virial(frame_count * 9);
    std::vector<float> virial_g(frame_count * 9);

    reduce_node_virial_cpu(frame_count, partial_count, frame_row_ptr.data(),
                           node_virial.data(), partial_g.data());
    finalize_virial_cpu(frame_count * 9, partial_count, partial_g.data(), virial_g.data());

    float *dnv = sycl::malloc_device<float>(node_count * 9, q);
    long *dfrp = sycl::malloc_device<long>(frame_count + 1, q);
    double *dp = sycl::malloc_device<double>(frame_count * 9 * partial_count, q);
    float *dv = sycl::malloc_device<float>(frame_count * 9, q);
    q.memcpy(dnv, node_virial.data(), node_count * 9 * sizeof(float));
    q.memcpy(dfrp, frame_row_ptr.data(), (frame_count + 1) * sizeof(long));
    q.wait();

    eforce_reduce_node_sycl(q, frame_count, partial_count, dfrp, dnv, dp);
    eforce_finalize_sycl(q, frame_count * 9, partial_count, dp, dv);

    q.memcpy(partial.data(), dp, frame_count * 9 * partial_count * sizeof(double));
    q.memcpy(virial.data(), dv, frame_count * 9 * sizeof(float));
    q.wait();

    sycl::free(dnv,q); sycl::free(dfrp,q); sycl::free(dp,q); sycl::free(dv,q);

    if (!allclose_d(partial, partial_g, 1e-9, 1e-10) || !allclose(virial, virial_g, 1e-6f, 1e-7f)) {
      std::printf("FAIL: reduce/finalize virial\n"); fail++;
    } else std::printf("PASS: reduce_node_virial + finalize_virial\n");
  }

  if (fail) { std::printf("OVERALL: FAIL (%d failures)\n", fail); return 1; }
  std::printf("OVERALL: PASS\n");
  return 0;
}