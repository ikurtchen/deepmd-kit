#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "device.h"
#include "gpu_sycl.h"
#include "neighbor_list.h"

namespace deepmd {

void nlist_build_sycl(int* ilist,
                       int* temp_nlist,
                       const double* c_cpy,
                       const int* type,
                       const double rcut2,
                       const int nloc,
                       const int nall,
                       const int mem_size,
                       const int nframes);
void nlist_build_sycl(int* ilist,
                       int* temp_nlist,
                       const float* c_cpy,
                       const int* type,
                       const float rcut2,
                       const int nloc,
                       const int nall,
                       const int mem_size,
                       const int nframes);

void nlist_fill_sycl(int** firstneigh,
                      const int* temp_nlist,
                      const int* nei_order,
                      const int mem_size,
                      const int nall,
                      const int_64 nrows);

void nlist_map_sycl(int* nlist,
                     const int* nlist_map,
                     const int nloc,
                     const int nnei);

void nlist_map_nei_info_sycl(int* nlist,
                              int* ntype,
                              int* nmask,
                              const int* type,
                              const int* nlist_map,
                              const int nloc,
                              const int nnei,
                              const int ntypes);

void nlist_map_nei_info_nc_sycl(int* nlist,
                                 int* ntype,
                                 int* nmask,
                                 const int* type,
                                 const int nloc,
                                 const int nnei,
                                 const int ntypes);
}

namespace {

template <typename FPTYPE>
void build_nlist_cpu_ref(int* ilist,
                         int* temp_nlist,
                         int* nei_order,
                         const FPTYPE* c_cpy,
                         const int* type,
                         const FPTYPE rcut2,
                         const int nloc,
                         const int nall,
                         const int mem_size,
                         const int nframes) {
  int_64 nrows = int_64(nframes) * nloc;
  memset(temp_nlist, -1, sizeof(int) * nrows * mem_size);

  for (int_64 row = 0; row < nrows; row++) {
    int atom_idx = row % nloc;
    int frame_idx = row / nloc;
    ilist[row] = atom_idx;

    int count = 0;
    const FPTYPE* frame_coord = c_cpy + int_64(frame_idx) * nall * 3;
    const FPTYPE* ccoord = frame_coord + atom_idx * 3;
    int_64 frame_offset = int_64(frame_idx) * nall;

    for (int j = 0; j < nall; j++) {
      if (j == atom_idx) continue;
      if (type != NULL &&
          (type[frame_offset + atom_idx] < 0 ||
           type[frame_offset + j] < 0)) {
        continue;
      }
      const FPTYPE* ncoord = frame_coord + j * 3;
      FPTYPE dx = ccoord[0] - ncoord[0];
      FPTYPE dy = ccoord[1] - ncoord[1];
      FPTYPE dz = ccoord[2] - ncoord[2];
      FPTYPE r2 = dx * dx + dy * dy + dz * dz;
      if (r2 < rcut2) {
        temp_nlist[row * mem_size + j] = j;
        count++;
      }
    }
  }

  for (int_64 row = 0; row < nrows; row++) {
    int pos = 0;
    for (int j = 0; j < nall; j++) {
      int val = temp_nlist[row * mem_size + j];
      if (val != -1) {
        nei_order[row * mem_size + j] = pos++;
      }
    }
  }
}

template <typename FPTYPE>
void build_nlist_cpu_full(deepmd::InputNlist& nlist,
                          int* temp_nlist,
                          int* nei_order,
                          const FPTYPE* c_cpy,
                          const FPTYPE rcut2,
                          const int nloc,
                          const int nall,
                          const int mem_size,
                          const int nframes,
                          const int* type) {
  int_64 nrows = int_64(nframes) * nloc;
  build_nlist_cpu_ref<FPTYPE>(nlist.ilist, temp_nlist, nei_order, c_cpy, type,
                               rcut2, nloc, nall, mem_size, nframes);
  for (int_64 row = 0; row < nrows; row++) {
    int pos = 0;
    for (int j = 0; j < nall; j++) {
      int val = temp_nlist[row * mem_size + j];
      if (val != -1) {
        nlist.firstneigh[row][pos++] = val;
      }
    }
    nlist.numneigh[row] = pos;
  }
}

bool allclose_int(const std::vector<int>& got,
                  const std::vector<int>& expected) {
  if (got.size() != expected.size()) return false;
  for (size_t i = 0; i < got.size(); ++i) {
    if (got[i] != expected[i]) {
      std::printf("int mismatch at %zu: got %d expected %d\n", i, got[i],
                  expected[i]);
      return false;
    }
  }
  return true;
}

bool allclose_bool(const std::vector<int>& got,
                   const std::vector<int>& expected) {
  if (got.size() != expected.size()) return false;
  for (size_t i = 0; i < got.size(); ++i) {
    if (got[i] != expected[i]) {
      std::printf("bool mismatch at %zu: got %d expected %d\n", i, got[i],
                  expected[i]);
      return false;
    }
  }
  return true;
}

}  // namespace

int main() {
  sycl::queue& q = deepmd::dp_sycl_queue();
  std::printf("device: %s\n",
              q.get_device().get_info<sycl::info::device::name>().c_str());

  int passed = 0;
  int failed = 0;

  // Test 1: nlist_build (double, 1 frame)
  {
    std::printf("Test 1: nlist_build (double, 1 frame)\n");
    const int nloc = 5;
    const int nall = 8;
    const int nframes = 1;
    const int mem_size = nall;
    const int_64 nrows = int_64(nframes) * nloc;
    const double rcut = 3.5;
    const double rcut2 = rcut * rcut;

    std::vector<double> c_cpy(nframes * nall * 3);
    std::vector<int> type(nframes * nall);
    std::srand(123);
    for (int i = 0; i < nframes * nall; i++) {
      c_cpy[i * 3 + 0] = (double)std::rand() / RAND_MAX * 10.0;
      c_cpy[i * 3 + 1] = (double)std::rand() / RAND_MAX * 10.0;
      c_cpy[i * 3 + 2] = (double)std::rand() / RAND_MAX * 10.0;
      type[i] = (i < nloc) ? i : i - nloc;
    }

    std::vector<int> ilist_ref(nrows);
    std::vector<int> temp_nlist_ref(nrows * mem_size);
    std::vector<int> nei_order_ref(nrows * mem_size);
    build_nlist_cpu_ref<double>(ilist_ref.data(), temp_nlist_ref.data(),
                                 nei_order_ref.data(), c_cpy.data(),
                                 type.data(), rcut2, nloc, nall, mem_size,
                                 nframes);

    int *ilist_dev = NULL, *temp_nlist_dev = NULL, *type_dev = NULL;
    double* c_cpy_dev = NULL;
    deepmd::malloc_device_memory(ilist_dev, nrows);
    deepmd::malloc_device_memory(temp_nlist_dev, nrows * mem_size * 2);
    deepmd::malloc_device_memory_sync(c_cpy_dev, c_cpy);
    deepmd::malloc_device_memory_sync(type_dev, type);

    int* nei_order_dev = temp_nlist_dev + nrows * mem_size;
    deepmd::memset_device_memory(temp_nlist_dev, -1, nrows * mem_size * 2);

    deepmd::nlist_build_sycl(ilist_dev, temp_nlist_dev, c_cpy_dev, type_dev,
                              rcut2, nloc, nall, mem_size, nframes);

    std::vector<int> ilist_sycl(nrows);
    std::vector<int> temp_nlist_sycl(nrows * mem_size);
    deepmd::memcpy_device_to_host(ilist_dev, ilist_sycl);
    deepmd::memcpy_device_to_host(temp_nlist_dev, temp_nlist_sycl);

    deepmd::delete_device_memory(ilist_dev);
    deepmd::delete_device_memory(temp_nlist_dev);
    deepmd::delete_device_memory(c_cpy_dev);
    deepmd::delete_device_memory(type_dev);

    bool ok1 = allclose_int(ilist_sycl, ilist_ref);
    bool ok2 = allclose_int(temp_nlist_sycl, temp_nlist_ref);

    if (ok1 && ok2) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL (ilist=%d, nlist=%d)\n", ok1 ? 1 : 0, ok2 ? 1 : 0);
      failed++;
    }
  }

  // Test 2: nlist_build (float, 1 frame)
  {
    std::printf("Test 2: nlist_build (float, 1 frame)\n");
    const int nloc = 5;
    const int nall = 8;
    const int nframes = 1;
    const int mem_size = nall;
    const int_64 nrows = int_64(nframes) * nloc;
    const float rcut = 3.5f;
    const float rcut2 = rcut * rcut;

    std::vector<float> c_cpy(nframes * nall * 3);
    std::vector<int> type(nframes * nall);
    std::srand(123);
    for (int i = 0; i < nframes * nall; i++) {
      c_cpy[i * 3 + 0] = (float)std::rand() / RAND_MAX * 10.0f;
      c_cpy[i * 3 + 1] = (float)std::rand() / RAND_MAX * 10.0f;
      c_cpy[i * 3 + 2] = (float)std::rand() / RAND_MAX * 10.0f;
      type[i] = (i < nloc) ? i : i - nloc;
    }

    std::vector<int> ilist_ref(nrows);
    std::vector<int> temp_nlist_ref(nrows * mem_size);
    std::vector<int> nei_order_ref(nrows * mem_size);
    build_nlist_cpu_ref<float>(ilist_ref.data(), temp_nlist_ref.data(),
                                nei_order_ref.data(), c_cpy.data(), type.data(),
                                rcut2, nloc, nall, mem_size, nframes);

    int *ilist_dev = NULL, *temp_nlist_dev = NULL, *type_dev = NULL;
    float* c_cpy_dev = NULL;
    deepmd::malloc_device_memory(ilist_dev, nrows);
    deepmd::malloc_device_memory(temp_nlist_dev, nrows * mem_size);
    deepmd::malloc_device_memory_sync(c_cpy_dev, c_cpy);
    deepmd::malloc_device_memory_sync(type_dev, type);

    deepmd::memset_device_memory(temp_nlist_dev, -1, nrows * mem_size);

    deepmd::nlist_build_sycl(ilist_dev, temp_nlist_dev, c_cpy_dev, type_dev,
                              rcut2, nloc, nall, mem_size, nframes);

    std::vector<int> ilist_sycl(nrows);
    std::vector<int> temp_nlist_sycl(nrows * mem_size);
    deepmd::memcpy_device_to_host(ilist_dev, ilist_sycl);
    deepmd::memcpy_device_to_host(temp_nlist_dev, temp_nlist_sycl);

    deepmd::delete_device_memory(ilist_dev);
    deepmd::delete_device_memory(temp_nlist_dev);
    deepmd::delete_device_memory(c_cpy_dev);
    deepmd::delete_device_memory(type_dev);

    if (allclose_int(ilist_sycl, ilist_ref) &&
        allclose_int(temp_nlist_sycl, temp_nlist_ref)) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL\n");
      failed++;
    }
  }

  // Test 3: nlist_fill (verify fill_nlist end-to-end after build + scan)
  {
    std::printf("Test 3: nlist_fill (integrated build+scan+fill, 1 frame)\n");
    const int nloc = 5;
    const int nall = 8;
    const int nframes = 1;
    const int mem_size = nall;
    const int_64 nrows = int_64(nframes) * nloc;
    const float rcut = 3.5f;
    const float rcut2 = rcut * rcut;

    std::vector<float> c_cpy(nframes * nall * 3);
    std::vector<int> type(nframes * nall);
    std::srand(99);
    for (int i = 0; i < nframes * nall; i++) {
      c_cpy[i * 3 + 0] = (float)std::rand() / RAND_MAX * 10.0f;
      c_cpy[i * 3 + 1] = (float)std::rand() / RAND_MAX * 10.0f;
      c_cpy[i * 3 + 2] = (float)std::rand() / RAND_MAX * 10.0f;
      type[i] = i;
    }

    deepmd::InputNlist nlist_cpu;
    nlist_cpu.inum = nrows;
    nlist_cpu.ilist = new int[nrows];
    nlist_cpu.numneigh = new int[nrows];
    nlist_cpu.firstneigh = new int*[nrows];
    for (int i = 0; i < nrows; i++) {
      nlist_cpu.firstneigh[i] = new int[nall];
      memset(nlist_cpu.firstneigh[i], -1, sizeof(int) * nall);
    }

    std::vector<int> temp_data(nrows * mem_size * 2);
    int* temp_nlist = temp_data.data();
    int* nei_order = temp_nlist + nrows * mem_size;

    build_nlist_cpu_full<float>(nlist_cpu, temp_nlist, nei_order, c_cpy.data(),
                                 rcut2, nloc, nall, mem_size, nframes,
                                 type.data());

    int *temp_nlist_dev = NULL, *nei_order_dev = NULL;
    float* c_cpy_dev = NULL;
    int *type_dev = NULL;
    int* ilist_dev = NULL;
    int** firstneigh_dev = NULL;
    int* firstneigh_data_dev = NULL;

    deepmd::malloc_device_memory(temp_nlist_dev, nrows * mem_size);
    deepmd::malloc_device_memory(nei_order_dev, nrows * mem_size);
    deepmd::malloc_device_memory_sync(c_cpy_dev, c_cpy.data(), (int)c_cpy.size());
    deepmd::malloc_device_memory_sync(type_dev, type);
    deepmd::malloc_device_memory(ilist_dev, nrows);
    firstneigh_dev = sycl::malloc_device<int*>(nrows, q);
    deepmd::malloc_device_memory(firstneigh_data_dev, nrows * nall);

    deepmd::memset_device_memory(temp_nlist_dev, -1, nrows * mem_size);
    deepmd::memset_device_memory(nei_order_dev, -1, nrows * mem_size);
    deepmd::memset_device_memory(firstneigh_data_dev, -1, nrows * nall);

    std::vector<int*> firstneigh_host(nrows);
    for (int i = 0; i < nrows; i++) {
      firstneigh_host[i] = firstneigh_data_dev + i * nall;
    }
    q.memcpy(firstneigh_dev, firstneigh_host.data(), sizeof(int*) * nrows)
        .wait();

    deepmd::nlist_build_sycl(ilist_dev, temp_nlist_dev, c_cpy_dev, type_dev,
                              rcut2, nloc, nall, mem_size, nframes);

    std::vector<int> nei_order_cpu(nrows * mem_size, 0);
    for (int_64 row = 0; row < nrows; row++) {
      int pos = 0;
      for (int j = 0; j < nall; j++) {
        if (temp_nlist[row * mem_size + j] != -1) {
          nei_order_cpu[row * mem_size + j] = pos++;
        }
      }
    }
    deepmd::memcpy_host_to_device(nei_order_dev, nei_order_cpu.data(),
                                   nrows * mem_size);

    deepmd::nlist_fill_sycl(firstneigh_dev, temp_nlist_dev, nei_order_dev,
                             mem_size, nall, nrows);

    std::vector<int> firstneigh_sycl(nrows * nall);
    deepmd::memcpy_device_to_host(firstneigh_data_dev, firstneigh_sycl);

    bool ok = true;
    for (int_64 row = 0; row < nrows; row++) {
      for (int j = 0; j < nall; j++) {
        if (firstneigh_sycl[row * nall + j] !=
            nlist_cpu.firstneigh[row][j]) {
          std::printf("  mismatch at row %lld col %d: got %d expected %d\n",
                      (long long)row, j, firstneigh_sycl[row * nall + j],
                      nlist_cpu.firstneigh[row][j]);
          ok = false;
          j = nall;
          row = nrows;
        }
      }
    }

    if (ok) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL\n");
      failed++;
    }

    for (int i = 0; i < nrows; i++) delete[] nlist_cpu.firstneigh[i];
    delete[] nlist_cpu.firstneigh;
    delete[] nlist_cpu.numneigh;
    delete[] nlist_cpu.ilist;

    deepmd::delete_device_memory(temp_nlist_dev);
    deepmd::delete_device_memory(nei_order_dev);
    deepmd::delete_device_memory(c_cpy_dev);
    deepmd::delete_device_memory(type_dev);
    deepmd::delete_device_memory(ilist_dev);
    sycl::free(firstneigh_dev, q);
    deepmd::delete_device_memory(firstneigh_data_dev);
  }

  // Test 4: nlist_map (reindex neighbor list)
  {
    std::printf("Test 4: nlist_map\n");
    const int nloc = 3;
    const int nnei = 4;
    std::vector<int> nlist = {0, 1, -1, 2, 3, -1, 4, 5, 6, -1, 7, 8};
    std::vector<int> nlist_map = {
        0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110};
    std::vector<int> ref(nloc * nnei);
    for (int i = 0; i < nloc * nnei; i++) {
      ref[i] = (nlist[i] == -1) ? -1 : nlist_map[nlist[i]];
    }

    int *nlist_dev = NULL, *nlist_map_dev = NULL;
    deepmd::malloc_device_memory_sync(nlist_dev, nlist);
    deepmd::malloc_device_memory_sync(nlist_map_dev, nlist_map);

    deepmd::nlist_map_sycl(nlist_dev, nlist_map_dev, nloc, nnei);

    std::vector<int> nlist_sycl(nloc * nnei);
    deepmd::memcpy_device_to_host(nlist_dev, nlist_sycl);

    deepmd::delete_device_memory(nlist_dev);
    deepmd::delete_device_memory(nlist_map_dev);

    if (allclose_int(nlist_sycl, ref)) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL\n");
      failed++;
    }
  }

  // Test 5: nlist_map_nei_info (with type conversion)
  {
    std::printf("Test 5: nlist_map_nei_info\n");
    const int nloc = 2;
    const int nnei = 4;
    const int ntypes = 5;
    std::vector<int> nlist = {0, 1, -1, 3, 2, -1, 4, -1};
    std::vector<int> nlist_map = {0, 0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<int> type = {1, 2, 3, 4, 0, 1, 2, 3};

    std::vector<int> nlist_ref(nloc * nnei);
    std::vector<int> ntype_ref(nloc * nnei);
    std::vector<int> nmask_ref(nloc * nnei);
    for (int i = 0; i < nloc * nnei; i++) {
      if (nlist[i] != -1) {
        int temp = nlist_map[nlist[i]];
        nlist_ref[i] = temp;
        ntype_ref[i] = type[temp];
        nmask_ref[i] = 1;
      } else {
        nlist_ref[i] = -1;
        ntype_ref[i] = ntypes;
        nmask_ref[i] = 0;
      }
    }

    int *nlist_dev = NULL, *ntype_dev = NULL, *type_dev = NULL;
    int* nlist_map_dev = NULL;
    int* nmask_dev = NULL;
    deepmd::malloc_device_memory_sync(nlist_dev, nlist);
    deepmd::malloc_device_memory_sync(nlist_map_dev, nlist_map);
    deepmd::malloc_device_memory_sync(type_dev, type);
    deepmd::malloc_device_memory(ntype_dev, nloc * nnei);
    nmask_dev = sycl::malloc_device<int>(nloc * nnei, q);
    deepmd::memset_device_memory(ntype_dev, 0, nloc * nnei);
    deepmd::memset_device_memory(nmask_dev, 0, nloc * nnei);

    deepmd::nlist_map_nei_info_sycl(nlist_dev, ntype_dev, nmask_dev, type_dev,
                                     nlist_map_dev, nloc, nnei, ntypes);

    std::vector<int> nlist_sycl(nloc * nnei);
    std::vector<int> ntype_sycl(nloc * nnei);
    std::vector<int> nmask_sycl(nloc * nnei);
    deepmd::memcpy_device_to_host(nlist_dev, nlist_sycl);
    deepmd::memcpy_device_to_host(ntype_dev, ntype_sycl);
    deepmd::memcpy_device_to_host(nmask_dev, nmask_sycl);

    deepmd::delete_device_memory(nlist_dev);
    deepmd::delete_device_memory(ntype_dev);
    deepmd::delete_device_memory(type_dev);
    deepmd::delete_device_memory(nlist_map_dev);
    sycl::free(nmask_dev, q);

    bool ok1 = allclose_int(nlist_sycl, nlist_ref);
    bool ok2 = allclose_int(ntype_sycl, ntype_ref);
    bool ok3 = allclose_bool(nmask_sycl, nmask_ref);

    if (ok1 && ok2 && ok3) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL (nlist=%d, ntype=%d, nmask=%d)\n", ok1 ? 1 : 0,
                  ok2 ? 1 : 0, ok3 ? 1 : 0);
      failed++;
    }
  }

  // Test 6: nlist_map_nei_info_nc (no conversion)
  {
    std::printf("Test 6: nlist_map_nei_info_nc\n");
    const int nloc = 2;
    const int nnei = 3;
    const int ntypes = 5;
    std::vector<int> nlist = {0, -1, 2, 1, 3, -1};
    std::vector<int> type = {1, 2, 3, 4, 0, 1, 2, 3};

    std::vector<int> ntype_ref(nloc * nnei);
    std::vector<int> nmask_ref(nloc * nnei);
    for (int i = 0; i < nloc * nnei; i++) {
      if (nlist[i] != -1) {
        ntype_ref[i] = type[nlist[i]];
        nmask_ref[i] = 1;
      } else {
        ntype_ref[i] = ntypes;
        nmask_ref[i] = 0;
      }
    }

    int *nlist_dev = NULL, *ntype_dev = NULL, *type_dev = NULL;
    int* nmask_dev = NULL;
    deepmd::malloc_device_memory_sync(nlist_dev, nlist);
    deepmd::malloc_device_memory_sync(type_dev, type);
    deepmd::malloc_device_memory(ntype_dev, nloc * nnei);
    nmask_dev = sycl::malloc_device<int>(nloc * nnei, q);
    deepmd::memset_device_memory(ntype_dev, 0, nloc * nnei);
    deepmd::memset_device_memory(nmask_dev, 0, nloc * nnei);

    deepmd::nlist_map_nei_info_nc_sycl(nlist_dev, ntype_dev, nmask_dev,
                                        type_dev, nloc, nnei, ntypes);

    std::vector<int> ntype_sycl(nloc * nnei);
    std::vector<int> nmask_sycl(nloc * nnei);
    deepmd::memcpy_device_to_host(ntype_dev, ntype_sycl);
    deepmd::memcpy_device_to_host(nmask_dev, nmask_sycl);

    deepmd::delete_device_memory(nlist_dev);
    deepmd::delete_device_memory(ntype_dev);
    deepmd::delete_device_memory(type_dev);
    sycl::free(nmask_dev, q);

    bool ok1 = allclose_int(ntype_sycl, ntype_ref);
    bool ok2 = allclose_bool(nmask_sycl, nmask_ref);

    if (ok1 && ok2) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL (ntype=%d, nmask=%d)\n", ok1 ? 1 : 0, ok2 ? 1 : 0);
      failed++;
    }
  }

  std::printf("\n==========\nResults: %d passed, %d failed\n", passed, failed);
  return (failed > 0) ? 1 : 0;
}