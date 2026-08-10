#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "device.h"
#include "gpu_sycl.h"

namespace deepmd {
void env_mat_a_sycl(double* em,
                     double* em_deriv,
                     double* rij,
                     const double* coord,
                     const double* avg,
                     const double* std,
                     const int* type,
                     const int* nlist,
                     const int nnei,
                     const double rmin,
                     const double rmax,
                     const int nloc,
                     const int nall,
                     const int nframes);
}

static double spline5_switch_val(double xx, double rmin, double rmax) {
  if (xx < rmin) return 1.0;
  if (xx >= rmax) return 0.0;
  double uu = (xx - rmin) / (rmax - rmin);
  return uu * uu * uu * (-6.0 * uu * uu + 15.0 * uu - 10.0) + 1.0;
}

static double spline5_switch_deriv(double xx, double rmin, double rmax) {
  if (xx < rmin || xx >= rmax) return 0.0;
  double uu = (xx - rmin) / (rmax - rmin);
  double du = 1.0 / (rmax - rmin);
  return (3.0 * uu * uu * (-6.0 * uu * uu + 15.0 * uu - 10.0) +
          uu * uu * uu * (-12.0 * uu + 15.0)) *
         du;
}

static void env_mat_a_cpu_ref(double* em,
                               double* em_deriv,
                               double* rij,
                               const double* coord,
                               const double* avg,
                               const double* std,
                               const int* type,
                               const int* nlist,
                               const int nnei,
                               const double rmin,
                               const double rmax,
                               const int nloc,
                               const int nall,
                               const int nframes) {
  int_64 nblocks = int_64(nframes) * nloc;
  int ndescrpt = nnei * 4;
  for (int_64 bid = 0; bid < nblocks; bid++) {
    int_64 frame_idx = bid / nloc;
    int_64 atom_idx = bid % nloc;
    int_64 i_idx_nall = frame_idx * nall + atom_idx;
    if (type[i_idx_nall] < 0) continue;
    const int* row_nlist = nlist + bid * nnei;
    double* row_rij = rij + bid * nnei * 3;
    double* row_descript = em + bid * nnei * 4;
    double* row_descript_deriv = em_deriv + bid * nnei * 12;
    for (int ii = 0; ii < nnei; ii++) {
      int idx_value = ii * 4;
      int idx_deriv = ii * 12;
      if (row_nlist[ii] >= 0) {
        int_64 j_idx = frame_idx * nall + row_nlist[ii];
        double rr0 = coord[j_idx * 3 + 0] - coord[i_idx_nall * 3 + 0];
        double rr1 = coord[j_idx * 3 + 1] - coord[i_idx_nall * 3 + 1];
        double rr2 = coord[j_idx * 3 + 2] - coord[i_idx_nall * 3 + 2];
        row_rij[ii * 3 + 0] = rr0;
        row_rij[ii * 3 + 1] = rr1;
        row_rij[ii * 3 + 2] = rr2;

        double nr2 = rr0 * rr0 + rr1 * rr1 + rr2 * rr2;
        double inr = 1.0 / std::sqrt(nr2);
        double nr = nr2 * inr;
        double inr2 = inr * inr;
        double inr4 = inr2 * inr2;
        double inr3 = inr4 * nr;

        double sw = spline5_switch_val(nr, rmin, rmax);
        double dsw = spline5_switch_deriv(nr, rmin, rmax);

        double inv_nr = 1.0 / nr;
        double inv_nr2 = 1.0 / nr2;
        double dd0 = inv_nr, dd1 = rr0 * inv_nr2;
        double dd2 = rr1 * inv_nr2, dd3 = rr2 * inv_nr2;

        double vv[12];
        vv[0] = (rr0 * inr3 * sw - dd0 * dsw * rr0 * inr);
        vv[1] = (rr1 * inr3 * sw - dd0 * dsw * rr1 * inr);
        vv[2] = (rr2 * inr3 * sw - dd0 * dsw * rr2 * inr);
        vv[3] = ((2.0 * rr0 * rr0 * inr4 - inr2) * sw - dd1 * dsw * rr0 * inr);
        vv[4] = ((2.0 * rr0 * rr1 * inr4) * sw - dd1 * dsw * rr1 * inr);
        vv[5] = ((2.0 * rr0 * rr2 * inr4) * sw - dd1 * dsw * rr2 * inr);
        vv[6] = ((2.0 * rr1 * rr0 * inr4) * sw - dd2 * dsw * rr0 * inr);
        vv[7] = ((2.0 * rr1 * rr1 * inr4 - inr2) * sw - dd2 * dsw * rr1 * inr);
        vv[8] = ((2.0 * rr1 * rr2 * inr4) * sw - dd2 * dsw * rr2 * inr);
        vv[9] = ((2.0 * rr2 * rr0 * inr4) * sw - dd3 * dsw * rr0 * inr);
        vv[10] = ((2.0 * rr2 * rr1 * inr4) * sw - dd3 * dsw * rr1 * inr);
        vv[11] = ((2.0 * rr2 * rr2 * inr4 - inr2) * sw - dd3 * dsw * rr2 * inr);

        dd0 *= sw; dd1 *= sw; dd2 *= sw; dd3 *= sw;

        int type_idx = type[i_idx_nall];
        for (int i = 0; i < 12; i++)
          row_descript_deriv[idx_deriv + i] =
              vv[i] / std[type_idx * ndescrpt + idx_value + i / 3];
        row_descript[idx_value + 0] =
            (dd0 - avg[type_idx * ndescrpt + idx_value + 0]) /
            std[type_idx * ndescrpt + idx_value + 0];
        row_descript[idx_value + 1] =
            (dd1 - avg[type_idx * ndescrpt + idx_value + 1]) /
            std[type_idx * ndescrpt + idx_value + 1];
        row_descript[idx_value + 2] =
            (dd2 - avg[type_idx * ndescrpt + idx_value + 2]) /
            std[type_idx * ndescrpt + idx_value + 2];
        row_descript[idx_value + 3] =
            (dd3 - avg[type_idx * ndescrpt + idx_value + 3]) /
            std[type_idx * ndescrpt + idx_value + 3];
      } else {
        int type_idx = type[i_idx_nall];
        row_descript[idx_value + 0] -=
            avg[type_idx * ndescrpt + idx_value + 0] /
            std[type_idx * ndescrpt + idx_value + 0];
        row_descript[idx_value + 1] -=
            avg[type_idx * ndescrpt + idx_value + 1] /
            std[type_idx * ndescrpt + idx_value + 1];
        row_descript[idx_value + 2] -=
            avg[type_idx * ndescrpt + idx_value + 2] /
            std[type_idx * ndescrpt + idx_value + 2];
        row_descript[idx_value + 3] -=
            avg[type_idx * ndescrpt + idx_value + 3] /
            std[type_idx * ndescrpt + idx_value + 3];
      }
    }
  }
}

static bool check_close(const double* sycl, const double* ref, int n,
                        double rtol = 1e-5, double atol = 1e-8,
                        const char* label = "") {
  int errors = 0;
  for (int i = 0; i < n; i++) {
    double diff = std::fabs(sycl[i] - ref[i]);
    if (diff > atol + rtol * std::fabs(ref[i])) {
      if (errors < 10)
        std::printf("  %s mismatch at %d: got %.10g expected %.10g (diff %.10g)\n",
                    label, i, sycl[i], ref[i], diff);
      errors++;
    }
  }
  if (errors > 0) {
    std::printf("  %d total %s mismatches\n", errors, label);
    return false;
  }
  return true;
}

int main() {
  sycl::queue& q = deepmd::dp_sycl_queue();
  std::printf("device: %s\n",
              q.get_device().get_info<sycl::info::device::name>().c_str());

  int passed = 0, failed = 0;

  const int seed = 42;
  std::srand(seed);

  // Test 1: Small (nframes=1, nloc=2, nall=4, nnei=3)
  {
    const int nframes = 1, nloc = 2, nall = 4, nnei = 3;
    double rmin = 0.5, rmax = 5.0;
    int_64 nblocks = int_64(nframes) * nloc;
    int ndescrpt_a = nnei * 4;

    std::printf("Test: env_mat_a small (nframes=%d nloc=%d nnei=%d)\n",
                nframes, nloc, nnei);

    std::vector<double> coord(nframes * nall * 3);
    std::vector<int> type(nframes * nall);
    std::vector<int> nlist(nblocks * nnei);
    std::vector<double> avg(nall * ndescrpt_a);
    std::vector<double> stddev(nall * ndescrpt_a);

    for (int i = 0; i < nframes * nall; i++) {
      coord[i * 3 + 0] = i * 0.8;
      coord[i * 3 + 1] = i * 0.5;
      coord[i * 3 + 2] = i * 0.3;
      type[i] = 1;
    }
    for (int_64 i = 0; i < nblocks; i++) {
      for (int j = 0; j < nnei; j++) {
        nlist[i * nnei + j] = (j == 0 && (i % nloc) == j) ? -1 : j;
      }
    }
    for (int i = 0; i < nall * ndescrpt_a; i++) {
      avg[i] = 0.1;
      stddev[i] = 1.0;
    }

    int n_em = nblocks * nnei * 4;
    int n_deriv = nblocks * nnei * 12;
    int n_rij = nblocks * nnei * 3;

    std::vector<double> em_ref(n_em, 0.0), em_deriv_ref(n_deriv, 0.0),
        rij_ref(n_rij, 0.0);
    env_mat_a_cpu_ref(em_ref.data(), em_deriv_ref.data(), rij_ref.data(),
                       coord.data(), avg.data(), stddev.data(), type.data(),
                       nlist.data(), nnei, rmin, rmax, nloc, nall, nframes);

    double *em_dev, *em_deriv_dev, *rij_dev, *coord_dev, *avg_dev, *std_dev;
    int *type_dev, *nlist_dev;
    em_dev = sycl::malloc_device<double>(n_em, q);
    em_deriv_dev = sycl::malloc_device<double>(n_deriv, q);
    rij_dev = sycl::malloc_device<double>(n_rij, q);
    coord_dev = sycl::malloc_device<double>(nframes * nall * 3, q);
    avg_dev = sycl::malloc_device<double>(nall * ndescrpt_a, q);
    std_dev = sycl::malloc_device<double>(nall * ndescrpt_a, q);
    type_dev = sycl::malloc_device<int>(nframes * nall, q);
    nlist_dev = sycl::malloc_device<int>(nblocks * nnei, q);

    q.memset(em_dev, 0, sizeof(double) * n_em).wait();
    q.memset(em_deriv_dev, 0, sizeof(double) * n_deriv).wait();
    q.memset(rij_dev, 0, sizeof(double) * n_rij).wait();
    q.memcpy(coord_dev, coord.data(), sizeof(double) * nframes * nall * 3)
        .wait();
    q.memcpy(avg_dev, avg.data(), sizeof(double) * nall * ndescrpt_a).wait();
    q.memcpy(std_dev, stddev.data(), sizeof(double) * nall * ndescrpt_a).wait();
    q.memcpy(type_dev, type.data(), sizeof(int) * nframes * nall).wait();
    q.memcpy(nlist_dev, nlist.data(), sizeof(int) * nblocks * nnei).wait();

    deepmd::env_mat_a_sycl(em_dev, em_deriv_dev, rij_dev, coord_dev, avg_dev,
                            std_dev, type_dev, nlist_dev, nnei, rmin, rmax,
                            nloc, nall, nframes);

    std::vector<double> em_sycl(n_em), em_deriv_sycl(n_deriv), rij_sycl(n_rij);
    q.memcpy(em_sycl.data(), em_dev, sizeof(double) * n_em).wait();
    q.memcpy(em_deriv_sycl.data(), em_deriv_dev, sizeof(double) * n_deriv)
        .wait();
    q.memcpy(rij_sycl.data(), rij_dev, sizeof(double) * n_rij).wait();

    bool ok = true;
    ok &= check_close(rij_sycl.data(), rij_ref.data(), n_rij, 1e-5, 1e-8,
                      "rij");
    ok &= check_close(em_sycl.data(), em_ref.data(), n_em, 1e-5, 1e-8, "em");
    ok &= check_close(em_deriv_sycl.data(), em_deriv_ref.data(), n_deriv, 1e-5,
                      1e-8, "em_deriv");
    if (ok) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL\n");
      failed++;
    }

    sycl::free(em_dev, q); sycl::free(em_deriv_dev, q); sycl::free(rij_dev, q);
    sycl::free(coord_dev, q); sycl::free(avg_dev, q); sycl::free(std_dev, q);
    sycl::free(type_dev, q); sycl::free(nlist_dev, q);
  }

  // Test 2: Medium (nframes=2, nloc=4, nall=8, nnei=6)
  {
    const int nframes = 2, nloc = 4, nall = 8, nnei = 6;
    double rmin = 0.5, rmax = 5.0;
    int_64 nblocks = int_64(nframes) * nloc;
    int ndescrpt_a = nnei * 4;

    std::printf("Test: env_mat_a medium (nframes=%d nloc=%d nnei=%d)\n",
                nframes, nloc, nnei);

    std::vector<double> coord(nframes * nall * 3);
    std::vector<int> type(nframes * nall);
    std::vector<int> nlist(nblocks * nnei);
    std::vector<double> avg(nall * ndescrpt_a);
    std::vector<double> stddev(nall * ndescrpt_a);

    for (int i = 0; i < nframes * nall; i++) {
      coord[i * 3 + 0] = i * 0.7 + (std::rand() % 100) * 0.01;
      coord[i * 3 + 1] = i * 0.4 + (std::rand() % 100) * 0.01;
      coord[i * 3 + 2] = i * 0.2 + (std::rand() % 100) * 0.01;
      type[i] = i % 2 + 1;
    }
    for (int_64 i = 0; i < nblocks; i++) {
      for (int j = 0; j < nnei; j++) {
        nlist[i * nnei + j] = (j < nall) ? j : -1;
      }
    }
    for (int i = 0; i < nall * ndescrpt_a; i++) {
      avg[i] = 0.1 + 0.01 * i;
      stddev[i] = 1.0 + 0.001 * i;
    }

    int n_em = nblocks * nnei * 4;
    int n_deriv = nblocks * nnei * 12;
    int n_rij = nblocks * nnei * 3;

    std::vector<double> em_ref(n_em, 0.0), em_deriv_ref(n_deriv, 0.0),
        rij_ref(n_rij, 0.0);
    env_mat_a_cpu_ref(em_ref.data(), em_deriv_ref.data(), rij_ref.data(),
                       coord.data(), avg.data(), stddev.data(), type.data(),
                       nlist.data(), nnei, rmin, rmax, nloc, nall, nframes);

    double *em_dev, *em_deriv_dev, *rij_dev, *coord_dev, *avg_dev, *std_dev;
    int *type_dev, *nlist_dev;
    em_dev = sycl::malloc_device<double>(n_em, q);
    em_deriv_dev = sycl::malloc_device<double>(n_deriv, q);
    rij_dev = sycl::malloc_device<double>(n_rij, q);
    coord_dev = sycl::malloc_device<double>(nframes * nall * 3, q);
    avg_dev = sycl::malloc_device<double>(nall * ndescrpt_a, q);
    std_dev = sycl::malloc_device<double>(nall * ndescrpt_a, q);
    type_dev = sycl::malloc_device<int>(nframes * nall, q);
    nlist_dev = sycl::malloc_device<int>(nblocks * nnei, q);

    q.memset(em_dev, 0, sizeof(double) * n_em).wait();
    q.memset(em_deriv_dev, 0, sizeof(double) * n_deriv).wait();
    q.memset(rij_dev, 0, sizeof(double) * n_rij).wait();
    q.memcpy(coord_dev, coord.data(), sizeof(double) * nframes * nall * 3)
        .wait();
    q.memcpy(avg_dev, avg.data(), sizeof(double) * nall * ndescrpt_a).wait();
    q.memcpy(std_dev, stddev.data(), sizeof(double) * nall * ndescrpt_a).wait();
    q.memcpy(type_dev, type.data(), sizeof(int) * nframes * nall).wait();
    q.memcpy(nlist_dev, nlist.data(), sizeof(int) * nblocks * nnei).wait();

    deepmd::env_mat_a_sycl(em_dev, em_deriv_dev, rij_dev, coord_dev, avg_dev,
                            std_dev, type_dev, nlist_dev, nnei, rmin, rmax,
                            nloc, nall, nframes);

    std::vector<double> em_sycl(n_em), em_deriv_sycl(n_deriv), rij_sycl(n_rij);
    q.memcpy(em_sycl.data(), em_dev, sizeof(double) * n_em).wait();
    q.memcpy(em_deriv_sycl.data(), em_deriv_dev, sizeof(double) * n_deriv)
        .wait();
    q.memcpy(rij_sycl.data(), rij_dev, sizeof(double) * n_rij).wait();

    bool ok = true;
    ok &= check_close(rij_sycl.data(), rij_ref.data(), n_rij, 1e-5, 1e-8,
                      "rij");
    ok &= check_close(em_sycl.data(), em_ref.data(), n_em, 1e-5, 1e-8, "em");
    ok &= check_close(em_deriv_sycl.data(), em_deriv_ref.data(), n_deriv, 1e-5,
                      1e-8, "em_deriv");
    if (ok) {
      std::printf("  PASS\n");
      passed++;
    } else {
      std::printf("  FAIL\n");
      failed++;
    }

    sycl::free(em_dev, q); sycl::free(em_deriv_dev, q); sycl::free(rij_dev, q);
    sycl::free(coord_dev, q); sycl::free(avg_dev, q); sycl::free(std_dev, q);
    sycl::free(type_dev, q); sycl::free(nlist_dev, q);
  }

  std::printf("\n==========\nResults: %d passed, %d failed\n", passed, failed);
  return (failed > 0) ? 1 : 0;
}