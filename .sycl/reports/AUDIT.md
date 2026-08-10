# AUDIT — DeePMD-kit SYCL Migration Evidence Index

Generated from `.sycl/reports/evidence/`. Every claim in FINAL_REPORT.md can be traced to a run record and raw log below.

## Correctness Evidence (Test Suite)

| Claim | Run ID | Status | Log |
|-------|--------|--------|-----|
| gelu (3 sub-tests) | test-1786192774 | PASS | evidence/test/gelu_fwd/ |
| region (3 sub-tests) | test-1786192775 | PASS | evidence/test/region_phys2inter/ |
| coord (2 sub-tests) | test-1786192775 | PASS | evidence/test/coord_norm/ |
| coord2 (4 sub-tests) | test-1786192776 | PASS | evidence/test/coord_cellmap/ |
| nlist (1 sub-test) | test-1786192777 | PASS | evidence/test/nlist_filter_ftype/ |
| nlist2 (6 sub-tests) | test-1786192777 | PASS | evidence/test/nlist_build/ |
| nlist_prefix_scan (4 sub-tests) | test-1786192778 | PASS | evidence/test/nlist_prefix_scan/ |
| env_mat (2 sub-tests) | test-1786192779 | PASS | evidence/test/env_mat_enc_dec/ |
| env_mat2 (2 sub-tests) | test-1786192779 | PASS | evidence/test/env_mat_fill_nei_iter/ |
| env_mat_sort (5 sub-tests) | test-1786192780 | PASS | evidence/test/env_mat_nlist_fill_a/ |
| env_mat_a (2 sub-tests) | test-1786192780 | PASS | evidence/test/env_mat_a/ |
| env_mat_r (2 sub-tests) | test-1786192781 | PASS | evidence/test/env_mat_r/ |
| env_mat_compute (2 sub-tests) | test-1786192782 | PASS | evidence/test/env_mat_compute/ |
| force (2 sub-tests) | test-1786192782 | PASS | evidence/test/prod_force/ |
| force_grad (2 sub-tests) | test-1786192783 | PASS | evidence/test/prod_force_grad/ |
| virial (2 sub-tests) | test-1786192784 | PASS | evidence/test/prod_virial/ |
| virial_grad (2 sub-tests) | test-1786192784 | PASS | evidence/test/prod_virial_grad/ |
| tabulate (8 sub-tests) | test-1786192785 | PASS | evidence/test/tabulate/ |
| Full suite (18 binaries) | test-1786283788 | PASS | evidence/test/sycl-suite/ |

## Performance Evidence (Benchmarks)

| Claim | Run ID | Status |
|-------|--------|--------|
| tabulate bench | bench-1786192821 | recorded |
| env_mat_a bench | bench-1786192866 | recorded |
| force bench | bench-1786192866 | recorded |
| virial bench | bench-1786192866 | recorded |
| nlist bench | bench-1786192866 | recorded |

## Environment

| Claim | Run ID |
|-------|--------|
| Machine fingerprint | env-88c2a2c1 |
| GPU: Intel Arc Pro B70 BMG-G31, 256 EUs, 32 GB | |
| icpx 2025.3.2, freq pinned 2200 MHz | |

## Git History

All accepted changes committed to git. One commit per kernel group migration.
