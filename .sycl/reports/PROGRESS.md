# Optimization Progress

## virial_n_a (prod_virial_a)

**Status:** Checklist exhausted — no viable improvement found

| Trial | Strategy | Large FP64 Δ | Decision |
|-------|----------|-------------|----------|
| 1 | WG-size LEN=64 | -1.5% | Reject |
| 2 | WG-size LEN=32 | -1.4% | Reject |
| 3 | Register prefetch | +0.7% | Reject |
| 4 | WG-size LEN=8 | +3.3% | Reject |
| 5 | Coalesced reduction | -0.2% | Reject |
| 6 | Grid restructure | +66.8% (wrong) | Reject |

**Baseline:** 0.1784 ms (large 1024,1536,128 FP64)
**Best result:** 0.1757 ms (LEN=64, -1.5% — within noise, not kept)
**Stop reason:** `checklist-exhausted` — all promising single-change tuning strategies tried

**Key finding:** This kernel's performance is fundamentally limited by 9 atomic writes per thread to shared neighbor indices. Incremental work-group tuning or memory access optimization cannot improve this significantly. A qualitative algorithmic redesign (e.g., sorting by neighbor index, or using per-atom accumulation buffers) would be needed for meaningful gains.

**Target device:** Intel Arc Pro B70 (BMG-G31, Xe2), oneAPI 2025.3, driver 1.15.37833+4