# DHDH: V1 stages 5-6 plan (test first, then measure)

Owner: DHDH. Written Fri 11/12. Deadlines (EMERGENCY_PLAN.md 5.3): stage 6 pushed by **Fri 11/12 22:00**,
stage 5 by **Sat 12/12 18:00** (NDB tags `v1` after it).

## 1. Scope

| File | Change |
|---|---|
| `src/helper/homography_math.cuh` | **new**: `map_point`, `solve8`, `dlt_rows`, `solve_h4` as `__host__ __device__ inline`, shared by V0 and V1 |
| `src/v0/v0_homography.cu` | use the header; split the refit out as `v0_refit_homography` (V0 output unchanged) |
| `src/v0/v0_warp.cu` | use the header's `map_point` instead of its own copy |
| `src/v0/v0.cuh` | declare `v0_refit_homography` |
| `src/v1/v1_homography.cu` | STUB → gather kernel + RANSAC kernel (1 thread / iteration) + host pick + host refit |
| `src/v1/v1_warp.cu` | STUB → warp kernel (1 thread / output pixel, 32x8) |
| `tests/test_v1_stage56.cu` | **new**: GPU tests, V1 vs V0 on made-up data |
| `tests/bench_v1_stage56.cu` | **new**: timing of the methods below, CSV out |

Not touched: the interface, the pipelines, `main.cu`, the Makefile (NDB's files, decision 8).

## 2. Behaviour contract (what "correct" means)

Stage 5 (`v1_homography_dev`), from `gpu_stages.cuh` and `v0_homography`:
- same sample list (`make_ransac_samples`), iteration `it` uses samples `4it..4it+3`;
- a sample whose 8x8 system is degenerate (pivot < 1e-10) is skipped;
- inlier: `dx^2 + dy^2 < RANSAC_THRESH^2`, B mapped by H in double; a point at infinity is not an inlier;
- best = largest count, tie → **smallest** `it`; no valid sample → return false, identity, 0 inliers;
- then the same host refit as V0, inliers counted again for the refit H.
- **Target: same H bit for bit and same inlier count as V0.**

Stage 6 (`v1_warp_blend_dev`), from `v0_warp_blend`:
- every canvas pixel: inside A? inside B (Hinv in double, `0 <= bx <= w-1`)? → blend / A / B / black;
- bilinear on B, alpha from the overlap, `to_u8` = `+0.5f`, clamp, truncate.
- **Target: output identical to V0 byte for byte** (verify only needs mean |diff| < 1).

How the "bit for bit" targets are reached: nvcc fuses `a*b + c` into one FMA on the device, the host
compiler does not (no `-march`). Every multiply that is followed by an add uses `__dmul_rn` / `__fmul_rn`
on the device (`hm_mul` in the shared header for the double math), like NDB's stages 1-2.

## 3. Tests first (`tests/test_v1_stage56.cu`, needs a GPU)

Written before the kernels; while the STUBs are in, the V1 checks pass trivially, so the red phase is
the shared-math tests (header does not exist yet) and the tests run again after each kernel.

| # | Test | Expected |
|---|---|---|
| T1 | `map_point` / `solve_h4` on the device vs on the host, 10 000 random inputs | bit-identical |
| T2 | stage 5, made-up matches (`make_matches` of `test_homography.cpp`), 1280x720 and 3840x2160, 40% outliers | H equal to V0's bit for bit, inliers equal |
| T3 | stage 5, exact points (no noise) | H equal, all inliers |
| T4 | stage 5, collinear points (all samples degenerate or near) | same return value / H / inliers as V0, no NaN |
| T5 | stage 5, exactly 4 matches; 2000 matches (the max) | same as V0 |
| T6 | stage 5, ties: many identical counts | the earliest iteration wins (same H as V0) |
| T7 | stage 6, identity H, B = A | out == A |
| T8 | stage 6, shift 40 px; rotation 2° + perspective; odd size 333x187 (partial blocks) | out == V0 byte for byte |
| T9 | stage 6, H that puts B left of A and above (negative tx/ty) | out == V0 |
| T10 | both stages: no leak — `cudaMemGetInfo` before / after 20 calls | free memory unchanged |

End-to-end on the dataset (after the unit tests pass):
- `python tools/verify.py --version 1 --sizes small`, then all sizes → ALL PASS, image max diff 0.
- `grep -n STUB src/v1/v1_homography.cu src/v1/v1_warp.cu` → nothing.
- `make test` (V0 unit tests, g++) still passes after the refactor.

Logs: every test / verify / benchmark run is saved under `results/dhdh/` (git-ignored) with the date,
GPU name and commit, so the numbers in the report can be traced back.

## 4. Methods compared (`tests/bench_v1_stage56.cu`)

Timing rules (same as `main.cu`): CUDA events, 1 warm-up, then N = 20 runs, report avg and min;
copies timed separately from kernels. Inputs: made-up matches (500 / 1000 / 2000) and images at the
3 sizes. Local GPU: RTX 3050 Laptop (dev numbers only); the report uses NDB's Colab T4 run.

Stage 5, RANSAC (1000 hypotheses × n matches):
| Method | Idea | Expected trade-off |
|---|---|---|
| M5.0 | V0 on the CPU | baseline |
| M5.1 | **V1**: 1 thread / hypothesis, d2h all counts + H, pick on host | simple; only 1000 threads (a few blocks) → GPU mostly idle; each thread loops over all matches |
| M5.2 | M5.1 + pick on the GPU with our own argmax reduction | saves the 1000 int + 9000 double copy; small gain since the copy is ~80 KB |
| M5.3 | 1 block / hypothesis, threads over matches + block reduction | many more threads (n × 1000), coalesced match reads; more launches of work per hypothesis (solve per block) — the "next idea" of section 9 |

Stage 6, warp + blend (1 thread / canvas pixel):
| Method | Idea | Expected trade-off |
|---|---|---|
| M6.0 | V0 on the CPU | baseline |
| M6.1 | **V1**: 32x8 blocks, double mapping, no-FMA | exact; double math is slow on consumer GPUs (1/32 or 1/64 rate) |
| M6.2 | block shape 16x16 / 32x32 / 64x4 | coalescing of the RGB rows vs occupancy |
| M6.3 | double mapping with FMA (plain `a*b+c`) | a bit faster; output may differ from V0 by ±1 at a few pixels |
| M6.4 | float mapping | fastest; error grows with the coordinate (≈ 1e-4 px at x = 3840), more ±1 pixels |
| — | copies around the kernel (round trip: A, B up, panorama down) | expected to dominate stage 6 time: the case for V2 (resident data + pinned, after the 11/12 reorder) |

Report for each method: time (avg, min), speed-up vs V0, and the exactness (H corner error, inlier
difference, image max / mean diff vs V0). The trade-off table goes to notebook sections 5 and 9.

## 5. Order of work

1. Plan (this file). Build locally (nvcc 12.6 + MSVC 2022), dataset into `dataset/`.
2. Tests T1-T10 + V0 refactor (header, refit split). `make test` and T1 pass; T2-T10 pass on the STUBs.
3. Stage 6 kernel → T7-T10 pass → verify small → **push stage 6 (tonight)**.
4. Stage 5 kernels → T2-T6, T10 pass → verify all sizes → push.
5. Benchmark M5.x, M6.x; logs to `results/dhdh/`; trade-off summary in section 6 below.
6. Optional (decision 9): if M5.2 is measurably faster, it becomes V1's best pick.

## 6. Results (Fri 11/12, local RTX 3050 Laptop, CUDA 12.6, MSVC 14.44)

Dev numbers only: a laptop GPU (WDDM, clocks vary), so avg and min differ a lot. The report uses
NDB's Colab T4 run. Logs: `results/dhdh/` (git-ignored, every file starts with date + commit).

### 6.1 Correctness

| Check | Result |
|---|---|
| `test_homography` (V0 unit tests, MSVC x64) after the refactor | 10/10 PASS |
| V0 before vs after the refactor, 12 dataset cases (counts, H, PNG md5) | 12/12 identical |
| `test_v1_stage56` with the old STUBs (checks the test itself) | 15/15 PASS |
| `test_v1_stage56` with the V1 kernels | 15/15 PASS: H bit-identical, 0 bytes differ, no leak |
| Mutant "tie → later iteration" (`>=`) | caught (T2, T4 fail). T6 alone does not catch it: both groups' first pure sample happens to favor the same group |
| Mutant "FMA allowed in warp" | caught (T8, T9: 1-5 bytes differ by 1) |
| `verify.py --version 1`, all 3 sizes × 4 pairs | **ALL PASS**, H corners 0.000 px, image max diff 0 (also the first GPU check of NDB's stages 1-2: counts equal) |

### 6.2 Time on the dataset (`run_benchmark.py`, 5 runs + warm-up, avg over the 4 pairs, ms)

| Size | V0 homo | V1 homo | V0 warp | V1 warp | V0 e2e | V1 e2e | V1 h2d + d2h |
|---|---|---|---|---|---|---|---|
| small | 8.5 | 2.2 | 90.7 | 8.2 | 499.6 | 54.5 | 13.2 |
| medium | 9.7 | 1.9 | 217.4 | 15.6 | 1012.5 | 88.9 | 28.9 |
| large | 10.1 | 2.2 | 872.3 | 53.1 | 3599.4 | 249.7 | 103.2 |

### 6.3 Methods compared (`bench_v1_stage56`, 20 runs + warm-up, avg ms)

Stage 5 (stage time incl. copies and host refit; all methods give V0's H bit for bit):
| n matches | M5.0 V0 | M5.1 V1 | M5.2 GPU argmax | M5.3 block/hypothesis |
|---|---|---|---|---|
| 500 | 9.3 | 4.7 | 4.3 | 5.0 |
| 1000 | 17.0 | 3.9 | 4.0 | 3.4 |
| 2000 | 25.8 | 5.9 | 6.3 | 4.2 |

Stage 6 (kernel only, CUDA events; V0 = CPU):
| Size | M6.0 V0 | M6.1 V1 32x8 | other shapes | M6.3 FMA | M6.4 float | copies pageable | copies pinned |
|---|---|---|---|---|---|---|---|
| 1280x720 | 77.8 | 1.78 | 1.56-1.73 | 1.43 (6 B differ, max 1) | 0.53 (0.09% differ, max 1) | 2.55 | 0.91 |
| 1920x1080 | 166.6 | 3.80 | 3.53-3.65 | 3.28 (13 B, max 1) | 1.10 (0.08%, **max 242**) | 7.21 | 2.03 |
| 3840x2160 | 662.4 | 14.35 | 14.26-15.09 | 13.72 (61 B, max 1) | 4.86 (0.13%, **max 200**) | 22.99 | 9.96 |

(M6.3 / M6.4 numbers from run 1; run 2 only fixed the block-shape order, see 6.5.)

### 6.4 Trade-offs and decisions

1. **Stage 5: keep M5.1 for V1.** RANSAC is 4-5x faster than V0 at the real match counts
   (100-900), and the whole stage is ~2 ms, under 1% of V1's end-to-end time.
   - M5.2 (GPU argmax) gives nothing: the copy it saves is ~80 KB (~0.1 ms) and it adds a launch
     and 3 small copies. Not adopted (decision 9 made it optional).
   - M5.3 (1 block per hypothesis) wins as n grows (1.4x at n = 2000: 1000 × 128 threads instead
     of 1000 threads, so the GPU is full), loses at n = 500 (127 threads wait while thread 0 solves
     the 8x8 system). Real data has ≤ 909 matches, so the gain would be < 0.5 ms. It goes to
     notebook section 9 ("what we would try next").
2. **Stage 6: exactness costs little, float mapping is not worth its error.**
   - The no-FMA version (M6.1) is only ~5-10% slower than letting nvcc fuse (M6.3), and gives V0's
     image byte for byte, so verify can require max diff 0.
   - Float mapping (M6.4) is ~3x faster (double math is slow on GeForce/T4), but pixels at the edge
     of the warped B flip between "inside" and "outside" B: up to 0.13% of the bytes change, by up
     to 242. verify would still pass (mean < 1), but the result is wrong at the seam, so we keep
     double.
   - Block shape does not matter (all within ~5%, noise level): the kernel is limited by the double
     math, not by memory access. 32x8 stays.
3. **The copies, not the kernels, are the bottleneck of V1 stage 6** (the argument for V2, resident data + pinned).
   On the dataset at large, stage 6 takes 53.1 ms, of which the warp kernel is ~11-14 ms. The rest
   is the round trip: A and B up, the panorama down. Pinned memory makes those copies 2.3-3.5x faster
   (bench, last two columns). V2 removes the A/B upload and pins the rest.
   Over the whole V1 pipeline at large, h2d + d2h = 103 ms = 41% of the 250 ms end to end.

### 6.5 Measurement pitfall found

In run 1 the first block shape (32x8) looked 2x slower at 1920x1080, because the GPU had clocked
down during the long V0 CPU run just before. Run 2 spins the GPU up first, and the difference goes
away. Same rule for the final benchmark: warm-up run first (main.cu does), and do not compare the
first configuration measured after a long CPU phase.
