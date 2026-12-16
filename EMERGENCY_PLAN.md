# Emergency Plan: Final (V1-V3 + Report + Video) in 6 days

CSC14120 Parallel Programming. Panorama image stitching. Group 08.
Team: **NDB** (lead), **LCK**, **DHDH**.

- **Hard deadline:** Wed 16/12.
- **Code freeze:** **Mon 14/12, 12:00** (tag `final`).
- **Our deadline:** **Tue 15/12, 23:59.** Everything is finished: notebook with outputs, PDF, slides, video uploaded.
- Wed 16/12 morning: zip, unzip-and-build check, Moodle upload, defence practice. No other work.

> **Revised Fri 11/12.** On D3 only V1 stages 3-4 were real kernels, so the first dates (tag `v1` on 10/12, freeze on 12/12, everything done on 14/12) could not hold. We used the 2-day buffer: **there is no buffer left.** What else changed after LCK's feedback (10/12):
> 1. **No Thrust.** Every GPU step is our own kernel code (decision 9). LCK's own scan already replaces `thrust::copy_if` in stages 3-4.
> 2. **Inside a stage, memory is the owner's** (decision 10). Only the device pointers in and out are fixed.
> 3. **Streams and A+B batching are cut** (section 1). They go to notebook section 9.
> 4. New calendar (section 2), new day-by-day tasks (section 5), decision 6 applied to stage 6 (section 3).
> 5. LCK measured that V1 describe at large is about 2x slower than V0, mostly from uploading the whole blurred image. That is the main argument for keeping the data on the GPU (section 5.3).
> 6. **The versions are reordered** (decision 2): V2 = data stays on the GPU + pinned memory (LCK), V3 = V2 + shared-memory tiles for the stencils and the matching (NDB + LCK), V4 only if there is time. The largest measured cost (the copies) is now optimized first.
> 7. **Owners changed (11/12):** V2 moved from DHDH to LCK. DHDH has no optimized version; DHDH makes the slides and keeps the verify tool, profiling runs, block-size benchmark, notebook 4 and 8 and the video.

This plan replaces sections 3 and 5 of `stage2_final_plan.md`. The methods (section 2 of the midterm plan) and the rules (section 6 of the Stage 2 plan) do not change.

---

## 0. Where we are (Mon 14/12, morning)

| Item | Owner | State |
|---|---|---|
| V0 sequential | all | Done (midterm). `make test` passes |
| V1 stages 1-2 | NDB | **Done**: own kernels and own bitonic sort, identical to V0 bit for bit (CPU emulator) |
| V1 stages 3-4 | LCK | **Done**: own kernels and own scan (now `src/helper/prefix_sum.cu`). Leak and memset timing fixed (issues 5-6). Still open: no file headers |
| V1 stages 5-6 | DHDH | **Done**: RANSAC and warp kernels, GPU tests vs V0, merged (6a423bb) |
| V1, V2, V3 on a GPU | LCK, DHDH | T4 (Colab): `verify.py` ALL PASS for V1, V2, V3 (42 cases each, 11/12, before the pinned + tiled match code). Final run 13/12 on the merged code: panoramas of V0-V3 byte-identical on all 12 cases (4 sets x 3 sizes) |
| V2: resident data + pinned | LCK | **Done** (merged 14/12, 0caa52d): `cudaHostRegister` on A, B and the panorama (`src/gpu/pinned_mem.cuh`) |
| V3: tiled stencils | NDB | **Done**: tiles + halo, `__constant__` weights, fused Harris (CPU emulator: same result as V0) |
| V3: tiled match | LCK | **Done** (merged 14/12): B descriptors tiled in shared memory, no STUB left in `src/` |
| V4 | DHDH | **Code written 16/12** (after the freeze, agreed with the group): V3's stages + a device memory pool (`cudaMallocAsync` / `cudaFreeAsync`, release threshold max) behind a switch in `dalloc` / `dfree`; V0-V3 unchanged. Builds with nvcc 12.6. **RTX 3050 Laptop (16/12, dev numbers): `verify.py --version 4` ALL PASS (12 cases, image max diff 0); V3 → V4 end-to-end 18.9 → 14.2 / 25.2 → 19.1 / 77.0 → 45.1 ms (1.33x / 1.32x / 1.71x) at small / medium / large**, mostly stages 1-2 (large: 12.6 → 7.4, 27.2 → 13.6 ms); describe a little slower (the wait that was inside `cudaFree` moves to the next sync). Logs in `results/dhdh/`. Notebook 6.3 a-d written, e after the T4 run. If verify fails or there is no time: remove 4 from `VERSIONS` and 6.3, the submission stays at V3 |
| Block-size benchmark | DHDH | **Cell written** (notebook section 7): `--describe-bs` / `--match-bs` 32-512 for V2 and V3, site1, medium + large; checks that matches and inliers do not change. Numbers come from the final Colab run; default stays 64 |
| Timing, verify, profile, benchmark tools | NDB, DHDH, LCK | Done. Final benchmark + nsys + ncu on the T4 done by LCK (13/12), in `profile/` (not in git) |
| Notebook | all | NDB's parts written (sections 2, 3, 5 stages 1-2, 6.2 stencils, 9, 10); 32 TODOs left for all three |
| README | NDB | Done except the CUDA version, the GPU line and the video link (after the final run) |
| Slides, video | DHDH (+ all for the video) | Not started |
| Tags | NDB | None yet (freeze Mon 14/12 12:00) |

All code is in: no stub left, every version gives V0's panorama on the T4, final benchmark done (V3 is 31x / 48x / 57x faster than V0 at small / medium / large). What remains: tags, the T4 numbers and profiles in the notebook, and all the writing (notebook, slides, video). Day-by-day history is in section 10.

---

## 1. What we cut and what we keep

**Must have (graded hard requirements):**
1. V1: all 6 stages on the GPU, simple kernels.
2. At least 2 optimized versions that pass verify. We plan 2 (V2, V3); a V4 only if there is time (decision 2). Section 3 says what happens if one fails.
3. CUDA-event timing per stage, copy time, end-to-end. Average of 5 runs after 1 warm-up. 3 sizes. All versions measured on one GPU in one Colab session.
4. Profiling evidence for each optimized version (text output of `nsys stats` / `ncu` is enough).
5. Notebook: the 10 sections, Run all on a fresh Colab, outputs saved, PDF export.
6. README, slides, a 20-30 min video (YouTube, unlisted), with the link in the notebook and the README.

**Cut (do NOT start these):**
- CUDA streams for A and B, and describing A and B in one launch (LCK's idea, 10/12). Both change the stage interface, and the gain is small (describe runs about 8 blocks). Cut on 11/12; before that, streams were allowed if the pinned memory was done by Sat noon.
- Fusing gray + blur, texture memory, copying only the describe patches instead of the whole blurred image (LCK, 10/12; V2 removes that copy anyway), warp-per-hypothesis RANSAC. They go in "what we would try next" (section 9).
- New unit tests and the synthetic H-error tool (the midterm already used it).
- Further re-ordering. The chain was reordered once, on 11/12, from the measurements (decision 2). It is fixed now. If the final profile disagrees, we say so honestly in the analysis.

---

## 2. Calendar

| Day | Date | Goal | Checkpoint (22:00, push to `dev`) |
|---|---|---|---|
| D0 | Tue 08/12 | Skeleton pushed, everyone reads this plan | Done |
| D1-D2 | Wed 09/12 - Thu 10/12 | V1 | Only stages 3-4 done (LCK, 10/12). The rest moved to D3-D4 |
| D3 | Fri 11/12 | V1 almost complete | Stage 1 (NDB) and stage 6 (DHDH) are real kernels; LCK's fixes pushed; versions reordered (decision 2) |
| D4 | Sat 12/12 | V1, then V2 + V3 | **Tag `v1`** (no STUB in `src/v1/`, `verify.py --version 1` ALL PASS on the T4). V2 pinned memory and the V3 tiled match started |
| D5 | Sun 13/12 | V2 + V3 | **Tag `v2`, `v3`**. Notebook section 7 cells tested on a partial CSV. Evening: NDB decides from the V3 profile whether a V4 is worth it (default: no) |
| D6 | Mon 14/12 | Freeze + measure | **12:00 CODE FREEZE**, tag `final`. 13:00-17:00 full benchmark + profiles (NDB). Evening: writing |
| D7 | Tue 15/12 | Writing + video | Every notebook `TODO` replaced, slides. Video parts on Drive by 17:00, video uploaded by 21:00. 22:00 Run all + PDF |
| D8 | Wed 16/12 | Submit | Morning: `make submission`, unzip-and-build check, Moodle upload. Defence practice (all, 1 h) |

*Revised 11/12 (first version: tag `v1` on 10/12, freeze Sat 12/12 18:00, everything done Mon 14/12). If a tag misses its day, the fallback owner joins at once (decision 6); at the freeze, decision 7 applies.*

---

## 3. Decisions taken for the emergency

**Decision 1. Owners stay the same** as in Stage 1 and Stage 2. Everyone can explain everything at the defence (rule 6 of the Stage 2 plan).

| Member | V1 stages | Optimized version | Shared work |
|---|---|---|---|
| **NDB** | 1. preprocess, 2. detect | **V3, stages 1-2**: shared-memory tiles + halo for blur, Sobel, Harris; blur weights in `__constant__` | harness + pipelines (done), Colab builds, final benchmark run, README, notebook 1-3, 9-10, submission |
| **LCK** | 3. describe, 4. match | **V2**: data stays on the GPU + pinned memory; **V3, stage 4**: shared-memory tiled matching | benchmark script, notebook 7 (tables + charts) |
| **DHDH** | 5. homography, 6. warp + blend | none (V2 moved to LCK on 11/12) | **slides**, verify tool (done, owner from now on), profiling runs, block-size benchmark, notebook 4 and 8, video script + editing |

**Decision 2. The version chain (reordered Fri 11/12).** Each version adds one idea to the one before:

```
V1  basic CUDA, round trip (copy in / copy out around every stage)             all
V2  = V1 kernels, data resident on the GPU + pinned memory                    LCK
V3  = V2 + shared-memory tiles: stencils (stages 1-2, + constant memory)       NDB
                                and matching (stage 4)                         LCK
V4  optional: only if the V3 profile shows a clear next bottleneck and there is time
```

Why we reordered (the first chain was V2 tiled matching, V3 tiled stencils, V4 resident data): we optimize the largest measured cost first, as LCK asked on 11/12.
- DHDH measured the copies at 41 % of V1's end-to-end time at the large size (103 of 250 ms, RTX 3050, `docs/dhdh_v1_plan.md`).
- LCK measured V1 describe at large about 2x slower than V0, because of the blur upload; the matching kernel is only ~0.7 ms.
- So the copies go first (V2). Tiling is one idea (neighbouring threads reuse the same data from shared memory) used in two places, so the stencils and the matching are one version (V3).
- V3 and V2 both use the resident pipeline, so their stage times can be compared directly: the copies no longer hide the tiling gain.

LCK's `v2_describe.cu` (mapped host memory + sorted pattern reads) is **not** in the chain. It is a second idea in a stage that is not a bottleneck (describe is ~2000 threads). It stays in the repo, unused. LCK may report it as "an idea we tried" in section 9 **only** if there is time to measure it; otherwise delete it before the freeze.

**Decision 3. One interface for all versions** (done tonight, `src/gpu/gpu_stages.cuh`). Every stage of every GPU version is a `_dev` function with device pointers in and out. A version is a table of 6 function pointers. Two shared pipelines run a table:
- `run_gpu_roundtrip` (`src/gpu/gpu_pipeline.cu`): V1.
- `run_gpu_resident` (`src/gpu/gpu_resident.cu`, moved from `src/v4/v4_pipeline.cu` on 11/12): V2 and V3. This is a working baseline. LCK adds pinned memory.

Nobody edits a pipeline to add a stage, and nobody waits for someone else's integration.

**Decision 4. How we time** (spec 4.2):
- Each stage is timed with CUDA events (`GpuClock`).
- Every host<->device copy goes through `h2d()` / `d2h()`, which time it with events.
- `./stitch` prints the per-stage averages, `copies H2D`, `copies D2H`, `GPU compute` (= sum of stages - copies) and the end-to-end time. It also prints a machine-readable `XFER,version,w,h,h2d,d2h,compute` line after the old `CSV,` line.
- Cross-check: `tools/profile.sh nsys` prints the real kernel total. The notebook shows it for V1 and V2.

**Decision 5. "Consistent with V0" is checked by `tools/verify.py`**, the same rules for everyone:
- keypoint and described counts equal to V0;
- matches and inliers within 1%;
- the corners of B mapped by H within 1 px of V0's;
- panorama the same size, mean |pixel difference| < 1.

No tag without ALL PASS. If float rounding makes a count differ by 1, write it down (do not loosen the tool).

**Decision 6. Fallback owners.** If a checkpoint is missed by more than 12 h, the fallback owner takes the task over. This is not a blame thing; it is the only way to reach the freeze.

| Task | Owner | Fallback |
|---|---|---|
| V1 stages 1-2, V3 stencils | NDB | LCK |
| V1 stages 3-4, V3 tiled match | LCK | NDB |
| V1 stage 5 (RANSAC) | DHDH | LCK |
| V1 stage 6 (warp) | DHDH | NDB |
| V2 (resident + pinned) | LCK | NDB |
| Slides | DHDH | NDB |
| Benchmark script, section 7 | LCK | NDB |

**Applied 11/12:** DHDH's stage 6 checkpoint (Wed 09/12) is missed by more than 12 h and nothing is pushed since 08/12. If stage 6 is not pushed by **Fri 11/12 22:00**, NDB takes stage 6 and LCK takes stage 5 on Sat 12/12; DHDH moves to V4 and the notebook. **Not needed:** DHDH pushed stages 5-6 on 11/12 (merged into `dev`, 6a423bb).

**Decision 7. If a version cannot be finished by the freeze (Mon 14/12 12:00):**
- Pinned memory not done → V2 is the resident pipeline without it (still one idea: no round-trip copies).
- Tiled match not done → V3 uses `v1_match_dev` (V3 = tiled stencils only), and the notebook says so.
- Tiled stencils fail verify → V3 uses `v1_preprocess_dev` / `v1_detect_dev` (V3 = tiled match only).
- In every case we still have 2 optimized versions. No V4 unless NDB opens it on Sun 13/12 (decision 2).

A version whose verify fails is never in the comparison table.

**Decision 8. Git.** Everyone works on `dev` with small commits: `git pull --rebase` before every push. **Edit only your own files** (section 4). Shared files (`common.cuh`, `cuda_utils.cuh`, `gpu_stages.cuh`, `gpu_pipeline.cu`, `main.cu`, `versions.h`, the Makefile) are changed only by NDB. Ask in the group chat if you need a change there. Tags: `v1` ... `v3` when a version passes verify, and `final` at the freeze.

**Decision 9. Our own kernels, no Thrust (11/12).** The project is for learning parallel programming, so every GPU step is our own code: compaction by a scan (LCK's `compute_prefix_sum_device` in `v1_describe.cu`), the keypoint sort by our own bitonic sort (NDB), the RANSAC best pick by our own reduction (DHDH, optional). A library call is allowed only as a stated fallback when a deadline is at risk, and then the notebook says so.

**Decision 10. Inside a stage, memory is the owner's (11/12).** The interface fixes only the boundary: device pointers in and out, in the format and capacity written in `gpu_stages.cuh`, and host<->device copies through `h2d()` / `d2h()`. Inside the function you choose: scratch buffers, `static` buffers allocated once and reused (the warm-up run pays for them), another data layout, shared memory, `__constant__`. If the boundary blocks an idea (a capacity, a layout, an extra output), ask NDB to change `gpu_stages.cuh`. Why the boundary is fixed: three of us write stages in parallel, the output of stage N is the input of stage N+1, and V2-V3 chain the stages on the device with no copies.

---

## 4. The code after tonight

```
src/
  core/common.cuh          shared types, parameters, StageTimes (+ h2d_ms, d2h_ms)          NDB
  core/versions.h          the version table: 0..3                                          NDB
  main.cu                  CLI, timing, report (+ copies, GPU compute, XFER line)           NDB
  helper/cuda_utils.cuh    CHECK, CHECK_LAUNCH, dalloc/dfree, GpuClock, h2d/d2h, div_up      NDB
  gpu/gpu_stages.cuh       THE INTERFACE: _dev function types, GpuStages, WarpCanvas         NDB
  gpu/gpu_pipeline.cu      round-trip pipeline (V1), make_warp_canvas, print_counts         NDB
  gpu/gpu_resident.cu      resident pipeline (V2, V3): baseline works -> + pinned memory      LCK
  v0/...                   V0 (unchanged)
  v1/v1.cuh                declarations of all v1_*_dev                                     NDB
  v1/v1_preprocess.cu      stage 1  kernels (done 11/12)                                    NDB
  v1/v1_detect.cu          stage 2  kernels + own bitonic sort (done 11/12)                 NDB
  v1/v1_describe.cu        stage 3  kernel + own scan compaction (done 10/12)                LCK
  v1/v1_match.cu           stage 4  kernel + scan compaction (done 10/12)                   LCK
  (v1/v1_lck_adapters.cu   deleted 10/12, c54ded1)
  v1/v1_homography.cu      stage 5  gather + RANSAC kernels, host refit (done 11/12)        DHDH
  v1/v1_warp.cu            stage 6  kernel (done 11/12)                                     DHDH
  v1/v1_pipline.cu         V1_STAGES + run_v1                                               NDB
  v2/v2_pipline.cu         V2_STAGES (= V1's) + run_v2 on the resident pipeline              LCK
  v2/v2_describe.cu        experiment, not in the chain (decision 2)                        LCK
  v3/v3_preprocess.cu      tiled blur + __constant__ weights (done 11/12)                   NDB
  v3/v3_detect.cu          tiled Sobel + fused Harris (done 11/12)                          NDB
  v3/v3_match.cu           STUB -> tiled kernel (moved from v2/v2_match.cu on 11/12)        LCK
  v3/v3_pipeline.cu        V3_STAGES + run_v3 on the resident pipeline                      NDB
  (v4/                     removed 11/12; created only if a V4 is opened, decision 2)
tools/
  verify.py                Vn vs V0 (counts, H, image), exit 1 on failure                   DHDH
  profile.sh               nsys / ncu text summaries into results/profile/                  DHDH
  run_benchmark.py         all versions x sizes x pairs -> one CSV                          LCK
Group08_Final.ipynb        the report skeleton, every TODO has an owner and a date          all
```

**How a STUB works.** Each `_dev` function starts with a block between `// ---- STUB` and `// ---- end STUB ----`. It copies its inputs to the host, runs V0 and copies the result back. So `./stitch ... --version 1` already works and verify already passes. Your job: replace that block with kernels and delete it.
- **Done** means: `grep -rn "STUB" src/v1/` (or `src/v3/`) shows nothing for your stage, and verify passes.
- While the stubs are there, the timing of that stage is meaningless (it is the CPU plus copies). That is expected until the stage is done (tag `v1` is planned for Sat 12/12).

**Rules for writing a stage** (read `src/gpu/gpu_stages.cuh` first, it is short):
1. Inputs and outputs are **device pointers**. Output sizes are in the comment of each function type. Scratch buffers are yours (decision 10): `dalloc<T>(n)` + `dfree` on every call, or a `static` buffer allocated once and reused. A buffer allocated on every call and never freed leaks on every run.
2. Never call `cudaMemcpy` host<->device directly. Use `h2d()` / `d2h()`, so the time is counted. Device->device `cudaMemcpy` is fine. `cudaMemset` is not a transfer: do not add its time to `h2d_ms` / `d2h_ms` (the stage clock already counts it).
3. After every launch: `CHECK_LAUNCH();`. If the next step reads results on the host, also `CHECK(cudaDeviceSynchronize())`. Do not synchronize between kernels on the same stream: they already run in order.
4. Keep V0's order of results: keypoints sorted (score, y, x); kept keypoints and matches in input order (order-preserving compaction with our own scan, e.g. LCK's `compute_prefix_sum_device`; it counts in `short`, so n <= 32767); RANSAC tie = earliest iteration. No Thrust (decision 9).
5. Keep V0's float expressions in the same order (same formula, same loop order), so results match. nvcc fuses `a * b + c` into one FMA (one rounding instead of V0's two): where the result must match V0 exactly, use `__fmul_rn` / `__fadd_rn` / `__fsub_rn` (double: `__dmul_rn` / `__dadd_rn`), which are never fused. Stages 1-2 do this and match V0 bit for bit (see `v1_detect.cu`).
6. In stage tables write the function names (`v1_match_dev`), never `V1_STAGES.match`. Global tables in different files have no defined initialization order.
7. Top of every file: purpose, `Authors:`, `External sources:`. Cite course demos, books and docs you used.

**Building and testing (Colab, GPU runtime):**
```
!git clone -b dev git@github.com:baobean/CSC14120-Final-Project.git    # or https + token; or Drive copy
%cd CSC14120-Final-Project
!nvcc -O2 -std=c++17 -Isrc -lineinfo -o stitch $(find src -name '*.cu' -o -name '*.cpp')
# dataset: unzip dataset.zip from the shared Drive (see the notebook setup cell)
!./stitch dataset/small/site1_A.png dataset/small/site1_B.png out.png --version 1 --runs 3
!python tools/verify.py --version 1 --sizes small          # quick check while coding
!python tools/verify.py --version 1                        # before a tag: all sizes
```
Locally, without a GPU, `make test` still checks V0 stages 4-6.

---

## 5. Instructions per person

### 5.1 NDB

**D0 Tue 08/12**
1. Review and push the skeleton. **The skeleton was checked with g++ and a fake CUDA header, not with nvcc.** The first nvcc build on Colab may show small errors. Fix them before anyone else starts.
2. Send this plan to the group. Ask LCK for `math_cmp.cuh` tonight.

**D1-D2 (Wed 09/12 - Thu 10/12)**: nothing pushed; the tasks moved to D3-D4 below.

**D3 Fri 11/12**: V1 stage 1 (`src/v1/v1_preprocess.cu`) + start stage 2
1. Revise this plan, the TODO headers and section 10 after LCK's feedback (done).
2. Make `gaussian_weights` in `v0_preprocess.cu` non-static, declare it in `v0.cuh`.
3. Kernels: gray (1 thread/pixel), blur row pass, blur column pass. 2D blocks 32x8. Follow the TODO list in the file header.
4. `verify.py --version 1 --sizes small` must still PASS. Push.
5. Stage 2: Sobel kernel and the Harris kernels (steps 1-2 of D4).
6. Delete the old `v1_describe()` / `v1_match()` declarations in `v1.cuh` (LCK deleted the functions).
7. 22:00: if DHDH has not pushed stage 6, take it over on Sat morning (decision 6).

**D4 Sat 12/12**: V1 stage 2 (`src/v1/v1_detect.cu`) → tag `v1`
1. Sobel kernel. Harris: products kernel, box-sum rows kernel, box-sum columns kernel (3 channels), R kernel. 1 thread per pixel each.
2. NMS kernel: `atomicAdd` on a counter, one 64-bit key per corner into a candidate array (a power of 2 long, >= `w*h/4`, so the padding below fits):
   `key = ((uint64_t)~__float_as_uint(R) << 32) | ((uint64_t)y << 16) | x`.
   R > 0, so the float bits grow with R and `~` turns that into "high score first". Ascending keys = score desc, y asc, x asc = V0's comparator. Keys are unique.
3. Our own bitonic sort of the keys (decision 9): pad to the next power of 2 with `UINT64_MAX` (`cudaMemset` with `0xFF`), one kernel launch per (k, j) step. Fallback only if late: `thrust::sort` on the same keys, stated in the notebook.
4. Decode kernel: the first `min(count, MAX_KEYPOINTS)` keys → `d_kps` (x, y, score from the key). Return the count (one `d2h` of an int).
5. Evening: when all 6 stages have no STUB, run `verify.py --version 1` (all sizes). ALL PASS → `git tag v1`, push the tag.
6. Run `bash tools/profile.sh nsys 1` and post the 2 tables in the group. They give the bottleneck numbers for V2-V3.

**D5 Sun 13/12**: V3 stages 1-2 (`src/v3/v3_preprocess.cu`, `src/v3/v3_detect.cu`, written 11/12) + LCK's tiled match → tag `v3`
1. Blur: `__constant__ float c_gauss[5]` + `cudaMemcpyToSymbol` (once). Row pass with a shared tile `[8][32 + 4]`, column pass with `[8 + 4][32]`, clamped halo loads, `__syncthreads()`.
2. Tiled Sobel (1-pixel halo). Fused Harris: products + window sums + R from one shared tile (2-pixel halo). Keep V0's summation order. NMS + sort: V1's.
3. After LCK's tiled match and LCK's `v2` tag: `verify.py --version 3` ALL PASS → `git tag v3`. Profiles (notebook cell of 6.2): `profile.sh nsys 2` and `nsys 3` (time of every kernel), then `ncu` on pairs of kernels, because `ncu` profiles only the first 2 matching launches: `ncu 2 'v1_blur_(row|col)'`, `ncu 3 'v3_blur_(row|col)'`, `ncu 2 'v1_boxsum_(row|col)'`, `ncu 3 'v3_(sobel|harris)'`.
4. Compare V3 with V2 (V2 runs V1's kernels, so `ncu 2 v1_...` is the "before"). Both use the resident pipeline, so the stage times are comparable directly; also give the kernel times (ncu / nsys). The report says: V2 removes the copies, V3 makes the kernels faster.
5. Evening: read the V3 profile (nsys 3). If one cost clearly dominates and fits in a day, open a V4 for it and name an owner; otherwise write "we stop at V3" in the group (default).

**D6 Mon 14/12**: freeze + measure
1. **12:00 freeze**: tag `final` on the commit everyone agrees on.
2. 13:00-17:00: fresh Colab GPU session. Run the notebook from the top through section 7 (benchmark: about 10-20 min, mostly V0 at the large size) and all `profile.sh` cells. Download `results/` to the shared Drive. Write down the GPU name and the CUDA version for the README.
3. Evening: notebook sections 1 (contribution table, from `git log --author`), 2, 3.

**D7 Tue 15/12**
1. Sections 9 and 10; README final (setup, CUDA version, build, run examples, versions, hardware, expected output).
2. Video part "problem overview + approach" (4-6 min), raw file on Drive by 17:00.
3. 21:00: put the video link in the notebook and the README. 22:00: fresh Colab, Runtime → Run all. Check there are no errors and no `TODO` left. Save the notebook with outputs. File → Print → PDF.

**D8 Wed 16/12**: `make submission`, unzip the zip into a new folder, check that it builds, upload to Moodle.


### 5.2 LCK

**D0 Tue 08/12 (tonight, 5 min)**: commit and push `src/core/math_cmp.cuh`. A fresh clone does not build without it. If nothing uses it, remove the two `#include` lines instead.

**Status 11/12:** D0 and D1 done on 10/12 (40ec6bd, c54ded1, 4cfb69a), with your own scan instead of Thrust. The D1 list below stays for the record.

**D1 Wed 09/12**: V1 stages 3-4 as `_dev` functions + benchmark script
1. In `v1_describe.cu`, add `int v1_describe_dev(...)` (signature in `src/v1/v1.cuh`):
   - your keep-flag kernel + descriptor kernel on the device pointers given;
   - then an order-preserving compaction on the device: `thrust::copy_if` with the flags as stencil, for both `d_kept` and `d_desc`;
   - return the count.
2. In `v1_match.cu`, add `int v1_match_dev(...)`: your kernel, then `thrust::copy_if` of the matches with `dist >= 0` (stable, so `idxA` stays ascending), return the count. The host `erase` loop in `v1_match()` is O(n^2) and goes away with it.
3. Delete `src/v1/v1_lck_adapters.cu`. You may also delete the old host functions `v1_describe()` / `v1_match()` and their declarations in `v1.cuh` (tell NDB if you do).
4. Small fixes in your files:
   - `v1_describe.cu`: `t.bits[block] |= 1 << bit` is a signed overflow when `bit == 31`. Use `1u << bit`.
   - `v2_describe.cu`, `v2_check_valid`: `kps[index]` is read before the `index < n` check (out-of-bounds read). Move it inside the `if`.
5. `tools/run_benchmark.py`:
   - key `results` by `(version, pair, size)`, not `(pair, size)`. Today only the last version survives;
   - panorama file name `{pair}_{size}_v{version}.png`;
   - parse the `XFER,` line too and add the columns `h2d,d2h,compute` to the CSV;
   - write the header once (not once per version);
   - print `stderr` when a run fails.
   The notebook expects these columns: `gpu,version,pair,size,w,h,runs,pre,det,desc,match,homo,warp,e2e_avg,e2e_min,h2d,d2h,compute`.
6. `verify.py --version 1 --sizes small` PASS, push.

**D3 Fri 11/12**: fixes from the review of c54ded1, then V2
1. `v1_match.cu`: `dfree(d_tmp)` and `dfree(d_keep)`. Today every run leaks both.
2. Both files: remove the `GpuClock` around `cudaMemset` (a memset is not a transfer, rule 2 of section 4).
3. Remove `cudaDeviceSynchronize()` between kernels on the same stream (rule 3); keep `CHECK_LAUNCH()`.
4. Optional (decision 10): BRIEF pattern in `__constant__` (one `cudaMemcpyToSymbol`, no `h2d` per call); `static` scratch buffers; block sums of the scan on the GPU instead of the host round trip.
5. File headers (rule 7) on both files; cite the source of the Hillis-Steele scan.
6. `verify.py --version 1 --sizes small`: post the result in the group.
7. Start the tiled match (`src/v3/v3_match.cu`; it was `src/v2/v2_match.cu` until the reorder on 11/12, and the function is now `v3_match_dev`). It is the stage-4 part of V3 (decision 2). Follow the TODO list in the file:
   - one block = T threads, T = `opt.match_block_size.x`;
   - each thread loads one B descriptor of the tile into `extern __shared__ Descriptor tile[]`, then `__syncthreads()`;
   - compare with the T descriptors in the tile, then `__syncthreads()` before the next tile;
   - threads with `index >= nA` must still load and reach `__syncthreads()`.

**D4 Sat 12/12**: finish the tiled match. `verify.py --version 3` ALL PASS (V3 = NDB's stencils + your match), tell NDB, who tags `v3`. Profiles: `profile.sh ncu 2 v1_match` and `profile.sh ncu 3 v3_match`; compare memory throughput and DRAM bytes. Block size T: DHDH runs the block-size benchmark (11/12); use its result as the default.
Also start V2 (it moved to you from DHDH on 11/12): the baseline residency already works (V2 = V1's kernels on `src/gpu/gpu_resident.cu`; checked on the CPU emulator 11/12: same counts, H and panorama as V0). Run `verify.py --version 2 --sizes small` on a GPU and compare the `copies H2D / D2H` lines of `--version 1` and `--version 2` on medium.

**D5 Sun 13/12**: V2 → tag `v2`, then notebook section 7 cells.
V2 (`src/gpu/gpu_resident.cu`; the table is `src/v2/v2_pipline.cu`; TODO list at the top of the file):
1. Pinned memory: 3 static pinned buffers (`cudaMallocHost`, grow if needed) for A, B and the panorama. Upload from them and download into them. The warm-up run pays for `cudaMallocHost`; the timed runs do not. Synchronous `h2d` / `d2h` from pinned memory is enough: no streams, no async copies (section 1).
2. After NDB tags `v1`: `verify.py --version 2` ALL PASS → `git tag v2` (Sun 13/12 at the latest). Profiles: `profile.sh nsys 1` and `profile.sh nsys 2` (memcpy count, size and time; kernel totals).

Notebook section 7 cells:
- speedup table vs V0 and vs the previous version, every size;
- chart 1: grouped bars of speedup vs V0, one group per size, log y axis;
- chart 2: stacked per-stage time of every version at medium, plus copies as an extra segment;
- chart 3: per-stage breakdown of the best version at the 3 sizes.
Test the cells on a partial CSV. The final numbers come from NDB's run on Mon 14/12 afternoon.

**D6 Mon 14/12** (after the 12:00 freeze and NDB's run): sections 5 (stages 3-4 rows + text), 6.1 (V2, the five parts a-e), 6.2 (V3: the matching part of a-e, with NDB), 7 (text). In 7, use the describe result: in the round trip, the blur upload costs more than the describe kernel, so V1 describe loses to V0 at large. Send DHDH the charts and the numbers for the slides.
The main argument of 6.1 is the per-stage time of V1 vs V2 (same kernels, only the copies change). Stage 3 at large is the clearest case: in the round trip, describe uploads the whole blurred image (2 x 33 MB) for about 2000 keypoints and loses to V0 (your measurement); in V2 it copies nothing. Use the numbers from NDB's run, not from your machine.

**D7 Tue 15/12**: record "performance results and analysis" (6-9 min) + your V2 and V3 tiled-match parts of "key optimizations", raw file on Drive by 17:00. Check the charts and the text against the outputs.

### 5.3 DHDH

**D0 Tue 08/12**: read this plan, `src/gpu/gpu_stages.cuh`, `src/v4/v4_pipeline.cu` (now `src/gpu/gpu_resident.cu`) and `tools/verify.py`. Build on Colab and run `python tools/verify.py --version 1 --sizes small`. It must say ALL PASS (stubs). Reply in the group that it works.

**Status 11/12:** stages 5-6 pushed on `dev-dhdh` and merged into `dev` after review (8fb2406..6a423bb), with GPU tests and a benchmark; decision 6 is not needed. Block-size benchmark: in progress. On 11/12 V2 moved to LCK: you have no optimized version. Your tasks from D4 are the slides, the block-size benchmark, the video and notebook sections 4, 5 (stages 5-6) and 8, below.

**D3 Fri 11/12**: V1 stage 6 (`src/v1/v1_warp.cu`), push by 22:00
1. The canvas is already computed on the host (`make_warp_canvas`). Pass the `WarpCanvas` struct **by value** to the kernel.
2. Kernel: 2D grid over `canvas.W x canvas.H`, 32x8 threads. The body is the body of the V0 double loop in `v0_warp.cu`:
   - `map_point` with `canvas.Hinv` (double);
   - bilinear sample of B;
   - alpha blend in the overlap (`canvas.ovl_left/right/width`);
   - A only, B only, or black.
   Write `map_point` and `to_u8` as `__device__` functions.
3. Delete the STUB. `verify.py --version 1 --sizes small`: image max diff should be 0 or 1.

**D4 Sat 12/12**: V1 stage 5 (`src/v1/v1_homography.cu`), push by 18:00 so NDB can tag `v1`
1. Create `src/helper/homography_math.cuh`. Move `map_point`, `solve8`, `dlt_rows`, `solve_h4` there from `v0_homography.cu` as `__host__ __device__ inline` (use `fabs`, not `std::fabs`). `v0_homography.cu` includes it. Run `make test`: it must still pass.
2. Split the refit out of `v0_homography` into a public `v0_refit_homography(kpA, kpB, matches, best_H, H_out, inliers)` (declared in `v0.cuh`). `v0_homography` calls it, so V0 does not change.
3. GPU, in this order (scratch buffers may be `static`, decision 10):
   - `make_ransac_samples` on the host, `h2d` the samples;
   - gather kernel: 1 thread per match → `float4 {xb, yb, xa, ya}`;
   - RANSAC kernel: 1 thread per iteration → `count[it]`, `H[it]`;
   - `d2h` both arrays and pick the best on the host (largest count, ties → smallest `it`);
   - `d2h` the kept keypoints + matches and call `v0_refit_homography`.
4. Delete the STUB. `verify.py --version 1` → inliers equal, H corners < 0.5 px.
5. Optional, only after verify passes (decision 9): pick the best iteration on the GPU with your own max-reduction (largest count, tie → smallest `it`). Then only one H and its count come back instead of 1000 ints + 9000 doubles.

**D4-D5 Sat 12/12 - Sun 13/12**: block-size benchmark + slides + video script
1. Finish the block-size benchmark; give LCK and NDB the best block sizes and put the numbers in the notebook (section 5 or 7).
2. Slides (12-15): problem, pipeline, methods, V1 mapping, V2/V3 (one slide each: bottleneck → idea → result), final charts, gallery, lessons. Draft by Sun 13/12 22:00 with placeholders for the charts; ask each owner to check their slide.
3. Write the video script (who says what, which commands the demo runs, a timing for each part).

**D6 Mon 14/12** (after the 12:00 freeze and NDB's run): notebook sections 4 (V0, short, from the midterm), 5 (stages 5-6 rows + text), 8 (gallery captions + why the `challenging` pair fails: low texture, moving clouds, inlier ratio from the output). Slides final with the charts and numbers from NDB's run (LCK sends them).

**D7 Tue 15/12**: record the live demo (6-9 min): build, run V0 and the best version on one pair, show the timing table, run verify, show the panorama. Then the "lessons learned" part (~1.5 min). Join all the parts (raw files on Drive by 17:00), upload to YouTube as **Unlisted** by 21:00, send the link to NDB.

---

## 6. Rules (short)

- Each version builds on the previous one. No removed optimization without a written reason.
- No tag without `verify.py` ALL PASS on all sizes.
- **Never edit numbers or images by hand.** Every number in the notebook text must be visible in an output cell. Fabricated results give a zero.
- All timings in the comparison: one GPU, one Colab session (NDB's run, Mon 14/12 afternoon). Print the GPU name.
- Cite every external source in the file header and in section 10. One AI-use line per member.
- After the freeze (Mon 14/12 12:00): only bug fixes that make verify pass. No new ideas.
- Everyone must be able to explain every stage and every version at the defence. Read the others' kernels on Mon 14/12.

## 7. Video plan (20-30 min)

| Part (spec) | Length | Who |
|---|---|---|
| Problem overview and approach | 4-6 min | NDB |
| Live demo of the code running | 6-9 min | DHDH |
| Performance results and analysis | 6-9 min | LCK |
| Key optimizations and lessons learned | 4-6 min | all: V2 + V3 matching LCK, V3 stencils NDB, lessons learned DHDH (~1.5-2 min each) |

Record with screen + voice (OBS or Google Meet recording). Each person records their own part on Tue 15/12 and uploads the raw file to Drive by 17:00. DHDH joins the parts and uploads by 21:00.

## 8. Submission checklist (Tue 15/12 - Wed 16/12)

- [ ] `Group08_Final.ipynb` runs with Run all on a fresh Colab GPU, outputs saved, no `TODO` left
- [ ] PDF export of the notebook
- [ ] `README.md`: setup, CUDA version, build command, run examples, hardware (GPU, memory), expected output, video link
- [ ] Source code: `make submission` → `Group08_Final.zip` (notebook, `src/`, `tools/`, `tests/`, README, Makefile); unzip in a new folder, build once and run `make test`
- [ ] Slides (PDF or PPTX)
- [ ] Video on YouTube, **Unlisted**, link in the notebook and the README; not uploaded to Moodle
- [ ] Contribution table and AI declaration filled

## 9. Risks

| Risk | Sign | What we do |
|---|---|---|
| The skeleton does not build with nvcc | ~~D1 morning~~ | Resolved: LCK built and ran V1 on 10/12 |
| Colab GPU quota runs out | "cannot connect to GPU" | Use another member's account; the final benchmark needs one session of ~1 h only |
| GPU result differs from V0 by float rounding | verify FAIL by 1-2 counts | Check that you use the same formula order. Last resort: build with `-fmad=false`, and say so in the notebook |
| RANSAC kernel late | no push by Sat 18:00 | LCK takes it over (decision 6); NDB tags `v1` with whatever passes |
| DHDH unreachable | ~~stage 6 not pushed by Fri 11/12 22:00~~ | Resolved 11/12: stages 5-6 merged. If V2 pinned memory is not pushed by Sun 13/12 18:00, NDB adds it (small) or decision 7 applies |
| A member disappears | missed checkpoint + no message for 12 h | Fallback owner (decision 6) takes the task; the contribution table shows it |
| Benchmark run too long | > 60 min | `--runs 5` stays; drop nothing. Start it right at 13:00 |

## 10. Progress (update every evening at 22:00)

| Day | NDB | LCK | DHDH |
|---|---|---|---|
| D0 Tue 08/12 | Skeleton, verify.py, profile.sh, notebook skeleton, `make test` fixed: done locally, **not built with nvcc yet** | `math_cmp.cuh`: open | read the plan: open |
| D1 Wed 09/12 | nothing pushed | nothing pushed | nothing pushed (stage 6 checkpoint missed) |
| D2 Thu 10/12 | nothing pushed | `v1_describe_dev` + `v1_match_dev` with own scan compaction, no Thrust; adapters deleted (c54ded1). Benchmark script (4cfb69a). `math_cmp.cuh` includes removed (40ec6bd). Reported: V1 describe at large ~2x slower than V0, mostly the blur upload; match ~1 ms (kernel ~0.7 ms) | nothing pushed |
| D3 Fri 11/12 | Plan revised after LCK's feedback: decisions 9-10, cuts, calendar to 16/12, sections 5-10, TODO headers (fa1c062). **V1 stages 1-2 and V3 stages 1-2 written, no STUB left in them** (gray, separable blur; Sobel, Harris, NMS + 64-bit keys, own bitonic sort; V3 tiles + halo, `__constant__` weights, fused Harris). Builds with nvcc 12.6 (sm_75). Not run on a GPU yet: checked on the CPU with a fake CUDA runtime (every block run with real threads + a barrier for `__syncthreads`): gray, blur, keypoints identical to V0 bit for bit on 2 real 1280x720 images, a 333x187 crop, a 7x5 image and a flat image; every device buffer freed. Notebook: sections 2, 3, 5 (stages 1-2), 6.2 b-c, 9 (limitations, next), 10 (sources). Pushed fa1c062, fd1df16. Reviewed and merged DHDH's `dev-dhdh` (V0 unchanged on 4 pairs x 2 sizes; DHDH's tests 15/15 on the CPU emulator). **Versions reordered** (decision 2): resident pipeline moved to `src/gpu/gpu_resident.cu`, V2 = V1 kernels on it, V3 = tiled stencils + tiled match on it, `v2_match.cu` → `v3/v3_match.cu`, `src/v4/` removed. Whole stitcher on the CPU emulator: V1, V2, V3 give V0's counts, H and panorama bytes on site1 and challenging (small). Notebook dry run (every code cell, with `./stitch` replaced by V0 relabelled, no GPU): all cells run; fixed `VERSIONS` (still had 4). `make submission` now includes `tests/`; checked: unzip in a new folder, nvcc build, `make test` ALL PASSED | | Stages 5-6 on the GPU: `homography_math.cuh` shared by V0 and V1, gather + RANSAC kernels + host refit, warp + blend kernel; GPU tests vs V0 and a benchmark (8fb2406..6a423bb). Reported `verify.py --version 1` ALL PASS, all sizes (RTX 3050). Block-size benchmark started |
| D4 Sat 12/12 | nothing pushed | `dev-lck`: prefix sum moved to `src/helper/prefix_sum.cu` and leak fix (375ce2f), V2 pinned memory (5f86adc), error handling in `run_benchmark.py` (098de03), V3 tiled match (3bc3684); per-version default block size 64 in `main.cu` | nothing pushed |
| D5 Sun 13/12 | nothing pushed | Final run on a Colab T4: `timing_all.csv` (V0-V3, site1 = set10, site2 = set12, site3 = set7, challenging = set5; 3 sizes, 10 runs), panoramas, nsys (V1-V3 x 3 sizes, site1), ncu on all kernels except the bitonic step. In `profile/results.zip`, not in git | nothing pushed |
| D6 Mon 14/12 | Merged `dev-lck` (0caa52d; `src/` identical to what LCK ran on the T4; `make test` ALL PASSED, no nvcc on NDB's machine). Read LCK's nsys reports (ncu not installed): (1) V1 to V2 is the transfer: 232 MB to 50 MB uploaded per run, pinned copies at 8-13 GB/s, h2d 53.6 to 6.7 ms, d2h 26 to 4 ms (large). (2) **`cudaFree` of a 33 MB buffer costs ~1 ms on the T4.** V2 stage 2 = ~10 ms of kernels + ~17 ms of `cudaFree` (9 frame buffers per image); V3's fused Harris needs 3, which explains most of 27 to 11 ms. Fused Harris itself 0.86 ms vs 2.94 ms for the 4 kernels; the tiled blur and Sobel are not faster than V1's (blur 0.44 vs 0.31-0.42 ms, Sobel 0.53 vs 0.44 ms). (3) `cudaFree` is still ~15 of V3's 40 ms at large: written in notebook section 9 as the first next step (memory pool / `cudaMallocAsync`), not implemented. (4) Warp kernel 9-15 ms at large, the slowest kernel. (5) Tiled match 0.30-0.39 ms vs 0.46-0.63 ms. (6) Same kernel varies up to 20% between nsys runs, first 2 of 4 runs up to 2x slower: use the CSV for the report. Notebook cleaned for the Drive draft (LCK edits on Drive, not git): stale TODOs and the V4 cell (6.3) removed, 28 TODOs left (LCK 16, DHDH 7, NDB 5); the Drive copy is the only one edited from now on, downloaded back into the repo before `make submission` | | |
| D7 Tue 15/12 | Slides drafted (`slides/`, `make` → `slides.pdf`, 24 pages, XeLaTeX, Beamer theme Madrid): every timing number and chart generated from `slides/data/timing_all.csv` (LCK's 13/12 T4 run) by `slides/tools/make_figdata.py`; nsys numbers re-read from `profile/results.zip` (per run, large: V1 232 MB up / 121 MB down, V2-V3 50 / 55 MB; `cudaFree` 38 / 28 / 17 ms for V1 / V2 / V3; fused Harris 2.95 → 1.10 ms, tiled match 0.63 → 0.39 ms, tiled blur and Sobel slower). Gallery counts from V0 built with g++ on this machine; its 4 medium panoramas are pixel-identical to the T4 V3 ones. Spoken script per slide and speaker: `docs/presentation_script.md` (4 parts, ~25 min); recording plan and demo checklist: `docs/video_script.md`. Open: LCK checks slides 8-16 and 18, DHDH slides 7 and 19 (footer numbers). Notebook: LCK's Drive copy downloaded into the repo (uncommitted); NDB's parts filled: contribution rows from git log (shares still to agree), 6.2 a and e for stages 1-2 (nsys of LCK's run: fused Harris 0.73 to 0.37 ms per photo, tiled blur and Sobel slower, most of the stage 2 gain is 54 to 40 `cudaFree` per run), cudaMalloc/cudaFree lines added to the 6.2 profile cell, V2/V3 stage table in 6.2 d, section 9 lessons; LCK's `!{make}` in the setup cell restored to `!{BUILD}`. DHDH's notebook commit 758b31f (sections 4, 5, 8) is not in the Drive copy | | Merged `dev` into `dev-dhdh`. Notebook: setup cell (GitHub clone fallback, CUDA / Nsight on PATH, gdown), V1 profile summary cell (copy vs kernel share and top 3 kernels from `nsys stats` CSV) + its reading (section 5), block-size benchmark cell + text (section 7), Nsight sources and AI row (section 10). New cells dry-run on fake data only: the local RTX 3050 driver is older than CUDA 12.6, so no GPU run. Video link still open |
| D8 Wed 16/12 | Pulled LCK's `profile.sh` fix (9efc1db). Merged `dev-dhdh` into `dev` (c956c0a): V4 code, DHDH's notebook with the T4 outputs (V0-V3) and V4 cells, merged cell by cell with LCK's and NDB's text (5.1-5.2, 6.1, 6.2 d/e, 7, 9, 10). Open in the notebook: V4 cells (6.3) not run on the T4; section 7 text, `BEST = 3` and the speedup chart (`range(1, 4)`) still V0-V3; two block-size studies of stages 3-4 (LCK's 5.1-5.2, DHDH's in 7); added lines in the 6.2 cells (cudaMalloc/cudaFree, V2/V3 stage table) not in the saved outputs | | |
| D8 Wed 16/12 (later) | Slides and scripts updated for V4 (NDB): data now `slides/data/timing_means.csv`, means copied from the notebook's final T4 run (V0-V4, 5 runs; that run's per-pair CSV stayed on Colab, so the charts show copies as one bar, no H2D/D2H split). New slide 3 (dataset: the 4 pairs, 3 sizes). Part 1 now explains the versions in plain words (slide 6: V0-V4 ladder, slide 7: pictures of V1/V2/V3/V4); new slides 14 (V4 result, nsys API table) and 22 (V4 memory pool, DHDH); 23 numbered slides. `docs/presentation_script.md` (new numbering, V4 lines, background section for the speaker) and `docs/video_script.md` (demo uses V4) follow. Open: notebook 6.3 e says V4's gain "grows with the size" but V4/V3 is 1.55 / 1.46 / 1.33 (only the ms saved grow) | | |

**Open issues**
1. **Done (10/12, 40ec6bd).** `src/core/math_cmp.cuh` is no longer included; a fresh clone builds.
2. **Done (08/12).** Midterm notebook and midterm-only tools deleted; README rewritten for the final (versions, build, verify, profile, layout). Left in the README: CUDA version, GPU line, video link (NDB, Mon 14/12 - Tue 15/12).
3. **Done (12/12).** LCK set the default describe/match block size to 64 for V1-V3 (`set_default_dim` in `main.cu`).
4. `--debug DIR` writes debug images for V0 only. GPU versions ignore it (fine for the report).
5. **Done (12/12, merged 14/12).** `v1_match.cu` frees `d_tmp` and `d_keep`.
6. **Done (12/12, merged 14/12).** The `cudaMemset` time is no longer added to `h2d_ms`.
7. LCK's scan counts in `short`: fine for stages 3-4 (n <= 2000), not usable for the NMS candidates (up to `w*h/4`). Stage 2 uses a sort instead.
8. **Done (11/12).** `v1.cuh` no longer declares the deleted host functions `v1_describe()` / `v1_match()`.
11. **Done (11/12 and 13/12).** V1, V2, V3 pass `verify.py` on the T4 (11/12); after the pinned + tiled match code, the 13/12 panoramas are byte-identical to V0's. Still to do: tag the versions (NDB, Mon 14/12).
9. **Done (11/12).** DHDH pushed stages 5-6 (merged, 6a423bb).
13. **Done (12/12, 098de03).** `tools/run_benchmark.py` writes -1 values when a run has no CSV/GPU/XFER line.
14. The Drive folder in the notebook setup cell (`DRIVE_PROJECT`) and the dataset file id are not visible from NDB's Drive account: check them on Colab with the account that owns the shared folder (NDB, Sat 12/12).
12. **Owners changed (11/12).** V2 (resident pipeline + pinned memory) moved from DHDH to LCK; DHDH takes the slides (from LCK) and keeps the rest of the shared work.
15. Stale comments in `src/gpu/gpu_resident.cu`: the header says `cudaMallocHost` and two "TODO(LCK): pinned memory" remain, but the code uses `cudaHostRegister` (LCK, comments only).
16. The 11/12 `verify` files predate LCK's 12/12 code; only the panorama checksums cover the merged code. If there is a GPU session before submission, rerun `verify.py` for V1-V3 (anyone).
10. **Moved (11/12).** `src/v2/v2_match.cu` is now `src/v3/v3_match.cu` (`v3_match_dev`), header dates and commands updated. LCK: if you have local edits, commit them and `git pull --rebase`; Git follows the rename. If it conflicts, keep your kernel and the new function name.
