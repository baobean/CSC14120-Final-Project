# Emergency Plan: Final (V1-V4 + Report + Video) in 6 days

CSC14120 Parallel Programming. Panorama image stitching. Group 08.
Team: **NDB** (lead), **LCK**, **DHDH**.

- **Hard deadline:** Wed 16/12.
- **Our deadline:** **Mon 14/12, 23:59.** Everything is finished: code, notebook with outputs, PDF, slides, video uploaded, zip built.
- Tue 15/12 and Wed 16/12 are **buffer only** (fixes, defence practice, Moodle upload). We plan no work for them.

This plan replaces sections 3 and 5 of `stage2_final_plan.md`. The methods (section 2 of the midterm plan) and the rules (section 6 of the Stage 2 plan) do not change.

---

## 0. Where we are (Tue 08/12, evening)

| Item | State |
|---|---|
| V0 sequential | Done (midterm). `make test` passes again. |
| V1 stage 1-2 (NDB) | **Not started** |
| V1 stage 3-4 (LCK) | Kernels done (`v1_describe.cu`, `v1_match.cu`), still with host vectors in and out |
| V1 stage 5-6 (DHDH) | **Not started** |
| V2 (LCK) | `v2_describe.cu` exists, but it is a *describe* idea. `v2_match.cu` was empty. |
| V3 (NDB), V4 (DHDH) | **Not started** |
| CUDA-event timing, copy timing | Done tonight (skeleton) |
| Verify tool | Done tonight (`tools/verify.py`, tested) |
| Final notebook | Skeleton done tonight (`Group08_Final.ipynb`) |
| Slides, video, README | Not started |
| **Build on a fresh clone** | **Broken**: `src/core/math_cmp.cuh` is included by LCK's files but is not in Git |

Roughly 60% of the Stage 2 coding is still to do, and all of the writing. The skeleton below is the shortcut: every version already **runs and gives V0's result** (each unfinished stage falls back to V0). Each of us now only replaces stub bodies with kernels in our own files.

---

## 1. What we cut and what we keep

**Must have (graded hard requirements):**
1. V1: all 6 stages on the GPU, simple kernels.
2. At least 2 optimized versions that pass verify. We plan 3 (V2, V3, V4). Section 3 says what happens if one fails.
3. CUDA-event timing per stage, copy time, end-to-end. Average of 5 runs after 1 warm-up. 3 sizes. All versions measured on one GPU in one Colab session.
4. Profiling evidence for each optimized version (text output of `nsys stats` / `ncu` is enough).
5. Notebook: the 10 sections, Run all on a fresh Colab, outputs saved, PDF export.
6. README, slides, a 20-30 min video (YouTube, unlisted), with the link in the notebook and the README.

**Cut (do NOT start these):**
- CUDA streams for A and B (V4 optional part): only if V4 pinned memory is done by Sat 12/12 noon.
- Fusing gray + blur, texture memory, prefix-sum compaction, warp-per-hypothesis RANSAC. They go in "what we would try next" (section 9).
- New unit tests and the synthetic H-error tool (the midterm already used it).
- Re-ordering V2-V4 after profiling. The order is fixed now (decision 2). If the profile disagrees, we say so honestly in the analysis. The spec allows this.

---

## 2. Calendar

| Day | Date | Goal | Checkpoint (22:00, push to `dev`) |
|---|---|---|---|
| D0 | Tue 08/12 | Skeleton pushed, everyone reads this plan | `math_cmp.cuh` committed (LCK); everyone builds on Colab |
| D1 | Wed 09/12 | V1 kernels part 1 | V1 stages 1, 3, 4, 6 are real kernels; benchmark script updated |
| D2 | Thu 10/12 | V1 complete | **Tag `v1`**: no STUB left in `src/v1/`, `verify.py --version 1` ALL PASS |
| D3 | Fri 11/12 | Optimized versions | **Tag `v2`**; V3 blur done; V4 pinned done |
| D4 | Sat 12/12 | Finish + freeze | **Tag `v3`, `v4`**. **18:00 CODE FREEZE.** Full benchmark + profiles (NDB) |
| D5 | Sun 13/12 | Writing day | Every `TODO` in the notebook replaced; slides draft |
| D6 | Mon 14/12 | Run all, PDF, video | 12:00 Run all + PDF; 20:00 video uploaded; 23:59 zip built |
| — | Tue 15/12 | Buffer | Defence practice (all, 1 h); Moodle upload |
| — | Wed 16/12 | Deadline | Nothing planned |

---

## 3. Decisions taken for the emergency

**Decision 1. Owners stay the same** as in Stage 1 and Stage 2. Everyone can explain everything at the defence (rule 6 of the Stage 2 plan).

| Member | V1 stages | Optimized version | Shared work |
|---|---|---|---|
| **NDB** | 1. preprocess, 2. detect | **V3**: shared-memory tiles + halo for blur, Sobel, Harris; blur weights in `__constant__` | harness + pipelines (done), Colab builds, final benchmark run, README, notebook 1-3, 9-10, submission |
| **LCK** | 3. describe, 4. match | **V2**: shared-memory tiled matching | benchmark script, notebook 7 (tables + charts), slides |
| **DHDH** | 5. homography, 6. warp + blend | **V4**: data stays on the GPU + pinned memory | verify tool (done, owner from now on), profiling runs, notebook 4 and 8, video editing |

**Decision 2. The version chain is fixed now.** Each version adds one idea to the one before:

```
V1  basic CUDA, round trip (copy in / copy out around every stage)
V2  = V1 + tiled matching (stage 4)                      LCK
V3  = V2 + tiled stencils (stages 1-2) + constant memory  NDB
V4  = V3 kernels, data resident on the GPU + pinned memory DHDH
```

LCK's `v2_describe.cu` (mapped host memory + sorted pattern reads) is **not** in the chain. It is a second idea in a stage that is not a bottleneck (describe is ~2000 threads). It stays in the repo, unused. LCK may report it as "an idea we tried" in section 9 **only** if there is time to measure it; otherwise delete it before the freeze.
*If NDB or LCK disagree, say so before Wed 09/12 12:00. After that, the chain is final.*

**Decision 3. One interface for all versions** (done tonight, `src/gpu/gpu_stages.cuh`). Every stage of every GPU version is a `_dev` function with device pointers in and out. A version is a table of 6 function pointers. Two shared pipelines run a table:
- `run_gpu_roundtrip` (`src/gpu/gpu_pipeline.cu`): V1, V2, V3.
- `run_gpu_resident` (`src/v4/v4_pipeline.cu`): V4. This is a working baseline. DHDH adds pinned memory.

Nobody edits a pipeline to add a stage, and nobody waits for someone else's integration.

**Decision 4. How we time** (spec 4.2):
- Each stage is timed with CUDA events (`GpuClock`).
- Every host<->device copy goes through `h2d()` / `d2h()`, which time it with events.
- `./stitch` prints the per-stage averages, `copies H2D`, `copies D2H`, `GPU compute` (= sum of stages - copies) and the end-to-end time. It also prints a machine-readable `XFER,version,w,h,h2d,d2h,compute` line after the old `CSV,` line.
- Cross-check: `tools/profile.sh nsys` prints the real kernel total. The notebook shows it for V1 and V4.

**Decision 5. "Consistent with V0" is checked by `tools/verify.py`**, the same rules for everyone:
- keypoint and described counts equal to V0;
- matches and inliers within 1%;
- the corners of B mapped by H within 1 px of V0's;
- panorama the same size, mean |pixel difference| < 1.

No tag without ALL PASS. If float rounding makes a count differ by 1, write it down (do not loosen the tool).

**Decision 6. Fallback owners.** If a checkpoint is missed by more than 12 h, the fallback owner takes the task over. This is not a blame thing; it is the only way to finish by 14/12.

| Task | Owner | Fallback |
|---|---|---|
| V1 stages 1-2, V3 | NDB | LCK |
| V1 stages 3-4, V2 | LCK | NDB |
| V1 stage 5 (RANSAC) | DHDH | LCK |
| V1 stage 6 (warp) | DHDH | NDB |
| V4 | DHDH | NDB |
| Benchmark script, section 7 | LCK | NDB |

**Decision 7. If a version cannot be finished by the freeze (Sat 18:00):**
- V3 fails → V4 is built on V2 (`run_v4` uses `V2_STAGES`) and renamed V3. We still have 2 optimized versions.
- V2 fails → V3 uses `v1_match_dev`, and the versions are renumbered.
- V4 fails → we stop at V3.

A version whose verify fails is never in the comparison table.

**Decision 8. Git.** Everyone works on `dev` with small commits: `git pull --rebase` before every push. **Edit only your own files** (section 4). Shared files (`common.cuh`, `cuda_utils.cuh`, `gpu_stages.cuh`, `gpu_pipeline.cu`, `main.cu`, `versions.h`, the Makefile) are changed only by NDB. Ask in the group chat if you need a change there. Tags: `v1` ... `v4` when a version passes verify, and `final` at the freeze.

---

## 4. The code after tonight

```
src/
  core/common.cuh          shared types, parameters, StageTimes (+ h2d_ms, d2h_ms)          NDB
  core/versions.h          the version table: 0..4                                          NDB
  main.cu                  CLI, timing, report (+ copies, GPU compute, XFER line)           NDB
  helper/cuda_utils.cuh    CHECK, CHECK_LAUNCH, dalloc/dfree, GpuClock, h2d/d2h, div_up      NDB
  gpu/gpu_stages.cuh       THE INTERFACE: _dev function types, GpuStages, WarpCanvas         NDB
  gpu/gpu_pipeline.cu      round-trip pipeline, make_warp_canvas, print_counts              NDB
  v0/...                   V0 (unchanged)
  v1/v1.cuh                declarations of all v1_*_dev                                     NDB
  v1/v1_preprocess.cu      stage 1  STUB -> kernels                                         NDB
  v1/v1_detect.cu          stage 2  STUB -> kernels                                         NDB
  v1/v1_describe.cu        stage 3  (LCK's kernel; add v1_describe_dev here)                LCK
  v1/v1_match.cu           stage 4  (LCK's kernel; add v1_match_dev here)                   LCK
  v1/v1_lck_adapters.cu    TEMPORARY wrappers for stages 3-4; LCK deletes it on D1          LCK
  v1/v1_homography.cu      stage 5  STUB -> kernels                                         DHDH
  v1/v1_warp.cu            stage 6  STUB -> kernel                                          DHDH
  v1/v1_pipline.cu         V1_STAGES + run_v1                                               NDB
  v2/v2_match.cu           STUB -> tiled kernel                                             LCK
  v2/v2_pipline.cu         V2_STAGES + run_v2                                               LCK
  v2/v2_describe.cu        experiment, not in the chain (decision 2)                                LCK
  v3/v3_preprocess.cu      STUB -> tiled blur + __constant__ weights                        NDB
  v3/v3_detect.cu          STUB -> tiled Sobel / Harris                                     NDB
  v3/v3_pipeline.cu        V3_STAGES + run_v3                                               NDB
  v4/v4_pipeline.cu        run_gpu_resident (baseline works) -> + pinned memory; run_v4      DHDH
tools/
  verify.py                Vn vs V0 (counts, H, image), exit 1 on failure                   DHDH
  profile.sh               nsys / ncu text summaries into results/profile/                  DHDH
  run_benchmark.py         all versions x sizes x pairs -> one CSV                          LCK
Group08_Final.ipynb        the report skeleton, every TODO has an owner and a date          all
```

**How a STUB works.** Each `_dev` function starts with a block between `// ---- STUB` and `// ---- end STUB ----`. It copies its inputs to the host, runs V0 and copies the result back. So `./stitch ... --version 1` already works and verify already passes. Your job: replace that block with kernels and delete it.
- **Done** means: `grep -rn "STUB" src/v1/` (or `v2/`, `v3/`) shows nothing for your stage, and verify passes.
- While the stubs are there, the timing of that stage is meaningless (it is the CPU plus copies). That is expected until D2.

**Rules for writing a stage** (read `src/gpu/gpu_stages.cuh` first, it is short):
1. Inputs and outputs are **device pointers**. Output sizes are in the comment of each function type. Allocate your scratch buffers inside with `dalloc<T>(n)` and free them with `dfree`.
2. Never call `cudaMemcpy` host<->device directly. Use `h2d()` / `d2h()`, so the time is counted. Device->device `cudaMemcpy` is fine.
3. After every launch: `CHECK_LAUNCH();`. If the next step reads results on the host, also `CHECK(cudaDeviceSynchronize())`.
4. Keep V0's order of results: keypoints sorted (score, y, x); kept keypoints and matches in input order (stable compaction, e.g. `thrust::copy_if`); RANSAC tie = earliest iteration.
5. Keep V0's float expressions in the same order (same formula, same loop order), so results match.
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

**D1 Wed 09/12**: V1 stage 1 (`src/v1/v1_preprocess.cu`)
1. Morning: build on Colab, run verify for V1-V4 on small (all should PASS through the stubs). Post "build OK" in the group.
2. Make `gaussian_weights` in `v0_preprocess.cu` non-static, declare it in `v0.cuh`.
3. Kernels: gray (1 thread/pixel), blur row pass, blur column pass. 2D blocks 32x8. Follow the TODO list in the file header.
4. `verify.py --version 1 --sizes small` must still PASS.
5. Update the README build line and the version list (10 min).

**D2 Thu 10/12**: V1 stage 2 (`src/v1/v1_detect.cu`)
1. Sobel kernel. Harris: products kernel, box-sum rows kernel, box-sum columns kernel (3 channels), R kernel. 1 thread per pixel each.
2. NMS kernel with an `atomicAdd` counter into a candidate array (capacity `w*h/4`).
3. `thrust::sort` of the candidates with V0's comparator (score desc, y asc, x asc). Device->device copy of the first `min(count, MAX_KEYPOINTS)` into `d_kps`. Return the count (one `d2h` of an int).
4. Evening: when all 6 stages have no STUB, run `verify.py --version 1` (all sizes). ALL PASS → `git tag v1`, push the tag.
5. Run `bash tools/profile.sh nsys 1` and post the 2 tables in the group. They give the bottleneck numbers for V2-V4.

**D3 Fri 11/12**: V3 stage 1 (`src/v3/v3_preprocess.cu`)
1. `__constant__ float c_gauss[5]` + `cudaMemcpyToSymbol` (once).
2. Row pass with a shared tile `[8][32 + 4]`, column pass with `[8 + 4][32]`, clamped halo loads, `__syncthreads()`.
3. Verify V3 on small.

**D4 Sat 12/12**: V3 stage 2 (`src/v3/v3_detect.cu`) + freeze
1. Tiled Sobel (1-pixel halo). Fused Harris: products + window sums + R from one shared tile (2-pixel halo). Keep V0's summation order.
2. Before 17:00: `verify.py --version 3` ALL PASS → `git tag v3`. Profiles: `profile.sh ncu 2 'v1_blur|v1_harris'` and `profile.sh ncu 3 'v3_blur|v3_harris'`.
3. **18:00 freeze**: tag `final` on the commit everyone agrees on.
4. 18:00-21:00: fresh Colab GPU session. Run the notebook from the top through section 7 (benchmark: about 10-20 min, mostly V0 at the large size; time it on D2) and all `profile.sh` cells. Download `results/` to the shared Drive. Write down the GPU name and the CUDA version for the README.

**D5 Sun 13/12**: notebook sections 1 (contribution table, from `git log --author`), 2, 3, 9, 10; README final (setup, CUDA version, build, run examples, versions, hardware, expected output, video link placeholder).

**D6 Mon 14/12**
1. 09:00 fresh Colab, Runtime → Run all. Check there are no errors and no `TODO` left. Save the notebook with outputs. File → Print → PDF.
2. Video part "problem overview + approach" (4-6 min).
3. Evening: put the video link in the notebook and the README, `make submission`, unzip the zip into a new folder, check that it builds.

### 5.2 LCK

**D0 Tue 08/12 (tonight, 5 min)**: commit and push `src/core/math_cmp.cuh`. A fresh clone does not build without it. If nothing uses it, remove the two `#include` lines instead.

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

**D2 Thu 10/12**: start V2 (`src/v2/v2_match.cu`). Follow the TODO list in the file:
- one block = T threads, T = `opt.match_block_size.x`;
- each thread loads one B descriptor of the tile into `extern __shared__ Descriptor tile[]`, then `__syncthreads()`;
- compare with the T descriptors in the tile, then `__syncthreads()` before the next tile;
- threads with `index >= nA` must still load and reach `__syncthreads()`.

If DHDH is stuck on RANSAC by 16:00, help (you are the fallback owner, decision 6).

**D3 Fri 11/12**: finish V2. `verify.py --version 2` ALL PASS → `git tag v2`. Profiles: `profile.sh ncu 1 v1_match` and `profile.sh ncu 2 v2_match`; compare memory throughput and DRAM bytes. Try T = 64 / 128 / 256 on medium and keep the best as the default (write the numbers in the notebook).

**D4 Sat 12/12**: notebook section 7 cells:
- speedup table vs V0 and vs the previous version, every size;
- chart 1: grouped bars of speedup vs V0, one group per size, log y axis;
- chart 2: stacked per-stage time of every version at medium, plus copies as an extra segment;
- chart 3: per-stage breakdown of the best version at the 3 sizes.
Test the cells on a partial CSV from D2-D3. The final numbers come from NDB's run at 18:00.

**D5 Sun 13/12**: sections 5 (stages 3-4 rows + text), 6.1 (V2, the five parts a-e), 7 (text). Slides (12-15): problem, pipeline, methods, V1 mapping, V2/V3/V4 (one slide each: bottleneck → idea → result), final charts, gallery, lessons.

**D6 Mon 14/12**: record "performance results and analysis" (6-9 min) + your V2 part of "key optimizations". Check the charts and the text against the outputs.

### 5.3 DHDH

**D0 Tue 08/12**: read this plan, `src/gpu/gpu_stages.cuh`, `src/v4/v4_pipeline.cu` and `tools/verify.py`. Build on Colab and run `python tools/verify.py --version 1 --sizes small`. It must say ALL PASS (stubs). Reply in the group that it works.

**D1 Wed 09/12**: V1 stage 6 (`src/v1/v1_warp.cu`)
1. The canvas is already computed on the host (`make_warp_canvas`). Pass the `WarpCanvas` struct **by value** to the kernel.
2. Kernel: 2D grid over `canvas.W x canvas.H`, 32x8 threads. The body is the body of the V0 double loop in `v0_warp.cu`:
   - `map_point` with `canvas.Hinv` (double);
   - bilinear sample of B;
   - alpha blend in the overlap (`canvas.ovl_left/right/width`);
   - A only, B only, or black.
   Write `map_point` and `to_u8` as `__device__` functions.
3. Delete the STUB. `verify.py --version 1 --sizes small`: image max diff should be 0 or 1.

**D2 Thu 10/12**: V1 stage 5 (`src/v1/v1_homography.cu`)
1. Create `src/helper/homography_math.cuh`. Move `map_point`, `solve8`, `dlt_rows`, `solve_h4` there from `v0_homography.cu` as `__host__ __device__ inline` (use `fabs`, not `std::fabs`). `v0_homography.cu` includes it. Run `make test`: it must still pass.
2. Split the refit out of `v0_homography` into a public `v0_refit_homography(kpA, kpB, matches, best_H, H_out, inliers)` (declared in `v0.cuh`). `v0_homography` calls it, so V0 does not change.
3. GPU, in this order:
   - `make_ransac_samples` on the host, `h2d` the samples;
   - gather kernel: 1 thread per match → `float4 {xb, yb, xa, ya}`;
   - RANSAC kernel: 1 thread per iteration → `count[it]`, `H[it]`;
   - `d2h` both arrays and pick the best on the host (largest count, ties → smallest `it`);
   - `d2h` the kept keypoints + matches and call `v0_refit_homography`.
4. Delete the STUB. `verify.py --version 1` → inliers equal, H corners < 0.5 px. Push before 20:00 so NDB can tag `v1`.

**D3 Fri 11/12**: V4 (`src/v4/v4_pipeline.cu`)
1. The baseline residency already works. Run `verify.py --version 4 --sizes small` and compare the `copies H2D / D2H` lines of `--version 3` and `--version 4` on medium.
2. Pinned memory: 3 static pinned buffers (`cudaMallocHost`, grow if needed) for A, B and the panorama. Upload from them and download into them. The warm-up run pays for `cudaMallocHost`; the timed runs do not.
3. `verify.py --version 4` ALL PASS.

**D4 Sat 12/12**:
1. After NDB tags `v3`: re-run verify V4 → `git tag v4`. Profiles: `profile.sh nsys 3` and `profile.sh nsys 4` (memcpy count, size and time; kernel totals).
2. Streams only if everything above was done before 12:00, and only after talking to NDB (it changes the interface).
3. Write the video script (who says what, which commands the demo runs, a timing for each part).

**D5 Sun 13/12**: notebook sections 4 (V0, short, from the midterm), 5 (stages 5-6 rows + text), 6.3 (V4, the five parts a-e), 8 (gallery captions + why the `challenging` pair fails: low texture, moving clouds, inlier ratio from the output).

**D6 Mon 14/12**: record the live demo (6-9 min): build, run V0 and V4 on one pair, show the timing table, run verify, show the panorama. Then your V4 part of "key optimizations". Edit the whole video (20-30 min total), upload it to YouTube as **Unlisted** by 20:00, send the link to NDB.

---

## 6. Rules (short)

- Each version builds on the previous one. No removed optimization without a written reason.
- No tag without `verify.py` ALL PASS on all sizes.
- **Never edit numbers or images by hand.** Every number in the notebook text must be visible in an output cell. Fabricated results give a zero.
- All timings in the comparison: one GPU, one Colab session (NDB's run, D4 evening). Print the GPU name.
- Cite every external source in the file header and in section 10. One AI-use line per member.
- After the freeze (Sat 18:00): only bug fixes that make verify pass. No new ideas.
- Everyone must be able to explain every stage and every version at the defence. Read the others' kernels on D5.

## 7. Video plan (20-30 min)

| Part (spec) | Length | Who |
|---|---|---|
| Problem overview and approach | 4-6 min | NDB |
| Live demo of the code running | 6-9 min | DHDH |
| Performance results and analysis | 6-9 min | LCK |
| Key optimizations and lessons learned | 4-6 min | all: V2 LCK, V3 NDB, V4 DHDH (~1.5-2 min each) |

Record with screen + voice (OBS or Google Meet recording). Each person records their own part on D6 afternoon and uploads the raw file to Drive by 17:00. DHDH joins the parts.

## 8. Submission checklist (D6)

- [ ] `Group08_Final.ipynb` runs with Run all on a fresh Colab GPU, outputs saved, no `TODO` left
- [ ] PDF export of the notebook
- [ ] `README.md`: setup, CUDA version, build command, run examples, hardware (GPU, memory), expected output, video link
- [ ] Source code: `make submission` → `Group08_Final.zip` (notebook, `src/`, `tools/`, README, Makefile); unzip in a new folder and build once
- [ ] Slides (PDF or PPTX)
- [ ] Video on YouTube, **Unlisted**, link in the notebook and the README; not uploaded to Moodle
- [ ] Contribution table and AI declaration filled

## 9. Risks

| Risk | Sign | What we do |
|---|---|---|
| The skeleton does not build with nvcc | D1 morning, NDB's first build | NDB fixes it before 10:00; others start reading the V0 code of their stage |
| Colab GPU quota runs out | "cannot connect to GPU" | Use another member's account; the final benchmark needs one session of ~1 h only |
| GPU result differs from V0 by float rounding | verify FAIL by 1-2 counts | Check that you use the same formula order. Last resort: build with `-fmad=false`, and say so in the notebook |
| RANSAC kernel late | no push by Thu 20:00 | LCK takes it over (decision 6); NDB tags `v1` with whatever passes |
| A member disappears | missed checkpoint + no message for 12 h | Fallback owner (decision 6) takes the task; the contribution table shows it |
| Benchmark run too long | > 60 min | `--runs 5` stays; drop nothing. Start it right at 18:00 |

## 10. Progress (update every evening at 22:00)

| Day | NDB | LCK | DHDH |
|---|---|---|---|
| D0 Tue 08/12 | Skeleton, verify.py, profile.sh, notebook skeleton, `make test` fixed: done locally, **not built with nvcc yet** | `math_cmp.cuh`: open | read the plan: open |
| D1 Wed 09/12 | | | |
| D2 Thu 10/12 | | | |
| D3 Fri 11/12 | | | |
| D4 Sat 12/12 | | | |
| D5 Sun 13/12 | | | |
| D6 Mon 14/12 | | | |

**Open issues**
1. `src/core/math_cmp.cuh` is not in Git: a fresh clone does not build (LCK, D0).
2. `GroupXX_Midterm.ipynb`, `tools/homography_error.py` and `tools/make_synthetic_pair.py` are deleted in the working tree but not committed. The README still mentions the two tools (NDB: commit the deletion and update the README on D1).
3. The default block size was 1 thread per block (`--describe-bs/--match-bs`); NDB changed it to 256 in `main.cu`. LCK: choose the real default from the D3 measurements.
4. `--debug DIR` writes debug images for V0 only. GPU versions ignore it (fine for the report).
