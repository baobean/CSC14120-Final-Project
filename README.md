# CSC14120 Final Project: Panorama Image Stitching on the GPU

Group 08. Team: NDB (lead), LCK, DHDH.

Two photos taken by rotating the camera in one place (left `A`, right `B`) are stitched into one panorama:
grayscale + blur → Harris corners → BRIEF descriptors → Hamming matching → RANSAC homography → warp + blend.

| Version | What | Owner |
|---|---|---|
| V0 | sequential C++, one CPU thread (reference for correctness and speedup) | all |
| V1 | basic CUDA: every stage on the GPU, simple kernels, inputs/outputs copied around each stage | all (own stages) |
| V2 | V1 kernels, data stays on the GPU between stages + pinned host memory | LCK |
| V3 | V2 + shared-memory tiles: with halo for blur / Sobel / Harris (blur weights in constant memory), and tiles of descriptors for matching | NDB (stencils), LCK (matching) |
| V4 | V3 + a device memory pool: `cudaMallocAsync` / `cudaFreeAsync` with a pool that keeps freed memory, so a run does not pay `cudaMalloc` / `cudaFree` (same kernels as V3) | DHDH |

Report: `Group08_Final.ipynb` (and its PDF export). Work plan: `EMERGENCY_PLAN.md`.

**Video (YouTube, unlisted):** TODO(NDB, 14/12): link

## Setup

Google Colab with a GPU runtime (Runtime → Change runtime type → GPU). `nvcc` and the Nsight tools are already installed there.

- CUDA version: **CUDA 13.0** (toolkit 13.0.3, NVIDIA driver 580.82.07): Colab's image in the session of the final benchmark (13/12/2026). `nvcc --version` shows the version of your session.
- C++17, no external libraries (images via stb, included in `src/core/`).
- Python 3 packages for `tools/` and the notebook: `numpy`, `Pillow`, `pandas`, `matplotlib` (all preinstalled on Colab).

The notebook does the setup in its first cells: copy the code, build it, print the GPU, get the dataset, run the benchmark.

## Build

```
nvcc -O2 -std=c++17 -Isrc -lineinfo -o stitch $(find src -name '*.cu' -o -name '*.cpp')
```

No OpenMP and no `-march=native`, so V0 stays a fair single-thread baseline. `-lineinfo` lets Nsight Compute show source lines.
The Makefile runs the same command and a few helpers:

```
make                          # build ./stitch (same nvcc command as above)
make clean
make test                     # unit tests of V0 stages 4-6 (g++, no GPU needed)
make submission               # Group08_Final.zip = notebook + src/ + tools/ + tests/ + README.md + Makefile
```

## Run

```
./stitch <left_image> <right_image> <output_image> --version <0|1|2|3|4> [--runs N]
         [--describe-bs X[,Y[,Z]]] [--match-bs X[,Y[,Z]]] [--debug DIR]
```

- `--version`: the pipeline (table above). `./stitch` with no arguments lists them.
- `--runs N`: timed runs after 1 untimed warm-up run (default 5). The report gives the average and the minimum.
- `--describe-bs`, `--match-bs`: threads per block of the describe / match kernels (default 256).
- `--debug DIR`: intermediate images from the warm-up run (V0 only).

Examples:

```
./stitch dataset/medium/site1_A.png dataset/medium/site1_B.png out/site1_v0.png --version 0
./stitch dataset/medium/site1_A.png dataset/medium/site1_B.png out/site1_v3.png --version 3 --runs 5
```

Tools (Python 3, run from the repository root after building `./stitch`):

```
# check that a version gives the same result as V0 (counts, H, panorama); exit code 1 on failure
python tools/verify.py --version 1                      # all pairs, all sizes
python tools/verify.py --version 2 --sizes small        # quick check

# timing of every version, pair and size in one CSV (LCK)
python tools/run_benchmark.py --stitch ./stitch --dataset dataset --out results/timing_all.csv --versions 0 1 2 3 4

# profiling summaries as text (Nsight Systems / Nsight Compute) into results/profile/
bash tools/profile.sh nsys 1                            # V1: copies vs kernels
bash tools/profile.sh ncu 3 v3_match                    # one kernel: throughput, memory, occupancy

# dataset: crop the raw photos to 16:9 and resize to the 3 sizes (LCK, C++)
# input: raw/<pair>/A.png and raw/<pair>/B.png   output: dataset/<size>/<pair>_A.png, _B.png
g++ -O2 -std=c++17 -o resize script/resize/*.cpp
./resize bicubic              # run in the folder that holds raw/; type: near | bilinear | bicubic
```

## Expected output

`./stitch` prints the GPU, the image size, then (warm-up run) the counts and the estimated homography, then the timing table and two machine-readable lines:

```
GPU: <name> (compute X.Y, N GB)
Version: V3 shared-memory tiles | Image: 1920x1080 | Runs: 5 (+1 warm-up)
V3 counts: keypoints A=2000 B=2000 | described A=... B=... | matches=... | inliers=...
H,h0,h1,h2,h3,h4,h5,h6,h7,1
Stage                avg (ms)     min (ms)    share
1.preprocess              ...
...
6.warp+blend              ...
sum of stages             ...
end-to-end                ...
  copies H2D              ...
  copies D2H              ...
  GPU compute             ...   (sum of stages - copies)
CSV,version,w,h,runs,pre,det,desc,match,homo,warp,e2e_avg,e2e_min
XFER,version,w,h,h2d,d2h,compute
Output written to <output_image> (WxH)
```

- GPU versions time each stage with CUDA events; every host↔device copy is timed too (`copies H2D/D2H`). V0 uses `std::chrono`. Image loading and saving are not timed.
- The panorama goes to `<output_image>` (PNG, or JPEG if the name ends in `.jpg`).
- The `counts` and `H,` lines are read by `tools/verify.py`; the `CSV,` and `XFER,` lines by `tools/run_benchmark.py`.

## Hardware

`GPU: Tesla T4 (compute 7.5, 14.6 GB)`: the `GPU:` line of the final benchmark session (Colab, 13/12/2026). Tested on Colab's Tesla T4 only. V0 runs on the Colab CPU, single thread.

## Dataset

Shared Drive file `dataset.zip` (the notebook downloads it with `gdown`, Drive ID in the setup cell).
Layout: `dataset/<small|medium|large>/<pair>_A.png` and `<pair>_B.png`, sizes 1280x720, 1920x1080, 3840x2160,
`<pair>` = `site1`, `site2`, `site3`, `challenging`. `dataset/` is not in Git.

## Repository layout

| Path | What | Owner |
|---|---|---|
| `src/main.cu` | command line, image loading, timing harness (1 warm-up + N runs), report | NDB |
| `src/core/` | shared types and parameters (`common.cuh`), version table (`versions.h`), stb | NDB |
| `src/helper/` | CUDA helpers and timers (`cuda_utils.cuh`), image I/O, BRIEF pattern (LCK), RANSAC samples, debug drawing | NDB, LCK, DHDH |
| `src/gpu/` | the stage interface of all GPU versions (`gpu_stages.cuh`), round-trip pipeline (V1), warp canvas (NDB); resident pipeline of V2-V4 (`gpu_resident.cu`, LCK) | NDB, LCK |
| `src/v0/` | V0: one file per stage + `v0_pipeline.cu` | NDB (1-2), LCK (3-4), DHDH (5-6) |
| `src/v1/` | V1 kernels: `v1_preprocess`, `v1_detect` (NDB), `v1_describe`, `v1_match` (LCK), `v1_homography`, `v1_warp` (DHDH) | all |
| `src/v2/` | V2 table (V1 kernels on the resident pipeline); `v2_describe.cu` is an experiment, not in the chain | LCK |
| `src/v3/` | V3 tiled blur / Sobel / Harris (NDB), tiled matching `v3_match.cu` (LCK) | NDB, LCK |
| `src/v4/` | V4: memory pool on V3's stages (`v4_pipeline.cu`; the switch is in `dalloc` / `dfree`, `helper/cuda_utils.cuh`) | DHDH |
| `tools/` | `verify.py`, `profile.sh` (DHDH), `run_benchmark.py` (LCK) | LCK, DHDH |
| `tests/` | unit tests of V0 stages 4-6 (`make test`) | NDB |
| `script/resize/` | dataset tool: crop to 16:9, resize to the 3 sizes | LCK |
| `docs/method_notes.md` | method notes per stage | all |
