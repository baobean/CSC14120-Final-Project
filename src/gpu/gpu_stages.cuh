/*
 * gpu_stages.cuh - the one interface every GPU version implements (V1..V4).
 * Authors: Đỗ Bảo
 * External sources: none
 *
 * Every stage of every GPU version is ONE function that takes DEVICE pointers in and
 * writes DEVICE pointers out ("_dev" functions). It does no big host<->device copies.
 * A version is then just a table (GpuStages) that says which function runs each stage:
 *
 *   V1 = all v1_*_dev                     (basic kernels)
 *   V2 = V1 + v2_match_dev                (LCK: shared-memory tiled matching)
 *   V3 = V2 + v3_preprocess/detect_dev    (NDB: shared-memory tiles + constant weights)
 *   V4 = V3 stages, run by the RESIDENT pipeline (DHDH: data stays on the GPU + pinned memory)
 *
 * Two pipelines run a table:
 *   run_gpu_roundtrip (gpu_pipeline.cu): before each stage, copy its inputs host -> device;
 *       after it, copy its outputs device -> host and free everything. This is the
 *       straightforward V1 style, used by V1, V2, V3.
 *   run_gpu_resident (v4/v4_pipeline.cu): copy A and B once, run the 6 stages on device
 *       buffers, copy only the panorama back. Used by V4.
 *
 * So each member only writes kernels inside their own _dev functions; nobody edits a
 * pipeline to add a stage. See EMERGENCY_PLAN.md section 4.
 */
#pragma once

#include "core/common.cuh"

// ---------------------------------------------------------------------------
// Stage 6 helper: the panorama canvas. Computed on the HOST from H, with exactly the
// same math as v0_warp_blend, so every version makes the same canvas.
// ---------------------------------------------------------------------------
struct WarpCanvas {
    bool ok = false;          // false: bad H or canvas too large -> output is image A only
    int W = 0, H = 0;         // canvas size in pixels
    int tx = 0, ty = 0;       // A's pixel (0,0) sits at canvas (tx, ty)
    Homography H_BtoA;        // H itself (only the V0 fallback stubs need it)
    double Hinv[9];           // maps a point of A's frame to B (inverse of H_BtoA)
    double ovl_left = 0, ovl_right = 0, ovl_width = 0;  // overlap in canvas x, for the blend
};
// A and B have the same size (w x h), checked in main.cu.
WarpCanvas make_warp_canvas(const Homography& H_BtoA, int w, int h);

// ---------------------------------------------------------------------------
// The stage functions. All pointers are DEVICE pointers. Output buffers are allocated
// by the caller with the sizes written below. Scratch buffers (Ix, Iy, candidates, ...)
// are allocated and freed inside the function.
// ---------------------------------------------------------------------------

// Stage 1. d_rgb: w*h*3 bytes. Out: d_gray, d_blur: w*h floats each.
typedef void (*PreprocessDevFn)(const uint8_t* d_rgb, int w, int h, float* d_gray,
                                float* d_blur, const PipelineOptions& opt);

// Stage 2. d_blur: w*h. Out: d_kps (capacity MAX_KEYPOINTS), sorted exactly like V0
// (score high -> low, then y, then x). Returns the number of keypoints written.
typedef int (*DetectDevFn)(const float* d_blur, int w, int h, Keypoint* d_kps,
                           const PipelineOptions& opt);

// Stage 3. d_kps: n keypoints. Out: d_kept + d_desc (capacity n): the keypoints far enough
// from the border, in the SAME order as d_kps, and their descriptors. Returns the count.
typedef int (*DescribeDevFn)(const float* d_blur, int w, int h, const Keypoint* d_kps,
                             int n, Keypoint* d_kept, Descriptor* d_desc,
                             const PipelineOptions& opt);

// Stage 4. Out: d_matches (capacity nA), ordered by idxA ascending like V0.
// Returns the number of matches.
typedef int (*MatchDevFn)(const Descriptor* d_descA, int nA, const Descriptor* d_descB,
                          int nB, Match* d_matches, const PipelineOptions& opt);

// Stage 5. d_kpA / d_kpB are the KEPT keypoints (stage 3 output), nA / nB of them.
// Out (host): H_BtoA, inliers. Returns false if no H was found (same rule as V0).
typedef bool (*HomographyDevFn)(const Keypoint* d_kpA, int nA, const Keypoint* d_kpB, int nB,
                                const Match* d_matches, int nMatches, Homography& H_BtoA,
                                int& inliers, const PipelineOptions& opt);

// Stage 6. Only called when canvas.ok. d_A, d_B: w*h*3. Out: d_out: canvas.W*canvas.H*3.
typedef void (*WarpDevFn)(const uint8_t* d_A, const uint8_t* d_B, int w, int h,
                          const WarpCanvas& canvas, uint8_t* d_out, const PipelineOptions& opt);

struct GpuStages {
    const char* tag;          // "V1", "V2", ... printed in the counts line
    PreprocessDevFn preprocess;
    DetectDevFn detect;
    DescribeDevFn describe;
    MatchDevFn match;
    HomographyDevFn homography;
    WarpDevFn warp;
};

// ---------------------------------------------------------------------------
// Pipelines
// ---------------------------------------------------------------------------
void run_gpu_roundtrip(const GpuStages& S, const ImageRGB& A, const ImageRGB& B, ImageRGB& out,
                       StageTimes& t, const PipelineOptions& opt);
void run_gpu_resident(const GpuStages& S, const ImageRGB& A, const ImageRGB& B, ImageRGB& out,
                      StageTimes& t, const PipelineOptions& opt);

// Prints the counts line and the H line in the same format as V0, so tools/verify.py
// can compare any version with V0. Called by the pipelines when opt.verbose (warm-up run).
void print_counts(const char* tag, int kpA, int kpB, int keptA, int keptB, int matches,
                  int inliers, bool found, const Homography& H);
