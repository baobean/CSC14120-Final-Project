/*
 * v1.cuh - V1 basic CUDA: one _dev function per stage (interface: gpu/gpu_stages.cuh).
 * Authors: Đỗ Bảo (interface), stage owners below
 * External sources: none
 *
 * V1 rule (spec 3): every stage on the GPU, straightforward kernels (one thread per pixel,
 * keypoint, match or RANSAC iteration), global memory is fine.
 * Each _dev function starts as a STUB that copies its inputs to the host, runs V0 and copies
 * the result back, so --version 1 works from day 1. The owner replaces the stub body with
 * kernels and deletes the "STUB" line. See EMERGENCY_PLAN.md section 5.
 */
#pragma once

#include <vector>
#include "core/common.cuh"
#include "gpu/gpu_stages.cuh"

// ---- Stage 1: preprocessing (NDB, v1_preprocess.cu) ----
void v1_preprocess_dev(const uint8_t* d_rgb, int w, int h, float* d_gray, float* d_blur,
                       const PipelineOptions& opt);

// ---- Stage 2: keypoint detection (NDB, v1_detect.cu) ----
int v1_detect_dev(const float* d_blur, int w, int h, Keypoint* d_kps, const PipelineOptions& opt);

// ---- Stage 3: description (LCK, v1_describe.cu) ----
int v1_describe_dev(const float* d_blur, int w, int h, const Keypoint* d_kps, int n,
                    Keypoint* d_kept, Descriptor* d_desc, const PipelineOptions& opt);

// ---- Stage 4: matching (LCK, v1_match.cu) ----
int v1_match_dev(const Descriptor* d_descA, int nA, const Descriptor* d_descB, int nB,
                 Match* d_matches, const PipelineOptions& opt);

// ---- Stage 5: homography (DHDH, v1_homography.cu) ----
bool v1_homography_dev(const Keypoint* d_kpA, int nA, const Keypoint* d_kpB, int nB,
                       const Match* d_matches, int nMatches, Homography& H_BtoA, int& inliers,
                       const PipelineOptions& opt);

// ---- Stage 6: warping + blending (DHDH, v1_warp.cu) ----
void v1_warp_blend_dev(const uint8_t* d_A, const uint8_t* d_B, int w, int h,
                       const WarpCanvas& canvas, uint8_t* d_out, const PipelineOptions& opt);

// The V1 table (v1_pipline.cu). V2 and V3 copy it and change their own stages.
extern const GpuStages V1_STAGES;

// ---- LCK's first V1 code (host vectors in and out, v1_describe.cu / v1_match.cu) ----
// Used only by v1_lck_adapters.cu until LCK moves the kernels into the _dev functions above.
void v1_describe(const ImageF& blurred, const std::vector<Keypoint>& kps,
                 std::vector<Keypoint>& kept, std::vector<Descriptor>& desc, dim3 blockSize);
void v1_match(const std::vector<Descriptor>& descA, const std::vector<Descriptor>& descB,
              std::vector<Match>& matches, dim3 blockSize);
