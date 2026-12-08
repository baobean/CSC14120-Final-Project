/*
 * v3.cuh - V3 = V2 + shared-memory tiles with halo for the stencil stages (one idea:
 *          stages 1-2), blur weights in constant memory.
 * Authors: Đỗ Bảo
 * External sources: none
 */
#pragma once

#include "v2/v2.cuh"

// ---- Stage 1 (NDB, v3_preprocess.cu). Same contract as v1_preprocess_dev. ----
void v3_preprocess_dev(const uint8_t* d_rgb, int w, int h, float* d_gray, float* d_blur,
                       const PipelineOptions& opt);
// ---- Stage 2 (NDB, v3_detect.cu). Same contract as v1_detect_dev. ----
int v3_detect_dev(const float* d_blur, int w, int h, Keypoint* d_kps, const PipelineOptions& opt);

extern const GpuStages V3_STAGES;
