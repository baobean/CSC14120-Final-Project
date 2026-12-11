/*
 * v3.cuh - V3 = V2 + shared-memory tiles where neighbouring threads read the same data
 *          (one idea, two places): the stencil stages 1-2 (tiles with halo, blur weights in
 *          constant memory) and the matching stage 4 (tiles of B descriptors).
 *          Still the resident pipeline of V2.
 * Authors: Đỗ Bảo (stages 1-2), Chí Khải (stage 4)
 * External sources: none
 */
#pragma once

#include "v2/v2.cuh"

// ---- Stage 1 (NDB, v3_preprocess.cu). Same contract as v1_preprocess_dev. ----
void v3_preprocess_dev(const uint8_t* d_rgb, int w, int h, float* d_gray, float* d_blur,
                       const PipelineOptions& opt);
// ---- Stage 2 (NDB, v3_detect.cu). Same contract as v1_detect_dev. ----
int v3_detect_dev(const float* d_blur, int w, int h, Keypoint* d_kps, const PipelineOptions& opt);
// ---- Stage 4 (LCK, v3_match.cu). Same contract as v1_match_dev. ----
int v3_match_dev(const Descriptor* d_descA, int nA, const Descriptor* d_descB, int nB,
                 Match* d_matches, const PipelineOptions& opt);

extern const GpuStages V3_STAGES;
