/*
 * v2.cuh - V2 = V1 + shared-memory tiled matching (one idea: stage 4).
 * Authors: Chí Khải
 * External sources: none
 */
#pragma once

#include "v1/v1.cuh"

// ---- Stage 4: tiled matching (LCK, v2_match.cu). Same contract as v1_match_dev. ----
int v2_match_dev(const Descriptor* d_descA, int nA, const Descriptor* d_descB, int nB,
                 Match* d_matches, const PipelineOptions& opt);

extern const GpuStages V2_STAGES;

// LCK's describe experiment (v2_describe.cu, mapped host memory + sorted pattern reads).
// NOT part of the V2 chain (EMERGENCY_PLAN.md section 3, decision 2).
void v2_describe(const ImageF& blurred, const std::vector<Keypoint>& kps,
                 std::vector<Keypoint>& kept, std::vector<Descriptor>& desc, dim3 blockSize);
