/*
 * v2.cuh - V2 = V1 stages, but the data stays on the GPU between stages (one idea: remove
 *          the round-trip copies), with pinned host memory for the copies left.
 *          The pipeline is run_gpu_resident (gpu/gpu_resident.cu).
 * Authors: DHDH (V2 idea), Chí Khải (v2_describe experiment)
 * External sources: none
 */
#pragma once

#include "v1/v1.cuh"

extern const GpuStages V2_STAGES;

// LCK's describe experiment (v2_describe.cu, mapped host memory + sorted pattern reads).
// NOT part of any version chain (EMERGENCY_PLAN.md section 3, decision 2).
void v2_describe(const ImageF& blurred, const std::vector<Keypoint>& kps,
                 std::vector<Keypoint>& kept, std::vector<Descriptor>& desc, dim3 blockSize);
