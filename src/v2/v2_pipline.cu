/*
 * v2_pipline.cu - V2: the V1 table, run by the RESIDENT pipeline (gpu/gpu_resident.cu).
 *                 Same kernels as V1; only the copies change.
 * Authors: DHDH, Chí Khải
 * External sources: none
 *
 * Write the function names, not V1_STAGES.xxx: the order in which global tables in
 * different .cu files are initialized is not defined.
 */
#include "v2/v2.cuh"
#include "core/versions.h"

const GpuStages V2_STAGES = {
    "V2",
    v1_preprocess_dev,
    v1_detect_dev,
    v1_describe_dev,
    v1_match_dev,
    v1_homography_dev,
    v1_warp_blend_dev,
};

void run_v2(const ImageRGB& A, const ImageRGB& B, ImageRGB& out, StageTimes& t,
            const PipelineOptions& opt) {
    run_gpu_resident(V2_STAGES, A, B, out, t, opt);  // <- the V2 idea
}
