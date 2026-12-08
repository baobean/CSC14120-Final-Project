/*
 * v1_pipline.cu - V1 basic CUDA: the stage table and run_v1.
 * Authors: Đỗ Bảo (table), Chí Khải (first V1 pipeline, stages 3-4)
 * External sources: none
 *
 * V1 runs every stage with the round-trip pipeline (gpu/gpu_pipeline.cu): inputs copied to
 * the device before each stage, outputs copied back after it.
 */
#include "v1/v1.cuh"
#include "core/versions.h"

const GpuStages V1_STAGES = {
    "V1",
    v1_preprocess_dev,   // NDB
    v1_detect_dev,       // NDB
    v1_describe_dev,     // LCK
    v1_match_dev,        // LCK
    v1_homography_dev,   // DHDH
    v1_warp_blend_dev,   // DHDH
};

void run_v1(const ImageRGB& A, const ImageRGB& B, ImageRGB& out, StageTimes& t,
            const PipelineOptions& opt) {
    run_gpu_roundtrip(V1_STAGES, A, B, out, t, opt);
}
