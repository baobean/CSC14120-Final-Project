/*
 * v3_pipeline.cu - V3: the V2 table with the tiled stencil stages. Round-trip pipeline.
 * Authors: Đỗ Bảo
 * External sources: none
 */
#include "v3/v3.cuh"
#include "core/versions.h"

const GpuStages V3_STAGES = {
    "V3",
    v3_preprocess_dev,   // <- the V3 idea
    v3_detect_dev,       // <- the V3 idea
    v1_describe_dev,
    v2_match_dev,        // from V2
    v1_homography_dev,
    v1_warp_blend_dev,
};

void run_v3(const ImageRGB& A, const ImageRGB& B, ImageRGB& out, StageTimes& t,
            const PipelineOptions& opt) {
    run_gpu_roundtrip(V3_STAGES, A, B, out, t, opt);
}
