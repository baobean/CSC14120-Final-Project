/*
 * v3_pipeline.cu - V3: the V2 table with the shared-memory tiled stages, run by the
 *                  resident pipeline like V2.
 * Authors: Đỗ Bảo, Chí Khải
 * External sources: none
 */
#include "v3/v3.cuh"
#include "core/versions.h"

const GpuStages V3_STAGES = {
    "V3",
    v3_preprocess_dev,   // <- the V3 idea (NDB)
    v3_detect_dev,       // <- the V3 idea (NDB)
    v1_describe_dev,
    v3_match_dev,        // <- the V3 idea (LCK)
    v1_homography_dev,
    v1_warp_blend_dev,
};

void run_v3(const ImageRGB& A, const ImageRGB& B, ImageRGB& out, StageTimes& t,
            const PipelineOptions& opt) {
    run_gpu_resident(V3_STAGES, A, B, out, t, opt);  // from V2
}
