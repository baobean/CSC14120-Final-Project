/*
 * versions.h - one entry point per version, selected by --version in main.cu.
 * Authors: Đỗ Bảo
 * External sources: none
 */
#pragma once

#include "core/common.cuh"

// Every version has the same signature: stitch B onto A's frame, write the
// panorama into `out`, and fill the per-stage times of this one run.
typedef void (*PipelineFn)(const ImageRGB& A, const ImageRGB& B, ImageRGB& out,
                           StageTimes& t, const PipelineOptions& opt);

// V0: sequential, single thread (v0/v0_pipeline.cu)
void run_v0(const ImageRGB& A, const ImageRGB& B, ImageRGB& out,
            StageTimes& t, const PipelineOptions& opt);

// V1..V4 (Stage 2). Each one builds on the previous one (EMERGENCY_PLAN.md section 3).
// V1: basic CUDA, round-trip pipeline (v1/v1_pipline.cu)
void run_v1(const ImageRGB& A, const ImageRGB& B, ImageRGB& out,
            StageTimes& t, const PipelineOptions& opt);
// V2: V1 + shared-memory tiled matching (v2/v2_pipline.cu)
void run_v2(const ImageRGB& A, const ImageRGB& B, ImageRGB& out,
            StageTimes& t, const PipelineOptions& opt);
// V3: V2 + shared-memory tiles for blur / Sobel / Harris (v3/v3_pipeline.cu)
void run_v3(const ImageRGB& A, const ImageRGB& B, ImageRGB& out,
            StageTimes& t, const PipelineOptions& opt);
// V4: V3 + data stays on the GPU, pinned memory (v4/v4_pipeline.cu)
void run_v4(const ImageRGB& A, const ImageRGB& B, ImageRGB& out,
            StageTimes& t, const PipelineOptions& opt);

struct VersionEntry {
    int id;
    const char* name;
    PipelineFn fn;
};

static const VersionEntry VERSIONS[] = {
    {0, "V0 sequential", run_v0},
    {1, "V1 basic CUDA", run_v1},
    {2, "V2 tiled matching", run_v2},
    {3, "V3 tiled stencils", run_v3},
    {4, "V4 resident data + pinned", run_v4},
};
static const int NUM_VERSIONS = sizeof(VERSIONS) / sizeof(VERSIONS[0]);

// Returns nullptr if the version does not exist.
inline const VersionEntry* get_version(int id) {
    for (int i = 0; i < NUM_VERSIONS; i++)
        if (VERSIONS[i].id == id) return &VERSIONS[i];
    return nullptr;
}
