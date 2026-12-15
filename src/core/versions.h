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

// V1..V3 (Stage 2). Each one builds on the previous one (EMERGENCY_PLAN.md section 3,
// decision 2). A V4 is optional: only if the V3 profile shows a clear next bottleneck.
// V1: basic CUDA, round-trip pipeline (v1/v1_pipline.cu)
void run_v1(const ImageRGB& A, const ImageRGB& B, ImageRGB& out,
            StageTimes& t, const PipelineOptions& opt);
// V2: V1 + data stays on the GPU, pinned memory (v2/v2_pipline.cu, gpu/gpu_resident.cu)
void run_v2(const ImageRGB& A, const ImageRGB& B, ImageRGB& out,
            StageTimes& t, const PipelineOptions& opt);
// V3: V2 + shared-memory tiles for blur / Sobel / Harris and matching (v3/v3_pipeline.cu)
void run_v3(const ImageRGB& A, const ImageRGB& B, ImageRGB& out,
            StageTimes& t, const PipelineOptions& opt);
// V4: V3 + device memory pool, no cudaMalloc / cudaFree per run (v4/v4_pipeline.cu)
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
    {2, "V2 resident data + pinned", run_v2},
    {3, "V3 shared-memory tiles", run_v3},
    {4, "V4 memory pool", run_v4},
};
static const int NUM_VERSIONS = sizeof(VERSIONS) / sizeof(VERSIONS[0]);

// Returns nullptr if the version does not exist.
inline const VersionEntry* get_version(int id) {
    for (int i = 0; i < NUM_VERSIONS; i++)
        if (VERSIONS[i].id == id) return &VERSIONS[i];
    return nullptr;
}
