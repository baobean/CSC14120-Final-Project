/*
 * v4_pipeline.cu - V4: V3's stages on the resident pipeline, with every device buffer taken
 *                  from a memory pool that keeps freed memory.
 * Authors: Duy Hưng
 * External sources: CUDA C++ Programming Guide, "Stream Ordered Memory Allocator"
 *                   (cudaMallocAsync / cudaFreeAsync, cudaMemPoolAttrReleaseThreshold).
 *
 * Bottleneck (nsys of V3 on the T4, large): about 17 ms of the 40 ms of a run are spent in
 * cudaFree; freeing one 33 MB buffer costs about 1 ms. The kernels do not change here.
 * With the release threshold at its maximum, the default pool never returns freed memory to
 * the driver, so after the warm-up run every dalloc of the timed runs reuses a pooled buffer.
 */
#include <cstdint>

#include "v4/v4.cuh"
#include "core/versions.h"
#include "helper/cuda_utils.cuh"

static void setup_mem_pool() {
    int dev = 0, supported = 0;
    CHECK(cudaGetDevice(&dev));
    CHECK(cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, dev));
    if (!supported) {
        fprintf(stderr, "V4: this GPU / driver has no memory pools (cudaMallocAsync)\n");
        exit(EXIT_FAILURE);
    }
    cudaMemPool_t pool;
    CHECK(cudaDeviceGetDefaultMemPool(&pool, dev));
    uint64_t keep_all = UINT64_MAX;
    CHECK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep_all));
}

void run_v4(const ImageRGB& A, const ImageRGB& B, ImageRGB& out, StageTimes& t,
            const PipelineOptions& opt) {
    static bool pool_ready = (setup_mem_pool(), true);
    (void)pool_ready;
    static const GpuStages V4_STAGES = [] {  // V3's stages, printed as "V4"
        GpuStages s = V3_STAGES;
        s.tag = "V4";
        return s;
    }();
    use_mem_pool() = true;
    run_gpu_resident(V4_STAGES, A, B, out, t, opt);  // from V3
    use_mem_pool() = false;
}
