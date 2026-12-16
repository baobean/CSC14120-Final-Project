/*
 * cuda_utils.cuh - CUDA helpers shared by all GPU versions.
 * Authors: Đỗ Bảo
 * External sources: CHECK macro follows the common pattern from the course demos
 *                   and the CUDA C Programming Guide (error handling section).
 *                   cudaEvent timing follows the CUDA C Best Practices Guide, "Using CUDA GPU Timers".
 *
 * Rules for every GPU stage (EMERGENCY_PLAN.md section 4):
 *   - copy between host and device ONLY with h2d() / d2h() below, so the time is counted;
 *   - check every launch with CHECK_LAUNCH();
 *   - allocate with dalloc<T>(n), free with dfree(p), or keep a static buffer and reuse it
 *     (inside a stage, memory is the owner's: EMERGENCY_PLAN.md decision 10);
 *   - cudaMemset is not a transfer: do not add its time to the h2d/d2h totals.
 */
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CHECK(call)                                                           \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(err_));                                \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

// After a kernel launch: catch launch errors (bad grid, too much shared memory).
#define CHECK_LAUNCH() CHECK(cudaGetLastError())

// Prints the GPU name (the spec asks for it with every result).
// Does not abort when there is no GPU, so V0 can still run.
inline void print_gpu_name() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        printf("GPU: no CUDA device found\n");
        return;
    }
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (compute %d.%d, %.1f GB)\n", prop.name, prop.major, prop.minor,
           prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
}

// Number of blocks of size `block` needed to cover n items.
inline int div_up(int n, int block) { return (n + block - 1) / block; }

// ---------------------------------------------------------------------------
// Device memory
// ---------------------------------------------------------------------------
// V4 (DHDH): while this is on, dalloc/dfree use the stream-ordered allocator on stream 0.
// run_v4 sets up a memory pool that keeps freed memory, so dfree gives the buffer back to
// the pool and the next dalloc of that size takes it again, without cudaFree/cudaMalloc
// (cudaFree of a 33 MB buffer costs ~1 ms on a T4). Stream 0 orders the free after the
// kernels that still use the buffer, as cudaFree does.
inline bool& use_mem_pool() {
    static bool on = false;
    return on;
}

template <typename T>
inline T* dalloc(size_t n) {
    T* p = nullptr;
    if (n == 0) return p;
    if (use_mem_pool()) CHECK(cudaMallocAsync((void**)&p, n * sizeof(T), 0));
    else CHECK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}
inline void dfree(void* p) {
    if (!p) return;
    if (use_mem_pool()) CHECK(cudaFreeAsync(p, 0));
    else CHECK(cudaFree(p));
}

// ---------------------------------------------------------------------------
// Timing (spec 4.2: CUDA events around each stage)
// ---------------------------------------------------------------------------

// One pair of CUDA events. tic() records the start, toc() records the end, waits for it
// and returns the milliseconds in between. Works on one stream (default: stream 0).
struct GpuClock {
    cudaEvent_t start_, stop_;
    cudaStream_t s_;
    explicit GpuClock(cudaStream_t s = 0) : s_(s) {
        CHECK(cudaEventCreate(&start_));
        CHECK(cudaEventCreate(&stop_));
    }
    ~GpuClock() {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }
    void tic() { CHECK(cudaEventRecord(start_, s_)); }
    float toc() {
        CHECK(cudaEventRecord(stop_, s_));
        CHECK(cudaEventSynchronize(stop_));
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return ms;
    }
};

// Host<->device copy time of the current run. main.cu resets it before each run and
// copies it into StageTimes after the run.
struct GpuStats {
    double h2d_ms = 0, d2h_ms = 0;
    void reset() { h2d_ms = d2h_ms = 0; }
};
inline GpuStats& gpu_stats() {
    static GpuStats s;
    return s;
}

// Timed synchronous copies. Use these for EVERY copy between host and device.
inline void h2d(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return;
    GpuClock c;
    c.tic();
    CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
    gpu_stats().h2d_ms += c.toc();
}
inline void d2h(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return;
    GpuClock c;
    c.tic();
    CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
    gpu_stats().d2h_ms += c.toc();
}
