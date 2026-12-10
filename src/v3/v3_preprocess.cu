/*
 * v3_preprocess.cu - V3 stage 1: blur with shared-memory tiles + halo, weights in __constant__.
 * Authors: Đỗ Bảo
 * External sources: tiled convolution with halo cells as in Kirk & Hwu, "Programming
 *                   Massively Parallel Processors", ch. 7 (cite in the notebook);
 *                   __constant__ + cudaMemcpyToSymbol from the CUDA C Programming Guide.
 *
 * Idea: in V1 each pixel of the row pass reads 5 neighbours from global memory, and each
 * neighbour is read by 5 threads. Here a block of 32x8 threads first loads its tile plus
 * BLUR_RADIUS halo columns (row pass) or rows (column pass) into shared memory, ONE global
 * read per element, then reads the 5 taps from shared memory. The 5 weights are the same
 * for every thread, so they live in __constant__ memory (one broadcast read per warp).
 *
 * Grayscale is V1's kernel (fusing it into the row pass would be a second idea).
 * Result: identical to V1 and V0 (same taps, same order, _rn intrinsics, see v1_preprocess.cu).
 */
#include "v3/v3.cuh"
#include "v0/v0.cuh"
#include "helper/cuda_utils.cuh"

#define V3_TW 32  // tile width  = blockDim.x
#define V3_TH 8   // tile height = blockDim.y
#define V3_R BLUR_RADIUS

__constant__ float c_gauss[2 * BLUR_RADIUS + 1];

// Row pass: the block's 8 rows, 32 + 2R columns (clamped at the image border).
__global__ void v3_blur_row_kernel(const float* in, int w, int h, float* out) {
    __shared__ float tile[V3_TH][V3_TW + 2 * V3_R];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int x0 = blockIdx.x * V3_TW, y0 = blockIdx.y * V3_TH;

    // 8 x 36 elements loaded by 256 threads: thread t loads elements t, t + 256, ...
    for (int i = ty * V3_TW + tx; i < V3_TH * (V3_TW + 2 * V3_R); i += V3_TW * V3_TH) {
        int r = i / (V3_TW + 2 * V3_R), c = i % (V3_TW + 2 * V3_R);
        int gy = y0 + r;
        int gx = min(max(x0 + c - V3_R, 0), w - 1);
        tile[r][c] = gy < h ? in[(size_t)gy * w + gx] : 0.0f;
    }
    __syncthreads();  // every thread reaches it: no early return above

    const int x = x0 + tx, y = y0 + ty;
    if (x >= w || y >= h) return;
    float s = 0.0f;
    for (int i = -V3_R; i <= V3_R; i++)  // tile[ty][tx + R + i] = in(clamp(x + i), y)
        s = __fadd_rn(s, __fmul_rn(c_gauss[i + V3_R], tile[ty][tx + V3_R + i]));
    out[(size_t)y * w + x] = s;
}

// Column pass: 8 + 2R rows (clamped), the block's 32 columns.
__global__ void v3_blur_col_kernel(const float* in, int w, int h, float* out) {
    __shared__ float tile[V3_TH + 2 * V3_R][V3_TW];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int x0 = blockIdx.x * V3_TW, y0 = blockIdx.y * V3_TH;

    for (int i = ty * V3_TW + tx; i < (V3_TH + 2 * V3_R) * V3_TW; i += V3_TW * V3_TH) {
        int r = i / V3_TW, c = i % V3_TW;
        int gx = x0 + c;
        int gy = min(max(y0 + r - V3_R, 0), h - 1);
        tile[r][c] = gx < w ? in[(size_t)gy * w + gx] : 0.0f;
    }
    __syncthreads();

    const int x = x0 + tx, y = y0 + ty;
    if (x >= w || y >= h) return;
    float s = 0.0f;
    for (int i = -V3_R; i <= V3_R; i++)  // tile[ty + R + i][tx] = in(x, clamp(y + i))
        s = __fadd_rn(s, __fmul_rn(c_gauss[i + V3_R], tile[ty + V3_R + i][tx]));
    out[(size_t)y * w + x] = s;
}

void v3_preprocess_dev(const uint8_t* d_rgb, int w, int h, float* d_gray, float* d_blur,
                       const PipelineOptions& opt) {
    (void)opt;
    // Weights to constant memory once per process (the warm-up run pays for it). Timed like
    // h2d(), since it is a host -> device copy.
    static bool weights_loaded = false;
    if (!weights_loaded) {
        float k[2 * BLUR_RADIUS + 1];
        gaussian_weights(k);
        GpuClock c;
        c.tic();
        CHECK(cudaMemcpyToSymbol(c_gauss, k, sizeof(k)));
        gpu_stats().h2d_ms += c.toc();
        weights_loaded = true;
    }

    float* d_tmp = dalloc<float>((size_t)w * h);
    dim3 block(V3_TW, V3_TH);
    dim3 grid(div_up(w, V3_TW), div_up(h, V3_TH));

    v1_grayscale_launch(d_rgb, w, h, d_gray);
    v3_blur_row_kernel<<<grid, block>>>(d_gray, w, h, d_tmp);
    CHECK_LAUNCH();
    v3_blur_col_kernel<<<grid, block>>>(d_tmp, w, h, d_blur);
    CHECK_LAUNCH();

    dfree(d_tmp);
}
