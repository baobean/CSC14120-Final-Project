/*
 * v1_preprocess.cu - V1 stage 1: grayscale + separable Gaussian blur, 1 thread per pixel.
 * Authors: Đỗ Bảo
 * External sources: none (same formulas as v0_preprocess.cu). The __fmul_rn / __fadd_rn
 *                   intrinsics are from the CUDA C Programming Guide, "Floating-Point
 *                   Standard" and the CUDA Math API ("Single Precision Intrinsics").
 *
 * Three kernels, all with 2D blocks of 32x8 threads and one thread per pixel:
 *   v1_gray_kernel      RGB -> gray
 *   v1_blur_row_kernel  gray -> tmp   (5 taps along x, clamped border)
 *   v1_blur_col_kernel  tmp -> blur   (5 taps along y, clamped border)
 * Every tap reads global memory; V3 replaces the two blur passes with shared-memory tiles.
 *
 * Same result as V0, bit for bit: nvcc fuses a * b + c into one FMA instruction (one
 * rounding instead of two), but V0 on the CPU rounds twice. __fmul_rn / __fadd_rn are
 * never fused, so each kernel does exactly V0's operations in V0's order.
 */
#include "v1/v1.cuh"
#include "v0/v0.cuh"
#include "helper/cuda_utils.cuh"

static const dim3 V1_BLOCK(32, 8);

__global__ void v1_gray_kernel(const uint8_t* rgb, int w, int h, float* gray) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    size_t i = (size_t)y * w + x;
    const uint8_t* p = rgb + 3 * i;
    // V0: 0.299f * R + 0.587f * G + 0.114f * B, evaluated left to right.
    float s = __fadd_rn(__fmul_rn(0.299f, (float)p[0]), __fmul_rn(0.587f, (float)p[1]));
    gray[i] = __fadd_rn(s, __fmul_rn(0.114f, (float)p[2]));
}

// Row pass: out(x, y) = sum_i k[i] * in(clamp(x + i), y), i = -R..R in this order.
__global__ void v1_blur_row_kernel(const float* in, int w, int h, const float* k, float* out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const float* row = in + (size_t)y * w;
    float s = 0.0f;
    for (int i = -BLUR_RADIUS; i <= BLUR_RADIUS; i++)
        s = __fadd_rn(s, __fmul_rn(k[i + BLUR_RADIUS], row[min(max(x + i, 0), w - 1)]));
    out[(size_t)y * w + x] = s;
}

// Column pass: out(x, y) = sum_i k[i] * in(x, clamp(y + i)).
__global__ void v1_blur_col_kernel(const float* in, int w, int h, const float* k, float* out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    float s = 0.0f;
    for (int i = -BLUR_RADIUS; i <= BLUR_RADIUS; i++)
        s = __fadd_rn(s, __fmul_rn(k[i + BLUR_RADIUS],
                                   in[(size_t)min(max(y + i, 0), h - 1) * w + x]));
    out[(size_t)y * w + x] = s;
}

void v1_grayscale_launch(const uint8_t* d_rgb, int w, int h, float* d_gray) {
    dim3 grid(div_up(w, V1_BLOCK.x), div_up(h, V1_BLOCK.y));
    v1_gray_kernel<<<grid, V1_BLOCK>>>(d_rgb, w, h, d_gray);
    CHECK_LAUNCH();
}

void v1_preprocess_dev(const uint8_t* d_rgb, int w, int h, float* d_gray, float* d_blur,
                       const PipelineOptions& opt) {
    (void)opt;
    const size_t n = (size_t)w * h;
    dim3 grid(div_up(w, V1_BLOCK.x), div_up(h, V1_BLOCK.y));

    // The 5 weights come from V0's own function, so both versions use the same floats.
    // V1 keeps them in global memory (5 floats, h2d is counted); V3 uses __constant__.
    float k[2 * BLUR_RADIUS + 1];
    gaussian_weights(k);
    float* d_k = dalloc<float>(2 * BLUR_RADIUS + 1);
    h2d(d_k, k, sizeof(k));
    float* d_tmp = dalloc<float>(n);

    v1_grayscale_launch(d_rgb, w, h, d_gray);
    v1_blur_row_kernel<<<grid, V1_BLOCK>>>(d_gray, w, h, d_k, d_tmp);
    CHECK_LAUNCH();
    v1_blur_col_kernel<<<grid, V1_BLOCK>>>(d_tmp, w, h, d_k, d_blur);
    CHECK_LAUNCH();

    // cudaFree waits for the kernels that still use d_tmp and d_k.
    dfree(d_tmp);
    dfree(d_k);
}
