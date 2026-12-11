/*
 * v1_warp.cu - V1 stage 6: inverse warp (bilinear) + linear blend, 1 thread per output pixel.
 * Authors: Duy Hưng
 * External sources: same method as v0_warp.cu. __fmul_rn: CUDA Math API, single precision
 *                   intrinsics (never fused into an FMA).
 *
 * The canvas (size, offset, Hinv, overlap) is computed on the host by make_warp_canvas and
 * passed BY VALUE as a kernel argument. The kernel body is the body of V0's double loop, with
 * the same float expressions in the same order and no FMA (map_point uses hm_mul, the bilinear
 * and blend products use __fmul_rn), so the panorama equals V0's byte for byte
 * (tests/test_v1_stage56.cu, T7-T9).
 */
#include "v1/v1.cuh"
#include "helper/cuda_utils.cuh"
#include "helper/homography_math.cuh"

static const dim3 V1_WARP_BLOCK(32, 8);

__device__ __forceinline__ uint8_t to_u8(float v) {
    return (uint8_t)fminf(255.0f, fmaxf(0.0f, v + 0.5f));
}

__global__ void v1_warp_kernel(const uint8_t* A, const uint8_t* B, int w, int h, WarpCanvas c,
                               uint8_t* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= c.W || y >= c.H) return;
    uint8_t* o = out + ((size_t)y * c.W + x) * 3;
    const int ax = x - c.tx, ay = y - c.ty;  // this pixel in A's frame
    const bool inA = ax >= 0 && ax < w && ay >= 0 && ay < h;

    // Inverse warp: which point of B lands here?
    double bx, by;
    const bool inB = map_point(c.Hinv, ax, ay, bx, by) && bx >= 0 && bx <= w - 1 && by >= 0 &&
                     by <= h - 1;
    float bpix[3] = {0, 0, 0};
    if (inB) {
        const int bx0 = (int)bx, by0 = (int)by;
        const int bx1 = min(bx0 + 1, w - 1), by1 = min(by0 + 1, h - 1);
        const float fx = (float)(bx - bx0), fy = (float)(by - by0);
        const uint8_t* p00 = B + ((size_t)by0 * w + bx0) * 3;
        const uint8_t* p01 = B + ((size_t)by0 * w + bx1) * 3;
        const uint8_t* p10 = B + ((size_t)by1 * w + bx0) * 3;
        const uint8_t* p11 = B + ((size_t)by1 * w + bx1) * 3;
        for (int k = 0; k < 3; k++)
            bpix[k] = __fmul_rn(1 - fy, __fmul_rn(1 - fx, p00[k]) + __fmul_rn(fx, p01[k])) +
                      __fmul_rn(fy, __fmul_rn(1 - fx, p10[k]) + __fmul_rn(fx, p11[k]));
    }

    if (inA && inB) {
        float alpha = c.ovl_width > 0 ? (float)((c.ovl_right - x) / c.ovl_width) : 1.0f;
        alpha = fminf(1.0f, fmaxf(0.0f, alpha));
        const uint8_t* a = A + ((size_t)ay * w + ax) * 3;
        for (int k = 0; k < 3; k++) o[k] = to_u8(__fmul_rn(alpha, a[k]) + __fmul_rn(1 - alpha, bpix[k]));
    } else if (inA) {
        const uint8_t* a = A + ((size_t)ay * w + ax) * 3;
        o[0] = a[0];
        o[1] = a[1];
        o[2] = a[2];
    } else if (inB) {
        for (int k = 0; k < 3; k++) o[k] = to_u8(bpix[k]);
    } else {
        o[0] = o[1] = o[2] = 0;  // black where neither image is
    }
}

void v1_warp_blend_dev(const uint8_t* d_A, const uint8_t* d_B, int w, int h,
                       const WarpCanvas& canvas, uint8_t* d_out, const PipelineOptions& opt) {
    dim3 grid(div_up(canvas.W, V1_WARP_BLOCK.x), div_up(canvas.H, V1_WARP_BLOCK.y));
    v1_warp_kernel<<<grid, V1_WARP_BLOCK>>>(d_A, d_B, w, h, canvas, d_out);
    CHECK_LAUNCH();
}
