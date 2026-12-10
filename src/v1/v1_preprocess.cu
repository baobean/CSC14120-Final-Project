/*
 * v1_preprocess.cu - V1 stage 1: grayscale + separable Gaussian blur, 1 thread per pixel.
 * Authors: NDB
 * External sources: none
 *
 * TODO(NDB, Fri 11/12; was Wed 9/12). Fallback owner: LCK.
 *   1. kernel v1_gray_kernel: 1 thread per pixel, gray = 0.299 R + 0.587 G + 0.114 B
 *      (same float expression and order as v0_grayscale, so the result is identical).
 *   2. Gaussian weights: compute on the host with the SAME code as v0 (make
 *      gaussian_weights in v0_preprocess.cu non-static and declare it in v0.cuh), copy
 *      them to the device (V1: a small global array; V3 moves them to constant memory).
 *   3. kernel v1_blur_row_kernel (gray -> tmp) and v1_blur_col_kernel (tmp -> blur):
 *      1 thread per pixel, clamp-to-edge borders, same loop order as V0.
 *   4. 2D blocks of 32x8 threads, grid = div_up(w,32) x div_up(h,8). CHECK_LAUNCH() after each.
 *   5. Delete the STUB block. Run tools/verify.py --version 1: keypoints must not change.
 */
#include "v1/v1.cuh"
#include "v0/v0.cuh"
#include "helper/cuda_utils.cuh"

void v1_preprocess_dev(const uint8_t* d_rgb, int w, int h, float* d_gray, float* d_blur,
                       const PipelineOptions& opt) {
    // ---- STUB (falls back to V0, remove when the kernels are done) ----
    const size_t n = (size_t)w * h;
    ImageRGB img;
    img.w = w;
    img.h = h;
    img.data.resize(n * 3);
    d2h(img.data.data(), d_rgb, n * 3);
    ImageF gray, blur;
    v0_grayscale(img, gray);
    v0_gaussian_blur(gray, blur);
    h2d(d_gray, gray.data.data(), n * sizeof(float));
    h2d(d_blur, blur.data.data(), n * sizeof(float));
    // ---- end STUB ----
}
