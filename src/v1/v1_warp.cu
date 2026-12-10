/*
 * v1_warp.cu - V1 stage 6: inverse warp (bilinear) + linear blend, 1 thread per output pixel.
 * Authors: DHDH
 * External sources: none (same method as v0_warp.cu)
 *
 * TODO(DHDH, Fri 11/12 22:00; was Wed 9/12). Fallback owner: NDB, who takes it over if it
 * is not pushed by then (EMERGENCY_PLAN.md decision 6).
 *   1. The canvas (size, offset tx/ty, Hinv, overlap) is already computed on the host by
 *      make_warp_canvas (gpu/gpu_pipeline.cu); pass the WarpCanvas struct BY VALUE to the kernel.
 *   2. v1_warp_kernel: 2D grid over the canvas (canvas.W x canvas.H), 32x8 threads.
 *      Copy the body of the V0 double loop (v0_warp.cu) into the kernel: one thread = one
 *      (x, y). map_point with Hinv (double), bilinear on B, alpha blend in the overlap,
 *      black where neither image is. to_u8 must round the same way (v + 0.5f, clamp).
 *   3. CHECK_LAUNCH(). Delete the STUB block.
 *   4. verify --version 1: output image max abs diff vs V0 <= 1 (rounding), mean < 0.01.
 */
#include "v1/v1.cuh"
#include "v0/v0.cuh"
#include "helper/cuda_utils.cuh"

void v1_warp_blend_dev(const uint8_t* d_A, const uint8_t* d_B, int w, int h,
                       const WarpCanvas& canvas, uint8_t* d_out, const PipelineOptions& opt) {
    // ---- STUB (falls back to V0, remove when the kernel is done) ----
    // Same H -> same canvas as make_warp_canvas, so the size matches d_out.
    ImageRGB A, B, out;
    A.w = B.w = w;
    A.h = B.h = h;
    A.data.resize((size_t)w * h * 3);
    B.data.resize((size_t)w * h * 3);
    d2h(A.data.data(), d_A, A.data.size());
    d2h(B.data.data(), d_B, B.data.size());
    v0_warp_blend(A, B, canvas.H_BtoA, out);
    h2d(d_out, out.data.data(), out.data.size());
    // ---- end STUB ----
}
