/*
 * v3_preprocess.cu - V3 stage 1: blur with shared-memory tiles + halo, weights in __constant__.
 * Authors: Đỗ Bảo
 * External sources: tiled convolution with halo cells as in Kirk & Hwu, "Programming
 *                   Massively Parallel Processors", ch. 7 (cite in the notebook).
 *
 * Idea: in V1 each pixel of the row pass reads 5 neighbours from global memory, and each
 * neighbour is read by 5 threads. Here a block loads its tile + BLUR_RADIUS halo columns
 * (row pass) or rows (column pass) into shared memory once, then reads the 5 taps from there.
 *
 * TODO(NDB, Sun 13/12; was Fri 11/12):
 *   1. __constant__ float c_gauss[2 * BLUR_RADIUS + 1]; cudaMemcpyToSymbol once (host weights
 *      from the same function as V0).
 *   2. Row pass: block 32x8 -> __shared__ float s[8][32 + 2*BLUR_RADIUS]; load with clamp at the
 *      image border; __syncthreads(); same tap order as V0.
 *   3. Column pass: block 32x8 -> __shared__ float s[8 + 2*BLUR_RADIUS][32].
 *   4. Grayscale: keep the V1 kernel (or fuse gray into the row pass ONLY if the notebook
 *      says so: that would be a second idea).
 *   5. Delete the STUB. verify --version 3. ncu: global load transactions V1 vs V3.
 *      Compare V1 and V3 by KERNEL time (ncu / nsys, the compute column), not by stage time:
 *      in the round-trip pipeline the image copies of stages 1-2 hide the tiling gain.
 */
#include "v3/v3.cuh"
#include "helper/cuda_utils.cuh"

void v3_preprocess_dev(const uint8_t* d_rgb, int w, int h, float* d_gray, float* d_blur,
                       const PipelineOptions& opt) {
    // ---- STUB (uses V1, remove when the tiled kernels are done) ----
    v1_preprocess_dev(d_rgb, w, h, d_gray, d_blur, opt);
    // ---- end STUB ----
}
