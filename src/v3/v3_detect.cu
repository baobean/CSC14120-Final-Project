/*
 * v3_detect.cu - V3 stage 2: Sobel + Harris window sums from shared-memory tiles + halo.
 * Authors: Đỗ Bảo
 * External sources: same as v3_preprocess.cu
 *
 * TODO(NDB, Sun 13/12; was Sat 12/12):
 *   1. Sobel: tile 32x8 + 1-pixel halo in shared memory, then Ix, Iy.
 *   2. Harris: fuse "products + 5x5 box sum + R" into one kernel: load Ix, Iy of the tile + 2-pixel
 *      halo into shared memory, compute the 3 products there, sum the window, write R.
 *      (Summation order must stay row sums then column sums, like V0, or R changes in the
 *      last bits; check the keypoint count with verify.)
 *   3. NMS + sort: keep V1's (our own bitonic sort; not the idea of this version).
 *      Compare with V1 by kernel time, not stage time (see v3_preprocess.cu).
 *   4. Delete the STUB. verify --version 3. ncu on v1 vs v3 Harris kernel.
 */
#include "v3/v3.cuh"
#include "helper/cuda_utils.cuh"

int v3_detect_dev(const float* d_blur, int w, int h, Keypoint* d_kps, const PipelineOptions& opt) {
    // ---- STUB (uses V1, remove when the tiled kernels are done) ----
    return v1_detect_dev(d_blur, w, h, d_kps, opt);
    // ---- end STUB ----
}
