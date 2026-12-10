/*
 * v1_detect.cu - V1 stage 2: Sobel + Harris + 3x3 NMS + top K, 1 thread per pixel.
 * Authors: NDB
 * External sources: none
 *
 * TODO(NDB, Sat 12/12; was Thu 10/12). Fallback owner: LCK.
 * No Thrust: every step is our own kernel (EMERGENCY_PLAN.md decision 9).
 *   1. v1_sobel_kernel: 1 thread per pixel -> d_Ix, d_Iy (clamped border, same formula as v0_sobel).
 *   2. v1_harris_kernel: 1 thread per pixel. Products Ix^2, Iy^2, IxIy, 5x5 box sums
 *      (do it separable like V0: row-sum kernel then column-sum kernel, 3 channels),
 *      R = det - HARRIS_K * tr^2. Keep the V0 summation order so R matches V0.
 *   3. v1_nms_kernel: 1 thread per pixel, skip the 1-pixel border, keep R > 0 and strictly
 *      greater than all 8 neighbours. Write ONE 64-bit key per corner into a candidate array
 *      with atomicAdd on a counter:
 *          key = ((uint64_t)~__float_as_uint(R) << 32) | ((uint64_t)y << 16) | x
 *      R > 0, so the float bits grow with R, and ~ turns that into "high score first".
 *      Ascending keys = score desc, then y asc, then x asc = V0's comparator. Keys are unique.
 *      Capacity: w*h/4 is plenty (a 3x3 max cannot touch another one); round it up to a
 *      power of 2 so the padding of step 4 fits.
 *   4. Our own bitonic sort of the keys: pad from count to the next power of 2 with
 *      UINT64_MAX (cudaMemset with 0xFF), one kernel launch per (k, j) step, 1 thread per
 *      pair. The atomics give a random order; the full key gives back exactly V0's list.
 *      Fallback ONLY if late: thrust::sort on the same keys, and the notebook says so.
 *   5. Decode kernel: the first min(count, MAX_KEYPOINTS) keys -> d_kps {x, y, score}.
 *   6. Only the counter crosses to the host (d2h of 1 int). Return the keypoint count.
 *   7. Delete the STUB block. verify --version 1: keypoint counts must equal V0.
 */
#include "v1/v1.cuh"
#include "v0/v0.cuh"
#include "helper/cuda_utils.cuh"

int v1_detect_dev(const float* d_blur, int w, int h, Keypoint* d_kps, const PipelineOptions& opt) {
    // ---- STUB (falls back to V0, remove when the kernels are done) ----
    ImageF blur;
    blur.w = w;
    blur.h = h;
    blur.data.resize((size_t)w * h);
    d2h(blur.data.data(), d_blur, blur.data.size() * sizeof(float));
    std::vector<Keypoint> kps;
    v0_detect(blur, kps);
    h2d(d_kps, kps.data(), kps.size() * sizeof(Keypoint));
    return (int)kps.size();
    // ---- end STUB ----
}
