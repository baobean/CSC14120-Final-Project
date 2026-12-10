/*
 * v1_homography.cu - V1 stage 5: RANSAC on the GPU, 1 thread per iteration.
 * Authors: DHDH
 * External sources: none (same method as v0_homography.cu)
 *
 * TODO(DHDH, Sat 12/12 18:00; was Thu 10/12). Fallback owner: LCK, who takes it over on
 * Sat 12/12 if stage 6 is not pushed by Fri 11/12 22:00 (EMERGENCY_PLAN.md decision 6).
 * Scratch buffers (samples, d_count, d_H) may be static: allocate once, reuse (decision 10).
 *   1. Shared math: move map_point, solve8, dlt_rows, solve_h4 from v0_homography.cu into a
 *      new header src/helper/homography_math.cuh as `__host__ __device__ inline` functions
 *      (use fabs, not std::fabs). v0_homography.cu includes it, so V0 and V1 run the SAME code.
 *   2. Samples: make_ransac_samples(nMatches, samples) on the host (same list as V0),
 *      h2d to the device (RANSAC_ITERS * 4 ints).
 *   3. Gather the match coordinates once: kernel (1 thread per match) writes
 *      float4 {xb, yb, xa, ya} from d_kpB[m.idxB], d_kpA[m.idxA].
 *   4. v1_ransac_kernel: 1 thread per iteration it. Build the 4 points, solve_h4; if it fails
 *      count = -1. Else count inliers over ALL matches (dist^2 < RANSAC_THRESH^2, map_point in
 *      double like V0). Write d_count[it] and d_H[it*9 .. it*9+8].
 *   5. d2h d_count and d_H (1000 ints + 9000 doubles, small). On the host pick the max count;
 *      on a tie the SMALLER it wins (V0 rule: strictly greater).
 *      Optional, only after verify passes (decision 9): pick the best on the GPU with our own
 *      max-reduction (same tie rule) and d2h only that H and its count.
 *   6. Refit on the host: split v0_homography.cu so the refit part is a public function, e.g.
 *        bool v0_refit_homography(kpA, kpB, matches, const Homography& best,
 *                                 Homography& H_out, int& inliers);   // declare in v0.cuh
 *      and call it here with host copies of the kept keypoints and matches (d2h, small).
 *   7. Delete the STUB block. verify --version 1: inliers equal V0, H corner error < 0.5 px.
 */
#include "v1/v1.cuh"
#include "v0/v0.cuh"
#include "helper/cuda_utils.cuh"

bool v1_homography_dev(const Keypoint* d_kpA, int nA, const Keypoint* d_kpB, int nB,
                       const Match* d_matches, int nMatches, Homography& H_BtoA, int& inliers,
                       const PipelineOptions& opt) {
    // ---- STUB (falls back to V0, remove when the kernels are done) ----
    std::vector<Keypoint> kpA(nA), kpB(nB);
    std::vector<Match> matches(nMatches);
    d2h(kpA.data(), d_kpA, nA * sizeof(Keypoint));
    d2h(kpB.data(), d_kpB, nB * sizeof(Keypoint));
    d2h(matches.data(), d_matches, nMatches * sizeof(Match));
    return v0_homography(kpA, kpB, matches, H_BtoA, inliers);
    // ---- end STUB ----
}
