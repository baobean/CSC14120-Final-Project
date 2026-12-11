/*
 * v1_homography.cu - V1 stage 5: RANSAC on the GPU, 1 thread per iteration.
 * Authors: Duy Hưng
 * External sources: same method as v0_homography.cu (RANSAC, Fischler and Bolles 1981).
 *
 * Steps:
 *   1. make_ransac_samples on the host (the same list as V0), h2d.
 *   2. v1_gather_kernel   1 thread per match: float4 {xb, yb, xa, ya}, so the RANSAC loop reads
 *                         16 contiguous bytes per match instead of 2 indirect keypoint reads.
 *   3. v1_ransac_kernel   1 thread per iteration: solve_h4 on its 4 samples (count = -1 if
 *                         degenerate), then count the inliers over ALL matches.
 *   4. d2h the 1000 counts + H (~80 KB), pick the best on the host: largest count, a tie goes
 *      to the smaller iteration (V0's "strictly greater" rule).
 *   5. v0_refit_homography on the host, with host copies of the keypoints and matches.
 * The math (solve_h4, is_inlier) is helper/homography_math.cuh, the same code V0 runs, without
 * FMA, so H and the inlier count equal V0's bit for bit (tests/test_v1_stage56.cu, T2-T6).
 */
#include "v1/v1.cuh"
#include "v0/v0.cuh"
#include "helper/cuda_utils.cuh"
#include "helper/homography_math.cuh"
#include "helper/ransac_samples.cuh"

static const int V1_RANSAC_BLOCK = 128;

__global__ void v1_gather_kernel(const Keypoint* kpA, const Keypoint* kpB, const Match* matches,
                                 int n, float4* pts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Match m = matches[i];
    pts[i] = make_float4(kpB[m.idxB].x, kpB[m.idxB].y, kpA[m.idxA].x, kpA[m.idxA].y);
}

__global__ void v1_ransac_kernel(const float4* pts, int n, const int* samples, int* count,
                                 Homography* Hs) {
    int it = blockIdx.x * blockDim.x + threadIdx.x;
    if (it >= RANSAC_ITERS) return;
    double xb[4], yb[4], xa[4], ya[4];
    for (int k = 0; k < 4; k++) {
        float4 p = pts[samples[it * 4 + k]];
        xb[k] = p.x;
        yb[k] = p.y;
        xa[k] = p.z;
        ya[k] = p.w;
    }
    Homography H;
    if (!solve_h4(xb, yb, xa, ya, H)) {
        count[it] = -1;
        return;
    }
    int c = 0;
    for (int i = 0; i < n; i++) {
        float4 p = pts[i];
        c += is_inlier(H.h, p.x, p.y, p.z, p.w);
    }
    count[it] = c;
    Hs[it] = H;
}

bool v1_homography_dev(const Keypoint* d_kpA, int nA, const Keypoint* d_kpB, int nB,
                       const Match* d_matches, int nMatches, Homography& H_BtoA, int& inliers,
                       const PipelineOptions& opt) {
    H_BtoA = Homography{{1, 0, 0, 0, 1, 0, 0, 0, 1}};
    inliers = 0;
    std::vector<int> samples;
    make_ransac_samples(nMatches, samples);
    if (samples.empty()) return false;

    int* d_samples = dalloc<int>(samples.size());
    float4* d_pts = dalloc<float4>(nMatches);
    int* d_count = dalloc<int>(RANSAC_ITERS);
    Homography* d_H = dalloc<Homography>(RANSAC_ITERS);
    h2d(d_samples, samples.data(), samples.size() * sizeof(int));
    v1_gather_kernel<<<div_up(nMatches, 256), 256>>>(d_kpA, d_kpB, d_matches, nMatches, d_pts);
    CHECK_LAUNCH();
    v1_ransac_kernel<<<div_up(RANSAC_ITERS, V1_RANSAC_BLOCK), V1_RANSAC_BLOCK>>>(
        d_pts, nMatches, d_samples, d_count, d_H);
    CHECK_LAUNCH();

    std::vector<int> count(RANSAC_ITERS);
    std::vector<Homography> Hs(RANSAC_ITERS);
    d2h(count.data(), d_count, RANSAC_ITERS * sizeof(int));
    d2h(Hs.data(), d_H, RANSAC_ITERS * sizeof(Homography));
    dfree(d_samples);
    dfree(d_pts);
    dfree(d_count);
    dfree(d_H);

    int best = -1;
    for (int it = 0; it < RANSAC_ITERS; it++)
        if (count[it] > best) {  // strictly greater: a tie keeps the earlier iteration
            best = count[it];
            H_BtoA = Hs[it];
        }
    if (best < 0) return false;
    inliers = best;

    std::vector<Keypoint> kpA(nA), kpB(nB);
    std::vector<Match> matches(nMatches);
    d2h(kpA.data(), d_kpA, nA * sizeof(Keypoint));
    d2h(kpB.data(), d_kpB, nB * sizeof(Keypoint));
    d2h(matches.data(), d_matches, nMatches * sizeof(Match));
    v0_refit_homography(kpA, kpB, matches, H_BtoA, inliers);
    return true;
}
