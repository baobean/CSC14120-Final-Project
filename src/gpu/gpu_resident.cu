/*
 * gpu_resident.cu - the resident GPU pipeline (V2, V3). A and B go to the device once, all
 *                   6 stages work on device buffers, only the panorama comes back.
 * Authors: Chí Khải (pinned memory), Đỗ Bảo (baseline wiring)
 * External sources: pinned memory as in the CUDA C Best Practices Guide,
 *                   "Data Transfer Between Host and Device" (cite in the notebook).
 *
 * This is the V2 idea (EMERGENCY_PLAN.md section 3, decision 2): DHDH measured the copies at
 * ~41 % of V1's end-to-end time at the large size, the largest single cost, so V2 removes
 * them first. V3 keeps this pipeline and adds shared-memory tiles.
 *
 * What still crosses the bus: A and B (once), the panorama (once), a few counts (one int
 * per stage), and the small data the host refit of stage 5 needs (inside v1_homography_dev).
 *
 */
#include <cstdio>
#include <cstring>

#include "gpu/gpu_stages.cuh"
#include "helper/cuda_utils.cuh"
#include "pinned_mem.cuh"

void run_gpu_resident(const GpuStages& S, const ImageRGB& A, const ImageRGB& B, ImageRGB& out,
                      StageTimes& t, const PipelineOptions& opt) {
    const int w = A.w, h = A.h;
    const size_t npix = (size_t)w * h;
    GpuClock clk;

    // Device buffers for the whole run. d_rgb[i] is kept until stage 6.
    uint8_t* d_rgb[2] = {dalloc<uint8_t>(npix * 3), dalloc<uint8_t>(npix * 3)};
    float* d_gray = dalloc<float>(npix);  // scratch: only the blurred image is used later
    float* d_blur[2] = {dalloc<float>(npix), dalloc<float>(npix)};
    Keypoint* d_kps[2] = {dalloc<Keypoint>(MAX_KEYPOINTS), dalloc<Keypoint>(MAX_KEYPOINTS)};
    Keypoint* d_kept[2] = {dalloc<Keypoint>(MAX_KEYPOINTS), dalloc<Keypoint>(MAX_KEYPOINTS)};
    Descriptor* d_desc[2] = {dalloc<Descriptor>(MAX_KEYPOINTS), dalloc<Descriptor>(MAX_KEYPOINTS)};
    Match* d_matches = dalloc<Match>(MAX_KEYPOINTS);

    // Stage 1 (includes the one upload of A and B). TODO(LCK): upload from pinned memory.
    clk.tic();
    PinnedMemory::alloc_AB(A, B);
    
    h2d(d_rgb[0], A.data.data(), npix * 3);
    h2d(d_rgb[1], B.data.data(), npix * 3);

    for (int i = 0; i < 2; i++) S.preprocess(d_rgb[i], w, h, d_gray, d_blur[i], opt);
    t.ms[ST_PREPROCESS] = clk.toc();

    // Stage 2
    int nkp[2];
    clk.tic();
    for (int i = 0; i < 2; i++) nkp[i] = S.detect(d_blur[i], w, h, d_kps[i], opt);
    t.ms[ST_DETECT] = clk.toc();

    // Stage 3
    int nkept[2] = {0, 0};
    clk.tic();
    for (int i = 0; i < 2; i++)
        if (nkp[i] > 0)
            nkept[i] = S.describe(d_blur[i], w, h, d_kps[i], nkp[i], d_kept[i], d_desc[i], opt);
    t.ms[ST_DESCRIBE] = clk.toc();

    // Stage 4
    int nm = 0;
    clk.tic();
    if (nkept[0] > 0 && nkept[1] > 0)
        nm = S.match(d_desc[0], nkept[0], d_desc[1], nkept[1], d_matches, opt);
    t.ms[ST_MATCH] = clk.toc();

    // Stage 5
    Homography H{{1, 0, 0, 0, 1, 0, 0, 0, 1}};
    int inliers = 0;
    bool found = false;
    clk.tic();
    if (nm >= 4)
        found = S.homography(d_kept[0], nkept[0], d_kept[1], nkept[1], d_matches, nm, H,
                             inliers, opt);
    t.ms[ST_HOMOGRAPHY] = clk.toc();
    if (!found) H = Homography{{1, 0, 0, 0, 1, 0, 0, 0, 1}};

    // Stage 6 (includes the one download of the panorama). TODO(LCK): download into pinned memory.
    clk.tic();
    WarpCanvas canvas = make_warp_canvas(H, w, h);
    if (canvas.ok) {
        const size_t nout = (size_t)canvas.W * canvas.H * 3;
        uint8_t* d_out = dalloc<uint8_t>(nout);
        S.warp(d_rgb[0], d_rgb[1], w, h, canvas, d_out, opt);
        out.w = canvas.W;
        out.h = canvas.H;
        out.data.resize(nout);
        PinnedMemory::alloc_out(out);
        d2h(out.data.data(), d_out, nout);
        dfree(d_out);
    } else {
        if (opt.verbose)
            fprintf(stderr, "Warning: homography gives an invalid or too large canvas, "
                            "output is image A only\n");
        out = A;
    }
    t.ms[ST_WARP] = clk.toc();

    for (int i = 0; i < 2; i++) {
        dfree(d_rgb[i]);
        dfree(d_blur[i]);
        dfree(d_kps[i]);
        dfree(d_kept[i]);
        dfree(d_desc[i]);
    }
    dfree(d_gray);
    dfree(d_matches);

    if (opt.verbose) print_counts(S.tag, nkp[0], nkp[1], nkept[0], nkept[1], nm, inliers, found, H);
}
