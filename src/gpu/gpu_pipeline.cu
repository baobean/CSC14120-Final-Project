/*
 * gpu_pipeline.cu - the round-trip GPU pipeline (V1, V2, V3), the warp canvas and the
 *                   counts line shared by all GPU versions.
 * Authors: Đỗ Bảo
 * External sources: none
 *
 * Round trip = the straightforward V1 style: for each stage, copy its inputs to the
 * device, run the stage's _dev function, copy its outputs back, free the device memory.
 * Each stage is timed with CUDA events (GpuClock); the copies are timed by h2d()/d2h().
 */
#include <algorithm>
#include <cmath>
#include <cstdio>

#include "gpu/gpu_stages.cuh"
#include "helper/cuda_utils.cuh"

// ---------------------------------------------------------------------------
// Canvas: same math as v0_warp_blend (src/v0/v0_warp.cu), host only.
// ---------------------------------------------------------------------------
static bool map_point(const double h[9], double x, double y, double& ox, double& oy) {
    double w = h[6] * x + h[7] * y + h[8];
    if (std::fabs(w) < 1e-12) return false;
    ox = (h[0] * x + h[1] * y + h[2]) / w;
    oy = (h[3] * x + h[4] * y + h[5]) / w;
    return true;
}

static bool invert3x3(const double m[9], double inv[9]) {
    double c0 = m[4] * m[8] - m[5] * m[7];
    double c1 = m[5] * m[6] - m[3] * m[8];
    double c2 = m[3] * m[7] - m[4] * m[6];
    double det = m[0] * c0 + m[1] * c1 + m[2] * c2;
    if (std::fabs(det) < 1e-12) return false;
    double d = 1.0 / det;
    inv[0] = c0 * d;
    inv[1] = (m[2] * m[7] - m[1] * m[8]) * d;
    inv[2] = (m[1] * m[5] - m[2] * m[4]) * d;
    inv[3] = c1 * d;
    inv[4] = (m[0] * m[8] - m[2] * m[6]) * d;
    inv[5] = (m[2] * m[3] - m[0] * m[5]) * d;
    inv[6] = c2 * d;
    inv[7] = (m[1] * m[6] - m[0] * m[7]) * d;
    inv[8] = (m[0] * m[4] - m[1] * m[3]) * d;
    return true;
}

WarpCanvas make_warp_canvas(const Homography& H_BtoA, int w, int h) {
    WarpCanvas c;
    c.H_BtoA = H_BtoA;
    const double* H = H_BtoA.h;
    const double cx[4] = {0, (double)w - 1, 0, (double)w - 1};
    const double cy[4] = {0, 0, (double)h - 1, (double)h - 1};
    double bminx = 1e30, bmaxx = -1e30, bminy = 1e30, bmaxy = -1e30;
    bool ok = true;
    for (int i = 0; i < 4 && ok; i++) {
        double px, py;
        ok = map_point(H, cx[i], cy[i], px, py);
        bminx = std::min(bminx, px);
        bmaxx = std::max(bmaxx, px);
        bminy = std::min(bminy, py);
        bmaxy = std::max(bmaxy, py);
    }
    ok = ok && invert3x3(H, c.Hinv);
    if (!ok) return c;
    int x0 = (int)std::floor(std::min(0.0, bminx));
    int y0 = (int)std::floor(std::min(0.0, bminy));
    int x1 = (int)std::ceil(std::max((double)w - 1, bmaxx));
    int y1 = (int)std::ceil(std::max((double)h - 1, bmaxy));
    if (x1 - x0 + 1 > 4 * w || y1 - y0 + 1 > 4 * h) return c;  // ok = false
    c.ok = true;
    c.W = x1 - x0 + 1;
    c.H = y1 - y0 + 1;
    c.tx = -x0;
    c.ty = -y0;
    c.ovl_left = std::max((double)c.tx, bminx + c.tx);
    c.ovl_right = std::min((double)(c.tx + w - 1), bmaxx + c.tx);
    c.ovl_width = c.ovl_right - c.ovl_left;
    return c;
}

void print_counts(const char* tag, int kpA, int kpB, int keptA, int keptB, int matches,
                  int inliers, bool found, const Homography& H) {
    // Same text as the V0 line ("V0 counts: ..."), read by tools/verify.py.
    printf("%s counts: keypoints A=%d B=%d | described A=%d B=%d | matches=%d | inliers=%d%s\n",
           tag, kpA, kpB, keptA, keptB, matches, inliers,
           found ? "" : " (no homography found, using identity)");
    printf("H");
    for (int i = 0; i < 9; i++) printf(",%.10g", H.h[i]);
    printf("\n");
}

// ---------------------------------------------------------------------------
// Round-trip pipeline
// ---------------------------------------------------------------------------
void run_gpu_roundtrip(const GpuStages& S, const ImageRGB& A, const ImageRGB& B, ImageRGB& out,
                       StageTimes& t, const PipelineOptions& opt) {
    const int w = A.w, h = A.h;
    const size_t npix = (size_t)w * h;
    GpuClock clk;

    // Stage 1: preprocessing (A and B). Only the blurred image comes back (gray is debug only).
    ImageF blur[2];
    clk.tic();
    for (int i = 0; i < 2; i++) {
        const ImageRGB& img = i == 0 ? A : B;
        uint8_t* d_rgb = dalloc<uint8_t>(npix * 3);
        float* d_gray = dalloc<float>(npix);
        float* d_blur = dalloc<float>(npix);
        h2d(d_rgb, img.data.data(), npix * 3);
        S.preprocess(d_rgb, w, h, d_gray, d_blur, opt);
        blur[i].w = w;
        blur[i].h = h;
        blur[i].data.resize(npix);
        d2h(blur[i].data.data(), d_blur, npix * sizeof(float));
        dfree(d_rgb);
        dfree(d_gray);
        dfree(d_blur);
    }
    t.ms[ST_PREPROCESS] = clk.toc();

    // Stage 2: keypoint detection (A and B)
    std::vector<Keypoint> kps[2];
    clk.tic();
    for (int i = 0; i < 2; i++) {
        float* d_blur = dalloc<float>(npix);
        Keypoint* d_kps = dalloc<Keypoint>(MAX_KEYPOINTS);
        h2d(d_blur, blur[i].data.data(), npix * sizeof(float));
        int n = S.detect(d_blur, w, h, d_kps, opt);
        kps[i].resize(n);
        d2h(kps[i].data(), d_kps, n * sizeof(Keypoint));
        dfree(d_blur);
        dfree(d_kps);
    }
    t.ms[ST_DETECT] = clk.toc();

    // Stage 3: description (A and B)
    std::vector<Keypoint> kept[2];
    std::vector<Descriptor> desc[2];
    clk.tic();
    for (int i = 0; i < 2; i++) {
        const int n = (int)kps[i].size();
        if (n == 0) continue;
        float* d_blur = dalloc<float>(npix);
        Keypoint* d_kps = dalloc<Keypoint>(n);
        Keypoint* d_kept = dalloc<Keypoint>(n);
        Descriptor* d_desc = dalloc<Descriptor>(n);
        h2d(d_blur, blur[i].data.data(), npix * sizeof(float));
        h2d(d_kps, kps[i].data(), n * sizeof(Keypoint));
        int m = S.describe(d_blur, w, h, d_kps, n, d_kept, d_desc, opt);
        kept[i].resize(m);
        desc[i].resize(m);
        d2h(kept[i].data(), d_kept, m * sizeof(Keypoint));
        d2h(desc[i].data(), d_desc, m * sizeof(Descriptor));
        dfree(d_blur);
        dfree(d_kps);
        dfree(d_kept);
        dfree(d_desc);
    }
    t.ms[ST_DESCRIBE] = clk.toc();

    // Stage 4: matching
    std::vector<Match> matches;
    clk.tic();
    const int nA = (int)desc[0].size(), nB = (int)desc[1].size();
    if (nA > 0 && nB > 0) {
        Descriptor* d_descA = dalloc<Descriptor>(nA);
        Descriptor* d_descB = dalloc<Descriptor>(nB);
        Match* d_matches = dalloc<Match>(nA);
        h2d(d_descA, desc[0].data(), nA * sizeof(Descriptor));
        h2d(d_descB, desc[1].data(), nB * sizeof(Descriptor));
        int k = S.match(d_descA, nA, d_descB, nB, d_matches, opt);
        matches.resize(k);
        d2h(matches.data(), d_matches, k * sizeof(Match));
        dfree(d_descA);
        dfree(d_descB);
        dfree(d_matches);
    }
    t.ms[ST_MATCH] = clk.toc();

    // Stage 5: homography
    Homography H{{1, 0, 0, 0, 1, 0, 0, 0, 1}};
    int inliers = 0;
    bool found = false;
    clk.tic();
    if (matches.size() >= 4) {
        const int nm = (int)matches.size();
        Keypoint* d_kpA = dalloc<Keypoint>(nA);
        Keypoint* d_kpB = dalloc<Keypoint>(nB);
        Match* d_matches = dalloc<Match>(nm);
        h2d(d_kpA, kept[0].data(), nA * sizeof(Keypoint));
        h2d(d_kpB, kept[1].data(), nB * sizeof(Keypoint));
        h2d(d_matches, matches.data(), nm * sizeof(Match));
        found = S.homography(d_kpA, nA, d_kpB, nB, d_matches, nm, H, inliers, opt);
        dfree(d_kpA);
        dfree(d_kpB);
        dfree(d_matches);
    }
    t.ms[ST_HOMOGRAPHY] = clk.toc();
    if (!found) H = Homography{{1, 0, 0, 0, 1, 0, 0, 0, 1}};  // same fallback as V0

    // Stage 6: warping + blending
    clk.tic();
    WarpCanvas canvas = make_warp_canvas(H, w, h);
    if (canvas.ok) {
        const size_t nout = (size_t)canvas.W * canvas.H * 3;
        uint8_t* d_A = dalloc<uint8_t>(npix * 3);
        uint8_t* d_B = dalloc<uint8_t>(npix * 3);
        uint8_t* d_out = dalloc<uint8_t>(nout);
        h2d(d_A, A.data.data(), npix * 3);
        h2d(d_B, B.data.data(), npix * 3);
        S.warp(d_A, d_B, w, h, canvas, d_out, opt);
        out.w = canvas.W;
        out.h = canvas.H;
        out.data.resize(nout);
        d2h(out.data.data(), d_out, nout);
        dfree(d_A);
        dfree(d_B);
        dfree(d_out);
    } else {
        if (opt.verbose)
            fprintf(stderr, "Warning: homography gives an invalid or too large canvas, "
                            "output is image A only\n");
        out = A;
    }
    t.ms[ST_WARP] = clk.toc();

    if (opt.verbose)
        print_counts(S.tag, (int)kps[0].size(), (int)kps[1].size(), nA, nB,
                     (int)matches.size(), inliers, found, H);
}
