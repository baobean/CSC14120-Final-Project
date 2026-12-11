/*
 * test_v1_stage56.cu - GPU tests of V1 stages 5-6 against V0, on made-up data (no images).
 * Authors: Duy Hưng
 * External sources: none
 *
 * The target is "same as V0 bit for bit": same H, same inliers, same panorama bytes
 * (docs/dhdh_v1_plan.md section 3). Needs a GPU. Build and run from the repository root:
 *   nvcc -O2 -std=c++17 -Isrc -o build/test_v1_stage56 tests/test_v1_stage56.cu \
 *        src/v0/v0_homography.cu src/v0/v0_warp.cu src/helper/ransac_samples.cu \
 *        src/v1/v1_homography.cu src/v1/v1_warp.cu src/gpu/gpu_pipeline.cu
 *   ./build/test_v1_stage56
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "helper/cuda_utils.cuh"
#include "helper/homography_math.cuh"
#include "v0/v0.cuh"
#include "v1/v1.cuh"

static int failures = 0;

static void check(bool ok, const char* name, const char* detail = "") {
    printf("[%s] %s%s%s\n", ok ? "PASS" : "FAIL", name, detail[0] ? "  " : "", detail);
    if (!ok) failures++;
}

static const double PI = 3.14159265358979323846;

// Same synthetic H as tests/test_homography.cpp: shift 35% of w, 2 degrees, a small perspective.
static Homography make_h_true(int w) {
    const double a = 2.0 * PI / 180.0;
    return Homography{{std::cos(a), -std::sin(a), 0.35 * w, std::sin(a), std::cos(a), 10.0,
                       1e-5 * 1280.0 / w, 0, 1}};
}

// n matches: B spread over the image, A = H(B) + noise; a fraction `outliers` is random.
static void make_matches(const Homography& H, int w, int h, int n, double sigma, double outliers,
                         unsigned seed, std::vector<Keypoint>& kpA, std::vector<Keypoint>& kpB,
                         std::vector<Match>& matches) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> ux(0, w - 1), uy(0, h - 1), u01(0, 1);
    std::normal_distribution<double> noise(0, sigma > 0 ? sigma : 1);
    kpA.clear();
    kpB.clear();
    matches.clear();
    for (int i = 0; i < n; i++) {
        double xb = ux(rng), yb = uy(rng), xa, ya;
        map_point(H.h, xb, yb, xa, ya);
        if (u01(rng) < outliers) {
            xa = ux(rng) + 0.35 * w;
            ya = uy(rng);
        } else if (sigma > 0) {
            xa += noise(rng);
            ya += noise(rng);
        }
        kpB.push_back({(float)xb, (float)yb, 1.0f});
        kpA.push_back({(float)xa, (float)ya, 1.0f});
        matches.push_back({i, i, 0});
    }
}

template <typename T>
static T* upload(const std::vector<T>& v) {
    T* d = dalloc<T>(v.size());
    h2d(d, v.data(), v.size() * sizeof(T));
    return d;
}

// V1 stage 5 on host vectors: upload, run, free.
static bool run_v1_homography(const std::vector<Keypoint>& kpA, const std::vector<Keypoint>& kpB,
                              const std::vector<Match>& matches, Homography& H, int& inliers) {
    Keypoint* dA = upload(kpA);
    Keypoint* dB = upload(kpB);
    Match* dM = upload(matches);
    PipelineOptions opt;
    bool ok = v1_homography_dev(dA, (int)kpA.size(), dB, (int)kpB.size(), dM, (int)matches.size(),
                                H, inliers, opt);
    dfree(dA);
    dfree(dB);
    dfree(dM);
    return ok;
}

// Stage 5 case: V1 must return the same flag, the same H bit for bit and the same inliers as V0.
static void compare_homography(const char* name, const std::vector<Keypoint>& kpA,
                               const std::vector<Keypoint>& kpB, const std::vector<Match>& m) {
    Homography H0, H1;
    int i0 = -1, i1 = -2;
    bool ok0 = v0_homography(kpA, kpB, m, H0, i0);
    bool ok1 = run_v1_homography(kpA, kpB, m, H1, i1);
    bool finite = true;
    for (double v : H1.h) finite = finite && std::isfinite(v);
    char detail[160];
    snprintf(detail, sizeof detail, "(found V0 %d V1 %d, inliers V0 %d V1 %d, H %s)", ok0, ok1, i0,
             i1, memcmp(H0.h, H1.h, sizeof H0.h) == 0 ? "bit-identical" : "DIFFERENT");
    check(ok0 == ok1 && i0 == i1 && finite && memcmp(H0.h, H1.h, sizeof H0.h) == 0, name, detail);
}

// Pseudo-random image with smooth and sharp parts, so bilinear sampling is exercised.
static ImageRGB make_image(int w, int h, unsigned seed) {
    ImageRGB im;
    im.w = w;
    im.h = h;
    im.data.resize((size_t)w * h * 3);
    std::mt19937 rng(seed);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            for (int c = 0; c < 3; c++)
                im.data[((size_t)y * w + x) * 3 + c] =
                    (uint8_t)((x * (c + 1) + y * 3 + (rng() % 32)) & 255);
    return im;
}

// Stage 6 case: V1 output must be V0's byte for byte.
static void compare_warp(const char* name, const ImageRGB& A, const ImageRGB& B,
                         const Homography& H) {
    ImageRGB out0;
    v0_warp_blend(A, B, H, out0);
    WarpCanvas canvas = make_warp_canvas(H, A.w, A.h);
    if (!canvas.ok) {
        check(false, name, "(canvas not ok: bad test H)");
        return;
    }
    const size_t nout = (size_t)canvas.W * canvas.H * 3;
    uint8_t* dA = upload(A.data);
    uint8_t* dB = upload(B.data);
    uint8_t* dOut = dalloc<uint8_t>(nout);
    CHECK(cudaMemset(dOut, 0x7F, nout));  // garbage: every pixel must be written
    PipelineOptions opt;
    v1_warp_blend_dev(dA, dB, A.w, A.h, canvas, dOut, opt);
    std::vector<uint8_t> out1(nout);
    d2h(out1.data(), dOut, nout);
    dfree(dA);
    dfree(dB);
    dfree(dOut);
    size_t ndiff = 0;
    int maxd = 0;
    bool same_size = out0.w == canvas.W && out0.h == canvas.H;
    if (same_size)
        for (size_t i = 0; i < nout; i++) {
            int d = std::abs((int)out0.data[i] - (int)out1[i]);
            ndiff += d != 0;
            maxd = std::max(maxd, d);
        }
    char detail[160];
    snprintf(detail, sizeof detail, "(canvas %dx%d, bytes differing %zu, max diff %d)", canvas.W,
             canvas.H, ndiff, maxd);
    check(same_size && ndiff == 0, name, detail);
}

// T1: the shared math gives the same bits on the device as on the host.
__global__ void t1_kernel(const double* in, int n, double* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double* p = in + (size_t)i * 16;  // 4 pairs (xb, yb, xa, ya)
    double xb[4], yb[4], xa[4], ya[4];
    for (int k = 0; k < 4; k++) {
        xb[k] = p[4 * k];
        yb[k] = p[4 * k + 1];
        xa[k] = p[4 * k + 2];
        ya[k] = p[4 * k + 3];
    }
    Homography H;
    double* o = out + (size_t)i * 12;
    o[11] = solve_h4(xb, yb, xa, ya, H) ? 1 : 0;
    for (int k = 0; k < 9; k++) o[k] = H.h[k];
    if (!map_point(H.h, p[0] + 0.37, p[1] - 0.91, o[9], o[10])) o[9] = o[10] = -1;
}

static void test_shared_math() {
    const int n = 10000;
    std::mt19937 rng(1);
    std::uniform_real_distribution<double> u(0, 3840);
    std::vector<double> in((size_t)n * 16), out0((size_t)n * 12, 0), out1((size_t)n * 12);
    for (auto& v : in) v = u(rng);
    for (int i = 0; i < n; i++) {
        const double* p = &in[(size_t)i * 16];
        double xb[4], yb[4], xa[4], ya[4];
        for (int k = 0; k < 4; k++) {
            xb[k] = p[4 * k];
            yb[k] = p[4 * k + 1];
            xa[k] = p[4 * k + 2];
            ya[k] = p[4 * k + 3];
        }
        Homography H;
        double* o = &out0[(size_t)i * 12];
        o[11] = solve_h4(xb, yb, xa, ya, H) ? 1 : 0;
        for (int k = 0; k < 9; k++) o[k] = H.h[k];
        if (!map_point(H.h, p[0] + 0.37, p[1] - 0.91, o[9], o[10])) o[9] = o[10] = -1;
    }
    double* d_in = upload(in);
    double* d_out = dalloc<double>(out1.size());
    t1_kernel<<<div_up(n, 128), 128>>>(d_in, n, d_out);
    CHECK_LAUNCH();
    d2h(out1.data(), d_out, out1.size() * sizeof(double));
    dfree(d_in);
    dfree(d_out);
    int bad = 0;
    for (int i = 0; i < n; i++)  // H of a failed solve is garbage on both sides: compare the flag only
        if (out0[i * 12 + 11] != out1[i * 12 + 11] ||
            (out0[i * 12 + 11] && memcmp(&out0[i * 12], &out1[i * 12], 11 * sizeof(double))))
            bad++;
    char detail[64];
    snprintf(detail, sizeof detail, "(%d of %d differ)", bad, n);
    check(bad == 0, "T1 solve_h4 + map_point: device == host bit for bit, 10000 random samples",
          detail);
}

int main() {
    print_gpu_name();

    test_shared_math();

    std::vector<Keypoint> kpA, kpB;
    std::vector<Match> m;

    // T2: noisy inliers + 40% outliers, the 2 extreme sizes.
    make_matches(make_h_true(1280), 1280, 720, 1000, 0.7, 0.4, 7, kpA, kpB, m);
    compare_homography("T2 1280x720, 1000 matches, noise 0.7 px, 40% outliers", kpA, kpB, m);
    make_matches(make_h_true(3840), 3840, 2160, 1000, 0.7, 0.4, 7, kpA, kpB, m);
    compare_homography("T2 3840x2160, 1000 matches, noise 0.7 px, 40% outliers", kpA, kpB, m);

    // T3: exact points: every sample ties at n inliers, the first one wins.
    make_matches(make_h_true(1280), 1280, 720, 200, 0.0, 0.0, 5, kpA, kpB, m);
    compare_homography("T3 exact points, 200 matches", kpA, kpB, m);

    // T4: collinear points: every sample is degenerate -> no H (V0 returns false).
    kpA.clear(); kpB.clear(); m.clear();
    for (int i = 0; i < 50; i++) {
        kpB.push_back({(float)(10 * i), (float)(5 * i), 1});
        kpA.push_back({(float)(10 * i + 400), (float)(5 * i), 1});
        m.push_back({i, i, 0});
    }
    compare_homography("T4 collinear points (degenerate samples)", kpA, kpB, m);

    // T5: the smallest and the largest match counts.
    make_matches(make_h_true(1280), 1280, 720, 4, 0.5, 0.0, 9, kpA, kpB, m);
    compare_homography("T5 exactly 4 matches", kpA, kpB, m);
    make_matches(make_h_true(1920), 1920, 1080, MAX_KEYPOINTS, 1.0, 0.5, 11, kpA, kpB, m);
    compare_homography("T5 2000 matches, 50% outliers", kpA, kpB, m);
    {
        std::vector<Match> few = {{0, 0, 0}, {1, 1, 0}, {2, 2, 0}};
        compare_homography("T5 3 matches: no H", kpA, kpB, few);
    }

    // T6: tie between 2 groups of 40 exact matches with different H: the earliest iteration's
    //     group must win, so V1 refits the same group as V0.
    {
        std::vector<Keypoint> a1, b1, a2, b2;
        std::vector<Match> m1, m2;
        Homography Hs = {{1, 0, 300, 0, 1, 20, 0, 0, 1}};
        make_matches(make_h_true(1280), 1280, 720, 40, 0.0, 0.0, 21, a1, b1, m1);
        make_matches(Hs, 1280, 720, 40, 0.0, 0.0, 22, a2, b2, m2);
        kpA = a1; kpB = b1; m = m1;
        for (int i = 0; i < 40; i++) {
            kpA.push_back(a2[i]);
            kpB.push_back(b2[i]);
            m.push_back({40 + i, 40 + i, 0});
        }
        compare_homography("T6 tie between 2 groups of 40: earliest iteration wins", kpA, kpB, m);
    }

    // T7-T9: warp + blend.
    {
        ImageRGB A = make_image(64, 48, 1);
        compare_warp("T7 identity H, B = A", A, A, Homography{{1, 0, 0, 0, 1, 0, 0, 0, 1}});
        ImageRGB a = make_image(100, 50, 2), b = make_image(100, 50, 3);
        compare_warp("T8 shift 40 px", a, b, Homography{{1, 0, 40, 0, 1, 0, 0, 0, 1}});
        ImageRGB A2 = make_image(333, 187, 4), B2 = make_image(333, 187, 5);
        compare_warp("T8 rotation 2 deg + perspective, odd size 333x187", A2, B2, make_h_true(333));
        ImageRGB A3 = make_image(1280, 720, 6), B3 = make_image(1280, 720, 7);
        compare_warp("T8 rotation 2 deg + perspective, 1280x720", A3, B3, make_h_true(1280));
        const double a5 = -3.0 * PI / 180.0;
        Homography Hneg = {{std::cos(a5), -std::sin(a5), -250, std::sin(a5), std::cos(a5), -40,
                            -2e-5, 1e-5, 1}};
        compare_warp("T9 B left of and above A (negative offsets)", A2, B2, Hneg);
    }

    // T10: no device memory leak over 30 calls of each stage.
    {
        make_matches(make_h_true(1280), 1280, 720, 1000, 0.7, 0.4, 7, kpA, kpB, m);
        ImageRGB A = make_image(1280, 720, 6);
        Homography H = make_h_true(1280);
        WarpCanvas canvas = make_warp_canvas(H, A.w, A.h);
        uint8_t* dA = upload(A.data);
        uint8_t* dOut = dalloc<uint8_t>((size_t)canvas.W * canvas.H * 3);
        PipelineOptions opt;
        Homography Hx;
        int inl;
        run_v1_homography(kpA, kpB, m, Hx, inl);  // a first call may allocate static buffers
        v1_warp_blend_dev(dA, dA, A.w, A.h, canvas, dOut, opt);
        CHECK(cudaDeviceSynchronize());
        size_t free0, free1, total;
        CHECK(cudaMemGetInfo(&free0, &total));
        for (int i = 0; i < 30; i++) {
            run_v1_homography(kpA, kpB, m, Hx, inl);
            v1_warp_blend_dev(dA, dA, A.w, A.h, canvas, dOut, opt);
        }
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemGetInfo(&free1, &total));
        dfree(dA);
        dfree(dOut);
        char detail[64];
        snprintf(detail, sizeof detail, "(free memory change %lld bytes)",
                 (long long)free1 - (long long)free0);
        check(free1 == free0, "T10 no device memory leak over 30 calls of stages 5 and 6", detail);
    }

    printf("\n%s (%d failed)\n", failures == 0 ? "ALL PASSED" : "SOME TESTS FAILED", failures);
    return failures == 0 ? 0 : 1;
}
