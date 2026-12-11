/*
 * bench_v1_stage56.cu - timing of the methods compared for stages 5-6 (docs/dhdh_v1_plan.md
 * section 4), on made-up data. Each method is also checked against V0 (exactness).
 * Authors: Duy Hưng
 * External sources: argmax / block sum by shared-memory tree reduction, as in the course
 *                   slides on reduction and M. Harris, "Optimizing Parallel Reduction in CUDA"
 *                   (NVIDIA); written from the description, no code copied.
 *
 * The V1 files are #included, so the bench launches the real V1 kernels; the other methods are
 * bench-only kernels below. Build and run from the repository root (it is one translation unit
 * plus V0):
 *   nvcc -O2 -std=c++17 -Isrc -o build/bench_v1_stage56 tests/bench_v1_stage56.cu \
 *        src/v0/v0_homography.cu src/v0/v0_warp.cu src/helper/ransac_samples.cu src/gpu/gpu_pipeline.cu
 *   ./build/bench_v1_stage56 [runs=20] > results/dhdh/bench.txt
 * Output: a readable table, and one line per measurement:
 *   BENCH,stage,method,case,avg_ms,min_ms,check
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>

#include "v1/v1_homography.cu"
#include "v1/v1_warp.cu"

static int RUNS = 20;

struct Timing {
    double avg = 0, min = 1e30;
};

// Wall time of fn (host + GPU, synchronized), 1 warm-up + RUNS runs. Same as main.cu's V0 clock.
static Timing time_wall(const std::function<void()>& fn) {
    Timing t;
    fn();
    CHECK(cudaDeviceSynchronize());
    for (int r = 0; r < RUNS; r++) {
        auto t0 = std::chrono::high_resolution_clock::now();
        fn();
        CHECK(cudaDeviceSynchronize());
        double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::high_resolution_clock::now() - t0).count();
        t.avg += ms / RUNS;
        t.min = std::min(t.min, ms);
    }
    return t;
}

// GPU time of fn (kernels only) with CUDA events, 1 warm-up + RUNS runs.
static Timing time_events(const std::function<void()>& fn) {
    Timing t;
    GpuClock clk;
    fn();
    CHECK(cudaDeviceSynchronize());
    for (int r = 0; r < RUNS; r++) {
        clk.tic();
        fn();
        double ms = clk.toc();
        t.avg += ms / RUNS;
        t.min = std::min(t.min, ms);
    }
    return t;
}

static void report(const char* stage, const std::string& method, const std::string& cas,
                   const Timing& t, const std::string& check) {
    printf("  %-44s %-22s avg %9.3f ms  min %9.3f ms  %s\n", method.c_str(), cas.c_str(), t.avg,
           t.min, check.c_str());
    printf("BENCH,%s,%s,%s,%.4f,%.4f,%s\n", stage, method.c_str(), cas.c_str(), t.avg, t.min,
           check.c_str());
}

// ---------------------------------------------------------------------------
// Made-up data (same generators as tests/test_v1_stage56.cu)
// ---------------------------------------------------------------------------
static Homography make_h_true(int w) {
    const double a = 2.0 * 3.14159265358979323846 / 180.0;
    return Homography{{std::cos(a), -std::sin(a), 0.35 * w, std::sin(a), std::cos(a), 10.0,
                       1e-5 * 1280.0 / w, 0, 1}};
}

static void make_matches(const Homography& H, int w, int h, int n, double sigma, double outliers,
                         unsigned seed, std::vector<Keypoint>& kpA, std::vector<Keypoint>& kpB,
                         std::vector<Match>& matches) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> ux(0, w - 1), uy(0, h - 1), u01(0, 1);
    std::normal_distribution<double> noise(0, sigma);
    kpA.clear();
    kpB.clear();
    matches.clear();
    for (int i = 0; i < n; i++) {
        double xb = ux(rng), yb = uy(rng), xa, ya;
        map_point(H.h, xb, yb, xa, ya);
        if (u01(rng) < outliers) {
            xa = ux(rng) + 0.35 * w;
            ya = uy(rng);
        } else {
            xa += noise(rng);
            ya += noise(rng);
        }
        kpB.push_back({(float)xb, (float)yb, 1.0f});
        kpA.push_back({(float)xa, (float)ya, 1.0f});
        matches.push_back({i, i, 0});
    }
}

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

template <typename T>
static T* upload(const std::vector<T>& v) {
    T* d = dalloc<T>(v.size());
    h2d(d, v.data(), v.size() * sizeof(T));
    return d;
}

// ---------------------------------------------------------------------------
// Stage 5 methods
// ---------------------------------------------------------------------------

// M5.2: argmax of (count, -it) on the GPU, one block of 1024 threads (RANSAC_ITERS <= 1024).
// key = count << 10 | (1023 - it): the largest key has the largest count, then the smallest it.
__global__ void argmax_kernel(const int* count, int* best_it) {
    __shared__ long long s[1024];
    int t = threadIdx.x;
    s[t] = t < RANSAC_ITERS && count[t] >= 0 ? ((long long)count[t] << 10) | (1023 - t) : -1;
    __syncthreads();
    for (int stride = 512; stride > 0; stride >>= 1) {
        if (t < stride) s[t] = max(s[t], s[t + stride]);
        __syncthreads();
    }
    if (t == 0) *best_it = s[0] < 0 ? -1 : 1023 - (int)(s[0] & 1023);
}

// M5.3: 1 block per hypothesis. Thread 0 solves H, all threads count a slice of the matches,
// block sum in shared memory.
__global__ void ransac_block_kernel(const float4* pts, int n, const int* samples, int* count,
                                    Homography* Hs) {
    __shared__ Homography H;
    __shared__ int ok;
    __shared__ int part[128];
    const int it = blockIdx.x, t = threadIdx.x;
    if (t == 0) {
        double xb[4], yb[4], xa[4], ya[4];
        for (int k = 0; k < 4; k++) {
            float4 p = pts[samples[it * 4 + k]];
            xb[k] = p.x;
            yb[k] = p.y;
            xa[k] = p.z;
            ya[k] = p.w;
        }
        ok = solve_h4(xb, yb, xa, ya, H);
    }
    __syncthreads();
    if (!ok) {
        if (t == 0) count[it] = -1;
        return;
    }
    int c = 0;
    for (int i = t; i < n; i += blockDim.x) {
        float4 p = pts[i];
        c += is_inlier(H.h, p.x, p.y, p.z, p.w);
    }
    part[t] = c;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (t < stride) part[t] += part[t + stride];
        __syncthreads();
    }
    if (t == 0) {
        count[it] = part[0];
        Hs[it] = H;
    }
}

enum Ransac { THREAD_PER_IT_HOST_PICK, THREAD_PER_IT_GPU_PICK, BLOCK_PER_IT_HOST_PICK };

// Stage 5 with the chosen RANSAC method; the rest is the same as v1_homography_dev.
// kernel_ms receives the time of the RANSAC kernel alone (CUDA events).
static bool homography_variant(Ransac method, const Keypoint* d_kpA, int nA, const Keypoint* d_kpB,
                               int nB, const Match* d_matches, int n, Homography& H, int& inliers,
                               float* kernel_ms) {
    H = Homography{{1, 0, 0, 0, 1, 0, 0, 0, 1}};
    inliers = 0;
    std::vector<int> samples;
    make_ransac_samples(n, samples);
    if (samples.empty()) return false;
    int* d_samples = dalloc<int>(samples.size());
    float4* d_pts = dalloc<float4>(n);
    int* d_count = dalloc<int>(RANSAC_ITERS);
    Homography* d_H = dalloc<Homography>(RANSAC_ITERS);
    h2d(d_samples, samples.data(), samples.size() * sizeof(int));
    v1_gather_kernel<<<div_up(n, 256), 256>>>(d_kpA, d_kpB, d_matches, n, d_pts);
    CHECK_LAUNCH();
    GpuClock clk;
    clk.tic();
    if (method == BLOCK_PER_IT_HOST_PICK)
        ransac_block_kernel<<<RANSAC_ITERS, 128>>>(d_pts, n, d_samples, d_count, d_H);
    else
        v1_ransac_kernel<<<div_up(RANSAC_ITERS, V1_RANSAC_BLOCK), V1_RANSAC_BLOCK>>>(
            d_pts, n, d_samples, d_count, d_H);
    CHECK_LAUNCH();
    *kernel_ms = clk.toc();

    int best = -1;
    if (method == THREAD_PER_IT_GPU_PICK) {
        int* d_best = dalloc<int>(1);
        argmax_kernel<<<1, 1024>>>(d_count, d_best);
        CHECK_LAUNCH();
        int it;
        d2h(&it, d_best, sizeof(int));
        if (it >= 0) {
            d2h(&best, d_count + it, sizeof(int));
            d2h(&H, d_H + it, sizeof(Homography));
        }
        dfree(d_best);
    } else {
        std::vector<int> count(RANSAC_ITERS);
        std::vector<Homography> Hs(RANSAC_ITERS);
        d2h(count.data(), d_count, RANSAC_ITERS * sizeof(int));
        d2h(Hs.data(), d_H, RANSAC_ITERS * sizeof(Homography));
        for (int it = 0; it < RANSAC_ITERS; it++)
            if (count[it] > best) {
                best = count[it];
                H = Hs[it];
            }
    }
    dfree(d_samples);
    dfree(d_pts);
    dfree(d_count);
    dfree(d_H);
    if (best < 0) return false;
    inliers = best;
    std::vector<Keypoint> kpA(nA), kpB(nB);
    std::vector<Match> matches(n);
    d2h(kpA.data(), d_kpA, nA * sizeof(Keypoint));
    d2h(kpB.data(), d_kpB, nB * sizeof(Keypoint));
    d2h(matches.data(), d_matches, n * sizeof(Match));
    v0_refit_homography(kpA, kpB, matches, H, inliers);
    return true;
}

static void bench_stage5() {
    printf("\n== Stage 5: RANSAC (%d hypotheses), coordinates of a 1920x1080 image, 40%% outliers\n",
           RANSAC_ITERS);
    for (int n : {500, 1000, 2000}) {
        std::vector<Keypoint> kpA, kpB;
        std::vector<Match> m;
        make_matches(make_h_true(1920), 1920, 1080, n, 0.7, 0.4, 7, kpA, kpB, m);
        const std::string cas = "n=" + std::to_string(n);
        Homography H0;
        int i0;
        Timing t0 = time_wall([&] { v0_homography(kpA, kpB, m, H0, i0); });
        report("5", "M5.0 V0 CPU", cas, t0, "reference");

        Keypoint* dA = upload(kpA);
        Keypoint* dB = upload(kpB);
        Match* dM = upload(m);
        const char* names[3] = {"M5.1 V1 thread/hypothesis, host pick",
                                "M5.2 thread/hypothesis, GPU argmax",
                                "M5.3 block/hypothesis, host pick"};
        for (int k = 0; k < 3; k++) {
            Homography H;
            int inl;
            float kms = 0;
            Timing kern;
            kern.min = 1e30;
            Timing t = time_wall([&] {
                homography_variant((Ransac)k, dA, n, dB, n, dM, n, H, inl, &kms);
                kern.avg += kms / (RUNS + 1);  // includes the warm-up: close enough for a ratio
                kern.min = std::min(kern.min, (double)kms);
            });
            char chk[128];
            snprintf(chk, sizeof chk, "H %s V0, inliers %d (V0 %d), speedup %.1fx",
                     memcmp(H.h, H0.h, sizeof H.h) == 0 ? "==" : "!=", inl, i0, t0.avg / t.avg);
            report("5", names[k], cas, t, chk);
            report("5", std::string(names[k]).substr(0, 4) + " RANSAC kernel only", cas, kern, "");
        }
        if (n == 1000) {  // the V1 function itself, as the pipeline calls it
            Homography H;
            int inl;
            PipelineOptions opt;
            Timing t = time_wall([&] { v1_homography_dev(dA, n, dB, n, dM, n, H, inl, opt); });
            report("5", "v1_homography_dev (pipeline call)", cas, t,
                   memcmp(H.h, H0.h, sizeof H.h) == 0 && inl == i0 ? "== V0" : "!= V0");
        }
        dfree(dA);
        dfree(dB);
        dfree(dM);
    }
}

// ---------------------------------------------------------------------------
// Stage 6 methods
// ---------------------------------------------------------------------------

// M6.3 / M6.4: the same warp written plainly, so nvcc may fuse multiply-adds (FMA), with the
// mapping in Real (double or float). Faster, but not bit-identical to V0.
template <typename Real>
__global__ void warp_plain_kernel(const uint8_t* A, const uint8_t* B, int w, int h, WarpCanvas c,
                                  uint8_t* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= c.W || y >= c.H) return;
    uint8_t* o = out + ((size_t)y * c.W + x) * 3;
    const int ax = x - c.tx, ay = y - c.ty;
    const bool inA = ax >= 0 && ax < w && ay >= 0 && ay < h;
    Real hi[9];
    for (int k = 0; k < 9; k++) hi[k] = (Real)c.Hinv[k];
    Real wz = hi[6] * ax + hi[7] * ay + hi[8];
    Real bx = (hi[0] * ax + hi[1] * ay + hi[2]) / wz;
    Real by = (hi[3] * ax + hi[4] * ay + hi[5]) / wz;
    const bool inB = fabs((double)wz) >= 1e-12 && bx >= 0 && bx <= w - 1 && by >= 0 && by <= h - 1;
    float bpix[3] = {0, 0, 0};
    if (inB) {
        const int bx0 = (int)bx, by0 = (int)by;
        const int bx1 = min(bx0 + 1, w - 1), by1 = min(by0 + 1, h - 1);
        const float fx = (float)(bx - bx0), fy = (float)(by - by0);
        const uint8_t* p00 = B + ((size_t)by0 * w + bx0) * 3;
        const uint8_t* p01 = B + ((size_t)by0 * w + bx1) * 3;
        const uint8_t* p10 = B + ((size_t)by1 * w + bx0) * 3;
        const uint8_t* p11 = B + ((size_t)by1 * w + bx1) * 3;
        for (int k = 0; k < 3; k++)
            bpix[k] = (1 - fy) * ((1 - fx) * p00[k] + fx * p01[k]) +
                      fy * ((1 - fx) * p10[k] + fx * p11[k]);
    }
    if (inA && inB) {
        float alpha = c.ovl_width > 0 ? (float)((c.ovl_right - x) / c.ovl_width) : 1.0f;
        alpha = fminf(1.0f, fmaxf(0.0f, alpha));
        const uint8_t* a = A + ((size_t)ay * w + ax) * 3;
        for (int k = 0; k < 3; k++) o[k] = to_u8(alpha * a[k] + (1 - alpha) * bpix[k]);
    } else if (inA) {
        const uint8_t* a = A + ((size_t)ay * w + ax) * 3;
        o[0] = a[0];
        o[1] = a[1];
        o[2] = a[2];
    } else if (inB) {
        for (int k = 0; k < 3; k++) o[k] = to_u8(bpix[k]);
    } else {
        o[0] = o[1] = o[2] = 0;
    }
}

// "bytes differing / max diff" of a device panorama vs V0's.
static std::string diff_vs(const ImageRGB& ref, const uint8_t* d_out) {
    std::vector<uint8_t> out(ref.data.size());
    CHECK(cudaMemcpy(out.data(), d_out, out.size(), cudaMemcpyDeviceToHost));
    size_t nd = 0;
    int md = 0;
    for (size_t i = 0; i < out.size(); i++) {
        int d = std::abs((int)out[i] - (int)ref.data[i]);
        nd += d != 0;
        md = std::max(md, d);
    }
    char s[96];
    snprintf(s, sizeof s, "vs V0: %zu bytes differ (%.4f%%), max %d", nd,
             100.0 * nd / out.size(), md);
    return s;
}

static void bench_stage6() {
    printf("\n== Stage 6: warp + blend, made-up images, H = 2 deg rotation + 35%% shift\n");
    const int sizes[3][2] = {{1280, 720}, {1920, 1080}, {3840, 2160}};
    for (auto& sz : sizes) {
        const int w = sz[0], h = sz[1];
        const std::string cas = std::to_string(w) + "x" + std::to_string(h);
        ImageRGB A = make_image(w, h, 1), B = make_image(w, h, 2), ref;
        const Homography H = make_h_true(w);
        Timing t0 = time_wall([&] { v0_warp_blend(A, B, H, ref); });
        report("6", "M6.0 V0 CPU", cas, t0, "reference");

        WarpCanvas c = make_warp_canvas(H, w, h);
        const size_t npix = (size_t)w * h * 3, nout = (size_t)c.W * c.H * 3;
        uint8_t* dA = upload(A.data);
        uint8_t* dB = upload(B.data);
        uint8_t* dOut = dalloc<uint8_t>(nout);

        // The GPU clocks down during the long V0 run: spin it up first, or the first shape
        // measured (32x8) looks slower than it is.
        for (int r = 0; r < 50; r++)
            v1_warp_kernel<<<dim3(div_up(c.W, 32), div_up(c.H, 8)), V1_WARP_BLOCK>>>(dA, dB, w, h, c, dOut);
        CHECK(cudaDeviceSynchronize());
        const int shapes[5][2] = {{32, 8}, {16, 16}, {32, 32}, {64, 4}, {128, 2}};
        for (auto& s : shapes) {
            dim3 blk(s[0], s[1]), grid(div_up(c.W, s[0]), div_up(c.H, s[1]));
            Timing t = time_events([&] {
                v1_warp_kernel<<<grid, blk>>>(dA, dB, w, h, c, dOut);
                CHECK_LAUNCH();
            });
            char name[64];
            snprintf(name, sizeof name, "%s exact, block %dx%d", s[0] == 32 && s[1] == 8 ? "M6.1 V1" : "M6.2",
                     s[0], s[1]);
            report("6", name, cas, t, diff_vs(ref, dOut) + ", kernel speedup " +
                                          std::to_string(t0.avg / t.avg).substr(0, 6) + "x");
        }
        dim3 grid(div_up(c.W, 32), div_up(c.H, 8));
        Timing td = time_events([&] {
            warp_plain_kernel<double><<<grid, V1_WARP_BLOCK>>>(dA, dB, w, h, c, dOut);
            CHECK_LAUNCH();
        });
        report("6", "M6.3 double mapping, FMA allowed", cas, td, diff_vs(ref, dOut));
        Timing tf = time_events([&] {
            warp_plain_kernel<float><<<grid, V1_WARP_BLOCK>>>(dA, dB, w, h, c, dOut);
            CHECK_LAUNCH();
        });
        report("6", "M6.4 float mapping, FMA allowed", cas, tf, diff_vs(ref, dOut));

        // The copies V1's round trip makes around stage 6 (A and B up, panorama down), with
        // pageable memory (V1) and with pinned memory (what V4 adds).
        std::vector<uint8_t> host_out(nout);
        Timing tp = time_events([&] {
            CHECK(cudaMemcpy(dA, A.data.data(), npix, cudaMemcpyHostToDevice));
            CHECK(cudaMemcpy(dB, B.data.data(), npix, cudaMemcpyHostToDevice));
            CHECK(cudaMemcpy(host_out.data(), dOut, nout, cudaMemcpyDeviceToHost));
        });
        report("6", "copies A,B up + panorama down, pageable", cas, tp, "");
        uint8_t* pin;
        CHECK(cudaMallocHost(&pin, 2 * npix + nout));
        memcpy(pin, A.data.data(), npix);
        memcpy(pin + npix, B.data.data(), npix);
        Timing tq = time_events([&] {
            CHECK(cudaMemcpy(dA, pin, npix, cudaMemcpyHostToDevice));
            CHECK(cudaMemcpy(dB, pin + npix, npix, cudaMemcpyHostToDevice));
            CHECK(cudaMemcpy(pin + 2 * npix, dOut, nout, cudaMemcpyDeviceToHost));
        });
        report("6", "copies A,B up + panorama down, pinned", cas, tq, "");
        CHECK(cudaFreeHost(pin));
        dfree(dA);
        dfree(dB);
        dfree(dOut);
    }
}

int main(int argc, char** argv) {
    if (argc > 1) RUNS = std::max(1, atoi(argv[1]));
    print_gpu_name();
    printf("Runs: %d (+1 warm-up). Wall = host clock incl. copies; kernel = CUDA events.\n", RUNS);
    bench_stage5();
    bench_stage6();
    return 0;
}
