/*
 * v1_detect.cu - V1 stage 2: Sobel + Harris + 3x3 NMS + top K, 1 thread per pixel.
 * Authors: Đỗ Bảo
 * External sources: bitonic sort from K. E. Batcher, "Sorting networks and their
 *                   applications", AFIPS 1968, in the usual "one kernel launch per (k, j)
 *                   step" form (e.g. the bitonic sort chapter of the CUDA samples and
 *                   course slides on sorting); written from the description, no code copied.
 *                   __fmul_rn / __fadd_rn / __fsub_rn: CUDA Math API, single precision
 *                   intrinsics (they are never fused into an FMA).
 *
 * Steps (2D blocks of 32x8, one thread per pixel, global memory only):
 *   1. v1_sobel_kernel        blur -> Ix, Iy                       (3x3, clamped border)
 *   2. v1_products_kernel     Ix, Iy -> Ix^2, Iy^2, IxIy
 *   3. v1_boxsum_row_kernel   5 sums along x of the 3 products     (clamped border)
 *   4. v1_boxsum_col_kernel   5 sums along y of the row sums       (clamped border)
 *   5. v1_harris_r_kernel     R = det - HARRIS_K * tr^2
 *   6. v1_nms_kernel          strict 3x3 maxima with R > 0 -> one 64-bit key each,
 *                             appended with atomicAdd (random order)
 *   7. v1_bitonic_step_kernel our own sort of the keys (no Thrust, EMERGENCY_PLAN.md decision 9)
 *   8. v1_decode_kernel       first min(count, MAX_KEYPOINTS) keys -> d_kps
 * Only the candidate count crosses to the host (one d2h of an int).
 *
 * The sort key gives back exactly V0's order (score high -> low, then y, then x):
 *     key = (~bits(R) << 32) | (y << 16) | x
 * R > 0 here, and for positive floats the bit pattern grows with the value, so ~bits(R)
 * sorts "high score first". (y, x) are unique, so all keys are different and the order
 * is fully fixed, whatever order the atomics produced.
 *
 * Same R as V0, bit for bit: every multiply-add uses the _rn intrinsics (no FMA), in V0's
 * order. The products in step 2 are stored before they are summed, as in V0.
 */
#include "v1/v1.cuh"
#include "helper/cuda_utils.cuh"

typedef unsigned long long u64;

static const dim3 V1_BLOCK(32, 8);
static const int SORT_BLOCK = 256;

__device__ __forceinline__ int clampd(int v, int lo, int hi) { return min(max(v, lo), hi); }

// Same expressions as v0_sobel:
//   gx = (up[xr] + 2 mid[xr] + down[xr]) - (up[xl] + 2 mid[xl] + down[xl])
//   gy = (down[xl] + 2 down[x] + down[xr]) - (up[xl] + 2 up[x] + up[xr])
__global__ void v1_sobel_kernel(const float* in, int w, int h, float* Ix, float* Iy) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const float* up = in + (size_t)clampd(y - 1, 0, h - 1) * w;
    const float* mid = in + (size_t)y * w;
    const float* down = in + (size_t)clampd(y + 1, 0, h - 1) * w;
    int xl = clampd(x - 1, 0, w - 1);
    int xr = clampd(x + 1, 0, w - 1);
    float a = __fadd_rn(__fadd_rn(up[xr], __fmul_rn(2.0f, mid[xr])), down[xr]);
    float b = __fadd_rn(__fadd_rn(up[xl], __fmul_rn(2.0f, mid[xl])), down[xl]);
    float c = __fadd_rn(__fadd_rn(down[xl], __fmul_rn(2.0f, down[x])), down[xr]);
    float d = __fadd_rn(__fadd_rn(up[xl], __fmul_rn(2.0f, up[x])), up[xr]);
    size_t i = (size_t)y * w + x;
    Ix[i] = __fsub_rn(a, b);
    Iy[i] = __fsub_rn(c, d);
}

__global__ void v1_products_kernel(const float* Ix, const float* Iy, int w, int h, float* xx,
                                   float* yy, float* xy) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    size_t i = (size_t)y * w + x;
    float gx = Ix[i], gy = Iy[i];
    xx[i] = __fmul_rn(gx, gx);
    yy[i] = __fmul_rn(gy, gy);
    xy[i] = __fmul_rn(gx, gy);
}

// Box sum, row pass, for the 3 products at once (same as box_sum in v0_detect.cu).
__global__ void v1_boxsum_row_kernel(const float* xx, const float* yy, const float* xy, int w,
                                     int h, float* rxx, float* ryy, float* rxy) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const int r = HARRIS_WIN / 2;
    const size_t row = (size_t)y * w;
    float sxx = 0.0f, syy = 0.0f, sxy = 0.0f;
    for (int i = -r; i <= r; i++) {
        size_t j = row + clampd(x + i, 0, w - 1);
        sxx = __fadd_rn(sxx, xx[j]);
        syy = __fadd_rn(syy, yy[j]);
        sxy = __fadd_rn(sxy, xy[j]);
    }
    rxx[row + x] = sxx;
    ryy[row + x] = syy;
    rxy[row + x] = sxy;
}

// Box sum, column pass of the row sums.
__global__ void v1_boxsum_col_kernel(const float* rxx, const float* ryy, const float* rxy, int w,
                                     int h, float* sxx, float* syy, float* sxy) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const int r = HARRIS_WIN / 2;
    float a = 0.0f, b = 0.0f, c = 0.0f;
    for (int i = -r; i <= r; i++) {
        size_t j = (size_t)clampd(y + i, 0, h - 1) * w + x;
        a = __fadd_rn(a, rxx[j]);
        b = __fadd_rn(b, ryy[j]);
        c = __fadd_rn(c, rxy[j]);
    }
    size_t i = (size_t)y * w + x;
    sxx[i] = a;
    syy[i] = b;
    sxy[i] = c;
}

// V0: det = sxx * syy - sxy * sxy; tr = sxx + syy; R = det - HARRIS_K * tr * tr.
__global__ void v1_harris_r_kernel(const float* sxx, const float* syy, const float* sxy, int w,
                                   int h, float* R) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    size_t i = (size_t)y * w + x;
    float det = __fsub_rn(__fmul_rn(sxx[i], syy[i]), __fmul_rn(sxy[i], sxy[i]));
    float tr = __fadd_rn(sxx[i], syy[i]);
    R[i] = __fsub_rn(det, __fmul_rn(__fmul_rn(HARRIS_K, tr), tr));
}

// Strict 3x3 maximum with R > 0, 1-pixel border skipped (same test as v0_detect).
__global__ void v1_nms_kernel(const float* R, int w, int h, u64* keys, unsigned* count,
                              unsigned cap) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < 1 || y < 1 || x >= w - 1 || y >= h - 1) return;
    float v = R[(size_t)y * w + x];
    if (v <= 0.0f) return;
    for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++) {
            if (dx == 0 && dy == 0) continue;
            if (R[(size_t)(y + dy) * w + (x + dx)] >= v) return;
        }
    unsigned pos = atomicAdd(count, 1u);
    if (pos < cap)
        keys[pos] = ((u64)(~__float_as_uint(v)) << 32) | ((u64)y << 16) | (u64)x;
}

// One step (k, j) of the bitonic sorting network, ascending overall. Thread i compares
// element i with element i ^ j; the pair is sorted up if bit k of i is 0, down otherwise.
__global__ void v1_bitonic_step_kernel(u64* keys, unsigned n, unsigned j, unsigned k) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned l = i ^ j;
    if (l <= i) return;  // each pair is handled once, by its lower index
    u64 a = keys[i], b = keys[l];
    bool up = (i & k) == 0;
    if (up ? (a > b) : (a < b)) {
        keys[i] = b;
        keys[l] = a;
    }
}

__global__ void v1_decode_kernel(const u64* keys, int n, Keypoint* kps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    u64 key = keys[i];
    Keypoint p;
    p.x = (float)(unsigned)(key & 0xFFFFu);
    p.y = (float)(unsigned)((key >> 16) & 0xFFFFu);
    p.score = __uint_as_float(~(unsigned)(key >> 32));
    kps[i] = p;
}

static unsigned next_pow2(size_t v) {
    unsigned p = 1;
    while (p < v) p <<= 1;
    return p;
}

int v1_select_keypoints(const float* d_R, int w, int h, Keypoint* d_kps) {
    if (w > 0xFFFF || h > 0xFFFF) {
        fprintf(stderr, "v1_select_keypoints: image too large for the 16-bit x/y of the key\n");
        exit(EXIT_FAILURE);
    }
    // Two strict 3x3 maxima are never neighbours, so there are at most ~w*h/4 of them.
    // A power of 2 capacity leaves room for the padding of the sort.
    const unsigned cap = next_pow2((size_t)w * h / 4 + 1);
    u64* d_keys = dalloc<u64>(cap);
    unsigned* d_count = dalloc<unsigned>(1);
    CHECK(cudaMemset(d_count, 0, sizeof(unsigned)));

    dim3 grid(div_up(w, V1_BLOCK.x), div_up(h, V1_BLOCK.y));
    v1_nms_kernel<<<grid, V1_BLOCK>>>(d_R, w, h, d_keys, d_count, cap);
    CHECK_LAUNCH();

    unsigned count = 0;
    d2h(&count, d_count, sizeof(unsigned));  // waits for the NMS kernel
    if (count > cap) count = cap;            // cannot happen (see above); just in case
    int nk = 0;
    if (count > 0) {
        // Pad to a power of 2 with the largest key (all bytes 0xFF): padding sorts last.
        const unsigned n = next_pow2(count);
        if (n > count) CHECK(cudaMemset(d_keys + count, 0xFF, (size_t)(n - count) * sizeof(u64)));
        const int blocks = div_up((int)n, SORT_BLOCK);
        for (unsigned k = 2; k <= n; k <<= 1)
            for (unsigned j = k >> 1; j > 0; j >>= 1) {
                v1_bitonic_step_kernel<<<blocks, SORT_BLOCK>>>(d_keys, n, j, k);
                CHECK_LAUNCH();
            }
        nk = (int)(count < (unsigned)MAX_KEYPOINTS ? count : (unsigned)MAX_KEYPOINTS);
        v1_decode_kernel<<<div_up(nk, SORT_BLOCK), SORT_BLOCK>>>(d_keys, nk, d_kps);
        CHECK_LAUNCH();
    }
    dfree(d_keys);
    dfree(d_count);
    return nk;
}

int v1_detect_dev(const float* d_blur, int w, int h, Keypoint* d_kps, const PipelineOptions& opt) {
    (void)opt;
    const size_t n = (size_t)w * h;
    dim3 grid(div_up(w, V1_BLOCK.x), div_up(h, V1_BLOCK.y));

    float* d_Ix = dalloc<float>(n);
    float* d_Iy = dalloc<float>(n);
    float* d_p[3] = {dalloc<float>(n), dalloc<float>(n), dalloc<float>(n)};  // xx, yy, xy
    float* d_r[3] = {dalloc<float>(n), dalloc<float>(n), dalloc<float>(n)};  // row sums
    float* d_R = dalloc<float>(n);

    v1_sobel_kernel<<<grid, V1_BLOCK>>>(d_blur, w, h, d_Ix, d_Iy);
    CHECK_LAUNCH();
    v1_products_kernel<<<grid, V1_BLOCK>>>(d_Ix, d_Iy, w, h, d_p[0], d_p[1], d_p[2]);
    CHECK_LAUNCH();
    v1_boxsum_row_kernel<<<grid, V1_BLOCK>>>(d_p[0], d_p[1], d_p[2], w, h, d_r[0], d_r[1],
                                             d_r[2]);
    CHECK_LAUNCH();
    // The products are not needed any more: the window sums go into their buffers.
    v1_boxsum_col_kernel<<<grid, V1_BLOCK>>>(d_r[0], d_r[1], d_r[2], w, h, d_p[0], d_p[1],
                                             d_p[2]);
    CHECK_LAUNCH();
    v1_harris_r_kernel<<<grid, V1_BLOCK>>>(d_p[0], d_p[1], d_p[2], w, h, d_R);
    CHECK_LAUNCH();

    int nk = v1_select_keypoints(d_R, w, h, d_kps);

    dfree(d_Ix);
    dfree(d_Iy);
    for (int c = 0; c < 3; c++) {
        dfree(d_p[c]);
        dfree(d_r[c]);
    }
    dfree(d_R);
    return nk;
}
