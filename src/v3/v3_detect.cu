/*
 * v3_detect.cu - V3 stage 2: Sobel + Harris window sums from shared-memory tiles + halo.
 * Authors: Đỗ Bảo
 * External sources: same as v3_preprocess.cu (tiled stencil with halo, Kirk & Hwu ch. 7).
 *
 * Idea (the same as the blur): V1 reads every input pixel many times from global memory
 * (Sobel: 8 reads per pixel; Harris: 5 + 5 reads of 3 arrays, through 4 kernels and 6
 * temporary images). Here each block of 32x8 threads loads its tile + halo once into
 * shared memory and does all the arithmetic from there:
 *   v3_sobel_kernel   tile of the blurred image + 1-pixel halo -> Ix, Iy
 *   v3_harris_kernel  tile of Ix, Iy + 2-pixel halo -> the 3 products in shared memory ->
 *                     row sums in shared memory -> column sums -> R.  One kernel instead of
 *                     V1's products, row-sum, column-sum and R kernels, and no temporaries
 *                     in global memory.
 *   NMS + sort + top K: V1's (v1_select_keypoints), not the idea of this version.
 *
 * Every halo element is loaded with clamped coordinates, so tile[r][c] holds exactly the
 * value V0 reads after clamping, and the sums run in V0's order (row sums, then column
 * sums, offsets -2..2). With the _rn intrinsics, R is identical to V0 and V1.
 */
#include "v3/v3.cuh"
#include "helper/cuda_utils.cuh"

#define V3_TW 32
#define V3_TH 8
#define V3_HR (HARRIS_WIN / 2)  // 2

__global__ void v3_sobel_kernel(const float* in, int w, int h, float* Ix, float* Iy) {
    __shared__ float t[V3_TH + 2][V3_TW + 2];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int x0 = blockIdx.x * V3_TW, y0 = blockIdx.y * V3_TH;

    // t[r][c] = in(clamp(x0 + c - 1), clamp(y0 + r - 1)); 10 x 34 elements, 256 threads.
    for (int i = ty * V3_TW + tx; i < (V3_TH + 2) * (V3_TW + 2); i += V3_TW * V3_TH) {
        int r = i / (V3_TW + 2), c = i % (V3_TW + 2);
        int gy = min(max(y0 + r - 1, 0), h - 1);
        int gx = min(max(x0 + c - 1, 0), w - 1);
        t[r][c] = in[(size_t)gy * w + gx];
    }
    __syncthreads();

    const int x = x0 + tx, y = y0 + ty;
    if (x >= w || y >= h) return;
    // up = row ty, mid = row ty + 1, down = row ty + 2; xl = col tx, x = tx + 1, xr = tx + 2.
    const float* up = t[ty];
    const float* mid = t[ty + 1];
    const float* down = t[ty + 2];
    const int xl = tx, xc = tx + 1, xr = tx + 2;
    float a = __fadd_rn(__fadd_rn(up[xr], __fmul_rn(2.0f, mid[xr])), down[xr]);
    float b = __fadd_rn(__fadd_rn(up[xl], __fmul_rn(2.0f, mid[xl])), down[xl]);
    float c = __fadd_rn(__fadd_rn(down[xl], __fmul_rn(2.0f, down[xc])), down[xr]);
    float d = __fadd_rn(__fadd_rn(up[xl], __fmul_rn(2.0f, up[xc])), up[xr]);
    size_t i = (size_t)y * w + x;
    Ix[i] = __fsub_rn(a, b);
    Iy[i] = __fsub_rn(c, d);
}

__global__ void v3_harris_kernel(const float* Ix, const float* Iy, int w, int h, float* R) {
    const int PH = V3_TH + 2 * V3_HR, PW = V3_TW + 2 * V3_HR;  // 12 x 36
    __shared__ float pxx[V3_TH + 2 * V3_HR][V3_TW + 2 * V3_HR];
    __shared__ float pyy[V3_TH + 2 * V3_HR][V3_TW + 2 * V3_HR];
    __shared__ float pxy[V3_TH + 2 * V3_HR][V3_TW + 2 * V3_HR];
    __shared__ float rxx[V3_TH + 2 * V3_HR][V3_TW];  // row sums, all 12 rows
    __shared__ float ryy[V3_TH + 2 * V3_HR][V3_TW];
    __shared__ float rxy[V3_TH + 2 * V3_HR][V3_TW];
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * V3_TW + tx;
    const int nthreads = V3_TW * V3_TH;
    const int x0 = blockIdx.x * V3_TW, y0 = blockIdx.y * V3_TH;

    // 1. Products of the tile + 2-pixel halo, from clamped coordinates (V0 computes the
    //    products at every pixel, then its box sum reads them at clamped coordinates).
    for (int i = tid; i < PH * PW; i += nthreads) {
        int r = i / PW, c = i % PW;
        int gy = min(max(y0 + r - V3_HR, 0), h - 1);
        int gx = min(max(x0 + c - V3_HR, 0), w - 1);
        size_t g = (size_t)gy * w + gx;
        float gxv = Ix[g], gyv = Iy[g];
        pxx[r][c] = __fmul_rn(gxv, gxv);
        pyy[r][c] = __fmul_rn(gyv, gyv);
        pxy[r][c] = __fmul_rn(gxv, gyv);
    }
    __syncthreads();

    // 2. Row sums for all 12 rows and the block's 32 columns: column c sums p[r][c .. c+4],
    //    i.e. offsets -2..+2 around x0 + c, in that order.
    for (int i = tid; i < PH * V3_TW; i += nthreads) {
        int r = i / V3_TW, c = i % V3_TW;
        float a = 0.0f, b = 0.0f, d = 0.0f;
        for (int k = 0; k < HARRIS_WIN; k++) {
            a = __fadd_rn(a, pxx[r][c + k]);
            b = __fadd_rn(b, pyy[r][c + k]);
            d = __fadd_rn(d, pxy[r][c + k]);
        }
        rxx[r][c] = a;
        ryy[r][c] = b;
        rxy[r][c] = d;
    }
    __syncthreads();

    // 3. Column sums (rows ty .. ty+4 = offsets -2..+2 around y) and R.
    const int x = x0 + tx, y = y0 + ty;
    if (x >= w || y >= h) return;
    float sxx = 0.0f, syy = 0.0f, sxy = 0.0f;
    for (int k = 0; k < HARRIS_WIN; k++) {
        sxx = __fadd_rn(sxx, rxx[ty + k][tx]);
        syy = __fadd_rn(syy, ryy[ty + k][tx]);
        sxy = __fadd_rn(sxy, rxy[ty + k][tx]);
    }
    float det = __fsub_rn(__fmul_rn(sxx, syy), __fmul_rn(sxy, sxy));
    float tr = __fadd_rn(sxx, syy);
    R[(size_t)y * w + x] = __fsub_rn(det, __fmul_rn(__fmul_rn(HARRIS_K, tr), tr));
}

int v3_detect_dev(const float* d_blur, int w, int h, Keypoint* d_kps, const PipelineOptions& opt) {
    (void)opt;
    const size_t n = (size_t)w * h;
    float* d_Ix = dalloc<float>(n);
    float* d_Iy = dalloc<float>(n);
    float* d_R = dalloc<float>(n);
    dim3 block(V3_TW, V3_TH);
    dim3 grid(div_up(w, V3_TW), div_up(h, V3_TH));

    v3_sobel_kernel<<<grid, block>>>(d_blur, w, h, d_Ix, d_Iy);
    CHECK_LAUNCH();
    v3_harris_kernel<<<grid, block>>>(d_Ix, d_Iy, w, h, d_R);
    CHECK_LAUNCH();

    int nk = v1_select_keypoints(d_R, w, h, d_kps);

    dfree(d_Ix);
    dfree(d_Iy);
    dfree(d_R);
    return nk;
}
