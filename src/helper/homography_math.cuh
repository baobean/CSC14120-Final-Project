/*
 * homography_math.cuh - homography math shared by V0 (host) and the GPU versions (device),
 *                       so every version runs the same code (stages 5 and 6).
 * Authors: Duy Hưng
 * External sources: moved from v0_homography.cu (see its sources); __dmul_rn: CUDA Math API,
 *                   double precision intrinsics (never fused into an FMA).
 *
 * hm_mul: nvcc fuses a*b + c into one FMA on the device (one rounding), the host compiler does
 * not (two roundings). Every product that is then added goes through hm_mul, so the device gives
 * the host's results bit for bit.
 */
#pragma once

#include <cmath>
#include "core/common.cuh"

// g++ builds V0 for the unit tests (make test) without CUDA.
#ifndef __CUDACC__
#define __host__
#define __device__
#endif

__host__ __device__ inline double hm_mul(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}

// Maps (x, y) with h and divides by w. Returns false if w is ~0 (point at infinity).
__host__ __device__ inline bool map_point(const double h[9], double x, double y, double& ox,
                                          double& oy) {
    double w = hm_mul(h[6], x) + hm_mul(h[7], y) + h[8];
    if (fabs(w) < 1e-12) return false;
    ox = (hm_mul(h[0], x) + hm_mul(h[1], y) + h[2]) / w;
    oy = (hm_mul(h[3], x) + hm_mul(h[4], y) + h[5]) / w;
    return true;
}

// Inlier test of RANSAC: B (xb, yb) mapped by h lands within RANSAC_THRESH pixels of A (xa, ya).
__host__ __device__ inline bool is_inlier(const double h[9], double xb, double yb, double xa,
                                          double ya) {
    double px, py;
    if (!map_point(h, xb, yb, px, py)) return false;
    double dx = px - xa, dy = py - ya;
    return hm_mul(dx, dx) + hm_mul(dy, dy) < RANSAC_THRESH * RANSAC_THRESH;
}

// Solves the 8x8 system in the augmented matrix [M | b] (8 rows, 9 columns).
// Gaussian elimination with partial pivoting, then back substitution.
// Returns false if a pivot is below 1e-10 (degenerate points, e.g. 3 on one line).
__host__ __device__ inline bool solve8(double M[8][9], double h[8]) {
    for (int col = 0; col < 8; col++) {
        // Partial pivoting: bring the row with the largest |value| in this column up.
        int piv = col;
        for (int r = col + 1; r < 8; r++)
            if (fabs(M[r][col]) > fabs(M[piv][col])) piv = r;
        if (fabs(M[piv][col]) < 1e-10) return false;
        if (piv != col)
            for (int c = 0; c < 9; c++) {
                double t = M[col][c];
                M[col][c] = M[piv][c];
                M[piv][c] = t;
            }
        // Remove this column from the rows below.
        for (int r = col + 1; r < 8; r++) {
            double f = M[r][col] / M[col][col];
            for (int c = col; c < 9; c++) M[r][c] = M[r][c] - hm_mul(f, M[col][c]);
        }
    }
    for (int r = 7; r >= 0; r--) {
        double s = M[r][8];
        for (int c = r + 1; c < 8; c++) s = s - hm_mul(M[r][c], h[c]);
        h[r] = s / M[r][r];
    }
    return true;
}

// The 2 equations that one point pair (xb, yb) -> (xa, ya) gives for h (h33 = 1):
//   [xb yb 1  0  0 0 -xa*xb -xa*yb] h = xa
//   [ 0  0 0 xb yb 1 -ya*xb -ya*yb] h = ya
// Each row is 8 coefficients followed by the right-hand side.
__host__ __device__ inline void dlt_rows(double xb, double yb, double xa, double ya, double r0[9],
                                         double r1[9]) {
    r0[0] = xb; r0[1] = yb; r0[2] = 1; r0[3] = 0;  r0[4] = 0;  r0[5] = 0;
    r0[6] = -xa * xb; r0[7] = -xa * yb; r0[8] = xa;
    r1[0] = 0;  r1[1] = 0;  r1[2] = 0; r1[3] = xb; r1[4] = yb; r1[5] = 1;
    r1[6] = -ya * xb; r1[7] = -ya * yb; r1[8] = ya;
}

// Solves H exactly from 4 point pairs (xb, yb) -> (xa, ya): an 8x8 system.
__host__ __device__ inline bool solve_h4(const double xb[4], const double yb[4],
                                         const double xa[4], const double ya[4], Homography& H) {
    double M[8][9];  // augmented matrix [M | b]
    for (int i = 0; i < 4; i++) dlt_rows(xb[i], yb[i], xa[i], ya[i], M[2 * i], M[2 * i + 1]);
    double h[8];
    if (!solve8(M, h)) return false;
    for (int i = 0; i < 8; i++) H.h[i] = h[i];
    H.h[8] = 1.0;
    return true;
}
