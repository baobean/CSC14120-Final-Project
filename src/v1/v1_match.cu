/*
 * v1_match.cu - V1 stage 4: basic brute-force Hamming matching with A,B descriptors in global memory
 *               
 * Authors: Chí Khải
 * External sources:
 *  - __popc intrinsic: https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__INT.html#_CPPv46__popcj
 */
#include "helper/brief_pattern.cuh"
#include "helper/cuda_utils.cuh"
#include "core/common.cuh"
#include "helper/prefix_sum.cuh"

// ---- Stage 4: matching (Chí Khải, v0_match.cpp) ----
// Brute-force Hamming + Lowe ratio test. idxA / idxB index into descA / descB.
__device__ __forceinline__ int hamming_distance(const Descriptor& A,const Descriptor& B){
    int total = 0;
    uint32_t v;
    for (int i = 0; i < BRIEF_BITS / 32 ;i++){
        v = A.bits[i] ^ B.bits[i];
        total += __popc(v);
    }
    return total;
}

struct cmp_result{
    int r = 257, index = -1;
};

__global__ void v1_match_gpu(const Descriptor* descA, int n_a,const Descriptor* descB, int n_b, Match* matches, short* keep){
    int index = threadIdx.x + blockDim.x * blockIdx.x;
    if (index < n_a){
        matches[index] = {-1, -1, -1};
        cmp_result first, second;
        for (int i = 0; i < n_b; i++){
            int dis = hamming_distance(descA[index], descB[i]);
            if (dis < first.r){
                second = first;
                first = {dis, i};
            }
            else if (dis < second.r){
                second = {dis, i};
            }
        }
        if (first.index != -1 && first.r < RATIO_TEST * second.r){
            matches[index] = {index, first.index, first.r};
            keep[index + 1] = 1;
        }
    }
}

__global__ void v1_match_filter(Match* d_matches, Match* d_tmp, short* keep, int n){
    int index = threadIdx.x + blockDim.x * blockIdx.x;
    if (index < n){
        if (keep[index + 1] - keep[index] > 0.0f){
            d_matches[keep[index]] = d_tmp[index];
        }
    }
}

int v1_match_dev(const Descriptor* d_descA, int nA, const Descriptor* d_descB, int nB,
                 Match* d_matches, const PipelineOptions& opt)
{
    Match* d_tmp = dalloc<Match>(nA); 
    short* d_keep = dalloc<short>(nA + 1), size = 0;
    CHECK(cudaMemset(d_keep, 0, sizeof(short) * (nA + 1)));
    
    dim3 blockSize = opt.match_block_size;
    int gridSize = div_up(nA, blockSize.x);
    v1_match_gpu<<<gridSize, blockSize.x>>>(d_descA, nA, d_descB, nB, d_tmp, d_keep);
    CHECK(cudaGetLastError());
    //CHECK(cudaDeviceSynchronize());
    compute_prefix_sum_device(&d_keep[1], nA, blockSize.x);

    v1_match_filter<<<gridSize, blockSize.x>>>(d_matches, d_tmp, d_keep, nA);
    CHECK(cudaGetLastError());
    //CHECK(cudaDeviceSynchronize());

    d2h(&size, &d_keep[nA], sizeof(short));
    dfree(d_tmp);
    dfree(d_keep);
    return size;
}

