/*
 * v3_match.cu - V3 stage 4: brute-force Hamming matching with B descriptors tiled in
 *               shared memory.
 * Authors: Chí Khải
 * External sources: tiling pattern as in the course's tiled matrix multiplication demo
 *                   (cite it in the notebook).
 *
 * Idea: in V1 every thread (one per A descriptor) reads ALL nB descriptors of B from global
 * memory: nA * nB * 32 bytes. Here a block of T threads loads a tile of T descriptors of B
 * into shared memory ONCE (each thread loads one), __syncthreads(), then every thread
 * compares its A descriptor with the T descriptors of the tile from shared memory.
 * Global reads of B drop by a factor T.
 *
 * Moved from src/v2/v2_match.cu on 11/12 (version reorder, EMERGENCY_PLAN.md decision 2):
 * V2 is now "data stays on the GPU"; shared-memory tiling, for the stencils and for this
 * matching, is the V3 idea.
 *
 * TODO(LCK, D3 = Fri 11/12 - D4 = Sat 12/12):
 *   1. v3_match_kernel<<<div_up(nA, T), T>>>, T = opt.match_block_size.x (default 128 or 256).
 *      __shared__ Descriptor tile[T] (dynamic shared memory: T * sizeof(Descriptor) bytes).
 *      Keep the A descriptor of the thread in registers (8 x uint32).
 *   2. Loop over tiles of B; inside: best / second best update EXACTLY as v1 (ties -> second),
 *      __popc on the XOR of each of the 8 words.
 *   3. Threads with index >= nA must still help load the tile and reach __syncthreads().
 *   4. Same output and compaction as v1_match_dev (rejected = {-1,-1,-1}, stable compaction).
 *   5. Delete the STUB. verify --version 3: matches identical to V0.
 *   6. Evidence: ncu on v1_match_gpu vs v3_match_kernel (memory throughput, dram bytes):
 *      tools/profile.sh ncu 2 v1_match / ncu 3 v3_match.
 */
#include "v3/v3.cuh"
#include "helper/cuda_utils.cuh"
#include "helper/prefix_sum.cuh"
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

__global__ void v3_match_gpu(const Descriptor* descA, int nA, const Descriptor* descB, int nB, Match* tmp_matches, short* keep){
    extern __shared__ Descriptor shareB[];
    int index = threadIdx.x + blockIdx.x * blockDim.x;
    Descriptor A;
    if (index < nA){
        A = descA[index];
    }
    cmp_result first, second;
    for (int tile_offset = 0; tile_offset < nB + blockDim.x; tile_offset += blockDim.x){
        if (threadIdx.x + tile_offset < nB){
            shareB[threadIdx.x] = descB[threadIdx.x + tile_offset];
        }
        __syncthreads();
        for (int i = 0; i < blockDim.x; i++){
            int dis = (i + tile_offset < nB)?hamming_distance(A, shareB[i]): 257;

            if (dis < first.r){
                second = first;
                first = {dis, i + tile_offset};
            }
            else if (dis < second.r){
                second = {dis, i + tile_offset};
            }
        }
        __syncthreads();
    }
    if (index < nA){
        if (first.index != -1 && first.r < RATIO_TEST * second.r){
            tmp_matches[index] = {index, first.index, first.r};
            keep[index + 1] = 1;
        }
    }
}

__global__ void v3_match_filter(Match* d_matches, Match* d_tmp, short* keep, int n){
    int index = threadIdx.x + blockDim.x * blockIdx.x;
    if (index < n){
        if (keep[index + 1] - keep[index] > 0.0f){
            d_matches[keep[index]] = d_tmp[index];
        }
    }
}

int v3_match_dev(const Descriptor* d_descA, int nA, const Descriptor* d_descB, int nB,
                 Match* d_matches, const PipelineOptions& opt) {
    Match* d_tmp = dalloc<Match>(nA); 
    short* d_keep = dalloc<short>(nA + 1), size = 0;
    CHECK(cudaMemset(d_keep, 0, sizeof(short) * (nA + 1)));
    
    dim3 blockSize = opt.match_block_size;
    int gridSize = div_up(nA, blockSize.x);
    v3_match_gpu<<<gridSize, blockSize.x, blockSize.x * sizeof(Descriptor)>>>(d_descA, nA, d_descB, nB, d_tmp, d_keep);
    CHECK(cudaGetLastError());
    //CHECK(cudaDeviceSynchronize());
    compute_prefix_sum_device(&d_keep[1], nA, blockSize.x);

    v3_match_filter<<<gridSize, blockSize.x>>>(d_matches, d_tmp, d_keep, nA);
    CHECK(cudaGetLastError());
    //CHECK(cudaDeviceSynchronize());

    d2h(&size, &d_keep[nA], sizeof(short));
    dfree(d_tmp);
    dfree(d_keep);
    return size;
}
