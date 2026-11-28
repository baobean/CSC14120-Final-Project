#include "helper/brief_pattern.h"
#include "helper/cuda_utils.cuh"
#include "core/common.cuh"


// ---- Stage 4: matching (Chí Khải, v0_match.cpp) ----
// Brute-force Hamming + Lowe ratio test. idxA / idxB index into descA / descB.
void v1_match(const std::vector<Descriptor>& descA, const std::vector<Descriptor>& descB,
              std::vector<Match>& matches);

__device__ __forceinline__ int hamming_distance(Descriptor& A, Descriptor& B){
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

__global__ void v1_match_gpu(Descriptor* descA, int n_a, Descriptor* descB, int n_b, Match* matches){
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
        if (first.index != -1 && first.r <= RATIO_TEST * second.r){
            matches[index] = {index, first.index, first.r};
        }
    }
}

void v1_match(const std::vector<Descriptor>& descA, const std::vector<Descriptor>& descB,
              std::vector<Match>& matches, int blockSize){
    int n_a = descA.size();
    int n_b = descB.size();
    Descriptor* d_descA;
    Descriptor* d_descB;
    Match* d_matches;
    CHECK(cudaMalloc(&d_descA, sizeof(Descriptor) * n_a));
    CHECK(cudaMalloc(&d_descB, sizeof(Descriptor) * n_b));
    CHECK(cudaMalloc(&d_matches, sizeof(Match) * n_a));

    CHECK(cudaMemcpy(d_descA, descA.data(), sizeof(Descriptor) * n_a, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_descB, descB.data(), sizeof(Descriptor) * n_b, cudaMemcpyHostToDevice));

    int numBlocks = (n_a + blockSize - 1) / blockSize;
    v1_match_gpu<<<numBlocks, blockSize>>>(d_descA, n_a, d_descB, n_b, d_matches);
    matches.resize(n_a);

    CHECK(cudaMemcpy(matches.data(), d_matches, sizeof(Match) * n_a, cudaMemcpyDeviceToHost));
    for (int i =0; i< matches.size(); i++){
        if (matches[i].dist == -1){
            matches.erase(matches.begin() + i);
            i--;
        }
    }
    CHECK(cudaFree(d_descA));
    CHECK(cudaFree(d_descB));
    CHECK(cudaFree(d_matches));
}
