#include "helper/brief_pattern.cuh"
#include "helper/cuda_utils.cuh"
#include "core/common.cuh"
#include "helper/brief_pattern.cuh"
#include "core/math_cmp.cuh"
__global__ void v1_describe_gpu(const float* blurred, int width, int height, 
    Keypoint* kps, bool* kepts,
    Descriptor* desc, int n,  const BriefPair* pairs)
{
    int index = threadIdx.x + blockDim.x * blockIdx.x, half_patch_width = BRIEF_PATCH / 2;
    if (index < n){
        Keypoint p = kps[index];
        bool keep =  (p.x - half_patch_width >= 0 && p.x + half_patch_width < width) &&
                        (p.y - half_patch_width >= 0 && p.y + half_patch_width < height);
        Descriptor t = {0};
        if (keep){
            for (int block = 0; block < BRIEF_BITS / 32; block++){
                for (int bit = 0; bit < 32; bit++){
                    BriefPair pair = pairs[block * 32 + bit];
                    int aIndex = p.x + pair.x1 + width * (pair.y1 + p.y),
                        bIndex = p.x + pair.x2 + width * (pair.y2 + p.y);
                    if (blurred[aIndex] > blurred[bIndex]){
                        t.bits[block] |= 1 << bit;
                    }
                }
            }
        }
        kepts[index] = keep;
        desc[index] = t;
    }
}

void v1_describe(const ImageF& blurred, const std::vector<Keypoint>& kps,
                 std::vector<Keypoint>& kept, std::vector<Descriptor>& desc, dim3 blockSize)
{
    float* d_bur;
    Keypoint* d_kps;
    bool* d_kepts, *kepts = new bool[kps.size()];
    Descriptor* d_desc, *descs = new Descriptor[kps.size()];
    BriefPair* d_pairs;
    CHECK(cudaMalloc(&d_bur, sizeof(float) * blurred.w * blurred.h));
    CHECK(cudaMalloc(&d_kps, sizeof(Keypoint) * kps.size()));
    CHECK(cudaMalloc(&d_kepts, sizeof(bool) * kps.size()));
    CHECK(cudaMalloc(&d_desc, sizeof(Descriptor) * kps.size()));
    CHECK(cudaMalloc(&d_pairs, sizeof(BriefPair) * BRIEF_BITS));
    
    CHECK(cudaMemcpy(d_bur, blurred.data.data(), sizeof(float) * blurred.w * blurred.h, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_kps, kps.data(), sizeof(Keypoint) * kps.size(), cudaMemcpyHostToDevice));

    CHECK(cudaMemcpy(d_pairs, brief_pattern(), sizeof(BriefPair) * BRIEF_BITS, cudaMemcpyHostToDevice));

    int gridSize = (kps.size() - 1) / blockSize.x + 1;

    v1_describe_gpu<<<gridSize, blockSize.x>>>(d_bur, blurred.w, blurred.h, d_kps, d_kepts, d_desc, kps.size(), d_pairs);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(kepts, d_kepts, sizeof(bool) * kps.size(), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(descs, d_desc, sizeof(Descriptor) * kps.size(), cudaMemcpyDeviceToHost));
    
    desc.reserve(kps.size());
    kept.reserve(kps.size());
    for (int i = 0; i < kps.size();i++){
        if (kepts[i]){
            kept.push_back(kps[i]);
            desc.push_back(descs[i]);
        }
    }
    delete[] kepts;
    delete[] descs;
    CHECK(cudaFree(d_bur));
    CHECK(cudaFree(d_kps));
    CHECK(cudaFree(d_kepts));
    CHECK(cudaFree(d_desc));
    CHECK(cudaFree(d_pairs));
}   



