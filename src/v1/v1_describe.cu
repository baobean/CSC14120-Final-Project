/*
 * v1_descriptor.cu - V1 stage 3: GPU transalation of CPU describe
 * Authors: Chí Khải
 * External sources: None
 */
#include "helper/brief_pattern.cuh"
#include "helper/cuda_utils.cuh"
#include "core/common.cuh"

#include "helper/prefix_sum.cuh"
__global__ void v1_describe_gpu(const float* blurred, int width, int height, 
    const Keypoint* kps, short* kepts,
    Descriptor* desc, int n,  const BriefPair* pairs)
{
    int index = threadIdx.x + blockDim.x * blockIdx.x, half_patch_width = BRIEF_PATCH / 2;
    if (index < n){
        Keypoint p = kps[index];
        bool keep = (p.x - half_patch_width >= 0 && p.x + half_patch_width < width) &&
                    (p.y - half_patch_width >= 0 && p.y + half_patch_width < height);
        Descriptor t = {0};
        if (keep){
            for (int bit = 0; bit < BRIEF_BITS; bit++){
                BriefPair pair = pairs[bit];
                int aIndex = p.x + pair.x1 + width * (pair.y1 + p.y),
                    bIndex = p.x + pair.x2 + width * (pair.y2 + p.y);
                if (blurred[aIndex] > blurred[bIndex]){
                    t.bits[bit / 32] |= 1l << (bit % 32);
                }
            }
        }
        
        kepts[index+1] = keep;
        
        desc[index] = t;
    }
}

__global__ void v1_des_filter(Keypoint * d_kept, const Keypoint* d_kps, Descriptor* d_desc, Descriptor *d_desc_tmp, short* keep, int n){
    int index = threadIdx.x + blockIdx.x * blockDim.x;
    if (index < n){
        if (keep[index+1] - keep[index] > 0.0f){
            d_kept[keep[index]] = d_kps[index];
            d_desc[keep[index]] = d_desc_tmp[index];
        }
    }
}

int v1_describe_dev(const float* d_blur, int w, int h, const Keypoint* d_kps, int n,
                    Keypoint* d_kept, Descriptor* d_desc, const PipelineOptions& opt) 
{
    short* d_keep = dalloc<short>(n + 1), total_keep = 0;
    CHECK(cudaMemset(d_keep,0,(n+1) * sizeof(short)));
   

    BriefPair* d_pairs = dalloc<BriefPair>(BRIEF_BITS);
    Descriptor* d_desc_tmp = dalloc<Descriptor>(n);

    h2d(d_pairs, brief_pattern(), BRIEF_BITS * sizeof(BriefPair));

    dim3 blockSize = opt.describe_block_size;
    int gridSize = (n - 1) / blockSize.x + 1;
    v1_describe_gpu<<<gridSize, blockSize.x>>>(d_blur, w, h, d_kps, d_keep, d_desc_tmp, n, d_pairs);
    CHECK(cudaGetLastError());
    //CHECK(cudaDeviceSynchronize());
    
    compute_prefix_sum_device(&d_keep[1], n, blockSize.x);
    v1_des_filter<<<gridSize, blockSize.x>>>(d_kept, d_kps, d_desc,d_desc_tmp, d_keep, n);
    CHECK(cudaGetLastError());
    //CHECK(cudaDeviceSynchronize());

    d2h(&total_keep, &d_keep[n], sizeof(short));

    dfree(d_desc_tmp);
    dfree(d_pairs);
    dfree(d_keep);
    return total_keep;
}
