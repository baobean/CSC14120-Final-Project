#include <algorithm>

#include "helper/brief_pattern.cuh"
#include "helper/cuda_utils.cuh"
#include "core/common.cuh"
#include "helper/brief_pattern.cuh"
#include "core/math_cmp.cuh"

__global__ void v2_check_valid(const Keypoint* kps, bool* keep, int width, int height, int n){
    int index = threadIdx.x + blockDim.x * blockIdx.x, half_patch_width = BRIEF_PATCH / 2;
    Keypoint p = kps[index];
    if (index < n)
        keep[index] = (p.x - half_patch_width >= 0 && p.x + half_patch_width < width) &&
                        (p.y - half_patch_width >= 0 && p.y + half_patch_width < height);
}

__global__ void v2_get_data(const float *mapped_blurred, int width, const Keypoint* kps, bool* keep, int n, float* d_reduce_blured,  const BriefPair* pairs, const short* sorted){
    int index = threadIdx.x + blockDim.x * blockIdx.x;
    int sortedIndex = index & (2 * BRIEF_BITS - 1), keypoint_index = index / (2 * BRIEF_BITS); // BRIEF_BITS is assume to be a power of 2
    if (keypoint_index < n && keep[keypoint_index]){
        Keypoint p = kps[keypoint_index];
        int x_location, y_location, sorted_position = sorted[sortedIndex]; 
        if ((sorted_position & 1) == 0){
            x_location = p.x + pairs[sorted_position >> 1].x1;
            y_location = p.y + pairs[sorted_position >> 1].y1;
        }
        else{
            x_location = p.x + pairs[sorted_position >> 1].x2;
            y_location = p.y + pairs[sorted_position >> 1].y2;
        }
        d_reduce_blured[sorted_position + keypoint_index * BRIEF_BITS * 2] = mapped_blurred[y_location * width + x_location];
    }
}

__global__ void v2_describe_gpu(const float* reduce_blured,
    Descriptor* desc, bool* keep, int n)
{
    int index = threadIdx.x + blockDim.x * blockIdx.x;
    if (index < n && keep[index]){
        Descriptor d = {0};
        for (int i = 0; i < BRIEF_BITS; i++){
            int aIndex = i * 2 + index * BRIEF_BITS * 2, bIndex = i * 2 + index * BRIEF_BITS * 2 + 1;
            if (reduce_blured[aIndex] > reduce_blured[bIndex])
                d.bits[i / 32] |= 1 << (i & 31);
        }
        desc[index] = d;
    }
}


void v2_describe(const ImageF& blurred, const std::vector<Keypoint>& kps,
                 std::vector<Keypoint>& kept, std::vector<Descriptor>& desc, dim3 blockSize)
{
    int keypoint_size = kps.size();
    Keypoint* d_kps;
    bool* d_kepts, *kepts = new bool[keypoint_size];

    int gridSize = (keypoint_size - 1) / blockSize.x + 1;
    
    CHECK(cudaMalloc(&d_kps, sizeof(Keypoint) * keypoint_size));
    CHECK(cudaMalloc(&d_kepts, sizeof(bool) * keypoint_size));
    CHECK(cudaMemcpy(d_kps, kps.data(), sizeof(Keypoint) * keypoint_size, cudaMemcpyHostToDevice));
    // Checking for valid keypoint
    v2_check_valid<<<gridSize, blockSize.x>>>(d_kps, d_kepts, blurred.w, blurred.h, keypoint_size);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(kepts, d_kepts, sizeof(bool) * keypoint_size, cudaMemcpyDeviceToHost));

    kept.reserve(keypoint_size);
    for (int i = 0; i < keypoint_size;i++){
        if (kepts[i]){
            kept.push_back(kps[i]);
        }
    }
    
    // Gernerate all 512 position
    const BriefPair* pairs = brief_pattern();
    std::vector<short> arr_of_point(2 * BRIEF_BITS); // 2 is the total number of point per pair
    for (int i = 0; i < 2 * BRIEF_BITS; i++){
        arr_of_point[i] = i;
    }
    auto cmp_func = [&pairs](int a, int b){
        // a, b are the location of the points
        // i1, i2 are the index to pairs of the point
        // a & 1 == 1 should indicate that a represent the x2, y2 points
        // a & 1 == 0 should indicate that a represent the x1, y1 points
        short i1 = a >> 1;
        short i2 = b >> 1;
        if ((a & 1)== 0)
        {
            if ((b & 1) == 0){
                return (pairs[i1].y1 == pairs[i2].y1)?(pairs[i1].x1 < pairs[i2].x1):(pairs[i1].y1 < pairs[i2].y1);
            }
            else{
                return (pairs[i1].y1 == pairs[i2].y2)?(pairs[i1].x1 < pairs[i2].x2):(pairs[i1].y1 < pairs[i2].y2);
            }
        }
        else{
            if ((b & 1)== 0){
                return (pairs[i1].y2 == pairs[i2].y1)?(pairs[i1].x2 < pairs[i2].x1):(pairs[i1].y2 < pairs[i2].y1);
            }
            else{
                return (pairs[i1].y2 == pairs[i2].y2)?(pairs[i1].x2 < pairs[i2].x2):(pairs[i1].y2 < pairs[i2].y2);
            }
        }
    };


    std::sort(arr_of_point.begin(), arr_of_point.end(), cmp_func);

    // Get 
    float* d_reduce_blurred, *d_mapped_blurred;
    short *d_sorted;
    BriefPair* d_pairs;

    CHECK(cudaMalloc(&d_reduce_blurred, 2 * BRIEF_BITS * keypoint_size * sizeof(float)));

    CHECK(cudaMalloc(&d_pairs, sizeof(BriefPair) * BRIEF_BITS));
    CHECK(cudaMemcpy(d_pairs, pairs, sizeof(BriefPair) * BRIEF_BITS, cudaMemcpyHostToDevice));

    CHECK(cudaMalloc(&d_sorted, sizeof(short) * 2 * BRIEF_BITS)); 
    CHECK(cudaMemcpy(d_sorted, arr_of_point.data(), sizeof(short) * 2 * BRIEF_BITS, cudaMemcpyHostToDevice));

    CHECK(cudaHostRegister((void *)blurred.data.data(), sizeof(float) * blurred.w * blurred.h, cudaHostRegisterMapped));
    CHECK(cudaHostGetDevicePointer(&d_mapped_blurred,(void *) blurred.data.data(), 0));
    gridSize = (2 * BRIEF_BITS * keypoint_size - 1) / blockSize.y  + 1;
    v2_get_data<<<gridSize, blockSize.y>>>(d_mapped_blurred, blurred.w, d_kps, d_kepts, keypoint_size, d_reduce_blurred, d_pairs, d_sorted);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaHostUnregister((void *)blurred.data.data()));
    CHECK(cudaFree(d_sorted));
    CHECK(cudaFree(d_pairs));

    // Descriptor generation
    Descriptor* d_desc, *tmp_desc =new Descriptor[keypoint_size];
    CHECK(cudaMalloc(&d_desc, sizeof(Descriptor) * keypoint_size));
    gridSize = (keypoint_size - 1)/ blockSize.z + 1;
    v2_describe_gpu<<<gridSize, blockSize.z>>>(d_reduce_blurred, d_desc, d_kepts, keypoint_size);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    
    
    CHECK(cudaMemcpy(tmp_desc, d_desc, sizeof(Descriptor) * keypoint_size, cudaMemcpyDeviceToHost));
    CHECK(cudaFree(d_desc));
    desc.reserve(keypoint_size);
    for (int i = 0; i < keypoint_size;i++){
        if (kepts[i]){
            desc.push_back(tmp_desc[i]);
            
        }
    }
    CHECK(cudaFree(d_reduce_blurred));
    delete[] kepts;
    delete[] tmp_desc;
    CHECK(cudaFree(d_kps));
    CHECK(cudaFree(d_kepts));
}   



