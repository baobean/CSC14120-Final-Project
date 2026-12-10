#include "helper/brief_pattern.cuh"
#include "helper/cuda_utils.cuh"
#include "core/common.cuh"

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

__global__ void inclusive_partial_Hillis_Steele_prefix_sum(short * d_arr, int n, short* d_startValue){
    int index = threadIdx.x + blockDim.x * blockIdx.x;

    __shared__ extern short _arr[];
    if (index < n){
        _arr[threadIdx.x] = d_arr[index]; // _arr need to be atleast block size
    }
    else{
        _arr[threadIdx.x] = 0;
    }
    
    __syncthreads();
   
    short tmp = 0;
    for (int stride = 1; stride < blockDim.x; stride *= 2){
        if (threadIdx.x + stride < blockDim.x){
            tmp = _arr[threadIdx.x];
        }
        __syncthreads();
        if (threadIdx.x + stride < blockDim.x){
            _arr[threadIdx.x + stride] += tmp;
        }
        __syncthreads();
    }
    if (index < n){
        d_arr[index] = _arr[threadIdx.x];
    }
    if (threadIdx.x == 0){
        d_startValue[blockIdx.x] = _arr[blockDim.x - 1]; // Assuming that startValue size equal to grid size
    }
}

__global__ void combine_with_start_value(short *d_arr, int n, short* d_startValue){
    int index = threadIdx.x + blockIdx.x * blockDim.x;
    if (index < n){
        d_arr[index] += d_startValue[blockIdx.x]; // Assuming that startValue size equal to grid size
    }
}

void compute_prefix_sum_device(short *d_arr, int n, int blockSize){
    int gridSize = div_up(n, blockSize);
    short * startValue = new short[gridSize]{0}, *d_startValue;

    d_startValue = dalloc<short>(gridSize);
    inclusive_partial_Hillis_Steele_prefix_sum<<<gridSize, blockSize, blockSize * sizeof(short)>>>(d_arr, n, d_startValue);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    
    d2h(startValue, d_startValue, gridSize * sizeof(short));

    for (int i = 1; i < gridSize;i++){
        startValue[i] += startValue[i - 1];
    }

    if (n - blockSize > 0){
        h2d(d_startValue, startValue, gridSize * sizeof(short));
        combine_with_start_value<<<gridSize - 1, blockSize>>>(&d_arr[blockSize], n-blockSize, d_startValue);
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());
    }

    dfree(d_startValue);
    delete[] startValue;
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
    {
        GpuClock c;
        c.tic();
        CHECK(cudaMemset(d_keep,0,(n+1) * sizeof(short)));
        gpu_stats().h2d_ms += c.toc();
    }

    BriefPair* d_pairs = dalloc<BriefPair>(BRIEF_BITS);
    Descriptor* d_desc_tmp = dalloc<Descriptor>(n);

    h2d(d_pairs, brief_pattern(), BRIEF_BITS * sizeof(BriefPair));

    dim3 blockSize = opt.describe_block_size;
    int gridSize = (n - 1) / blockSize.x + 1;
    v1_describe_gpu<<<gridSize, blockSize.x>>>(d_blur, w, h, d_kps, d_keep, d_desc_tmp, n, d_pairs);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    
    compute_prefix_sum_device(&d_keep[1], n, blockSize.x);
    v1_des_filter<<<gridSize, blockSize.x>>>(d_kept, d_kps, d_desc,d_desc_tmp, d_keep, n);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    d2h(&total_keep, &d_keep[n], sizeof(short));

    dfree(d_desc_tmp);
    dfree(d_pairs);
    dfree(d_keep);
    return total_keep;
}
