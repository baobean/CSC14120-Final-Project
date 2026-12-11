#include "prefix_sum.cuh"

/*
 * v1_detect.cu - V1 stage 2: Sobel + Harris + 3x3 NMS + top K, 1 thread per pixel.
 * Authors: Đỗ Bảo
 * External sources: Hillis_Steele adapted from class slide 
 * and Chapter 39.2.1 of GPU gem 3 (https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-39-parallel-prefix-sum-scan-cuda)
 * 
 */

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
    //CHECK(cudaDeviceSynchronize());
    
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