#pragma once
#include "helper/cuda_utils.cuh"

__global__ void inclusive_partial_Hillis_Steele_prefix_sum(short * d_arr, int n, short* d_startValue);
__global__ void combine_with_start_value(short *d_arr, int n, short* d_startValue);
void compute_prefix_sum_device(short *d_arr, int n, int blockSize);