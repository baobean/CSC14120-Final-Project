/*
 * v4.cuh - V4 = V3 + a device memory pool (one idea: stop paying cudaMalloc / cudaFree on
 *          every run). Same stages and kernels as V3, run by the resident pipeline of V2.
 * Authors: Duy Hưng
 * External sources: none
 */
#pragma once

#include "v3/v3.cuh"
