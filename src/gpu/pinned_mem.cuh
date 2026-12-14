/*
 * pinned_mem.cuh - register pinned memory on host
 * Authors: Chí Khải
 * External sources: 
 *  - Singleton pattern: https://andreasfertig.com/blog/2026/01/singleton-done-right-in-cpp/
 *  - Register and unregister API: 
 *      - https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__MEMORY.html#group__cudart__memory_1gae8d5c17670f16ac4fc8fcb4181cb490c
 *      - https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__MEMORY.html#_CPPv418cudaHostUnregisterPv
 */
#pragma once
#include <vector>
#include "core/common.cuh"
#include "helper/cuda_utils.cuh"

struct _memory{
    void* A, *B, *out;
};

class PinnedMemory{
    static _memory& getPointers(){
        static _memory mem;
        return mem; 
    }
public:

    PinnedMemory() = delete;
    PinnedMemory(const PinnedMemory&) = delete;
    PinnedMemory& operator=(const PinnedMemory&) = delete;

    static void alloc_AB(const ImageRGB& A, const ImageRGB& B){
        _memory& mem = getPointers();
        if (mem.A == nullptr){
            using T_A = typename decltype(A.data)::value_type;
            using T_B = typename decltype(B.data)::value_type;
            
            // T_A *h_A, *h_B;
            CHECK(cudaHostRegister((void*)A.data.data(), sizeof(T_A) * A.data.size(), cudaHostRegisterPortable));
            CHECK(cudaHostRegister((void*)B.data.data(), sizeof(T_A) * B.data.size(), cudaHostRegisterPortable));
            // CHECK(cudaHostAlloc(&h_A, sizeof(T_A) * A.data.size(), cudaHostAllocDefault)); // 3 is multiply as RBG have 3 element
            // CHECK(cudaHostAlloc(&h_B, sizeof(T_B) * B.data.size(), cudaHostAllocDefault));
            // memcpy(h_A, A.data.data(), sizeof(T_A) * A.data.size());
            // memcpy(h_B, B.data.data(), sizeof(T_B) * B.data.size());
            
            mem.A = (void*)A.data.data();
            mem.B = (void*)B.data.data();
        }
        // return mem;
    }
    static void alloc_out(ImageRGB& out){
        _memory& mem = getPointers();
        if (mem.out == nullptr){
            using T_out = typename decltype(out.data)::value_type;
            CHECK(cudaHostRegister(out.data.data(), sizeof(T_out) * out.data.size(), cudaHostRegisterPortable));
            mem.out = out.data.data();
        }
        
    }
    static void remove_all(){
        _memory& mem = getPointers();
        if (mem.A != nullptr)
            CHECK(cudaHostUnregister(mem.A));
        if (mem.B != nullptr)
            CHECK(cudaHostUnregister(mem.B));
        if (mem.out != nullptr)
            CHECK(cudaHostUnregister(mem.out));
        mem.A = mem.B = mem.out = nullptr;
    }
};