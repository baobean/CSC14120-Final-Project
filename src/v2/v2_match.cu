/*
 * v2_match.cu - V2 stage 4: brute-force Hamming matching with B descriptors tiled in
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
 * TODO(LCK, D3 = Fri 11/12 - D4 = Sat 12/12):
 *   1. v2_match_kernel<<<div_up(nA, T), T>>>, T = opt.match_block_size.x (default 128 or 256).
 *      __shared__ Descriptor tile[T] (dynamic shared memory: T * sizeof(Descriptor) bytes).
 *      Keep the A descriptor of the thread in registers (8 x uint32).
 *   2. Loop over tiles of B; inside: best / second best update EXACTLY as v1 (ties -> second),
 *      __popc on the XOR of each of the 8 words.
 *   3. Threads with index >= nA must still help load the tile and reach __syncthreads().
 *   4. Same output and compaction as v1_match_dev (rejected = {-1,-1,-1}, stable compaction).
 *   5. Delete the STUB. verify --version 2: matches identical to V0.
 *   6. Evidence: ncu on v1_match_gpu vs v2_match_kernel (memory throughput, dram bytes):
 *      tools/profile.sh ncu 1 / 2.
 */
#include "v2/v2.cuh"
#include "helper/cuda_utils.cuh"

int v2_match_dev(const Descriptor* d_descA, int nA, const Descriptor* d_descB, int nB,
                 Match* d_matches, const PipelineOptions& opt) {
    // ---- STUB (uses V1 matching, remove when the tiled kernel is done) ----
    return v1_match_dev(d_descA, nA, d_descB, nB, d_matches, opt);
    // ---- end STUB ----
}
