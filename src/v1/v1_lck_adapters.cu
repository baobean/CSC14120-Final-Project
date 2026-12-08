/*
 * v1_lck_adapters.cu - TEMPORARY: wraps LCK's first V1 code (host vectors in/out) as the
 *                      _dev functions of stages 3 and 4, so the V1 table works today.
 * Authors: NDB (adapter only; the kernels are LCK's, in v1_describe.cu and v1_match.cu)
 * External sources: none
 *
 * TODO(LCK, D1 = Wed 9/12): move the cudaMalloc/cudaMemcpy out of v1_describe() and
 * v1_match(): write v1_describe_dev() in v1_describe.cu and v1_match_dev() in v1_match.cu
 * (device pointers in and out, see gpu/gpu_stages.cuh), then DELETE THIS FILE.
 *   - describe: keep flags kernel + order-preserving compaction on the device
 *     (thrust::copy_if with a stencil keeps the order) -> d_kept, d_desc; return the count.
 *   - match: your kernel writes {-1,-1,-1} for rejected A; compact with thrust::copy_if
 *     (stable, so idxA stays ascending like V0); return the count.
 * Until then this file costs extra copies (they are counted as transfers).
 */
#include "v1/v1.cuh"
#include "helper/cuda_utils.cuh"

int v1_describe_dev(const float* d_blur, int w, int h, const Keypoint* d_kps, int n,
                    Keypoint* d_kept, Descriptor* d_desc, const PipelineOptions& opt) {
    ImageF blur;
    blur.w = w;
    blur.h = h;
    blur.data.resize((size_t)w * h);
    d2h(blur.data.data(), d_blur, blur.data.size() * sizeof(float));
    std::vector<Keypoint> kps(n), kept;
    std::vector<Descriptor> desc;
    d2h(kps.data(), d_kps, n * sizeof(Keypoint));
    v1_describe(blur, kps, kept, desc, opt.describe_block_size);
    h2d(d_kept, kept.data(), kept.size() * sizeof(Keypoint));
    h2d(d_desc, desc.data(), desc.size() * sizeof(Descriptor));
    return (int)kept.size();
}

int v1_match_dev(const Descriptor* d_descA, int nA, const Descriptor* d_descB, int nB,
                 Match* d_matches, const PipelineOptions& opt) {
    std::vector<Descriptor> descA(nA), descB(nB);
    std::vector<Match> matches;
    d2h(descA.data(), d_descA, nA * sizeof(Descriptor));
    d2h(descB.data(), d_descB, nB * sizeof(Descriptor));
    v1_match(descA, descB, matches, opt.match_block_size);
    h2d(d_matches, matches.data(), matches.size() * sizeof(Match));
    return (int)matches.size();
}
