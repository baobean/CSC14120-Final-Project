/*
 * main.cu - command line, image I/O and timing harness for all versions.
 * Authors: Đỗ Bảo
 * External sources: none
 *
 * Usage: ./stitch <left> <right> <out> --version <0|1|...> [--runs N] [--debug DIR]
 *
 * Timing rules (project spec 4.2): 1 warm-up run (not timed), then N timed runs.
 * Each version times its own stages; main also times the whole call (end-to-end).
 * Image loading and saving are not timed.
 *
 * GPU versions also report the host<->device copy time (h2d()/d2h() in cuda_utils.cuh) and
 * "GPU compute" = sum of stages - copies. Extra machine-readable line after the CSV line:
 *   XFER,version,w,h,h2d_avg,d2h_avg,compute_avg        (ms)
 */
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <stdexcept>
#include "core/common.cuh"
#include "helper/cuda_utils.cuh"
#include "helper/image_io.cuh"
#include "core/versions.h"
#include "gpu/pinned_mem.cuh"
static dim3 zero_dim =  {0, 0, 0};
static dim3 default_dim = {1,0,0};

static dim3 parse_block_size(std::string s){
    dim3 r = {1,1,1};
    size_t start = 0, total_size = 0;
    bool flag = false;
    int tmp[3] = {1,1,1};
    
    try{
        tmp[0] = std::stoi(s, &start);
    }
    catch(std::invalid_argument& e){
        tmp[0] = -1;
    }
    
    total_size += start;
    if (start < s.size()){
        total_size++;
        try{
            tmp[1] = std::stoi(s.substr(total_size), &start);
        }
        catch(std::invalid_argument& e){
            tmp[1] = -1;
        }
        total_size += start;
    }
    if (start < s.size()){
        total_size++;
        try{
            tmp[2] = std::stoi(s.substr(total_size), &start);
        }
        catch(std::invalid_argument& e){
            tmp[2] = -1;
        }
        total_size += start;
    }
    for (int i = 0; i < 3; i++){
        if (tmp[i] <= 0){
            flag = true;
            break;
        }
        else{
            if (i == 0) r.x = tmp[i];
            else if (i == 1) r.y = tmp[i];
            else r.z = tmp[i];
        }
    }
    
    if (flag || total_size != s.size())
        r = zero_dim;
    return r; 
}

static bool dim3_cmp(dim3 a, dim3 b){
    if (a.x == b.x){
        if (a.y == b.y){
            return (a.z == b.z)? 0:((a.z > b.z)?1: -1);
        }
        return (a.y == b.y)? 0:((a.y > b.y)?1: -1);
    }
    return (a.x == b.x)? 0:((a.x > b.x)?1: -1);
}

static void usage(const char* prog) {
    fprintf(stderr,
            "Usage: %s <left_image> <right_image> <output_image> --version <id> "
            "[--describe-bs X[,Y[,Z]]] [--match-bs X[,Y[,Z]]] [--runs N] [--debug DIR]\n"
            "  --version  pipeline version (required)\n"
            "  --runs     number of timed runs, default 5 (plus 1 warm-up)\n"
            "  --debug    write intermediate images to DIR (warm-up run only)\n"
            "Available versions:\n",
            prog);
    for (int i = 0; i < NUM_VERSIONS; i++)
        fprintf(stderr, "  %d  %s\n", VERSIONS[i].id, VERSIONS[i].name);
}

void set_default_dim(int ver, dim3& desc_bs, dim3& match_bs){
    if (ver == 1){ // version 1
        if (dim3_cmp(desc_bs, default_dim) == 0){
            desc_bs = {64, 1, 1};
        }
        if (dim3_cmp(match_bs, default_dim) == 0){
            match_bs = {64, 1, 1};
        }
        return;
    }
    if (ver == 2){
        if (dim3_cmp(desc_bs, default_dim) == 0){
            desc_bs = {64, 1, 1};
        }
        if (dim3_cmp(match_bs, default_dim) == 0){
            match_bs = {64, 1, 1};
        }
        return;
    }
    if (ver == 3 || ver == 4){
        if (dim3_cmp(desc_bs, default_dim) == 0){
            desc_bs = {64, 1, 1};
        }
        if (dim3_cmp(match_bs, default_dim) == 0){
            match_bs = {64, 1, 1};
        }
        return;
    }
}

int main(int argc, char** argv) {
    if (argc < 4) {
        usage(argv[0]);
        return 1;
    }
    const char* left_path = argv[1];
    const char* right_path = argv[2];
    const char* out_path = argv[3];
    int version = -1;
    int runs = 5;
    const char* debug_dir = nullptr;
    
    // Default to default_dim ({1, 0, 0}) threads per block to allow pass fail condition of parsing 
    // but also allow default for each version
    // This rely on the fact that the parse function only allow possitive value
    // If not true then the check for default fails
    dim3 describe_bs= default_dim, match_bs = default_dim;

    for (int i = 4; i < argc; i++) {
        if (strcmp(argv[i], "--version") == 0 && i + 1 < argc) {
            version = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) {
            runs = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--debug") == 0 && i + 1 < argc) {
            debug_dir = argv[++i];
        }
        else if (strcmp(argv[i], "--describe-bs") == 0 && i + 1 < argc){
            describe_bs = parse_block_size(argv[++i]);
            
        }else if (strcmp(argv[i], "--match-bs") == 0 && i + 1 < argc){
            match_bs = parse_block_size(argv[++i]);
        } else {
            fprintf(stderr, "Unknown or incomplete argument: %s\n", argv[i]);
            usage(argv[0]);
            return 1;
        }
    }
    const VersionEntry* ver = get_version(version);
    if (!ver) {
        fprintf(stderr, "Unknown or missing --version (%d)\n", version);
        usage(argv[0]);
        return 1;
    }
    if (runs < 1) {
        fprintf(stderr, "--runs must be >= 1\n");
        return 1;
    }
    if (dim3_cmp(describe_bs,zero_dim) == 0 ){
        fprintf(stderr, "--describe-bs must have positve values and have at most 3 value");
        return 1;
    }
    if (dim3_cmp(match_bs, zero_dim) == 0){
        fprintf(stderr, "--match-bs must have positve values and have at most 3 value");
        return 1;
    }
    // Set the default parameter for each version
    set_default_dim(version, describe_bs, match_bs);

    print_gpu_name();

    ImageRGB A, B, out;
    if (!load_rgb(left_path, A) || !load_rgb(right_path, B)) return 1;
    if (A.w != B.w || A.h != B.h) {
        fprintf(stderr, "Images must have the same size: %dx%d vs %dx%d\n", A.w, A.h, B.w, B.h);
        return 1;
    }
    printf("Version: %s | Image: %dx%d | Runs: %d (+1 warm-up)\n", ver->name, A.w, A.h, runs);


    printf("Descriptor blocksize: (%d, %d, %d)\n", describe_bs.x, describe_bs.y, describe_bs.z);
    printf("Match blocksize: (%d, %d, %d)\n", match_bs.x, match_bs.y, match_bs.z);
    // Warm-up run: not timed, prints counts and writes debug images.
    StageTimes t;
    gpu_stats().reset();
    PipelineOptions warm_opt;
    warm_opt.debug_dir = debug_dir;
    warm_opt.verbose = true;
    warm_opt.describe_block_size = describe_bs;
    warm_opt.match_block_size = match_bs;
    ver->fn(A, B, out, t, warm_opt);

    // Timed runs.
    PipelineOptions opt;
    opt.describe_block_size = describe_bs;
    opt.match_block_size = match_bs;
    std::vector<StageTimes> all(runs);
    std::vector<double> e2e(runs);
    for (int r = 0; r < runs; r++) {
        gpu_stats().reset();
        auto t0 = std::chrono::high_resolution_clock::now();
        ver->fn(A, B, out, all[r], opt);
        auto t1 = std::chrono::high_resolution_clock::now();
        e2e[r] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        all[r].h2d_ms = gpu_stats().h2d_ms;
        all[r].d2h_ms = gpu_stats().d2h_ms;
    }

    // Report: average and minimum per stage.
    double avg[NUM_STAGES], mn[NUM_STAGES];
    for (int s = 0; s < NUM_STAGES; s++) {
        avg[s] = 0.0;
        mn[s] = all[0].ms[s];
        for (int r = 0; r < runs; r++) {
            avg[s] += all[r].ms[s];
            mn[s] = std::min(mn[s], all[r].ms[s]);
        }
        avg[s] /= runs;
    }
    double e2e_avg = 0.0, e2e_min = e2e[0], sum_avg = 0.0;
    for (int r = 0; r < runs; r++) {
        e2e_avg += e2e[r];
        e2e_min = std::min(e2e_min, e2e[r]);
    }
    e2e_avg /= runs;
    for (int s = 0; s < NUM_STAGES; s++) sum_avg += avg[s];
    double h2d_avg = 0.0, d2h_avg = 0.0;
    for (int r = 0; r < runs; r++) {
        h2d_avg += all[r].h2d_ms;
        d2h_avg += all[r].d2h_ms;
    }
    h2d_avg /= runs;
    d2h_avg /= runs;
    const double compute_avg = sum_avg - h2d_avg - d2h_avg;

    printf("%-16s %12s %12s %8s\n", "Stage", "avg (ms)", "min (ms)", "share");
    for (int s = 0; s < NUM_STAGES; s++)
        printf("%-16s %12.3f %12.3f %7.1f%%\n", STAGE_NAMES[s], avg[s], mn[s],
               sum_avg > 0 ? 100.0 * avg[s] / sum_avg : 0.0);
    printf("%-16s %12.3f\n", "sum of stages", sum_avg);
    printf("%-16s %12.3f %12.3f\n", "end-to-end", e2e_avg, e2e_min);
    if (ver->id > 0) {
        printf("%-16s %12.3f\n", "  copies H2D", h2d_avg);
        printf("%-16s %12.3f\n", "  copies D2H", d2h_avg);
        printf("%-16s %12.3f   (sum of stages - copies)\n", "  GPU compute", compute_avg);
    }

    // One machine-readable line for the benchmark script (stage averages, then end-to-end).
    printf("CSV,%d,%d,%d,%d", ver->id, A.w, A.h, runs);
    for (int s = 0; s < NUM_STAGES; s++) printf(",%.3f", avg[s]);
    printf(",%.3f,%.3f\n", e2e_avg, e2e_min);
    printf("XFER,%d,%d,%d,%.3f,%.3f,%.3f\n", ver->id, A.w, A.h, h2d_avg, d2h_avg,
           ver->id > 0 ? compute_avg : 0.0);

    if (!save_rgb(out_path, out)) return 1;
    printf("Output written to %s (%dx%d)\n", out_path, out.w, out.h);
    PinnedMemory::remove_all();
    return 0;
}
