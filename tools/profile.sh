#!/usr/bin/env bash
# profile.sh - profiling evidence for the notebook (spec 4.2: each optimized version needs
#              an Nsight Systems timeline or Nsight Compute metrics that motivate it).
# Authors: DHDH (commands by NDB)
# External sources: Nsight Systems / Nsight Compute command-line user guides.
#
# Usage (on Colab, after building ./stitch; medium size = the main benchmark):
#   bash tools/profile.sh nsys <version> [pair] [size]   -> results/profile/nsys_v<version>.txt
#   bash tools/profile.sh ncu  <version> <kernel-regex> [pair] [size]
#                                                        -> results/profile/ncu_v<version>_<kernel>.txt
# Examples:
#   bash tools/profile.sh nsys 1                  # V1: where does the time go? (copies vs kernels)
#   bash tools/profile.sh nsys 2                  # V2: fewer / faster copies
#   bash tools/profile.sh ncu 2 v1_match          # matching kernel before tiling (V2 runs V1's)
#   bash tools/profile.sh ncu 3 v3_match          # V3 after tiling
#   bash tools/profile.sh ncu 2 'v1_blur_(row|col)'   # stencils before / after tiling
#   bash tools/profile.sh ncu 3 'v3_blur_(row|col)'
#
# The .txt files are what the notebook prints (text summaries are accepted by the spec).
# --runs 1: the profile shows the warm-up run + 1 timed run.
set -euo pipefail
mode=${1:?nsys or ncu}; ver=${2:?version}
mkdir -p results/profile
if [ "$mode" = nsys ]; then
  pair=${3:-site1}; size=${4:-medium}
  out=results/profile/nsys_v${ver}
  nsys profile --force-overwrite true -o "$out" --stats=false \
    ./stitch dataset/$size/${pair}_A.png dataset/$size/${pair}_B.png /tmp/p.png --version $ver --runs 1 > /dev/null
  # GPU kernel time per kernel + memcpy time and size: the two tables the notebook needs.
  nsys stats --force-export=true --force-export=true --report cuda_gpu_kern_sum --report cuda_gpu_mem_time_sum --report cuda_gpu_mem_size_sum \
    --format table "$out.nsys-rep" | tee "$out.txt"
elif [ "$mode" = ncu ]; then
  kernel=${3:?kernel name regex}; pair=${4:-site1}; size=${5:-medium}
  out=results/profile/ncu_v${ver}_$(echo "$kernel" | tr -c 'a-zA-Z0-9_\n' '_')
  # 1 launch of each matching kernel; SpeedOfLight + memory + occupancy sections.
  ncu --kernel-name "regex:$kernel" --launch-count 2 \
    --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy \
    ./stitch dataset/$size/${pair}_A.png dataset/$size/${pair}_B.png /tmp/p.png --version $ver --runs 1 \
    | tee "$out.txt"
else
  echo "mode must be nsys or ncu"; exit 1
fi
