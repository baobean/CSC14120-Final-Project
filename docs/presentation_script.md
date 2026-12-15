# Presentation script: Group 08 final presentation

For: Đỗ Bảo (NDB), Duy Hưng (DHDH), Chí Khải (LCK).
Slides: `slides/slides.pdf`. Recording, file names and joining: `docs/video_script.md`.

"Slide n" is the number in the slide's footer (1/19 to 19/19); the part title pages and the last page have no number.
The script is a guide. Say it in your own words, but keep the numbers exact: they are the ones on the slide. About 130 words per minute.

## Outline

| Part | Slides | Speaker | Time |
|---|---|---|---|
| Opening | 1 | NDB | 0:20 |
| 1. Problem overview and approach | Part 1 page, 2-6 | NDB | 4:40 |
| 2. Live demo | Part 2 page, 7, then Colab | DHDH | 7:00 |
| 3. Performance results and analysis | Part 3 page, 8-15 | LCK | 7:30 |
| 4a. V2: resident data + pinned memory | Part 4 page, 16 | LCK | 1:15 |
| 4b. V3: tiles for the stencils | 17 | NDB | 1:15 |
| 4c. V3: tiled matching | 18 | LCK | 1:00 |
| 4d. Lessons learned, closing | 19, last page | DHDH | 1:45 |
| **Total** | | | **about 25 min** |

Hand-overs: NDB → DHDH (after slide 6), DHDH → LCK (after the demo), LCK → NDB (after slide 16), NDB → LCK (after slide 17), LCK → DHDH (after slide 18).

---

## Opening: NDB

### Slide 1: title (0:20)
> Hello, we are Group 08: Nguyễn Đỗ Bảo, Đỗ Hoàng Duy Hưng and Lâm Chí Khải. This is our final project for CSC14120 Parallel Programming: panorama image stitching on the GPU. We wrote one sequential version and three CUDA versions, and in about 25 minutes we will show how they work, how fast they are, and what we learned.

## Part 1. Problem overview and approach: NDB

### Part 1 page (0:05)
> First, the problem and our approach.

### Slide 2: the problem (1:00)
> We take two photos of the same scene from one spot: photo A, then we turn the camera to the right and take photo B. We do not walk between the shots, because moving sideways creates parallax that one transform cannot fix. The two photos share 30 to 50 percent of their width.
> The output is one wide panorama: we find the 3 by 3 homography H that maps B onto A, warp B into A's frame, and blend the overlap, like the result at the bottom left.
> We took our own photos: three sites, buildings, a metal roof and a tree canopy, and one challenging pair of sky and clouds. Each pair comes in three sizes, from 1280 by 720 up to 4K, so we can see how the speedup changes with the image size.

### Slide 3: pipeline (1:00)
> The pipeline has six stages. Stage 1 makes the photo gray and blurs it. Stage 2 finds corners with Harris and keeps the best 2000. Stage 3 describes each corner with a 256-bit BRIEF code. Stage 4 matches the codes of A and B. Stage 5 estimates H with RANSAC. Stage 6 warps B and blends.
> The colors show the kind of parallel work. Blue stages work per pixel: one thread per pixel, up to 8.3 million pixels, so there is a lot of work. Orange stages work per keypoint, at most 2000 threads, which is little for a GPU. Stage 5 tries 1000 hypotheses that are independent, one thread each. Stages 1 to 3 run on A, then on B.

### Slide 4: methods (0:50)
> These are the methods and parameters. We use a separable Gaussian, so 10 multiply-adds per pixel instead of 25. Harris with k equal to 0.04 and 2000 keypoints. BRIEF, because our photos stay upright and at the same scale, and binary codes are cheap to compare with popcount. The ratio test with 0.8 drops ambiguous matches. RANSAC runs 1000 iterations with a 3-pixel threshold, and the warp uses bilinear sampling and a linear fade.
> The important point: every version uses exactly the same methods and parameters, so the timings compare the parallel code only.

### Slide 5: versions (0:50)
> We have four versions, and each adds one idea. V0 is plain C++ on one CPU thread: our reference. V1 puts every stage on the GPU with simple kernels, but it copies the inputs to the GPU and the outputs back around each stage. V2 keeps the data on the GPU from the first stage to the last, with pinned host memory. V3 adds shared-memory tiles to the stencils and to the matching.
> We chose this order from measurements: V1's largest cost was the copies, so V2 removes them first. All versions are in one program, selected with the version flag.

### Slide 6: correctness (1:00)
> Every GPU version must give the same result as V0. Our verify tool compares the counts, the homography and the panorama pixels, and all three GPU versions pass on all pairs and sizes. In the final run the panoramas are byte-identical to V0's.
> This needed four details. One: the compiler fuses a multiply and an add into one FMA instruction, which rounds differently, so we use intrinsics that are never fused, in V0's order. Two: corners collected with atomics come out in a random order, so we pack score, y and x into one 64-bit key and sort it with our own bitonic sort. Three: stages 3 and 4 keep valid items with a prefix sum, which keeps the order. Four: RANSAC uses the same random samples as V0.
> Now Duy Hưng will run the code live.

## Part 2. Live demo: DHDH

Prepare before recording (not in the video): Colab with a **T4** runtime, setup cells run, so the code, `./stitch` and `dataset/` exist. Run each step in its own cell.

### Part 2 page and slide 7 (0:30)
> Thank you, Bảo. I will run the program on Google Colab with a Tesla T4. This slide lists what I will do: build, run the sequential version and the fastest version on the same pair, check them against each other, and look at the panoramas.

### Step 1: build (0:40), cell `!make && mkdir -p out`, then `!./stitch`
> One nvcc command builds one program for all versions. Without arguments, it lists the versions: 0 to 3.

### Step 2: V0 (1:15), cell `!./stitch dataset/medium/site1_A.png dataset/medium/site1_B.png out/v0.png --version 0 --runs 3`
> This is the sequential version on site1 at 1920 by 1080. It prints the GPU, then the counts: 2000 keypoints per photo, the matches and the inliers, then the homography, then the time of each stage. The whole pipeline takes about [read the end-to-end line] milliseconds, and stage 2, detection, is the largest part.

### Step 3: V1 (1:00), same cell with `--version 1 --runs 5` and `out/v1.png`
> Now V1, every stage on the GPU. It is already more than 10 times faster. But look at the two copy lines: copies to the GPU and back take almost half of the time. That is why V2 keeps the data on the GPU.

### Step 4: V3 (1:00), same cell with `--version 3 --runs 5` and `out/v3.png`
> And V3, our fastest version: about [read it] milliseconds, about 50 times faster than V0. The counts line and the homography line are exactly the same as V0's. The copies are now small.

### Step 5: large size (0:45), same pair at `large`: `--version 0 --runs 1`, then `--version 3 --runs 5`
> At 4K the difference is larger: V0 needs more than 2 seconds, V3 about 40 milliseconds.

### Step 6: verify (1:00), cell `!python tools/verify.py --version 3 --sizes small`
> The verify tool runs V0 and V3 on every pair and compares the counts, the homography and every pixel of the panorama. All pairs pass.

### Step 7: panoramas (1:00), cell `from IPython.display import Image, display` then `display(Image('out/v0.png', width=900)); display(Image('out/v3.png', width=900))`
> Here are the two panoramas: the same picture. The roof lines continue across the seam, and the black parts are where neither photo has data.

### Hand-over (0:10)
> Next, Chí Khải will go through the measurements.

If the numbers differ a little from the slides, say "about". If Colab gives another GPU than a T4, say which one, and do not compare its numbers with the slides.

## Part 3. Performance results and analysis: LCK

### Part 3 page and slide 8: measurement and V0 (1:00)
> Thank you, Hưng. First, how we measure. On the GPU we put CUDA events around every stage and every copy; V0 uses std::chrono. One warm-up run, then 10 timed runs, and we report the mean. Loading and saving images is not timed. All versions ran on the same T4 in one Colab session, and the numbers are the mean over our 4 pairs.
> V0 takes 307 milliseconds at the small size, 627 at medium and 2304 at large. The chart shows where the time goes: the per-pixel stages 1, 2 and 6 take 77 percent at small and 96 percent at large, and detection alone takes about half. So the per-pixel work is what the GPU must speed up.

### Slide 9: V1 (1:00)
> V1 is 9.7 to 13.9 times faster than V0. But the chart shows the problem: orange and yellow are the copies, and they take 32, 44 and 48 percent of V1's time. In V1 each stage uploads its inputs and downloads its outputs. For example, stage 3 uploads the whole blurred image, a float image, to describe at most 2000 keypoints. Nsight Systems shows 232 megabytes uploaded and 121 downloaded per run at the large size. So the next step is clear: keep the data on the GPU.

### Slide 10: V2 result (1:00)
> V2 uses the same kernels as V1, but A and B are uploaded once and only the panorama comes back: 50 megabytes up and 55 down. The copies at the large size drop from 79.7 to 10.7 milliseconds, and they now come from pinned memory. The rest also drops, from 83.3 to 39.8 milliseconds; part of that is fewer buffers to allocate and free. End to end, V2 is 2.96 times faster than V1 at the large size, and 2.27 times at small.
> Now the largest stage is detection: 27.1 of 56.1 milliseconds. That is the target of V3.

### Slide 11: V3 result (1:15)
> V3 adds shared-memory tiles. On the left: detection drops from 27.1 to 11.2 milliseconds, and the total from 56.1 to 40.1, 1.4 times faster than V2.
> On the right, the kernels measured by Nsight Systems. The fused Harris kernel takes 1.10 milliseconds instead of 2.95 for V1's four kernels, and the tiled matching 0.39 instead of 0.63. But the tiled blur and Sobel are slower than the simple ones: the L1 and L2 caches already serve the neighbour reads, so the tile only adds a barrier and the halo loads.
> And a surprise: most of the detection gain is not the kernels. The fused Harris needs 3 full-size buffers instead of 9, and on the T4 freeing one 33-megabyte buffer costs about 1 millisecond. cudaFree went from 28.1 to 17.0 milliseconds per run. Note that Nsight numbers vary between runs: the same warp kernel measured 14.0 and 15.2 milliseconds.

### Slide 12: final comparison (1:15)
> Here is the speedup over V0 for every version and size. V3 is 31 times faster at small, 48 at medium and 57 at large. The table gives the times and the speedup over the previous version: V1 gives about 10 to 14 times, V2 another 2.3 to 3 times, V3 another 1.4 to 1.5 times.
> The speedup grows with the image size because the per-pixel work grows 9 times from small to large, while the fixed costs do not: about 370 kernel launches per run, RANSAC and the refit on the host cost the same at every size.

### Slide 13: where V3's time goes (0:50)
> At the large size V3 takes 40.1 milliseconds. Warping is the largest stage, 12.1 milliseconds: one gather per output pixel, plus the download of the panorama. Detection is 11.2, mostly the sort of all corners, with one kernel launch per bitonic step. cudaFree still costs about 17 milliseconds per run, spread over the stages. And stages 3 to 5 have only about 2000 threads, so the GPU is mostly idle there.

### Slide 14: gallery (0:40)
> These are the panoramas of V3 at 1920 by 1080, the same as V0's. Site1 has 400 inliers out of 447 matches, site2 370 of 549, site3 212 of 243. Edges and roof lines continue across the seam. The black parts are canvas that neither photo covers, because B becomes a trapezoid. In site3 the leaves repeat, so the ratio test drops many matches, but the matches left are good.

### Slide 15: failure case (0:50)
> Our challenging pair is blue sky with clouds. Only 37 percent of the matches are inliers at medium, and 15 percent at large, against 59 to 92 percent for the three sites. Two reasons: the sky has almost no corners, so keypoints sit on soft cloud edges whose patches look alike, and wrong matches pass the ratio test. And the clouds move between the two shots, so even correct matches do not follow one rigid homography. This is a limit of the method, corners plus BRIEF plus one homography, not of the GPU code: all versions give the same result.

## Part 4. Key optimizations and lessons learned

### Part 4 page and slide 16: V2 (LCK, 1:15)
> Now a closer look at the optimizations, starting with V2. In V1 every stage uploads its inputs, runs its kernels and downloads its outputs. In V2 every stage is a function on device pointers, and one function, run_gpu_resident, runs all six. The code on the right: we register A and B as pinned memory once, upload them, and then each stage reads the device buffers of the stage before. At the end, one download of the panorama.
> A few things still cross the bus: some counts, and the 1000 RANSAC scores and homographies, about 80 kilobytes, because the best pick and the final refit run on the host. Pinned memory lets the DMA engine read the pages directly, without a staging copy. The copies at the large size go from 79.7 to 10.7 milliseconds.
> Bảo will explain the tiles for the stencils.

### Slide 17: V3 stencils (NDB, 1:15)
> Blur, Sobel and the Harris window sums are stencils: each output pixel reads its neighbours, so neighbouring threads read the same pixels many times. In V3 a block of 32 by 8 threads first copies its tile plus a 2-pixel halo into shared memory, one global read per pixel, waits at a barrier, and then reads every tap from shared memory. The table counts the global reads per output pixel: for example 8 down to 1.3 for Sobel, and for Harris 35 reads and 10 writes down to 3.4 reads and 1 write, because we fused its four kernels into one and its six temporary images stay in shared memory. The blur weights are in constant memory.
> The result was mixed: Harris got 2.7 times faster, but blur and Sobel did not, because the caches already caught that reuse. Fusion, fewer kernels and fewer buffers, is what paid off. Khải will now show the tiled matching.

### Slide 18: V3 matching (LCK, 1:00)
> Matching compares every descriptor of A with every descriptor of B, like a matrix product. In V1 every thread reads all descriptors of B from global memory. In V3 a block of 64 threads loads 64 descriptors of B into shared memory once, and all 64 threads compare against them: 64 times fewer global reads. Each comparison is 8 popcounts of an XOR. The kernel went from 0.63 to 0.39 milliseconds. It is the right idea for an all-pairs problem, but stage 4 is under 1 percent of the time, so the total barely changes. Hưng will close with what we learned.

### Slide 19: lessons and next steps (DHDH, 1:30)
> Four lessons. First, measure before you optimize: V1 lost up to half its time to copies, and removing them gave 2.96 times, more than the faster kernels in V3, 1.4 times. Second, exact results on the GPU are possible: no FMA, a sort key after atomics, the same random samples. Then checking is just a byte compare. Third, shared memory is not automatically faster: the tiled blur and Sobel lost; the fusion won. Fourth, look outside the kernels: cudaFree costs about 1 millisecond per 33-megabyte buffer, about 17 of V3's 40 milliseconds at the large size.
> What we would try next: reuse device memory with a memory pool, which we estimate would bring the large size from 40 to 25 to 28 milliseconds with no kernel change; CUDA streams so A and B run at the same time; selecting the top 2000 corners without sorting all of them; and texture memory for the warp.

### Last page (DHDH, 0:15)
> Thank you for your attention!

---

## If asked (defence)

Everyone should be able to answer these, whoever wrote the code.

- **Why is V1 already 10x faster if half of it is copies?** The per-pixel stages take up to 96% of V0's time, and on the GPU they become one thread per pixel: millions of threads. Even with the copies, that gives 9.7 to 13.9x.
- **Why not streams for A and B?** Stages 3-4 have at most 2000 threads, about 30 blocks of 64, so running A and B at the same time would help. It changes the stage interface, so we cut it for time and list it as a next step.
- **Why are the tiled blur and Sobel slower?** Their reuse is small (5 or 9 taps) and the L1/L2 caches already serve it; the tile adds a `__syncthreads()` and the halo loads. Harris has much more reuse, and fusion removed 6 full-size images.
- **How do you know the results are the same?** `tools/verify.py`: counts, H corners and panorama pixels against V0, all pairs and sizes; the panoramas are byte-identical.
- **What is the next bottleneck?** `cudaFree` (about 17 ms of 40 at large), then the warp kernel (12 ms).
