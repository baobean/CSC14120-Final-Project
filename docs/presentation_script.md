# Presentation script: Group 08 final presentation

For: Đỗ Bảo (NDB), Duy Hưng (DHDH), Chí Khải (LCK).
Slides: `slides/slides.pdf`. Recording, file names and joining: `docs/video_script.md`.

"Slide n" is the number in the slide's footer (1/23 to 23/23); the part title pages and the last page have no number.
The script is a guide. Say it in your own words, but keep the numbers exact: they are the ones on the slide. About 130 words per minute.
All timings are from the final T4 run in the notebook (16/12, 1 warm-up + 5 timed runs, mean over the 4 pairs).

## Outline

| Part | Slides | Speaker | Time |
|---|---|---|---|
| Opening | 1 | NDB | 0:20 |
| 1. Problem overview and approach | Part 1 page, 2-8 | NDB | 5:40 |
| 2. Live demo | Part 2 page, 9, then Colab | DHDH | 7:00 |
| 3. Performance results and analysis | Part 3 page, 10-18 | LCK | 8:30 |
| 4a. V2: resident data + pinned memory | Part 4 page, 19 | LCK | 1:10 |
| 4b. V3: tiles for the stencils | 20 | NDB | 1:10 |
| 4c. V3: tiled matching | 21 | LCK | 0:50 |
| 4d. V4: memory pool, lessons, closing | 22, 23, last page | DHDH | 2:30 |
| **Total** | | | **about 27 min** |

Hand-overs: NDB → DHDH (after slide 8), DHDH → LCK (after the demo), LCK → NDB (after slide 19), NDB → LCK (after slide 20), LCK → DHDH (after slide 21).

---

## Background for the speaker: the five versions in plain words

Read this before slides 5 and 6. You do not say it all; it is so you can explain the versions and answer a question.

- **V0, sequential.** Ordinary C++ on one CPU core. It visits the 8 million pixels of a 4K photo one after another. It is our reference: every other version must give exactly its panorama, and every speedup is measured against it.
- **V1, basic CUDA.** Each of the 6 stages becomes GPU kernels: thousands of GPU threads, one per pixel (stages 1, 2, 6), per keypoint (3, 4) or per RANSAC try (5). The catch: the GPU has its own memory. In V1 every stage is written like a self-contained function: copy its input from the computer's memory (RAM) to the GPU's memory, run, copy the result back. Those copies go over the PCIe bus, which is much slower than the GPU's own memory. At 4K they are 46% of V1's time.
- **V2, resident data.** Same kernels as V1. Only the organisation changes: upload photos A and B once at the start, let every stage read the previous stage's result directly in GPU memory, and download only the final panorama. "Resident" = the data lives on the GPU. Also *pinned memory*: normally the driver first copies your RAM buffer into a special locked buffer and then sends it; pinned (page-locked) RAM lets the GPU read it directly, one copy less.
- **V3, shared-memory tiles.** Now the kernels themselves get faster. Blur, Sobel and Harris are *stencils*: each output pixel reads its neighbours, so every pixel is read by many threads. Each GPU block (a group of 256 threads working on a 32×8 patch) has a small, fast memory on the chip, *shared memory*. In V3 the block first copies its patch plus a 2-pixel border (the *halo*) into shared memory once, then all threads read from there. Harris's 4 kernels are also *fused* into 1, so it needs 3 big temporary images instead of 9. Matching uses the same idea: a block loads 64 descriptors of B once and its 64 threads all compare against them.
- **V4, memory pool.** Same kernels as V3. Every stage asks the GPU for scratch buffers (`cudaMalloc`) and gives them back at its end (`cudaFree`). Giving back is slow: `cudaFree` waits for the GPU to finish and returns the memory to the driver, about 1 ms for a 33 MB buffer at 4K. V4 uses a *memory pool*: freed buffers go into the pool and the next run takes them again, with no driver call. Like keeping your plates on the table between meals instead of washing and putting them away each time.
- **Why this order.** Each version fixes the biggest cost the measurements showed in the one before: V1's copies → V2; V2's slowest stage, detect → V3; V3's time in `cudaMalloc`/`cudaFree` → V4.

Words you may hear: **kernel** = a function that runs on the GPU, many threads at once. **H2D / D2H** = copy host (CPU) to device (GPU) / device to host. **nsys** = Nsight Systems, NVIDIA's profiler: it shows the time of every kernel, copy and CUDA call. **Bitonic sort** = a sort that fits the GPU; we use it to put corners in V0's order.

---

## Opening: NDB

### Slide 1: title (0:20)
> Hello, we are Group 08: Nguyễn Đỗ Bảo, Đỗ Hoàng Duy Hưng and Lâm Chí Khải. This is our final project for CSC14120 Parallel Programming: panorama image stitching on the GPU. We wrote one sequential version and four CUDA versions, and in about 25 minutes we will show how they work, how fast they are, and what we learned.

## Part 1. Problem overview and approach: NDB

### Part 1 page (0:05)
> First, the problem and our approach.

### Slide 2: the problem (0:40)
> We take two photos of the same scene from one spot: photo A, then we turn the camera to the right and take photo B. We do not walk between the shots, because moving sideways creates parallax that one transform cannot fix. The two photos share 30 to 50 percent of their width.
> The output is one wide panorama: we find the 3 by 3 homography H that maps B onto A, warp B into A's frame, and blend the overlap.
> We took our own photos; the next slide shows them.

### Slide 3: dataset (0:40)
> Our dataset is four pairs of our own photos, A on the left and B on the right. Site1 is buildings and rooftops, with many corners: the easy case. Site2 is a metal roof under a dark sky: all the corners are on the roof and the wall. Site3 looks up into a tree canopy: dense, repetitive leaves. And the challenging pair is blue sky with moving clouds: few corners, and the content moves between the shots; it is our failure case.
> Each pair comes in three sizes, from 1280 by 720, about 0.9 megapixels, up to 4K, 8.3 megapixels. So we have 12 cases, and every version runs all of them.

### Slide 4: pipeline (0:50)
> The pipeline has six stages. Stage 1 makes the photo gray and blurs it. Stage 2 finds corners with Harris and keeps the best 2000. Stage 3 describes each corner with a 256-bit BRIEF code. Stage 4 matches the codes of A and B. Stage 5 estimates H with RANSAC. Stage 6 warps B and blends.
> The colors show the kind of parallel work. Blue stages work per pixel: one thread per pixel, up to 8.3 million pixels, so a lot of work. Orange stages work per keypoint, at most 2000 threads, which is little for a GPU. Stage 5 tries 1000 independent hypotheses, one thread each.

### Slide 5: methods (0:35)
> These are the methods and parameters: a separable Gaussian, Harris with 2000 keypoints, BRIEF, which is cheap to compare with popcount, the ratio test, RANSAC with 1000 iterations, and bilinear warping with a linear blend. The important point: every version uses exactly the same methods and parameters, so the timings compare only the parallel code.

### Slide 6: the five versions (1:15)
> We built five versions, and each one fixes the slowest part of the one before.
> V0 is plain C++ on one CPU thread. It handles one pixel after another, and it is our reference: the correct panorama, and the base of every speedup. At 4K it takes 2.6 seconds.
> V1 puts every stage on the GPU, with one thread per pixel or per keypoint. That already gives 15 times. But the GPU has its own memory, and V1 copies each stage's data to the GPU and back. Those copies are 46 percent of its time.
> So V2 uploads the two photos once, keeps every intermediate result on the GPU, and downloads only the panorama. The kernels are the same as V1's. 43 times faster than V0.
> Then the slowest stage is detection. V3 makes those kernels faster with shared memory, a small fast memory on the chip: 59 times.
> Last, V4 keeps the GPU memory between runs instead of freeing and allocating it every time. Same kernels as V3, and 79 times faster than V0 at 4K.
> All five are in one program; a flag picks the version.

### Slide 7: the GPU versions in pictures (1:00)
> Here is what changes, in pictures. On the left, V1 and V2. In V1 each stage, the blue boxes, is wrapped in a copy to the GPU and a copy back over the bus. In V2 there is one upload at the start and one download at the end; the stages run back to back on the GPU. V2 also uses pinned host memory, which the GPU can read directly, without an extra copy.
> Top right, V3. Blur, Sobel and Harris read the neighbours of every pixel, so each pixel is read many times. A block of threads first loads its tile, in blue, plus a border, in orange, into shared memory once, and then every thread reads from there.
> Bottom right, V4. In V3 every run allocates its buffers and frees them, the orange marks, and freeing a 33-megabyte buffer costs about a millisecond. V4 puts freed buffers in a pool, so only the first run allocates; the next runs reuse them.
> Parts 3 and 4 show the measurements and the details.

### Slide 8: correctness (0:45)
> Every GPU version must give exactly V0's result. Our verify tool compares the counts, the homography and the panorama pixels. All four GPU versions pass on all pairs and sizes, and the panoramas are byte-identical to V0's.
> This needed four details. One: the compiler fuses a multiply and an add into one FMA instruction, which rounds differently, so we use intrinsics that are never fused, in V0's order. Two: corners collected with atomics come out in a random order, so we sort them with our own bitonic sort on a key of score, y and x. Three: stages 3 and 4 keep valid items with a prefix sum, which keeps the order. Four: RANSAC uses the same random samples as V0.
> Now Duy Hưng will run the code live.

## Part 2. Live demo: DHDH

Prepare before recording (not in the video): Colab with a **T4** runtime, setup cells run, so the code, `./stitch` and `dataset/` exist. Run each step in its own cell.

### Part 2 page and slide 9 (0:30)
> Thank you, Bảo. I will run the program on Google Colab with a Tesla T4. This slide lists what I will do: build, run the sequential version and the fastest version on the same pair, check them against each other, and look at the panoramas.

### Step 1: build (0:40), cell `!make && mkdir -p out`, then `!./stitch`
> One nvcc command builds one program for all versions. Without arguments, it lists the versions: 0 to 4.

### Step 2: V0 (1:15), cell `!./stitch dataset/medium/site1_A.png dataset/medium/site1_B.png out/v0.png --version 0 --runs 3`
> This is the sequential version on site1 at 1920 by 1080. It prints the GPU, then the counts: 2000 keypoints per photo, the matches and the inliers, then the homography, then the time of each stage. The whole pipeline takes about [read the end-to-end line] milliseconds, and stage 2, detection, is the largest part.

### Step 3: V1 (1:00), same cell with `--version 1 --runs 5` and `out/v1.png`
> Now V1, every stage on the GPU. It is already more than 10 times faster. But look at the two copy lines: the copies to the GPU and back are more than a third of the time. That is why V2 keeps the data on the GPU.

### Step 4: V4 (1:00), same cell with `--version 4 --runs 5` and `out/v4.png`
> And V4, our fastest version: about [read it] milliseconds, about 60 times faster than V0. The counts line and the homography line are exactly the same as V0's. The copies are now small.

### Step 5: large size (0:45), same pair at `large`: `--version 0 --runs 1`, then `--version 4 --runs 5`
> At 4K the difference is larger: V0 needs more than 2 seconds, V4 about 33 milliseconds.

### Step 6: verify (1:00), cell `!python tools/verify.py --version 4 --sizes small`
> The verify tool runs V0 and V4 on every pair and compares the counts, the homography and every pixel of the panorama. All pairs pass.

### Step 7: panoramas (1:00), cell `from IPython.display import Image, display` then `display(Image('out/v0.png', width=900)); display(Image('out/v4.png', width=900))`
> Here are the two panoramas: the same picture. The roof lines continue across the seam, and the black parts are where neither photo has data.

### Hand-over (0:10)
> Next, Chí Khải will go through the measurements.

If the numbers differ a little from the slides, say "about". If Colab gives another GPU than a T4, say which one, and do not compare its numbers with the slides.

## Part 3. Performance results and analysis: LCK

### Part 3 page and slide 10: measurement and V0 (1:00)
> Thank you, Hưng. First, how we measure. On the GPU we put CUDA events around every stage and every copy; V0 uses std::chrono. One warm-up run, then 5 timed runs, and we report the mean. Loading and saving images is not timed. All versions ran on the same T4 in one Colab session, and the numbers are the mean over our 4 pairs.
> V0 takes 344 milliseconds at the small size, 742 at medium and 2616 at large. The chart shows where the time goes: the per-pixel stages 1, 2 and 6 take 78 percent at small and 97 percent at large, and detection alone 50 to 63 percent. So the per-pixel work is what the GPU must speed up.

### Slide 11: V1 (1:00)
> V1 is 11.6 to 15.3 times faster than V0. But the chart shows the problem: orange is the copies, and they take 32, 37 and 46 percent of V1's time. In V1 each stage uploads its inputs and downloads its outputs. For example, stage 3 uploads the whole blurred image, a float image, to describe at most 2000 keypoints. Nsight Systems shows 232 megabytes uploaded and 121 downloaded per run at the large size. So the next step is clear: keep the data on the GPU.

### Slide 12: V2 result (1:00)
> V2 uses the same kernels as V1, but A and B are uploaded once and only the panorama comes back: 50 megabytes up and 55 down. The copies at the large size drop from 78.8 to 9.5 milliseconds, and they now come from pinned memory. The rest also drops, from 89.1 to 44.9 milliseconds; part of that is fewer buffers to allocate and free. End to end, V2 is 2.82 times faster than V1 at the large size, and 2.06 times at small.
> Now the largest stage is detection: 29.9 of 60.8 milliseconds. That is the target of V3.

### Slide 13: V3 result (1:10)
> V3 adds shared-memory tiles. On the left: detection drops from 29.9 to 12.7 milliseconds, and the total from 60.8 to 44.4, 1.37 times faster than V2.
> On the right, the kernels measured by Nsight Systems. The fused Harris kernel takes 1.10 milliseconds instead of 2.95 for V1's four kernels, and the tiled matching 0.39 instead of 0.63. But the tiled blur and Sobel are slower than the simple ones: the L1 and L2 caches already serve the neighbour reads, so the tile only adds a barrier and the halo loads.
> And a surprise: most of the detection gain is not the kernels. The fused Harris needs 3 full-size buffers instead of 9, and on the T4 freeing one 33-megabyte buffer costs about 1 millisecond. That points to V4.

### Slide 14: V4 result (1:00)
> V4 keeps V3's kernels and only changes how memory is allocated. At the large size it is 1.33 times faster than V3: 44.4 down to 33.3 milliseconds.
> The table on the right is from Nsight Systems: cudaFree took 17.5 milliseconds per run in V3 and cudaMalloc 3.7; in V4 both are gone, and the pool calls cost 1.6. On the left, the gain is in the stages with full-size buffers: detection 12.7 to 7.2. And "outside the stages", where the frame buffers are freed after the last stage, goes from 6.8 to almost zero.
> V4 saves 3.9, 5.5 and 11.1 milliseconds at the three sizes, because the buffers grow with the image. Not all 21 milliseconds come back: cudaFree also waited for the GPU to finish, and that wait is still paid, now in cudaEventSynchronize.

### Slide 15: final comparison (1:10)
> Here is the speedup over V0 for every version and size. V4 is 49 times faster at small, 63 at medium and 79 at large. The table gives the times and the speedup over the previous version: V1 gives 12 to 15 times, V2 another 2 to 2.8, V3 another 1.25 to 1.37, and V4 another 1.33 to 1.55.
> The speedup over V0 grows with the image size because the per-pixel work grows 9 times from small to large, while the fixed costs do not: about 370 kernel launches per run, RANSAC and the refit on the host cost the same at every size.

### Slide 16: where V4's time goes (0:50)
> At the large size V4 takes 33.3 milliseconds. Warping is now the largest stage, 15.5 milliseconds: one gather per output pixel with double-precision math, plus the download of the panorama. The copies are 9 milliseconds, 27 percent, but these are only A and B in and the panorama out, the minimum for this task. Preprocessing and detection are about 7 each; detection is mostly the sort of all corners, one kernel launch per bitonic step. And stages 3 to 5 have only about 2000 threads, so the GPU is mostly idle there.

### Slide 17: gallery (0:40)
> These are the panoramas of V4 at 1920 by 1080, the same as V0's. Site1 has 400 inliers out of 447 matches, site2 370 of 549, site3 212 of 243. Edges and roof lines continue across the seam. The black parts are canvas that neither photo covers, because B becomes a trapezoid. In site3 the leaves repeat, so the ratio test drops many matches, but the matches left are good.

### Slide 18: failure case (0:50)
> Our challenging pair is blue sky with clouds. Only 37 percent of the matches are inliers at medium, and 15 percent at large, against 59 to 92 percent for the three sites. Two reasons: the sky has almost no corners, so keypoints sit on soft cloud edges whose patches look alike, and wrong matches pass the ratio test. And the clouds move between the two shots, so even correct matches do not follow one rigid homography. This is a limit of the method, not of the GPU code: all versions give the same result.

## Part 4. Key optimizations and lessons learned

### Part 4 page and slide 19: V2 (LCK, 1:10)
> Now a closer look at the optimizations, starting with V2. In V1 every stage uploads its inputs, runs its kernels and downloads its outputs. In V2 every stage is a function on device pointers, and one function, run_gpu_resident, runs all six. The code on the right: we register A and B as pinned memory once, upload them, and then each stage reads the device buffers of the stage before. At the end, one download of the panorama.
> A few things still cross the bus: some counts, and the 1000 RANSAC scores and homographies, about 80 kilobytes, because the best pick and the final refit run on the host. The copies at the large size go from 78.8 to 9.5 milliseconds.
> Bảo will explain the tiles for the stencils.

### Slide 20: V3 stencils (NDB, 1:10)
> Blur, Sobel and the Harris window sums are stencils: each output pixel reads its neighbours, so neighbouring threads read the same pixels many times. In V3 a block of 32 by 8 threads first copies its tile plus a 2-pixel halo into shared memory, one global read per pixel, waits at a barrier, and then reads every tap from shared memory. The table counts the global reads per output pixel: for example 8 down to 1.3 for Sobel, and for Harris 35 reads and 10 writes down to 3.4 reads and 1 write, because we fused its four kernels into one and its six temporary images stay in shared memory.
> The result was mixed: Harris got 2.7 times faster, but blur and Sobel did not, because the caches already caught that reuse. Fusion, fewer kernels and fewer buffers, is what paid off. Khải will now show the tiled matching.

### Slide 21: V3 matching (LCK, 0:50)
> Matching compares every descriptor of A with every descriptor of B, like a matrix product. In V1 every thread reads all descriptors of B from global memory. In V3 a block of 64 threads loads 64 descriptors of B into shared memory once, and all 64 threads compare against them: 64 times fewer global reads. The kernel went from 0.63 to 0.39 milliseconds. The right idea for an all-pairs problem, but stage 4 is under 1 percent of the time, so the total barely changes. Hưng will present V4 and close.

### Slide 22: V4 memory pool (DHDH, 1:00)
> V4 is a small change with a large effect. Every stage allocates and frees its device buffers through two helpers, dalloc and dfree, on the left. In V1 to V3 they call cudaMalloc and cudaFree. cudaFree is expensive: it waits for the GPU to finish and gives the memory back to the driver, about 1 millisecond for a 33-megabyte buffer.
> In V4 the same two helpers call cudaMallocAsync and cudaFreeAsync, the stream-ordered allocator. A freed buffer goes back to a memory pool, and the next allocation of that size takes it again, with no driver call. We set the pool's release threshold to the maximum, so it never gives memory back: the warm-up run fills it, and the timed runs allocate nothing new. No kernel changes, and 1.33 times faster at the large size. It helps repeated runs, like many pairs or video frames; a single run still pays for its first allocations.

### Slide 23: lessons and next steps (DHDH, 1:15)
> Four lessons. First, measure before you optimize: removing the copies in V2 gave 2.82 times at the large size, more than the faster kernels of V3, 1.37 times. Second, exact results on the GPU are possible: no FMA, a sort key after atomics, the same random samples; then checking is a byte compare. Third, shared memory is not automatically faster: the tiled blur and Sobel lost; the fusion won. Fourth, look outside the kernels: cudaMalloc and cudaFree took about 21 of V3's 44 milliseconds, and the memory pool gave 1.33 times with no kernel change.
> Next we would try CUDA streams, so A and B run at the same time; CUDA Graphs for the 370 short kernel launches; selecting the top 2000 corners without sorting all of them; and a faster warp, now the largest stage, with single precision and texture memory.

### Last page (DHDH, 0:15)
> Thank you for your attention!

---

## If asked (defence)

Everyone should be able to answer these, whoever wrote the code.

- **Why is V1 already 10x faster if a third to a half of it is copies?** The per-pixel stages take up to 97% of V0's time, and on the GPU they become one thread per pixel: millions of threads. Even with the copies, that gives 11.6 to 15.3x.
- **Why not streams for A and B?** Stages 3-4 have at most 2000 threads, about 30 blocks of 64, so running A and B at the same time would help. It changes the stage interface, so we cut it for time and list it as a next step.
- **Why are the tiled blur and Sobel slower?** Their reuse is small (5 or 9 taps) and the L1/L2 caches already serve it; the tile adds a `__syncthreads()` and the halo loads. Harris has much more reuse, and fusion removed 6 full-size images.
- **Why does V4 gain less than the 21 ms of `cudaMalloc` + `cudaFree`?** `cudaFree` also synchronizes: it waits for the kernels before it. With the pool that wait does not disappear; it moves to the next synchronization (`cudaEventSynchronize` grows from 0.2 to 4.3 ms per run).
- **Why is V4's speedup over V3 smaller at large (1.33) than at small (1.55)?** The saved time grows with the size (3.9, 5.5, 11.1 ms), but V3's total grows faster, because the kernels and copies grow with the pixels too.
- **Is the memory pool fair in the benchmark?** It helps every timed run after the warm-up, as it would for many pairs or video frames. A program that stitches one pair once would gain little.
- **How do you know the results are the same?** `tools/verify.py`: counts, H corners and panorama pixels against V0, all pairs and sizes; the panoramas are byte-identical.
- **What is the next bottleneck?** The warp (15.5 ms of 33.3 at large), then the copies (9 ms, already the minimum: A, B and the panorama).
