# Video script: Group 08 final presentation

For: Duy Hưng (DHDH), Chí Khải (LCK), Đỗ Bảo (NDB).
Slides: `slides/slides.pdf` (build: `cd slides && make`). The speaker of each slide is in its top right corner.
Spec: 20-30 min, YouTube **Unlisted**, link in the notebook and the README, not on Moodle.

## Summary

| Part (spec time) | Slides (page in the PDF) | Speaker | Target |
|---|---|---|---|
| 1. Problem overview and approach (4-6 min) | 1-7 | NDB | 5:00 |
| 2. Live demo (6-9 min) | 8-9, then Colab | DHDH | 7:00 |
| 3. Performance results and analysis (6-9 min) | 10-18 | LCK | 7:30 |
| 4. Key optimizations and lessons learned (4-6 min) | 19-24 | LCK, NDB, DHDH | 5:00 |
| **Total** | | | **about 25 min** |

Each person records their own part as a separate file. Part 4 is three short recordings: LCK (V2 + tiled matching), NDB (stencils), DHDH (lessons + "thank you").

## How to record

- Screen + voice, 1920x1080. OBS (Display Capture) or a Google Meet recording both work. Camera is optional.
- Open `slides.pdf` in full screen (presentation mode). For the demo, use the Colab tab in full screen, browser zoom 125% so the text is readable.
- Speak from the bullet points below. Do not read the slide word for word. Leave 1 s of silence at the start and the end of each file, so it is easy to join.
- File name: `Group08_part<N>_<who>.mp4`, e.g. `Group08_part3_LCK.mp4`, `Group08_part4b_NDB.mp4`.
- Upload the raw file to the shared Drive folder, then tell the group.
- Deadlines from EMERGENCY_PLAN.md section 7: raw parts on Drive by **17:00 Tue 15/12**, final video on YouTube by **21:00**. If you are late, say so in the group at once.
- **Before recording**, check your own slides: every number, and whether you can explain it. If something is wrong, tell NDB (the numbers come from `slides/data/timing_all.csv`, LCK's T4 run of 13/12).

## Part 1: overview (NDB, slides 1-7, about 5 min)

| Slide | Time | Points |
|---|---|---|
| 1 Title | 0:20 | Group 08, the three members, what the project is: panorama stitching, 4 versions, V0 to V3 |
| 3 The problem | 1:00 | Two photos from one spot, B continues A, 30-50% overlap. Output: B warped into A's frame. Our own 4 pairs: 3 sites + 1 challenging, 3 sizes |
| 4 Pipeline | 1:00 | The 6 stages. Colors: per-pixel stages (lots of work), per-keypoint stages (at most 2000 threads), RANSAC (1000 independent tries). Stages 1-3 run on A, then on B |
| 5 Methods | 1:00 | One line per stage; the parameters; the same in every version so the timings are fair |
| 6 Versions | 0:50 | V0 to V3, one idea each. Why V2 is "copies" and V3 is "tiles": the order came from measuring V1 |
| 7 Correctness | 1:00 | The GPU gives V0's panorama byte for byte. The 4 tricks: no FMA, sort key after atomics, prefix-sum compaction, same RANSAC samples. Hand over: "Duy Hưng will now run it live" |

## Part 2: live demo (DHDH, slides 8-9, then Colab, about 7 min)

Prepare **before** you press record (not in the video): open the notebook on Colab with a **T4** runtime, run the setup cells (code, build, dataset), so `./stitch` and `dataset/` exist. Then run each step below in its own code cell, so the video shows the cell and its output.

| Step | Time | Cell | What to show and say |
|---|---|---|---|
| 0 | 0:20 | slide 9 | "This is what I will run" |
| 1 | 0:40 | `!make && mkdir -p out` | One nvcc build, one binary for all versions. `!./stitch` with no arguments lists the versions. (If the build is long, cut the wait while editing) |
| 2 | 1:15 | `!./stitch dataset/medium/site1_A.png dataset/medium/site1_B.png out/v0.png --version 0 --runs 3` | The GPU line, the counts line (keypoints, matches, inliers), the H line, the timing table. V0 takes about 0.6-0.7 s at 1920x1080; stage 2 (detect) is the largest |
| 3 | 1:00 | the same with `--version 1 --runs 5` and `out/v1.png` | About 47 ms. Point at `copies H2D` and `copies D2H`: almost half of the time is copying. This is why V2 exists |
| 4 | 1:00 | the same with `--version 3 --runs 5` and `out/v3.png` | About 13 ms, about 50x V0. The **counts and H lines are the same as V0's**. The copies are now small |
| 5 | 0:45 | the same pair at `large` with `--version 0 --runs 1`, then `--version 3 --runs 5` | 3840x2160: V0 about 2.3 s, V3 about 40 ms |
| 6 | 1:00 | `!python tools/verify.py --version 3 --sizes small` | It runs V0 and V3 on every pair and compares counts, H and the panorama pixels: **ALL PASS** |
| 7 | 1:00 | `from IPython.display import Image, display`<br>`display(Image('out/v0.png', width=900)); display(Image('out/v3.png', width=900))` | The two panoramas are the same. Show the seam: the roof lines continue |
| 8 | 0:15 | - | Hand over: "Chí Khải will now go through the measurements" |

The times above are from the 13/12 run on a T4. Your numbers will differ a little: say "about". If Colab gives a GPU other than a T4, say which one; do not compare its numbers with the slides.

## Part 3: results and analysis (LCK, slides 10-18, about 7.5 min)

| Slide | Time | Points |
|---|---|---|
| 11 How we measure | 1:00 | CUDA events per stage and per copy, `std::chrono` for V0, 1 warm-up + 10 runs, one T4 and one session, mean of the 4 pairs. V0: the per-pixel stages take 77% to 96% of the time, detection alone about half |
| 12 V1 | 1:00 | 10-14x faster than V0, but the copies are a third to half of the time. Each stage copies its inputs and outputs; stage 3 uploads the whole blurred image for 2000 keypoints. 232 MB up and 121 MB down per run at large |
| 13 V2 | 1:00 | Same kernels, data stays on the GPU: 50 MB up (only A and B), 55 MB down (only the panorama). Copies 80 to 11 ms at large, 3x faster overall. New largest stage: detect |
| 14 V3 | 1:15 | Left: stage 2 drops from 27 to 11 ms. Right: the fused Harris kernel and the tiled matching are faster; the tiled blur and Sobel are not (the caches already catch the reuse). Most of stage 2's gain comes from fewer buffers: `cudaFree` of a 33 MB buffer costs about 1 ms. Mention the noise line at the bottom |
| 15 Final comparison | 1:15 | 31x, 48x, 57x faster than V0. Speedup over the previous version in the table. Why it grows with size: per-pixel work grows 9x, fixed costs do not (about 370 kernel launches per run, RANSAC, host refit) |
| 16 Where V3's time goes | 0:50 | Warp is the slowest kernel, detect has the sort, `cudaFree` about 17 ms per run, stages 3-5 leave the GPU mostly idle |
| 17 Gallery | 0:40 | The 3 sites at medium; the inlier ratios; black = no photo there |
| 18 Failure case | 0:50 | The sky: few corners, look-alike patches, moving clouds. Inliers 37% at medium, 15% at large. A limit of the method, not of the GPU code. Hand over to part 4 |

## Part 4: key optimizations and lessons (about 5 min)

| Slide | Speaker | Time | Points |
|---|---|---|---|
| 20 V2: resident data + pinned | LCK | 1:15 | V1 vs V2 in one sentence each. Walk through the code: register once, two uploads, stages pass device pointers, one download. What still crosses the bus and why (the best RANSAC pick and the refit run on the host). Pinned = the DMA reads the page directly, no staging copy |
| 21 V3: tiles with halo | NDB | 1:15 | The picture: tile + 2-pixel halo, load once, barrier, read taps from shared memory. The global-read table. Fused Harris: 4 kernels and 6 temporary images become 1 kernel. Honest result: Harris faster, blur and Sobel not |
| 22 V3: tiled matching | LCK | 1:00 | All-pairs like a matrix product: a tile of 64 descriptors of B in shared memory, reused by 64 threads, 64x fewer global reads. Kernel 0.63 to 0.39 ms, but stage 4 is under 1% of the time |
| 23 Lessons learned | DHDH | 1:30 | The 4 lessons in your own words, then the next steps (memory pool first: about 40 to 25-28 ms at large, no kernel change) |
| 24 Thank you | DHDH | 0:15 | The final speedups, thanks |

## Joining and uploading (DHDH)

1. Order: part 1, part 2, part 3, part 4a (LCK, slide 20), part 4b (NDB, slide 21), part 4c (LCK, slide 22), part 4d (DHDH, slides 23-24). LCK may record 4a and 4c as one file with slide 21 skipped.
2. Join with any editor, or with ffmpeg if all files have the same format:
   `ffmpeg -f concat -safe 0 -i list.txt -c copy Group08_Final_video.mp4` (`list.txt`: one `file 'name.mp4'` line per part).
   Check the total length: 20-30 min.
3. YouTube: title "CSC14120 Final Project - Group 08 - Panorama Stitching on the GPU", visibility **Unlisted**.
4. Send the link to NDB (README and notebook) by 21:00.
