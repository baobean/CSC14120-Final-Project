# Video plan: Group 08 final presentation

For: Duy Hưng (DHDH), Chí Khải (LCK), Đỗ Bảo (NDB).
Slides: `slides/slides.pdf` (build: `cd slides && make`).
**Who says what on each slide: `docs/presentation_script.md`.** This file is only about recording, joining and uploading.
Spec: 20-30 min, YouTube **Unlisted**, link in the notebook and the README, not on Moodle.

## Who records what

"Slide n" is the number in the slide's footer.

| File | Part (spec time) | Slides | Speaker | Target |
|---|---|---|---|---|
| part1 | Opening + 1. Problem overview and approach (4-6 min) | 1, Part 1 page, 2-8 | NDB | 6:00 |
| part2 | 2. Live demo (6-9 min) | Part 2 page, 9, then Colab | DHDH | 7:00 |
| part3 | 3. Performance results and analysis (6-9 min) | Part 3 page, 10-18 | LCK | 8:30 |
| part4a | 4. V2: resident data + pinned memory | Part 4 page, 19 | LCK | 1:10 |
| part4b | 4. V3: tiles for the stencils | 20 | NDB | 1:10 |
| part4c | 4. V3: tiled matching | 21 | LCK | 0:50 |
| part4d | 4. V4: memory pool, lessons learned, closing | 22, 23, last page | DHDH | 2:30 |
| | **Total** | | | **about 27 min** |

Part 4 (spec 4-6 min) is the four short files 4a-4d, 5:40 in all.

## How to record

- Screen + voice, 1920x1080. OBS (Display Capture) or a Google Meet recording both work. Camera is optional.
- Open `slides.pdf` in full screen (presentation mode). For the demo, use the Colab tab in full screen, browser zoom 125% so the text is readable.
- Speak from `docs/presentation_script.md` in your own words; do not read the slide word for word. Leave 1 s of silence at the start and the end of each file, so it is easy to join.
- File name: `Group08_<file>_<who>.mp4`, e.g. `Group08_part3_LCK.mp4`, `Group08_part4b_NDB.mp4`.
- Upload the raw file to the shared Drive folder, then tell the group.
- Deadlines from EMERGENCY_PLAN.md section 7: raw parts on Drive by **17:00 Tue 15/12**, final video on YouTube by **21:00**. If you are late, say so in the group at once.
- **Before recording**, check your own slides: every number, and whether you can explain it. If something is wrong, tell NDB (the numbers come from `slides/data/timing_means.csv`: the means of the notebook's final T4 run of 16/12).

## Demo checklist (DHDH)

Before recording (not in the video): open the notebook on Colab with a **T4** runtime and run the setup cells (code, build, dataset), so `./stitch` and `dataset/` exist. Then run each step in its own code cell, so the video shows the cell and its output. What to say at each step is in the presentation script, part 2.

| Step | Cell | Expected (T4, 16/12 run) |
|---|---|---|
| 1 | `!make && mkdir -p out`, then `!./stitch` | the build; the list of versions 0-4. Cut a long build wait while editing |
| 2 | `!./stitch dataset/medium/site1_A.png dataset/medium/site1_B.png out/v0.png --version 0 --runs 3` | about 0.7 s end-to-end; stage 2 is the largest |
| 3 | the same with `--version 1 --runs 5` and `out/v1.png` | about 55 ms; the copies are more than a third |
| 4 | the same with `--version 4 --runs 5` and `out/v4.png` | about 12 ms; counts and H lines the same as V0's |
| 5 | the same pair at `large`: `--version 0 --runs 1`, then `--version 4 --runs 5` | V0 about 2.6 s, V4 about 33 ms |
| 6 | `!python tools/verify.py --version 4 --sizes small` | ALL PASS |
| 7 | `from IPython.display import Image, display`<br>`display(Image('out/v0.png', width=900)); display(Image('out/v4.png', width=900))` | the same panorama twice |

Your numbers will differ a little: say "about". If Colab gives a GPU other than a T4, say which one; do not compare its numbers with the slides.

## Joining and uploading (DHDH)

1. Order: part1, part2, part3, part4a, part4b, part4c, part4d.
2. Join with any editor, or with ffmpeg if all files have the same format:
   `ffmpeg -f concat -safe 0 -i list.txt -c copy Group08_Final_video.mp4` (`list.txt`: one `file 'name.mp4'` line per part).
   Check the total length: 20-30 min.
3. YouTube: title "CSC14120 Final Project - Group 08 - Panorama Stitching on the GPU", visibility **Unlisted**.
4. Send the link to NDB (README and notebook) by 21:00.
