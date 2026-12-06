# T31 · a sixth subject: the green creature, and the first run of --around

- **When:** 2026-12-06 00:29 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `7e01dac`
- **Cost:** about $0.47
- **Verdict:** the trained splat alone is the cleanest again. `--around` puts SHARP on four times as much of the surface (3% for 0.8%) and what it adds is ragged speckle: more of SHARP is not better. A negative result for the new setting
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run31-green/`

## Tested

Two things at once. The recipe on a sixth subject: a green dragon-like creature, a smooth glossy whole figure with large thin ears and a fin of a tail, on a pale grey backdrop (`docs/reports/data/22nbml8`, 1740×1192, 242 frames, generated), through everything on one GPU with `docs/reports/figures/subject_run.sh`. And the first run of `--around` (commit 77c163f): the front-facing rule measured round the turntable's axis only, so that each frame holds a strip of the subject from top to bottom instead of a patch at camera height. Four fusions: the `gradient` preset (eight frames, shine), the same with `--around`, the same with `--even 36`, and the `shell` preset with one frame.

## Settings

`V=22nbml8 F=00049 RUN=run31-green VARIANTS='shine=--preset gradient --frames 8|shine-around=--preset gradient --frames 8 --around|shine-even=--preset gradient --frames 8 --even 36|shell-one-frame=--preset shell --frames 1' bash docs/reports/figures/subject_run.sh`. Training: `--steps 15000 --sh-degree 2 --strategy mcmc --masked --pose-opt --eval-split-every 16`.

## Result

**Everything before the fusion went through at the first try.** Cutout 43 s. Poses: 220 of 220 images at COLMAP's ordinary start, 19,353 points, 0.957 px, in 119 s; focal length 13,394 px, 7.4° across, the longest lens of the six. Training 314 s: 22.9 dB and SSIM 0.9125 on the 14 frames held out, the lowest of the six subjects, 269,000 Gaussians: the body is clean, the thin ears and the tail fin are soft at their edges. Mesh 152,236 triangles. **Eight frames with the plain rule add next to nothing**: SHARP lands on 1,192 triangles, 0.8% of the surface, the least of any subject (4,816 of its Gaussians), as two small patches and specks. The picture is the trained splat's with a few flecks. **`--around` does what it was written for and it does not help**: 4,540 triangles (3%), 17,461 of SHARP's Gaussians, and on 3,564 of those triangles SHARP is thinning out. In the pictures the extra is ragged speckle: on the hip and under the wing from behind, beside the arm and on the flank from the front and the three-quarter view. Nothing became sharper for it. The strips are there in the numbers; what fills them is SHARP's surface seen at a slant, which is its weak side. **Even** (0.066 of full brightness off the trained splat in the large before, 0.017 after; 0.061 and 0.017 from nine cameras between) changes nothing one can see on 0.8% of the surface. **One frame as a shell** keeps 15,512 of SHARP's 220,670 Gaussians on the subject (188,755 lie on a surface seen from the side: a rounded figure through a long lens); head-on the face is a touch crisper, and 13 frames round (about 21°) there are pale flecks on the forehead and a rough patch on the thigh, from behind dark specks and a pink fleck on the head. On a smooth figure there is little fine detail for SHARP to add, so its flaws are all that shows. Fusions: 90 s the first (with the mesh and SHARP on eight frames), 18 s with `--around`, 20 s with even, 8 s one frame.

## Pictures

**T31-1_side-by-side-front.jpg** · The front frame 00049, close on the head and chest. The video's frame, the trained splat, 8 frames with shine; below: 8 frames with shine and `--around`, with shine and even, one frame (shell).

![side by side, front](T31-1_side-by-side-front.jpg)

**T31-2_front-15-higher.jpg** · From 15° above the frame (no frame of the video): SHARP alone, the trained splat, 8 frames with shine; below: with shine and `--around`, with shine and even, one frame.

![front, 15 higher](T31-2_front-15-higher.jpg)

**T31-3_side-by-side-back.jpg** · Frame 00145, from behind, close. The video's frame, the trained splat, 8 frames with shine; below: 8 frames with shine and `--around`, with shine and even, one frame (shell). `--around` leaves speckle on the hip and under the wing.

![side by side, back](T31-3_side-by-side-back.jpg)

**T31-4_side-by-side-three-quarter.jpg** · Frame 00062, 13 frames round from the front, close. The video's frame, the trained splat, 8 frames with shine; below: 8 frames with shine and `--around`, with shine and even, one frame (shell). `--around` leaves a ragged patch on the flank; one frame flecks the forehead and the thigh.

![side by side, three quarter](T31-4_side-by-side-three-quarter.jpg)

**T31-5_turns-front.jpg** · The whole figure turned 40° and 20° left and right from the front frame. Rows: SHARP alone from this frame, the trained splat, 8 frames with shine, with shine and `--around`, with shine and even, one frame (shell), which frame gave which part.

![turns, front](T31-5_turns-front.jpg)

**T31-6_tilts-front.jpg** · Tilted 30° and 15° lower and higher from the front frame. Rows: SHARP alone from this frame, the trained splat, 8 frames with shine, with shine and `--around`, with shine and even, one frame (shell), which frame gave which part.

![tilts, front](T31-6_tilts-front.jpg)

**T31-7_turns-back.jpg** · Turned from frame 00145. Rows: SHARP alone from this frame, the trained splat, 8 frames with shine, with shine and `--around`, with shine and even, one frame (shell), which frame gave which part.

![turns, back](T31-7_turns-back.jpg)

**T31-8_close-up-front.jpg** · The front frame 00049. Columns: the video's frame, SHARP alone, the trained splat, 8 frames with shine, with shine and `--around`, with shine and even, one frame (shell), which frame gave which part; below, 15° higher.

![close-up, front](T31-8_close-up-front.jpg)

**T31-9_close-up-back.jpg** · Frame 00145. Columns: the video's frame, SHARP alone, the trained splat, 8 frames with shine, with shine and `--around`, with shine and even, one frame (shell), which frame gave which part; below, 15° higher.

![close-up, back](T31-9_close-up-back.jpg)

**T31-10_close-up-three-quarter.jpg** · Frame 00062. Columns: the video's frame, SHARP alone, the trained splat, 8 frames with shine, with shine and `--around`, with shine and even, one frame (shell), which frame gave which part; below, 15° higher.

![close-up, three quarter](T31-10_close-up-three-quarter.jpg)
