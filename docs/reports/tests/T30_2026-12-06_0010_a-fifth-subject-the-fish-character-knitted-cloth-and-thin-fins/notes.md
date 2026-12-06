# T30 · a fifth subject: the fish character, knitted cloth and thin fins

- **When:** 2026-12-06 00:10 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `e5399a0`
- **Cost:** about $0.54
- **Verdict:** the trained splat alone is the cleanest: it is already sharp. One frame adds a little head-on and smears 20° round; eight frames add small flaws on 5% of the surface
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run30-fish/`

## Tested

The same recipe on a whole figure with a lot of fine texture of its own: the fish character in a knitted jumper and dungarees, holding a clear cup (`docs/reports/data/289x7b2`, 1440×1440, 242 frames, generated) through everything on one GPU with `docs/reports/figures/subject_run.sh`: 220 frames, cutout, camera poses, training (15,000 steps), mesh, SHARP on eight frames, and three fusions: the `gradient` preset (eight frames, shine), the same with `--even 36`, and the `shell` preset with one frame.

## Settings

`V=289x7b2 F=00055 RUN=run30-fish bash docs/reports/figures/subject_run.sh`. Training: `--steps 15000 --sh-degree 2 --strategy mcmc --masked --pose-opt --eval-split-every 16`. Fusions: `stage --front-frame 00055 --preset gradient --frames 8`, the same with `--even 36`, and `--preset shell --frames 1`.

## Result

**Everything before the fusion went through at the first try.** Cutout 44 s. Poses: 220 of 220 images at COLMAP's ordinary start, 83,292 points (the most of any subject: scales and knit give it much to hold on to), 0.62 px, in 262 s; focal length 7,521 px, 10.9° across. Training 351 s: 25.7 dB and SSIM 0.909 on the 14 frames held out, 334,510 Gaussians. **The trained splat is already sharp**: the weave of the jumper, the seams of the dungarees and the scales are there from every side, and the clear cup holds. **Eight frames all round add little and a few flaws.** SHARP lands on 7,686 of the mesh's 152,464 triangles, 5%, and on 5,715 of those it is thinning out: the bib, a sleeve, part of the tail. In the pictures: a dark smudge on the shorts, flecks beside the paw and on the fin behind the head. **Even** (0.049 of full brightness off the trained splat in the large before, 0.015 after; 0.051 and 0.016 from nine cameras between) takes some of the flecks away. **One frame as a shell** has fewer of SHARP's Gaussians than on any other subject (85,802: its cleaning drops most of what lies on cloth folds and behind the cup); head-on the knit is a little crisper than the trained splat's, and 12 frames round (about 20°) it already shows brown smears on the sleeve, a ragged patch on the shorts and a speckled hand. Fusions: 89 s the first (with the mesh and SHARP on eight frames), 20 s with even, 8 s one frame.

## Pictures

**T30-1_side-by-side-front.jpg** · The front frame 00055, close on the middle of the figure. The video's frame, the trained splat, 8 frames with shine; below: 8 frames with shine and even, one frame (shell), which frame gave which part. Hardly a difference: the trained splat is already sharp.

![side by side, front](T30-1_side-by-side-front.jpg)

**T30-2_front-15-higher.jpg** · From 15° above the frame (no frame of the video): SHARP alone, the trained splat, 8 frames with shine; below: with shine and even, one frame, which frame gave which part.

![front, 15 higher](T30-2_front-15-higher.jpg)

**T30-3_side-by-side-back.jpg** · Frame 00157, from behind, close. The video's frame, the trained splat, 8 frames with shine; below: 8 frames with shine and even, one frame (shell), which frame gave which part.

![side by side, back](T30-3_side-by-side-back.jpg)

**T30-4_side-by-side-three-quarter.jpg** · Frame 00067, 12 frames round from the front, close. The video's frame, the trained splat, 8 frames with shine; below: 8 frames with shine and even, one frame (shell), which frame gave which part. One frame smears the sleeve and the shorts here.

![side by side, three quarter](T30-4_side-by-side-three-quarter.jpg)

**T30-5_turns-front.jpg** · The whole figure turned 40° and 20° left and right from the front frame. Rows: SHARP alone from this frame, the trained splat, 8 frames with shine, with shine and even, one frame (shell), which frame gave which part.

![turns, front](T30-5_turns-front.jpg)

**T30-6_tilts-front.jpg** · Tilted 30° and 15° lower and higher from the front frame. Rows: SHARP alone from this frame, the trained splat, 8 frames with shine, with shine and even, one frame (shell), which frame gave which part.

![tilts, front](T30-6_tilts-front.jpg)

**T30-7_turns-back.jpg** · Turned from frame 00157. Rows: SHARP alone from this frame, the trained splat, 8 frames with shine, with shine and even, one frame (shell), which frame gave which part.

![turns, back](T30-7_turns-back.jpg)

**T30-8_close-up-front.jpg** · The front frame 00055, every column; below, 15° higher.

![close-up, front](T30-8_close-up-front.jpg)

**T30-9_close-up-back.jpg** · Frame 00157, every column; below, 15° higher.

![close-up, back](T30-9_close-up-back.jpg)

**T30-10_close-up-three-quarter.jpg** · Frame 00067, every column; below, 15° higher.

![close-up, three quarter](T30-10_close-up-three-quarter.jpg)
