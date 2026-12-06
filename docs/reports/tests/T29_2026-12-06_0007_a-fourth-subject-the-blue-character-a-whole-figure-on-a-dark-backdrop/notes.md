# T29 · a fourth subject: the blue character, a whole figure on a dark backdrop

- **When:** 2026-12-06 00:07 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `e5399a0`
- **Cost:** about $0.54
- **Verdict:** one frame is better than the trained splat alone from the front; eight frames all round are worse: a torn ornament, ragged scraps, on 5% of the surface
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run29-blue/`

## Tested

The same recipe on a whole figure with glossy skin, cloth, long hair and a tail, on a near-black backdrop: the blue character (`docs/reports/data/281do1p`, 1180×1756, 289 frames, generated) through everything on one GPU with `docs/reports/figures/subject_run.sh`: 220 frames, cutout, camera poses, training (15,000 steps), mesh, SHARP on eight frames, and three fusions: the `gradient` preset (eight frames, shine), the same with `--even 36`, and the `shell` preset with one frame.

## Settings

`V=281do1p F=00027 RUN=run29-blue bash docs/reports/figures/subject_run.sh`. Training: `--steps 15000 --sh-degree 2 --strategy mcmc --masked --pose-opt --eval-split-every 16`. Fusions: `stage --front-frame 00027 --preset gradient --frames 8`, the same with `--even 36`, and `--preset shell --frames 1`.

## Result

**Everything before the fusion went through at the first try**, dark backdrop and all. Cutout 40 s. Poses: 220 of 220 images at COLMAP's ordinary start, 34,670 points, 0.74 px, in 231 s; the longest lens yet (focal length 9,632 px, 7.0° across). Training 389 s: 24.6 dB and SSIM 0.888 on the 14 frames held out, 317,732 Gaussians; the trained splat is clean from every side, a little soft, and frays at the cap when tilted 30° up. **Eight frames all round make it worse.** SHARP lands on 6,415 of the mesh's 121,338 triangles, 5%, and on 4,592 of those it is thinning out: a few patches at the height of the chest, none on the head, legs or tail. In them the gold ornament on the chest is torn, with pale scraps round it, the ribs' edge is ragged and the arm's outline speckled. **Even** (0.039 of full brightness off the trained splat in the large before, 0.016 after; 0.039 and 0.017 from nine cameras between) changes the tone and leaves the tears. **One frame as a shell is the best from the front**: 203,947 of SHARP's Gaussians over the whole figure, the seams of the cloth, the skin's grain and the face sharper than the trained splat, the ornament whole; turned 40° and tilted 30° it holds, with some speckle on the thigh at 40° left. From behind it is the trained splat, with one dark fleck in the hair. Fusions: 86 s the first (with the mesh and SHARP on eight frames), 17 s with even, 7 s one frame.

## Pictures

**T29-1_side-by-side-front.jpg** · The front frame 00027, close on the middle of the figure. The video's frame, the trained splat, 8 frames with shine; below: 8 frames with shine and even, one frame (shell), which frame gave which part. One frame is the sharpest; eight frames tear the ornament on the chest.

![side by side, front](T29-1_side-by-side-front.jpg)

**T29-2_front-15-higher.jpg** · From 15° above the frame (no frame of the video): SHARP alone, the trained splat, 8 frames with shine; below: with shine and even, one frame, which frame gave which part.

![front, 15 higher](T29-2_front-15-higher.jpg)

**T29-3_side-by-side-back.jpg** · Frame 00125, from behind, close. The video's frame, the trained splat, 8 frames with shine; below: 8 frames with shine and even, one frame (shell), which frame gave which part.

![side by side, back](T29-3_side-by-side-back.jpg)

**T29-4_side-by-side-three-quarter.jpg** · Frame 00041, half-way between two frames SHARP was given, close. The video's frame, the trained splat, 8 frames with shine; below: 8 frames with shine and even, one frame (shell), which frame gave which part.

![side by side, three quarter](T29-4_side-by-side-three-quarter.jpg)

**T29-5_turns-front.jpg** · The whole figure turned 40° and 20° left and right from the front frame. Rows: SHARP alone from this frame, the trained splat, 8 frames with shine, with shine and even, one frame (shell), which frame gave which part.

![turns, front](T29-5_turns-front.jpg)

**T29-6_tilts-front.jpg** · Tilted 30° and 15° lower and higher from the front frame. Rows: SHARP alone from this frame, the trained splat, 8 frames with shine, with shine and even, one frame (shell), which frame gave which part.

![tilts, front](T29-6_tilts-front.jpg)

**T29-7_turns-back.jpg** · Turned from frame 00125. Rows: SHARP alone from this frame, the trained splat, 8 frames with shine, with shine and even, one frame (shell), which frame gave which part.

![turns, back](T29-7_turns-back.jpg)

**T29-8_close-up-front.jpg** · The front frame 00027, every column; below, 15° higher.

![close-up, front](T29-8_close-up-front.jpg)

**T29-9_close-up-back.jpg** · Frame 00125, every column; below, 15° higher.

![close-up, back](T29-9_close-up-back.jpg)

**T29-10_close-up-three-quarter.jpg** · Frame 00041, every column; below, 15° higher.

![close-up, three quarter](T29-10_close-up-three-quarter.jpg)
