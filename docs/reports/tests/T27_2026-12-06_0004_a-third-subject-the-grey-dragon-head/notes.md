# T27 · a third subject: the grey dragon head

- **When:** 2026-12-06 00:04 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `d158d9e`
- **Cost:** about $0.46 (and about $0.36 for two tries that stopped at the camera poses)
- **Verdict:** one frame on the face is better than the trained splat alone; eight frames all round are worse: ragged pale patches on the back, torn rims of the eyes
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run27-grey/`

## Tested

The same recipe on a subject with matt, smooth skin: the grey dragon head (`docs/reports/data/2yd1dnp`, 1292×1604, 242 frames, generated) through everything on one GPU with `docs/reports/figures/subject_run.sh`: 220 frames, cutout, camera poses, training (15,000 steps), mesh, SHARP on eight frames, and three fusions: the `gradient` preset (eight frames, shine), the same with `--even 36`, and the `shell` preset with one frame. It is filed after test 28 although numbered before it: its camera poses took three tries.

## Settings

`V=2yd1dnp F=00001 RUN=run27-grey bash docs/reports/figures/subject_run.sh`. Training: `--steps 15000 --sh-degree 2 --strategy mcmc --masked --pose-opt --eval-split-every 16`. Fusions: `stage --front-frame 00001 --preset gradient --frames 8`, the same with `--even 36`, and `--preset shell --frames 1`.

## Result

**The camera poses were the hard part.** The skin is smooth and the lens very long, so COLMAP's ordinary start placed 0 to 4 of the 220 images in three runs. `host/poses.py` now tries again by itself with the focal length held at 4 × the picture's longer side (6,416 px, 11.5° across) and lets COLMAP start from another pair of images when a start stalls: here it started twice (models of 3 and 220 images) and placed 220 of 220, 15,767 points, 1.00 px. Cutout 44 s. **The trained splat is softer than the other subjects'**: 24.5 dB and SSIM 0.927 on the 14 frames held out (the brown dragon: 27.6 dB), 306,130 Gaussians, 348 s; the fur is smoothed away, and tilted 30° the eye turns into a grey smudge. **Eight frames all round make it worse.** SHARP lands on 16,633 of the mesh's 184,652 triangles, 9% (the fox 16%, the brown dragon 5%), and on 13,061 of those it is thinning out: a belt of patches at the cameras' height. On the face the patches tear the rim of both eyes; on the back they are pale and mottled with ragged edges and dark flecks along the fin. **Even does not help here**: 0.042 of full brightness off the trained splat in the large before, 0.023 after (0.044 and 0.023 from nine cameras between), and to the eye the patches on the back are as plain as before, whiter if anything. **One frame as a shell is the best picture of this subject**: 214,779 of SHARP's Gaussians on the face, the fur back, both eyes whole, and clean when turned 40° and tilted 30°, where the trained splat's eye smudges; behind, it is the trained splat untouched. A few dark specks on the tongue. Fusions: 88 s the first (with the mesh and SHARP on eight frames), 17 s with even, 8 s one frame.

## Pictures

**T27-1_side-by-side-front.jpg** · The front frame 00001, close. The video's frame, the trained splat, 8 frames with shine; below: 8 frames with shine and even, one frame (shell), which frame gave which part. One frame is the cleanest and sharpest; eight frames tear the eyes' rims.

![side by side, front](T27-1_side-by-side-front.jpg)

**T27-2_front-15-higher.jpg** · From 15° above the frame (no frame of the video): SHARP alone, the trained splat, 8 frames with shine; below: with shine and even, one frame, which frame gave which part.

![front, 15 higher](T27-2_front-15-higher.jpg)

**T27-3_side-by-side-back.jpg** · Frame 00100, from behind, close. The video's frame, the trained splat, 8 frames with shine; below: 8 frames with shine and even, one frame (shell), which frame gave which part. Pale ragged patches with eight frames; one frame leaves the back as trained.

![side by side, back](T27-3_side-by-side-back.jpg)

**T27-4_back-15-higher.jpg** · From 15° above the frame (no frame of the video): SHARP alone, the trained splat, 8 frames with shine; below: with shine and even, one frame, which frame gave which part.

![back, 15 higher](T27-4_back-15-higher.jpg)

**T27-5_side-by-side-three-quarter.jpg** · Frame 00022, half-way between two frames SHARP was given, close. The video's frame, the trained splat, 8 frames with shine; below: 8 frames with shine and even, one frame (shell), which frame gave which part.

![side by side, three quarter](T27-5_side-by-side-three-quarter.jpg)

**T27-6_side-by-side-back-side.jpg** · Frame 00113, half-way between two frames SHARP was given, close. The video's frame, the trained splat, 8 frames with shine; below: 8 frames with shine and even, one frame (shell), which frame gave which part.

![side by side, back side](T27-6_side-by-side-back-side.jpg)

**T27-7_turns-front.jpg** · Turned 40° and 20° left and right from the front frame. Rows: SHARP alone from this frame, the trained splat, 8 frames with shine, with shine and even, one frame (shell), which frame gave which part.

![turns, front](T27-7_turns-front.jpg)

**T27-8_tilts-front.jpg** · Tilted 30° and 15° lower and higher from the front frame. Rows: SHARP alone from this frame, the trained splat, 8 frames with shine, with shine and even, one frame (shell), which frame gave which part.

![tilts, front](T27-8_tilts-front.jpg)

**T27-9_turns-back.jpg** · Turned from frame 00100. Rows: SHARP alone from this frame, the trained splat, 8 frames with shine, with shine and even, one frame (shell), which frame gave which part.

![turns, back](T27-9_turns-back.jpg)

**T27-10_tilts-back.jpg** · Tilted from frame 00100. Rows: SHARP alone from this frame, the trained splat, 8 frames with shine, with shine and even, one frame (shell), which frame gave which part.

![tilts, back](T27-10_tilts-back.jpg)

**T27-11_close-up-front.jpg** · The front frame 00001, every column; below, 15° higher.

![close-up, front](T27-11_close-up-front.jpg)

**T27-12_close-up-back.jpg** · Frame 00100, every column; below, 15° higher.

![close-up, back](T27-12_close-up-back.jpg)

**T27-13_close-up-three-quarter.jpg** · Frame 00022, every column; below, 15° higher.

![close-up, three quarter](T27-13_close-up-three-quarter.jpg)

**T27-14_close-up-back-side.jpg** · Frame 00113, every column; below, 15° higher.

![close-up, back side](T27-14_close-up-back-side.jpg)
