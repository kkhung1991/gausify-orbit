# T28 · a second subject: the brown dragon bust

- **When:** 2026-12-05 23:04 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `7f29165`
- **Cost:** about $0.55
- **Verdict:** the recipe does not carry over cleanly: the trained splat alone is the cleanest; SHARP covers 5% of the surface and its edges are ragged
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run28-brown/`

## Tested

Whether the recipe tuned on the fox holds on another subject. A second turnaround video the user gave (`docs/reports/data/2j7gd7h`, a brown dragon bust, 1292×1604, 242 frames, generated) through everything on one GPU with `docs/reports/figures/subject_run.sh`: 220 frames, cutout, camera poses, training (15,000 steps), mesh, SHARP on eight frames, and three fusions: the `gradient` preset (eight frames, shine), the same with `--even 36`, and the `shell` preset with one frame.

## Settings

`V=2j7gd7h F=00051 RUN=run28-brown bash docs/reports/figures/subject_run.sh`. Training: `--steps 15000 --sh-degree 2 --strategy mcmc --masked --pose-opt --eval-split-every 16`. Fusions: `stage --front-frame 00051 --preset gradient --frames 8`, the same with `--even 36`, and `--preset shell --frames 1`.

## Result

**Everything before the fusion went as on the fox.** Cutout 45 s. Poses: 220 of 220 images, 46,224 points, 0.62 px, in 174 s; the lens is longer still (focal length 6,121 px, 12° across). Training 381 s: 27.6 dB and SSIM 0.945 on the 14 frames held out, 325,354 Gaussians. The trained splat is clean from every side, tilted too. **The fusion is not better than it.** With eight frames SHARP lands on 7,370 of the mesh's 158,944 triangles, 5% (the fox: 31,427 of 200,000, 16%), and on 5,453 of those it is thinning out: small patches across the face at the cameras' height, not a layer. The reason is the front-facing rule (`--facing 0.9`): a frame holds what lies within 26° of the line from the middle of the subject's box to its camera, and on a bust that middle is in the neck, so each frame is left a patch of cheek or jaw. In the patches the skin is finer (the scales on the cheek). At their edges it is worse than the trained splat: dark red scraps behind the jaw, flecks on the forehead and pale scraps on the neck. **Even** (0.042 of full brightness off the trained splat in the large before, 0.015 after; 0.040 and 0.016 from nine cameras between) fades the scraps a little and leaves them. **One frame as a shell** (213,034 of SHARP's Gaussians) is sharp from its own camera except for the eye, which is torn, and a dark mottled patch under it; turned 40° it shows pale patches on the neck and chest, as on the fox. Fusions: 88 s the first (with the mesh and SHARP on eight frames), 18 s with even, 7 s one frame. **A mistake of mine**: two of the four sheets (5 frames before the back, and a half-way frame) were not drawn, their frames being among the every-16th held out of the training; the script now takes the frame after. So there are no pictures from behind for this subject yet.

## Pictures

**T28-1_side-by-side-three-quarter.jpg** · Frame 00065, close. The video's frame, the trained splat, 8 frames with shine; below: 8 frames with shine and even, one frame (shell), which frame gave which part. The trained splat is the cleanest; ragged scraps at the edges of SHARP's patches.

![side by side, three quarter](T28-1_side-by-side-three-quarter.jpg)

**T28-2_side-by-side-front.jpg** · The front frame 00051, close. The video's frame, the trained splat, 8 frames with shine; below: 8 frames with shine and even, one frame (shell), which frame gave which part.

![side by side, front](T28-2_side-by-side-front.jpg)

**T28-3_three-quarter-15-higher.jpg** · From 15° above frame 00065 (no frame of the video), close: SHARP alone, the trained splat, 8 frames with shine; below: with shine and even, one frame, which frame gave which part.

![three quarter, 15 higher](T28-3_three-quarter-15-higher.jpg)

**T28-4_turns-front.jpg** · Turned 40° and 20° left and right from the front frame. Rows: SHARP alone from this frame, the trained splat, 8 frames with shine, with shine and even, one frame (shell), which frame gave which part.

![turns, front](T28-4_turns-front.jpg)

**T28-5_tilts-front.jpg** · Tilted 30° and 15° lower and higher from the front frame. Rows: SHARP alone from this frame, the trained splat, 8 frames with shine, with shine and even, one frame (shell), which frame gave which part.

![tilts, front](T28-5_tilts-front.jpg)

**T28-6_turns-three-quarter.jpg** · Turned from frame 00065. Rows: SHARP alone from this frame, the trained splat, 8 frames with shine, with shine and even, one frame (shell), which frame gave which part.

![turns, three quarter](T28-6_turns-three-quarter.jpg)

**T28-7_tilts-three-quarter.jpg** · Tilted from frame 00065. Rows: SHARP alone from this frame, the trained splat, 8 frames with shine, with shine and even, one frame (shell), which frame gave which part.

![tilts, three quarter](T28-7_tilts-three-quarter.jpg)

**T28-8_close-up-front.jpg** · The front frame 00051, every column; below, 15° higher.

![close-up, front](T28-8_close-up-front.jpg)

**T28-9_close-up-three-quarter.jpg** · Frame 00065, every column; below, 15° higher.

![close-up, three quarter](T28-9_close-up-three-quarter.jpg)
