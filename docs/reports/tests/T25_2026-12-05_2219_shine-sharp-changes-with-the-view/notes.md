# T25 · shine: SHARP changes with the view

- **When:** 2026-12-05 22:19 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `82ddd5d`
- **Cost:** about $0.17
- **Verdict:** works (the dark band nearly gone; kept in the presets)
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run25/`

## Tested

The cure for what test 24 measured: `--shine`. Each of SHARP's Gaussians takes the trained splat's spherical harmonics above the constant (how its colour changes with the view), blended as the Gaussian's own frame sees them at its pixel; its own colour is then set so that from its frame's camera it shows exactly what it showed. So SHARP's detail stays, and from any other camera it brightens and darkens as the trained splat under and beside it does. Three fusions with 8 frames: front-facing 0.9, 0.7 and 0.5. SHARP's splats of the eight frames came from test 23's run, so SHARP was not set up.

## Settings

`stage --front-frame 00004 --preset gradient --frames 8 --shine`, the same with `--facing 0.7`, and with `--facing 0.5`. Measured with `view_light.py` (test 24's seven pairs) and `sharp_layers.py`.

## Result

**The dark band is nearly gone.** From 45° round the back (frame 00086) the dark piece beside the ear is gone, and in the views turned 20° and 40° and tilted 15° and 30° the helmet is even where test 21 has a dark blotch. From straight behind (00114) a fainter, darker area is still there with a soft edge: in the helmet's belt the fused splat was 12% darker than the trained one (0.283 against 0.323) and is 7% darker (0.299); at 00119 it was 8% and is 3.5% (0.306 against 0.317). **The fused splat now changes with the view as the video does**: what frame 00095 looks at from the front is × 1.36 brighter from 00119 (the video × 1.35, without shine × 1.26); the other pairs × 1.27 (video 1.27), 0.88 (0.78), 1.38 (1.36), 1.31 (1.38), 0.78 (0.80), and on the face 1.15 (1.16). What is left is 5 to 8% either way: the harmonics are the trained splat's as one frame sees them blended, not fitted to the other views. The face is as it was: clean at 0.9, the far eye's highlight still broken (two frames share that eye). **At 0.7** shine takes the dark mottling off the helmet too, and pale scuffs stay, as do the flecks beside the near eye; at 0.5 more of them. 0.9 stays the setting. So `--shine` is in the presets with several frames (gradient, claim) and the app has a switch for it. Counts and times: 0.9: 552,466 Gaussians (233,165 of SHARP's), 28 s with the mesh; 0.7: 842,621, 18 s; 0.5: 984,436, 19 s. Not tested: shine with one frame (the shell preset stays without).

## Pictures

**T25-1_side-by-side-back.jpg** · The back frame 00114, close. Left to right: the video's frame, the trained splat, test 21 with front-facing 0.9 and no shine, 0.9 with shine, test 21 with 0.7 and no shine, 0.7 with shine. With shine the band at 0.9 is faint; at 0.7 the dark mottling is gone and pale scuffs stay.

![side by side, back](T25-1_side-by-side-back.jpg)

**T25-2_side-by-side-back-45.jpg** · Frame 00086, 45° round from the back, close. Left to right: the video's frame, the trained splat, test 21 with front-facing 0.9 and no shine, 0.9 with shine, test 21 with 0.7 and no shine, 0.7 with shine. The dark piece beside the ear is gone.

![side by side, back 45](T25-2_side-by-side-back-45.jpg)

**T25-3_side-by-side-front.jpg** · The front frame 00004, close. Left to right: the video's frame, the trained splat, test 21 with front-facing 0.9 and no shine, 0.9 with shine, test 21 with 0.7 and no shine, 0.7 with shine. The face is unchanged by shine.

![side by side, front](T25-3_side-by-side-front.jpg)

**T25-4_turns-back-three-rows.jpg** · Turned 40° and 20° left and right from the back frame. Rows: the trained splat, test 21 with 0.9 and no shine, 0.9 with shine.

![turns, back, three rows](T25-4_turns-back-three-rows.jpg)

**T25-5_tilts-back-three-rows.jpg** · Tilted 30° and 15° lower and higher from the back frame; the same three rows.

![tilts, back, three rows](T25-5_tilts-back-three-rows.jpg)

**T25-6_close-up-back.jpg** · The back frame 00114, every column; below, 15° higher. Columns: the frame, SHARP alone, the trained splat, test 21 with 0.9 (no shine), 0.9 with shine, test 21 with 0.7 (no shine), 0.7 with shine, 0.5 with shine, and which frame gave which part (0.7).

![close-up, back](T25-6_close-up-back.jpg)

**T25-7_close-up-back-45.jpg** · Frame 00086, every column.

![close-up, back 45](T25-7_close-up-back-45.jpg)

**T25-8_close-up-front.jpg** · The front frame 00004, every column.

![close-up, front](T25-8_close-up-front.jpg)

**T25-9_turns-back.jpg** · Every row, turned from the back frame.

![turns, back](T25-9_turns-back.jpg)

**T25-10_tilts-back.jpg** · Every row, tilted from the back frame.

![tilts, back](T25-10_tilts-back.jpg)

**T25-11_the-layers-back.jpg** · With shine at 0.9, from frame 00119's camera: the frame, the trained splat, the fused splat, SHARP's layer alone (two ways of blending), how much it covers, the trained splat's remainder.

![the layers, back](T25-11_the-layers-back.jpg)
