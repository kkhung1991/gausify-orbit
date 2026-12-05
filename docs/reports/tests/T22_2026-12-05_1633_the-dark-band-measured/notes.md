# T22 · the dark band, measured

- **When:** 2026-12-05 16:33 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `ddaac84`
- **Cost:** about $0.10
- **Verdict:** measured; its reading was wrong (see tests 23 and 24)
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run22/`

## Tested

After test 21's wrong guess: what the two layers of a fused splat are by themselves. A fused file has the trained splat's Gaussians first and SHARP's last, so it can be cut in two and each part shown alone from a frame's camera (`docs/reports/figures/sharp_layers.py`): how much of the view SHARP's layer covers, its own colour blended as the fused file blends it (sRGB values) and as SHARP blends (linear light), and what is left of the trained splat under it. Measured on test 21's 8 frames with both fixes at the back frames 00119 (one of the eight) and 00114, the same before the fixes (test 20), and on the face at the front frame 00004, for 8 frames and for test 19's one-frame shell.

## Settings

`sharp_layers.py <fused.ply> <SHARP's Gaussians> <frame> <out> --trained … --data … --box 0.38,0.34,0.62,0.56` (the helmet's belt at 00119; `0.30,0.25,0.75,0.75` for the face at 00004).

## Result

**What is kept of SHARP is itself darker than the frame, on the helmet only.** In the belt on the back of the helmet (frame 00119, 97,117 pixels) SHARP's layer covers 98% of the view, so nothing shows through it; its own brightness is 0.248 where the frame has 0.319 and the trained splat 0.317: **22% darker**. The fused splat shows 0.292 there. Blending in linear light instead makes 0.254: the colour space is not it. Before test 21's fixes the numbers are the same (0.248 against 0.317). At 00114 the same (0.251 against 0.327). **On the face it is right**: SHARP's layer 0.407, the frame 0.403 (8 frames); 0.405 against 0.410 for the one-frame shell. So the three guesses fall: not see-through, not the missing trained splat under it, not the blending. What is left: the clean-up. SHARP's whole splat does show the frame's brightness (that is what its tone is matched on), and the clean-up then takes away its large, faint and floating Gaussians. On matt skin and fur they carry little; on glossy leather they carry the gloss, and what stays is the darker leather under it. The cure to try (test 23): match the tone a second time, on what is kept, shown by itself. **Corrected since:** the numbers stand, this reading does not. Test 23 showed that what is kept of each frame is as bright as the trained splat from its own camera; test 24, that the leather itself is a third brighter from 45° round, and that the dark part of the belt is the pieces of frames farther round, seen from here. It is gloss, but not gloss lost in the clean-up: gloss that SHARP's one colour a Gaussian cannot follow.

## Pictures

**T22-1_the-layers-back.jpg** · The helmet's belt from frame 00119's camera. Left to right: the video's frame, the trained splat, the fused splat (8 frames, 0.9, both fixes), SHARP's layer alone as the fused file blends it, the same blended in linear light, how much of the view SHARP's layer covers (white: all), and what is left of the trained splat alone. SHARP's layer alone is the dark one, and it is solid.

![the layers, back](T22-1_the-layers-back.jpg)
