# T23 · the dark band: a second tone match

- **When:** 2026-12-05 16:50 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `d8afa1b`
- **Cost:** about $0.21
- **Verdict:** did not work (and showed where to look)
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run23/`

## Tested

Test 22's reading was that the clean-up takes gloss away with the Gaussians it drops, so that what is kept is darker on the helmet. The cure tried: `--tone`, a second tone match. After the clean-up, what is kept of each frame is rendered by itself from its frame's camera and its colours are fitted to the trained splat's picture once more, over a share of the picture's width. Four widths: 0.1, 0.03, 0.01 and 0.004 (159, 48, 16 and 6 pixels), all with 8 frames and front-facing 0.9.

## Settings

`stage --front-frame 00004 --preset gradient --frames 8 --tone 0.1` (and 0.03, 0.01, 0.004). Measured with `sharp_layers.py` as in test 22.

## Result

**The band is as it was.** In the helmet's belt at frame 00119 SHARP's layer is 0.252, 0.252, 0.251 and 0.250 bright with the four widths, against 0.248 without and 0.317 for the trained splat. The pictures show no difference between the columns. **And the reading of test 22 was wrong in its mechanism.** The second match had almost nothing to correct: what is kept of each frame, shown by itself from its own camera, is already 0.98 to 1.00 times as bright as the trained splat (00119: 0.986), and the colours moved by 1 to 2%. So each frame's piece is right from its own camera, and the fused layer is still dark from the camera of the measurement. What the pictures show instead: laid over the map of which frame gave which part, the dark part of the belt is on the pieces of the frames farther round (00095, 00070), not on the piece of the nearest frame (00119); and from 00086 the piece of 00095, 15° away, is right and the piece of 00070, 27° away, is dark. A piece is right near its own camera and dark from 30° round: the surface itself changes with the view, and SHARP's colours cannot. Test 24 measures that on the video's own frames. `--tone` stays in the script, off; it is not in the app. SHARP's own splats of the eight frames are kept in `run23/pred/`, so later runs need no SHARP set-up. Each fusion 18 to 20 s.

## Pictures

**T23-1_side-by-side-back.jpg** · The back frame 00114, close. Left to right: the video's frame, the trained splat, test 21 without the second tone match, with it over 0.03 of the width, over 0.004, and which frame gave which part (one flat colour a frame). The band is the same in all three.

![side by side, back](T23-1_side-by-side-back.jpg)

**T23-2_which-frame-over-the-band.jpg** · The back frame 00114: the video's frame, the fused splat, the map of which frame gave which part, and the two laid over each other. Orange is frame 00119 (8° from this view), pink 00095 (35° round), green 00070. The dark part of the belt lies on pink and green; red at the top is the front frame's piece, seen through from behind.

![which frame, over the band](T23-2_which-frame-over-the-band.jpg)

**T23-3_the-layers-back.jpg** · With the second tone match over 0.004, from frame 00119's camera: the frame, the trained splat, the fused splat, SHARP's layer alone (two ways of blending), how much it covers, the trained splat's remainder. As in test 22.

![the layers, back](T23-3_the-layers-back.jpg)

**T23-4_close-up-back.jpg** · The back frame 00114, every column: the frame, SHARP alone, the trained splat, test 21 without, the four widths, which frame gave which part. Below: 15° higher.

![close-up, back](T23-4_close-up-back.jpg)
