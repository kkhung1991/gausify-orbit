# T15 · eight frames, solid pieces (a bug)

- **When:** 2026-12-05 05:48 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `dcf08ad`
- **Cost:** about $0.15
- **Verdict:** worse (a mistake in the code)
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run15/`

## Tested

A frame may have a triangle only where the triangle faces it and the frame's Gaussians cover it solidly.

## Settings

`--side-on 0.4 --lift 0.004`

## Result

Worse, and by a mistake: the test for solid cover assumed a Gaussian a pixel, and SHARP has one every few pixels. Only 12,606 of the mesh's 200,000 triangles got a frame, nothing was cut, and all eight frames stayed on top of each other: the which-frame map is confetti. Corrected in `c3bb5c3`.

## Pictures

**T15-1_close-up.jpg** · Columns: the frame, raw SHARP, the trained splat, one frame of SHARP, eight frames of test 14, eight frames of this test, the shells alone, which frame.

![close-up](T15-1_close-up.jpg)

**T15-2_turns-front.jpg** · The same as rows, turned.

![turns, front](T15-2_turns-front.jpg)
