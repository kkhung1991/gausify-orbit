# T16 · gradient and claim in turn

- **When:** 2026-12-05 05:55 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `c3bb5c3`
- **Cost:** about $0.20 (and a few cents for a run cancelled before its pictures)
- **Verdict:** better (the gradient is the best eight-frame result so far; one frame is still cleaner)
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run16/`

## Tested

Two ideas of the user's, on the same eight frames. **Gradient** (`--blend`): where two frames have the same triangle each gives its Gaussians a share of their opacity, and SHARP thins out into the trained splat at its edges instead of stopping. **Claim in turn** (`--claim`): the frames take turns (front 00004, back 00114, the sides 00059 and 00169, then the four between); a frame takes all it holds and no later frame touches it. With hard edges and with faded ones. And the hard pieces of test 15 with its mistake corrected.

## Settings

`--side-on 0.4 --lift 0.004`, then nothing more (hard pieces) · `--blend 0.1` (edges fade over 32 pixels) · `--claim` · `--claim --blend 0.1`

## Result

The gradient is the smoothest of the four and fading helps the claim too: fewer flecks, softer joins. Claimed in turn, the face is all the front frame's, as meant, but the pieces of the later frames are ragged, because what each frame kept is ragged. In all four the back of the helmet still has pale flecks, even from the back frame's own angle, and the far eye is broken. The which-frame map shows scraps of other frames scattered over the piece of the frame that looks straight at it: the flecks are those scraps, bits of frames that see the surface from far to the side, filling small holes the trained splat would have filled better. The eye is a different matter: the iris sits under a clear dome, so each frame sees it at a different place on the surface, and two frames' eyes do not fit together. One frame of SHARP (test 11) is still the cleanest. SHARP's model is licensed for research use only.

## Pictures

**T16-1_close-up.jpg** · Columns: the frame, raw SHARP, the trained splat, one frame of SHARP, hard pieces, gradient, claimed in turn, claimed with faded edges, which frame (of the last).

![close-up](T16-1_close-up.jpg)

**T16-2_turns-front.jpg** · The same as rows, turned.

![turns, front](T16-2_turns-front.jpg)

**T16-3_turns-back.jpg** · The same rows from the back.

![turns, back](T16-3_turns-back.jpg)
