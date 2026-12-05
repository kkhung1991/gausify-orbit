# T14 · eight frames, one wide piece a frame

- **When:** 2026-12-05 05:36 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `bc93d5d`
- **Cost:** about $0.13
- **Verdict:** better (the best eight-frame result before the gradient)
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run14/`

## Tested

Each triangle goes to the frame that looks at it most nearly along the line from the middle of the subject, among those that see it: wide sectors instead of a patchwork. New row: which frame each bit came from, a colour a frame.

## Settings

`--side-on 0.4 --lift 0.004`

## Result

Much better: the face is clean. Still wrong: small pale flecks on the back of the helmet, dark bits on the edges of the ears, and the far eye is broken where two frames meet.

## Pictures

**T14-1_close-up.jpg** · Columns: the frame, raw SHARP, the trained splat, one frame of SHARP, eight frames, the eight shells alone, which frame.

![close-up](T14-1_close-up.jpg)

**T14-2_turns-front.jpg** · The same as rows, turned.

![turns, front](T14-2_turns-front.jpg)

**T14-3_turns-back.jpg** · The same rows from the back.

![turns, back](T14-3_turns-back.jpg)
