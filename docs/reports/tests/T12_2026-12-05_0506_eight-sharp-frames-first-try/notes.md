# T12 · eight SHARP frames, first try

- **When:** 2026-12-05 05:06 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `3efb8d6`
- **Cost:** about $0.27
- **Verdict:** worse
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run12/`

## Tested

SHARP from eight frames around the head (00004 00031 00059 00086 00114 00141 00169 00196) instead of one. Where two frames have the same surface, each Gaussian goes to the frame that sees its own bit of surface more face-on.

## Settings

`--side-on 0.4 --lift 0.004`

## Result

Worse than one frame: patchy, like torn paper. Which way a crease of the mesh faces changes from one triangle to the next, and so did the frame. The eight SHARP splats of this test (`run12/sharp/`) are the ones every later test uses.

## Pictures

**T12-1_close-up.jpg** · Columns: the frame, raw SHARP, the trained splat, one frame of SHARP, eight frames, the eight shells alone.

![close-up](T12-1_close-up.jpg)

**T12-2_turns-front.jpg** · Rows: raw SHARP, the trained splat, one frame of SHARP, eight frames, the eight shells alone.

![turns, front](T12-2_turns-front.jpg)

**T12-3_turns-back.jpg** · The same rows from the back.

![turns, back](T12-3_turns-back.jpg)

**T12-4_tilts-front.jpg** · The same rows, tilted.

![tilts, front](T12-4_tilts-front.jpg)
