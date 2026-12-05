# T18 · where the pale patches come from

- **When:** 2026-12-05 08:08 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `8328623`
- **Cost:** about $0.13
- **Verdict:** baseline (a diagnosis: the cause is found)
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run18/`

## Tested

Not a new method: a look at the pale patches left on the back of the helmet in test 17. Three fusions of one frame each (preset `shell`), all looked at from the back frame's angle: the back frame 00114 alone, and each of its neighbours alone, 00086 and 00141, which look at the helmet from 45° to either side.

## Settings

`--preset shell` (`--side-on 0.4 --lift 0.004`), one frame at a time

## Result

The back frame alone is clean from its own angle, as clean as the frame. Each neighbour alone, seen from the back, has the pale scuffed patches, on its side of the helmet; and the patches of the eight-frame result are where those neighbours' pieces are. So the patches are not made at the joins or by the blending: they are one frame's SHARP layer seen from 45° off its own angle, which the dark shiny leather does not forgive (the fur of the face holds to about 40°). It follows that eight frames are too few here: with frames 45° apart, some of every piece is seen from too far to the side. More frames, each keeping a narrower piece, is the next thing to try. SHARP's model is licensed for research use only.

## Pictures

**T18-1_close-up-back.jpg** · Columns: the frame, raw SHARP, the trained splat, the back frame alone, the neighbour 00086 alone, the neighbour 00141 alone, eight frames (C1), the SHARP layer of the back frame alone, the SHARP layer of 00086 alone.

![close-up, back](T18-1_close-up-back.jpg)

**T18-2_turns-back.jpg** · The same as rows, turned.

![turns, back](T18-2_turns-back.jpg)
