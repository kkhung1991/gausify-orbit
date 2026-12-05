# T07 · first fusion, before clean-up

- **When:** 2026-12-05 02:56 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `c2db1c8`
- **Cost:** about $0.30
- **Verdict:** worse
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run7/`

## Tested

The first fusion: SHARP's splat of one frame scaled along the lines of sight onto the trained splat, nothing thrown away. SHARP's model is licensed for research use only.

## Result

At the frame's own angle it is as crisp as SHARP. Tilted or turned: smears, grey streaks, broken goggles. The training of this run (`run7/train`) is the trained splat every later test uses.

## Pictures

**T07-1_tilts.jpg** · Rows: raw SHARP, the trained splat, SHARP wrapped alone, the two fused.

![tilts](T07-1_tilts.jpg)

**T07-2_turns.jpg** · The same rows, turned left and right.

![turns](T07-2_turns.jpg)

**T07-3_close-up.jpg** · The same, close up.

![close-up](T07-3_close-up.jpg)
