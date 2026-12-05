# T11 · hidden layer and backdrop colour removed

- **When:** 2026-12-05 04:24 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `ceb01fb`
- **Cost:** about $0.11
- **Verdict:** better (the best one-frame result)
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run11/`

## Tested

SHARP makes two Gaussians a pixel, one behind the visible one and often backdrop-coloured. This test drops that second layer and the backdrop-coloured Gaussians where the trained splat has none.

## Settings

`--side-on 0.4 --lift 0.004` (and 0.01)

## Result

Cleaner edges. `run11/fused-lift-0.004.ply` is the one-frame result every later test is compared with, and still the cleanest.

## Pictures

**T11-1_tilts.jpg** · Rows: raw SHARP, the trained splat, the last test's shell 0.4%, new shell 0.4%, new shell 1%, the SHARP shell alone.

![tilts](T11-1_tilts.jpg)

**T11-2_turns.jpg** · The same rows, turned.

![turns](T11-2_turns.jpg)

**T11-3_close-up.jpg** · The same, close up.

![close-up](T11-3_close-up.jpg)
