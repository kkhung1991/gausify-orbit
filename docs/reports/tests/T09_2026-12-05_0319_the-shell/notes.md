# T09 · the shell

- **When:** 2026-12-05 03:19 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `6032fc4`
- **Cost:** about $0.12
- **Verdict:** better
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run9/`

## Tested

The user's shell idea: SHARP's Gaussians on a shell a little off the surface (`--lift`: 0.2%, 0.4% and 1% of the subject's size), the trained splat kept underneath. And a smoothed mesh of 200,000 triangles.

## Settings

`--lift 0.002`, `0.004`, `0.01`

## Result

The shell rows hold together much better at 40° turns and 30° tilts: the eyes stay whole. 0.4% is the one kept.

## Pictures

**T09-1_tilts.jpg** · Rows: raw SHARP, the trained splat, the last test, new without a gap, shell 0.2%, shell 0.4%, shell 1%.

![tilts](T09-1_tilts.jpg)

**T09-2_turns.jpg** · The same rows, turned.

![turns](T09-2_turns.jpg)

**T09-3_close-up.jpg** · The same, close up.

![close-up](T09-3_close-up.jpg)

**T09-4_the-smoothed-mesh.jpg** · The mesh after smoothing, 200,000 triangles.

![the smoothed mesh](T09-4_the-smoothed-mesh.jpg)
