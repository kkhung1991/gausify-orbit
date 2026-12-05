# T13 · eight frames, triangles decide

- **When:** 2026-12-05 05:27 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `795f02e`
- **Cost:** about $0.17
- **Verdict:** about the same
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run13/`

## Tested

Each triangle of the mesh goes to one frame: the one a smoothed copy of the mesh faces most there. Also the first run of the host's mesh step (`host/mesh.py`) on a real GPU: 14 seconds.

## Settings

`--side-on 0.4` and `0.25`, `--lift 0.004`

## Result

Only a little better: still patchy. The first guess at the cause was not the whole of it.

## Pictures

**T13-1_close-up.jpg** · Columns: the frame, raw SHARP, the trained splat, one frame of SHARP, then the eight-frame variants.

![close-up](T13-1_close-up.jpg)

**T13-2_turns-front.jpg** · The same as rows, turned.

![turns, front](T13-2_turns-front.jpg)

**T13-3_turns-back.jpg** · The same rows from the back.

![turns, back](T13-3_turns-back.jpg)
