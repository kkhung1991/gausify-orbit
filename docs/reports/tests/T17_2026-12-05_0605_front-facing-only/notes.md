# T17 · front-facing only

- **When:** 2026-12-05 06:05 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `0838bcc`
- **Cost:** about $0.17
- **Verdict:** better (the best eight-frame result so far; one frame is still a little cleaner on the face)
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run17/`

## Tested

The user's rule that only front-facing parts claim (`--facing`): a frame holds a triangle only where the line from the middle of the subject out through it points at the frame's camera within the given cosine. With the gradient and with the claim in turn, both with faded edges, at 0.5 (within 60°) and 0.7 (within 45°).

## Settings

`--side-on 0.4 --lift 0.004 --blend 0.1` with `--facing 0.5` or `0.7`, and the same with `--claim`

## Result

The which-frame map is wide clean pieces at last, a frame each, and the scraps are gone. Far fewer flecks; the ears are clean, because no frame looks at an ear's flat sides from the front by this measure, so they are the trained splat's. 0.7 is cleaner than 0.5; gradient and claim are close, the gradient a little smoother on the fur. With 0.7 SHARP covers 67,952 of the mesh's 200,000 triangles (116,390 without the rule). Not fixed: some pale patches on the back of the helmet, which are in the SHARP shell itself (they show in the shells alone, test 14) and so are not holes; a guess, not checked: the shine of the leather as a neighbouring frame saw it. And the far eye, where two frames' irises do not fit together. Best file: `run17/fused-8-frames-gradient-facing-0.7.ply`. SHARP's model is licensed for research use only.

## Pictures

**T17-1_close-up.jpg** · Columns: the frame, raw SHARP, the trained splat, one frame of SHARP, the gradient of test 16, gradient with facing 0.5, with 0.7, claimed in turn with facing 0.5, with 0.7, which frame (gradient, 0.7).

![close-up](T17-1_close-up.jpg)

**T17-2_turns-front.jpg** · The same as rows, turned.

![turns, front](T17-2_turns-front.jpg)

**T17-3_turns-back.jpg** · The same rows from the back.

![turns, back](T17-3_turns-back.jpg)
