# T08 · clean-up and the first mesh

- **When:** 2026-12-05 03:11 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `8dbf7b7`
- **Cost:** about $0.14
- **Verdict:** better
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run8/`

## Tested

Throwing away what is not the subject's visible surface (backdrop, streaks, surfaces seen from the side: `--side-on`), laying the Gaussians flat, and wrapping onto a mesh of the trained splat instead of its blurred depth.

## Result

The streaks and the backdrop are gone. The first mesh has the right shape and a crumpled surface.

## Pictures

**T08-1_tilts.jpg** · Rows: raw SHARP, the trained splat, before clean-up, cleaned and laid flat, guided by the mesh, mesh and face-on parts only.

![tilts](T08-1_tilts.jpg)

**T08-2_turns.jpg** · The same rows, turned.

![turns](T08-2_turns.jpg)

**T08-3_close-up.jpg** · The same, close up.

![close-up](T08-3_close-up.jpg)

**T08-4_the-first-mesh.jpg** · The mesh of the trained splat: right shape, crumpled surface.

![the first mesh](T08-4_the-first-mesh.jpg)
