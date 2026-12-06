# T42 · Finer fur and frills in the mesh: eight settings, and a Surface choice in the app

- **When:** 2026-12-06 10:22 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `bc6a6e0`
- **Cost:** about $0.40 (one job of 13 minutes; said beforehand: about $0.33)
- **Verdict:** a little better, by one setting. Less calming (1 for 2) shows crisper frill edges, the neck's ribs and more of the eye, for a little more roughness (6.5° for 5.6°); it is in the app as Surface → Detailed. A finer grid, a finer Poisson, a rim of one pixel and twice the triangles add nothing to it. Fur as strands is not in the splat's depth, so no setting of the mesh brings it
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run42-grey.log (the numbers); run27-grey/mesh42/ (eight meshes, .ply and .obj, and the sheets; MODELS.md, T)`

## Tested

The user chose to try for finer fur and frills in the mesh. After test 38 the grey dragon's mesh has its frills as leaf shapes and its fur as a smooth surface. Four things in the mesh could be holding finer shape back, and each was loosened, alone and together, on the pressed-flat splat with the new carving: the calming of the grid (2 → 1 → 0), the rim (how many pixels in from a view's outline its depth starts to count: 4 → 1), the grid (320 → 480 cells along the subject), Poisson's depth (9 → 10), and the triangles (200,000 → 400,000).

## Settings

`V=2yd1dnp F=00001 RUN=run27-grey LOG=run42-grey REUSE=1 SHEETS=mesh42 MESHES='now=calm:2,splat:…/flat-normals.ply|calm 1=calm:1,…|calm 0=calm:0,…|rim 1 calm 1=calm:1,rim:1,…|cells 480 calm 1=calm:1,cells:480,…|cells 480 calm 1 poisson 10=calm:1,cells:480,depth:10,…|all four=calm:1,cells:480,depth:10,rim:1,…|all four 400k triangles=…,triangles:400000,…' bash docs/reports/figures/subject_run.sh`. In the app: Export → Mesh (GLB) → Build on the training host → Surface (`meshCalm`; the host's `--calm`).

## Result

**The numbers** (roughness; covered; inside; seconds). Now, calm 2: 5.6°; 0.958; 0.967; 19 s. Calm 1: 6.5°; 0.961; 0.969; 18 s. Calm 0: 8.2°; 0.963; 0.970; 19 s. Rim 1, calm 1: 6.9°; 0.959; 0.977; 18 s. 480 cells, calm 1: 7.0°; 0.958; 0.968; 23 s. With Poisson's depth 10: 7.4°; 0.958; 0.968; 51 s. All four: 8.4°; 0.957; 0.975; 52 s. All four with 400,000 triangles: 6.4°; 0.957; 0.975; 49 s. The outline does not tell them apart (0.957 to 0.963): the thin parts that can be had are in already since test 38. **In the pictures** calm 1 shows more than calm 2: the frills' edges and the feather-like ridges on them, the ribs of the neck, the eye's lid and pupil; the forehead stays smooth. Calm 0 shows a little more again and is faceted. The finer grid, the finer Poisson and the rim look like calm 1, with a rough patch back on the forehead; 400,000 triangles are the same shape, drawn finer. **Why nothing finer comes.** The mesh is made from the depth of what the pressed-flat splat shows, and that depth has the frills as sheets and the fur as a surface: the strands are colour on it, not shape. A finer grid holds what is there more exactly and there is nothing more there. **In the app.** The host's mesh export has a **Surface** choice: Smooth (calm 2, the default as before), Detailed (calm 1), As the splat (calm 0). **What it does not say.** One subject; Detailed was not run on the other four; the app's export asks for 50,000 triangles by default, the tests for 200,000, and that difference was not looked at.

## Pictures

**T42-1_side-by-side.jpg** · Five of the eight from two sides and close: now (calm 2), calm 1, calm 0, the finer grid, and everything finer with 400,000 triangles.

![side by side](T42-1_side-by-side.jpg)

**T42-2_all-eight.jpg** · All eight meshes from four places round, from 30° higher, and close, with their numbers.

![all eight](T42-2_all-eight.jpg)
