# T38 · The mesh's lumps and its trimmed side: press the splat flat, carve by many cameras

- **When:** 2026-12-06 08:17 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `cad77b6`
- **Cost:** about $1.15 (three jobs of 14, 14 and 10 minutes: $0.41, $0.43 and $0.31; said beforehand: about $0.40, $0.30 and $0.35. The second was for a guess of mine that was wrong)
- **Verdict:** better. The host's mesh of the grey dragon is smoother (roughness 9.2° to 5.6°), fills 96% of the splat's outline (87% before) and has its frills and ear tips back. Two causes, two cures: the lumps were the splat's blobs (cure: 3,000 steps that press the Gaussians flat, before the mesh), the missing band and the ripples were the carving by only three cameras (cure: 15% of the cameras). The mesh job takes 2 minutes for 21 seconds
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run38-grey.log, run38b-grey.log, run38c-grey.log (the numbers); run27-grey/flat.ply, flat-normals.ply, flat-normals-moving.ply; run27-grey/mesh38/, mesh38b/, mesh38c/ (the meshes, .ply and .obj, and the sheets), mesh38c/host/ (the host's own job); MODELS.md, Q`

## Tested

Test 36's mesh missed 12% of the splat's outline and kept lumps the size of a tuft of fur; the user chose that as the next thing to work on. Three runs on the grey dragon head (220 frames, the trained splat of test 27), every mesh scored the same way: roughness (the mean angle between neighbouring triangles), how much of the splat's outline the mesh fills from 24 cameras (covered), how much of the mesh's outline lies inside the splat's (inside), and how far it lies from what the splat shows. **Run 38**: the mesh's own knobs one at a time (no calming, a rim of 1 pixel, a grid of 480 cells, Poisson's depth 10), and three fine-tunes of the splat for 3,000 steps before meshing: Gaussians pressed flat; pressed flat and turned to face the surface; the same with their places free to move. **Run 38b**: the 14 frames whose cameras the trainer had not refined left out (my guess at the missing band), and on the flat splat 256 depth planes, the mean depth, calm 3, 40 rounds of smoothing. **Run 38c**: the carving (with masks, a place that some cameras see against the backdrop is cut away) by 3 cameras of 220 as it was, by 5%, 15% and 40% of them, and off; and the host's own mesh job from start to end with the fine-tune in it.

## Settings

`V=2yd1dnp F=00001 RUN=run27-grey REUSE=1 LOG=run38-grey SHEETS=mesh38 TRAIN_KEEP=1 MESH_TUNES='flat=--flatten 100|flat-normals=--flatten 100 --normal-weight 0.05|flat-normals-moving=--flatten 100 --normal-weight 0.05 --lr-mean 1.6e-4' MESHES='now=calm:2|no calm or smoothing=calm:0,smooth:0|rim 1=calm:2,rim:1|cells 480=calm:2,cells:480|poisson 10=calm:2,depth:10|flat=calm:2,splat:…/flat.ply|flat with normals=calm:2,splat:…/flat-normals.ply|…' bash docs/reports/figures/subject_run.sh`; 38c: `LOG=run38c-grey SHEETS=mesh38c MESH_HOST=1 MESHES='trained splat=calm:2|trained splat carving off=calm:2,carve:1|flat with normals=calm:2,splat:…|flat with normals carve 0.05=…,carve:0.05,…|… carve 0.15|… carve 0.4|… carving off'`. The mesh: `host/mesh.py` (`--flatten 3000 --carve 0.15`, the defaults now).

## Result

**The lumps were the splat's.** A splat trained for its pictures is a cloud of blobs and its depth is cobbled at their size. Pressed flat only, the mesh hardly changes (9.0° for 9.1°). Pressed flat and turned to face the surface (`--flatten 100 --normal-weight 0.05`, 3,000 steps, 45 seconds), the eye, the snout and the neck read as shapes: 6.9°. It costs the pictures 0.4 dB (24.95 to 24.57), which does not matter: that splat is only for the mesh. Places free to move: no better (6.8°). **Not the cause** of the lumps or the missing band: a finer grid (9.5°, covered 0.864), a rim of 1 pixel (0.863), Poisson's depth 10 (0.874), 256 depth planes, calm 3, more smoothing. **My wrong guess.** From the outlines I took the missing band, always on one side, for the work of the 14 frames with cameras the trainer had not refined, and built two changes on it (the mesh leaving them out; the trainer fitting them too). Run 38b: without those frames the mesh covers 0.8736 for 0.8737. Both changes are taken back. **The band and the ripples were the carving.** Three cameras of 220 seeing backdrop were enough to cut a place away, and the frames of a generated video do not agree with one another to the pixel: what any three views leave out went. On the flat splat (roughness, covered, inside): 3 cameras 6.9°, 0.898, 0.987; 5% 6.3°, 0.924, 0.979; **15% 5.6°, 0.958, 0.967**; 40% 5.3°, 0.956, 0.967; off 5.3°, 0.955, 0.967. On the trained splat, off: 8.6°, 0.930, 0.972 (for 9.2°, 0.874, 0.992). With it at 15% the frills and ear tips are back, and the ripples on the forehead are gone: they were the masks' edges, etched in. The price: 2% more of the mesh outside the splat's outline, most of it at one ear that the video draws differently from different sides. 15% is the default now: it still cuts what many cameras see as free space, and looks like no carving where the subject is. **In the app.** Export → Mesh (GLB) → Build on the training host now sends the frames too; the host presses the splat flat (progress shows it), then meshes: 120 seconds on the L40S for 21 before, end to end as the host runs it. Without the frames, or with `--flatten 0`, the splat is meshed as it is. **Left**: fine fur and thin frills come out as simple shapes; the one ear; other subjects are not meshed yet; the last run's host job was made before the carving's default changed (the 15% mesh is the same code, called with the setting).

## Pictures

**T38-1_before-and-now.jpg** · The mesh from five sides and close: as it was (the trained splat, a place cut away when 3 cameras see backdrop there), and as the host makes it now (the splat pressed flat first, 15% of the cameras).

![before and now](T38-1_before-and-now.jpg)

**T38-2_outline-before-and-now.jpg** · From six cameras: grey where mesh and splat agree, red what the splat shows and the mesh misses, blue the mesh outside the splat. Before: a red band along one side of every view. Now: a little red and blue, most of it at one ear.

![outline, before and now](T38-2_outline-before-and-now.jpg)

**T38-3_the-carving-meshes.jpg** · Run 38c, seven meshes: the trained splat with the carving by 3 cameras and off; the flat splat with the carving by 3 cameras, 5%, 15%, 40% and off. The ripples on the forehead go between 5% and 15%.

![the carving, meshes](T38-3_the-carving-meshes.jpg)

**T38-4_the-carving-outlines.jpg** · The same seven against the splat's outline: the red band shrinks as more cameras are asked for; from 15% on nothing more changes.

![the carving, outlines](T38-4_the-carving-outlines.jpg)

**T38-5_pressed-flat-first-look.jpg** · Run 38: the mesh of the trained splat and of the splat pressed flat with normals, the carving still by 3 cameras: smoother, with ripples.

![pressed flat, first look](T38-5_pressed-flat-first-look.jpg)

**T38-6_the-knobs-meshes.jpg** · Run 38, nine meshes: as it was, no calming, a rim of 1 pixel, 480 cells, Poisson's depth 10, and the three flat splats (with and without calming for the last).

![the knobs, meshes](T38-6_the-knobs-meshes.jpg)

**T38-7_the-knobs-outlines.jpg** · The same nine against the splat's outline: the red band stays whatever the knob.

![the knobs, outlines](T38-7_the-knobs-outlines.jpg)

**T38-8_the-wrong-guess-meshes.jpg** · Run 38b: only the refined cameras (no change), and on the flat splat 256 depth planes, the mean depth, calm 3, 40 rounds of smoothing, places free to move.

![the wrong guess, meshes](T38-8_the-wrong-guess-meshes.jpg)

**T38-9_the-wrong-guess-outlines.jpg** · The same against the splat's outline: leaving out the 14 frames changes nothing.

![the wrong guess, outlines](T38-9_the-wrong-guess-outlines.jpg)
