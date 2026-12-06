# T40 · SHARP wrapped on the new mesh

- **When:** 2026-12-06 10:02 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `9e9cb9b`
- **Cost:** about $0.43 (one job of 14.5 minutes; said beforehand: about $0.45)
- **Verdict:** the same. SHARP wrapped onto the new, smoother and fuller mesh looks like SHARP wrapped onto the first one, and scores the same within what one run can tell: a little nearer the video at its own frame, a little less fine contrast, a little farther off from the side. The better mesh is a better mesh; it does not make a better SHARP layer
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run40-grey.log (the numbers); run27-grey/shell-on-first-mesh.ply, shell-on-new-mesh.ply, shine-on-first-mesh.ply, shine-on-new-mesh.ply (MODELS.md, R); run27-grey/sheets40-00001/, -00100/, -00113/, -00022/ (and -x2)`

## Tested

The user's question after test 38: does SHARP, projected onto the new mesh and laid over the splat trained from the video, look better? Test 36 had tried a smoother mesh of the trained splat and found no gain; the mesh of test 38 is different in two more ways (the splat is pressed flat first, and the carving no longer trims a side: 96% of the splat's outline for 87%), so the edges, frills and ear tips could have changed. On the grey dragon head, SHARP's stage four ways: one frame as a shell (the app's Front) and eight frames with shine (All round), each wrapped onto the first mesh (what the presets use) and onto the new one. Each measured against 72 of the video's frames where SHARP shows: the error, and the fine contrast with the frame's taken as 1.

## Settings

`V=2yd1dnp F=00001 RUN=run27-grey LOG=run40-grey REUSE=1 SHEETS=sheets40 VARIANTS='shell-on-first-mesh=--preset shell --frames 1 --measure 72|shell-on-new-mesh=--preset shell --frames 1 --wrap fused --wrap-splat /out/run27-grey/flat-normals.ply --measure 72|shine-on-first-mesh=--preset gradient --frames 8 --measure 72|shine-on-new-mesh=--preset gradient --frames 8 --wrap fused --wrap-splat /out/run27-grey/flat-normals.ply --measure 72' bash docs/reports/figures/subject_run.sh`. `--wrap-splat` is new in `host/sharp_fuse.py`: the splat the mesh is made of.

## Result

**One frame** (error against the video, fine contrast; first mesh, then new mesh). At SHARP's own frame: 0.0136 and 0.84; 0.0128 and 0.80. Under 10° from it: 0.0179 and 0.84; 0.0173 and 0.80. 10° to 20°: 0.0382; 0.0387. 20° to 40°: 0.0655; 0.0676. Over 40°: 0.1064; 0.1145. SHARP's Gaussians kept: 214,805; 208,409. (The trained splat alone, in the same places: 0.0123 and 0.63 at the frame, 0.0143 over 40°.) **Eight frames.** At SHARP's own frames: 0.0446 and 0.96; 0.0464 and 0.92. 10° to 20°: 0.0555; 0.0564. Triangles that carry SHARP: 16,630 of 184,652; 21,543 of 200,000. Gaussians kept: 146,776; 172,744. **In the pictures** the pairs are hard to tell apart: from the front the same; from 40° the same stains on the neck and the same glassy far eye with one frame, the same broken lashes with eight. **Why.** As test 36 found: the wrap scales SHARP's depth along each line of sight to reach the mesh, smoothly, so it takes the mesh's large shape and nothing finer; what spoils a SHARP layer away from its frame is the layer itself (test 33), not what it is laid on. The fuller outline did not help either: SHARP's Gaussians at the outline are dropped by the fusion's own rules either way (35,946 of them on both meshes). **So** the presets keep the first mesh. **Beside it:** since test 37 the default training sharpens the frames, which gives the trained splat a fine contrast of 0.84 on this subject all the way round, at the trained splat's error (about an eighth of SHARP's from the side). That is what one SHARP frame gave at its own angle only. **What it does not say.** One subject, one run each; differences of 0.001 are inside what two runs differ by.

## Pictures

**T40-1_from-40-to-each-side.jpg** · The trained splat alone, one SHARP frame on the first mesh and on the new mesh, eight frames on the first and on the new: from 40° to the left and to the right of SHARP's frame.

![from 40° to each side](T40-1_from-40-to-each-side.jpg)

**T40-2_close-front.jpg** · From SHARP's own frame and from 15° higher: the video's frame, SHARP alone, the trained splat, the four fusions, and which frame gave which part.

![close, front](T40-2_close-front.jpg)

**T40-3_turns.jpg** · Each of them from 40° left to 40° right of the front frame.

![turns](T40-3_turns.jpg)

**T40-4_close-between-frames.jpg** · The same close-up from a frame half-way between two that SHARP was given.

![close, between frames](T40-4_close-between-frames.jpg)
