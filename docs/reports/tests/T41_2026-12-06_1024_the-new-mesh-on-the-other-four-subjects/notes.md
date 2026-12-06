# T41 · The new mesh on the other four subjects

- **When:** 2026-12-06 10:24 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `bc6a6e0`
- **Cost:** about $0.96 (two jobs of 16 minutes, two subjects each; said beforehand: about $0.66 for the two)
- **Verdict:** better, on every subject. The host's mesh as it is since test 38 (the splat pressed flat first, a place cut away when 15% of the cameras see backdrop there) is about half as rough as the one before on the fish character, the blue character, the green creature and the brown dragon, and fills 95 to 98% of the splat's outline. The green creature's mesh was broken before: a lump of its middle
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run41-fish.log, run41-blue.log, run41-green.log, run41-brown.log (the numbers); run30-fish/mesh41/, run29-blue/mesh41/, run31-green/mesh41/, run28-brown/mesh41/ (before and now, .ply and .obj, and the sheets); each run's flat-normals.ply (MODELS.md, S)`

## Tested

Test 38 changed the host's mesh on one subject, the grey dragon head. The user chose to check it on the others. For each of the four (their trained splats of tests 28 to 31): the mesh as it was (the trained splat, carved by 3 cameras) and as it is now (3,000 steps pressing the splat flat with normals, then carved by 15% of the cameras), scored the same way as in test 38: roughness (the mean angle between neighbouring triangles), how much of the trained splat's outline the mesh fills from 24 cameras (covered), and how much of the mesh's outline lies inside the splat's (inside).

## Settings

For each subject: `V=… F=… RUN=… REUSE=1 LOG=run41-… SHEETS=mesh41 MESH_TUNES='flat-normals=--flatten 100 --normal-weight 0.05' MESHES='before=calm:2,carve:0.015|now=calm:2,splat:/out/<run>/flat-normals.ply' bash docs/reports/figures/subject_run.sh` (fish: 289x7b2, 00055, run30-fish; blue: 281do1p, 00027, run29-blue; green: 22nbml8, 00049, run31-green; brown: 2j7gd7h, 00051, run28-brown).

## Result

**The numbers** (roughness; covered; inside; before, then now). Fish character: 9.2° → 5.1°; 0.927 → 0.980; 0.990 → 0.968. Blue character: 9.1° → 4.8°; 0.932 → 0.984; 0.987 → 0.968. Green creature: 10.6° → 5.7°; 0.356 → 0.951; 0.903 → 0.925. Brown dragon: 8.3° → 4.4°; 0.956 → 0.977; 0.978 → 0.962. (Grey dragon, test 38: 9.2° → 5.6°; 0.874 → 0.958; 0.992 → 0.967.) Pieces the surface came in before the largest was kept: fish 27 → 1, blue 13 → 1, green 15 → 6, brown 4 → 3. **The green creature** was the worst case of the old carving: its body is long and thin, three cameras' backdrop were enough to cut it through in several places, and the mesh, being the largest piece, was a lump of its middle (41% of the surface's points dropped). Now it is the whole creature: head, ears, legs, tail. **In the pictures** the new meshes read as the characters: the fish's snout, cup and tail fin; the blue character's arms, horns and tail; the brown dragon's eye, nostril and spines. They are smooth: faces are plain (the blue character's braid and face are simple shapes), cloth folds are gone, and thin fins are sheets with ragged edges. **The price** is the same as on the grey dragon: 2 to 3% more of the mesh outside the splat's outline, and the surface 4 to 7 thousandths of the subject's size in front of what the splat shows. **Pressing flat** cost the pictures 0 to 0.5 dB on held-out frames (fish 27.01 → 26.81, blue 27.72 → 27.75, green 23.80 → 23.57, brown 28.74 → 28.24); that splat is only for the mesh. **What it does not say.** No mesh is compared with a true shape, only with what the splat shows; the old default on these subjects was never looked at before, so the green creature's broken mesh was in the Space's build from test 36 until today.

## Pictures

**T41-1_fish-character.jpg** · The mesh before (top) and now (bottom), from four places round, from 30° higher, and close.

![fish character](T41-1_fish-character.jpg)

**T41-2_blue-character.jpg** · The same for the blue character.

![blue character](T41-2_blue-character.jpg)

**T41-3_green-creature.jpg** · The same for the green creature: before, a lump of its middle; now, the whole creature.

![green creature](T41-3_green-creature.jpg)

**T41-4_brown-dragon.jpg** · The same for the brown dragon.

![brown dragon](T41-4_brown-dragon.jpg)
