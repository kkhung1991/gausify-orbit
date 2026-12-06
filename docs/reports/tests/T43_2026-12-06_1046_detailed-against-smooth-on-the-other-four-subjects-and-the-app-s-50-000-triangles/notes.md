# T43 · Detailed against Smooth on the other four subjects, and the app's 50,000 triangles

- **When:** 2026-12-06 10:46 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `394767f`
- **Cost:** about $0.45 (one job of 15 minutes, four subjects one after the other; said beforehand: about $0.55)
- **Verdict:** better. Detailed (calm 1) shows more than Smooth (calm 2) on all four: the blue character's face, braid and clothes, the fish's straps, cup and scales, the brown dragon's eye and brow, for half a degree of roughness and with the outline as full. It is the default of the host's mesh now. At the app's 50,000 triangles the shape and the outline are the same, with facets from close
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run43-fish.log, run43-blue.log, run43-green.log, run43-brown.log (the numbers); run30-fish/mesh43/, run29-blue/mesh43/, run31-green/mesh43/, run28-brown/mesh43/ (smooth, detailed, detailed-50k-triangles: .ply and .obj, and the sheets; MODELS.md, U)`

## Tested

Test 42 found on the grey dragon that calming the mesh's grid by 1 for 2 shows crisper shape; the user chose it as the default, to be checked on the other subjects first. For the fish character, the blue character, the green creature and the brown dragon, from their pressed-flat splats of test 41: Smooth (calm 2), Detailed (calm 1), and Detailed at 50,000 triangles, which is what the app's export asks for unless told otherwise (the tests all made 200,000).

## Settings

For each subject: `V=… F=… RUN=… REUSE=1 LOG=run43-… SHEETS=mesh43 MESHES='smooth=calm:2,splat:/out/<run>/flat-normals.ply|detailed=calm:1,splat:…|detailed 50k triangles=calm:1,triangles:50000,splat:…' bash docs/reports/figures/subject_run.sh`. The default: `host/mesh.py` takes calm 1 when it pressed the splat flat, 2 when it meshes the splat as it is (no frames, no GPU, `--flatten 0`); the app's Surface choice shows Detailed first.

## Result

**The numbers** (roughness; covered; inside; Smooth, then Detailed). Fish character: 5.1° → 5.5°; 0.980 → 0.982; 0.968 → 0.973. Blue character: 4.8° → 5.6°; 0.984 → 0.985; 0.968 → 0.973. Green creature: 5.6° → 5.9°; 0.950 → 0.949; 0.926 → 0.930. Brown dragon: 4.4° → 4.9°; 0.977 → 0.979; 0.962 → 0.968. (Grey dragon, test 42: 5.6° → 6.5°; 0.958 → 0.961; 0.967 → 0.969.) Every mesh closed, in one to five pieces before the largest is kept. **In the pictures.** The blue character gains most: Smooth has a blank mask of a face and a plain body; Detailed has the eyes and mouth, the braid, the top's edge, the glove and the tail's segments. The fish: the dungarees' straps and buckle, the cup, the scales on the tail; a few pits where the tail meets the body show more too. The brown dragon: the eye's lid and the brow. The green creature: little either way. None shows the lumps of the mesh before test 38. **50,000 triangles.** Detailed at a quarter of the triangles: covered and inside the same to the third decimal, the surface the same distance from the splat; roughness reads 8.2° to 9.9°, which is the larger triangles, not lumps. From the usual distance the same mesh; from close the facets show on round parts. **So** Detailed is the default where the splat was pressed flat. A splat meshed as it is keeps calm 2: its blobs are what calm 2 was chosen against (test 36), and calm 1 was not tried on it. **What it does not say.** Taste: Smooth is the calmer object and stays a choice. Whether the host's mesh should make 200,000 triangles by default is open; the app's default is one number for the browser's mesh and the host's.

## Pictures

**T43-1_blue-character.jpg** · Smooth (top), Detailed (middle), Detailed at 50,000 triangles (bottom): from four places round, from 30° higher, and close.

![blue character](T43-1_blue-character.jpg)

**T43-2_fish-character.jpg** · The same for the fish character.

![fish character](T43-2_fish-character.jpg)

**T43-3_brown-dragon.jpg** · The same for the brown dragon.

![brown dragon](T43-3_brown-dragon.jpg)

**T43-4_green-creature.jpg** · The same for the green creature.

![green creature](T43-4_green-creature.jpg)
