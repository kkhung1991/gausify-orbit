# T46 · The mesh as a guide from above and below

- **When:** 2026-12-06 12:53 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `dad8e83`
- **Cost:** about $0.81 (two jobs of 14 and 13 minutes, two subjects each: $0.43 and $0.38; said beforehand: about $0.50 each)
- **Verdict:** better from above and below, at a price at the orbit's height. Shown the mesh from 64 places above and below the orbit, a finish of 3,000 steps takes nearly all the haze off (the grey dragon from 60° above: 14.1% → 0.3%) and costs 0.6 to 2 dB against the video's own frames. Used as a limit only (opacity must not lie clear of the mesh's outline), it takes half to three quarters off for 0.1 to 0.75 dB. Holding the colours plain up there made glitter and is dropped
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run46-fish.log, run46-grey.log, run47-fish.log, run47-grey.log (the numbers); above46/ and above47/ in run30-fish and run27-grey (the sheets); hull-finish.ply, hull-plain-finish.ply, hull-flat-finish.ply, limit-finish.ply, limit-strong-finish.ply, limit-flat-finish.ply in both (MODELS.md, V)`

## Tested

Test 45 measured the haze a splat grows from above and below and found pressing flat to take a part of it off. What the splat lacks there is any word on where the subject ends; the mesh has one (a closed solid, host/mesh.py). So `--hull mesh.ply` in the trainer: 64 cameras of the orbit swung 20° to 70° up or down round the point the cameras look at; every fourth step the splat is drawn from one of them at half size and its opacity held to the mesh's outline and its depth to the mesh's. Three finishes of 3,000 steps from the default splat: that; with the colours there also held to each Gaussian's one colour (`--hull-plain 1`); and with the Gaussians pressed flat as well. Then, because of what the first cost the grey dragon, a second run with the mesh as a limit only (`--hull-margin 0.015`: only opacity farther from the outline than 1.5% of the picture's width counts, nothing is asked inside): at weight 1, at weight 5, and with pressing flat. Fish character and grey dragon, measured as in test 45.

## Settings

For each subject: `MESH_TUNE_START=/out/<run>/sharpen-100.ply MESH_TUNES='hull-finish=--sharpen 100 --hull /out/<run>/<mesh>|hull-plain-finish=… --hull-plain 1|hull-flat-finish=… --flatten 100 --normal-weight 0.05'` (run 46) and `'limit-finish=--sharpen 100 --hull … --hull-margin 0.015|limit-strong-finish=… --hull-weight 5|limit-flat-finish=… --flatten 100 --normal-weight 0.05'` (run 47), with `OFF_ORBIT=…`, `bash docs/reports/figures/subject_run.sh`.

## Result

**The numbers** (held-out PSNR at the orbit's height before → after; stray from 60° below and from 60° above). **Grey dragon.** Default: 25.09 dB; 8.9%, 14.1%. Held to the mesh: → 23.07; 0.35%, 0.32%. With pressing flat: → 22.74; 0.17%, 0.20%. As a limit: → 24.34; 2.5%, 3.5%. As a limit, weight 5: → 23.83; 1.5%, 2.0%. As a limit, pressed flat: → 23.78; 1.5%, 2.0%. **Fish character.** Default: 27.1 dB; 2.2%, 1.9%. Held to the mesh: → 26.60; 0.15%, 0.15%. With pressing flat: → 26.25; 0.09%, 0.10%. As a limit: → 26.95; 1.2%, 1.0%. Weight 5: → 26.96; 0.9%, 0.8%. As a limit, pressed flat: → 26.71; 0.7%, 0.6%. (A finish of 3,000 steps with nothing new in it costs about 0.2 dB by itself: the needle finish of test 45.) **In the pictures.** Held to the mesh, the dragon from above and below is a solid with a clean outline where the default is a cloud; the fronds end where they end. As a limit, most of the cloud is gone too and a thin fringe stays. The face from 60° above is as blurred as before in all of them: no frame saw it. From the orbit's height all look like the default. **The price** is where the mesh is not the subject. The grey dragon's mesh misses 4% of the splat's outline (frond tips; one ear the video draws differently from different sides, test 38), and what the mesh has not, the guide takes away: 2 dB held to it, 0.75 dB as a limit with a margin of 1.5%. The fish's mesh fits better: 0.6 dB and 0.1 dB. **Plain colours** (`--hull-plain`): bright speckle all over the top and the underside, fine contrast 1.2 to 1.3 of the orbit's. Dropped: holding the banded colours to the plain ones from one side pushes the bands about on every side. **So** there is a way to a splat that is tidy all round: train, mesh, then this finish, a minute more. The limit is the careful setting; the hold the clean one. **What it does not say.** The measure is against the same mesh the finish is shown, so the stray numbers are what was asked for, not a check; the check is the pictures and the PSNR at the orbit's height. Two subjects. A wider margin (3%) is not tried. The colours above and below are still what the Gaussians had from the side.

## Pictures

**T46-1_grey-dragon-three-ways.jpg** · The default (top), the mesh as a limit (middle) and held to the mesh (bottom), from 60° and 30° below, the orbit's height, and 30°, 45° and 60° above.

![grey dragon, three ways](T46-1_grey-dragon-three-ways.jpg)

**T46-2_fish-character-three-ways.jpg** · The same for the fish character.

![fish character, three ways](T46-2_fish-character-three-ways.jpg)

**T46-3_grey-dragon-run-46.jpg** · The default, the pressed flat finish of test 45, held to the mesh, with plain colours (speckle), and with pressing flat.

![grey dragon, run 46](T46-3_grey-dragon-run-46.jpg)

**T46-4_fish-character-run-46.jpg** · The same for the fish character.

![fish character, run 46](T46-4_fish-character-run-46.jpg)

**T46-5_grey-dragon-run-47.jpg** · The default, held to the mesh, as a limit, as a limit at five times the weight, and as a limit with pressing flat.

![grey dragon, run 47](T46-5_grey-dragon-run-47.jpg)

**T46-6_fish-character-run-47.jpg** · The same for the fish character.

![fish character, run 47](T46-6_fish-character-run-47.jpg)
