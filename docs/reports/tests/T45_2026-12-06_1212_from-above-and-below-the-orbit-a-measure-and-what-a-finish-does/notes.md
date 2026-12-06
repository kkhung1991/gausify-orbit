# T45 · From above and below the orbit: a measure, and what a finish does

- **When:** 2026-12-06 12:12 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `a8a870f`
- **Cost:** about $0.51 (one job of 17 minutes, two subjects; said beforehand: about $0.50)
- **Verdict:** a little better, by one finish. From 30° to 60° above and below the orbit a trained splat grows a haze round the subject (opacity outside the mesh's outline: up to 14% of the outline's area on the grey dragon, 2% on the fish character). 3,000 more steps that press the Gaussians flat take a third to a half of it off, and leave a few dark blotches; the needle penalty and plainer colours change nothing of it
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run45-fish.log, run45-grey.log (the numbers); run30-fish/above45/, run27-grey/above45/ (the sheets); flat-finish.ply, flat-light.ply, needle-finish.ply in both runs (MODELS.md, V)`

## Tested

The user chose to try for a splat that is cleaner from above and below. A generated turnaround is one orbit at one height: nothing says what the subject looks like from elsewhere, and earlier pictures showed 15° holding up and 30° smearing (docs/host.md). There was no number for it. New: `docs/reports/figures/off_orbit.py`, which holds a splat against the mesh of the subject (a closed solid from the same video) from four places round the orbit, swung 30°, 45° and 60° up and down: **stray** (opacity outside the mesh's outline, a few pixels off it, as a share of the outline's area: haze, streaks, floaters), **holes** (opacity missing inside it) and **fine** (fine contrast against the same splat's orbit view). On the fish character and the grey dragon: the first training, the default (sharpened frames), the default drawn with its colour bands cut to degree 0 and 1, and three finishes of 3,000 steps from the default: pressed flat (`--flatten 100 --normal-weight 0.05`), a fifth of that, and the needle penalty (`--erank-reg 0.1`).

## Settings

For each subject: `REUSE=1 LOG=run45-… SHEETS=above45 MESH_TUNE_START=/out/<run>/sharpen-100.ply MESH_TUNES='flat-finish=--sharpen 100 --flatten 100 --normal-weight 0.05|flat-light=--sharpen 100 --flatten 20 --normal-weight 0.01|needle-finish=--sharpen 100 --erank-reg 0.1' OFF_ORBIT_MESH=/out/<run>/<mesh> OFF_ORBIT='first training=…|default=…|default one colour a Gaussian=…:sh0|…' bash docs/reports/figures/subject_run.sh` (meshes: run30-fish/mesh43/detailed.ply, run27-grey/mesh42/calm-1.ply).

## Result

**Stray, from 60° below, 30° below, the orbit, 30° above, 60° above** (percent of the outline's area). Grey dragon, default: 8.9, 3.8, 1.7, 5.3, 14.1. Pressed flat finish: 5.9, 3.0, 1.4, 3.9, 9.6. Light flat finish: 8.2, 3.7, 1.7, 5.0, 13.0. Needle finish: 8.7, 3.7, 1.7, 5.2, 13.6. Fish character, default: 2.2, 0.8, 0.2, 0.9, 1.9. Pressed flat finish: 1.1, 0.4, 0.1, 0.5, 0.9. Light: 1.9, 0.7, 0.2, 0.8, 1.6. Needle: 2.3, 0.8, 0.2, 0.9, 1.9. **Holes** are under 0.2% everywhere: the splats are not seen through. **Fine contrast** from 60° below falls to 0.73 to 0.79 of the orbit's (smear); with the colours' bands cut to one colour a Gaussian it stays at 0.90 to 0.95, which says part of the smear from below is the bands of direction, which learnt nothing about that side; the outline is the same, being the same Gaussians. **In the pictures.** The dragon from 45° and 60° above is a cloud with the face in it; pressed flat, the cloud is thinner and the fronds a little crisper, and there are dark blotches under the chin and beside the mouth that the default does not have. The fish holds up better from above and has a pale, half-transparent belly from below; pressed flat it is tidier at the edges and glassier on the belly. **At the orbit's height** the pressed flat finish costs the fish 0.3 dB (27.20 → 26.91) and raises its fine contrast (0.939 → 0.953). **So** pressing flat helps the haze and is no cure, the needle penalty does nothing for it (as the pictures of an earlier test said), and what the measure shows most is how different two subjects are: from 60° above the dragon's haze is a seventh of its outline's area, the fish's a fiftieth. **What it does not say.** The measure knows where the subject is, not what it looks like: a clean wrong colour scores as well as a right one. The mesh is from the same video and is not the truth above and below either: it is closed there by Poisson's guess.

## Pictures

**T45-1_grey-dragon.jpg** · The default (top) and the pressed flat finish (bottom) from 60° and 30° below, the orbit's height, and 30°, 45° and 60° above, with stray, holes and fine.

![grey dragon](T45-1_grey-dragon.jpg)

**T45-2_fish-character.jpg** · The same for the fish character.

![fish character](T45-2_fish-character.jpg)

**T45-3_grey-dragon-all-eight.jpg** · All eight: the first training, the default, the default with its colour bands cut to degree 0 and to 1, the three finishes, and the splat pressed flat for the mesh.

![grey dragon, all eight](T45-3_grey-dragon-all-eight.jpg)

**T45-4_fish-character-all-eight.jpg** · The same for the fish character.

![fish character, all eight](T45-4_fish-character-all-eight.jpg)
