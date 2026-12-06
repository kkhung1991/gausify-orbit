# Tests

Every GPU test with pictures, one folder each: `T<number>_<date>_<time UTC>_<what>`.
In a folder, `notes.md` says what was tested and what came of it, and each picture
carries the same stamp along its bottom edge. The number is the run's: the files of
test 16 are under `run16/` in the bucket named in its notes. `file_test.py` files a test.

The pictures here are no wider than 2,560 pixels, and a long strip of close-ups is folded
in two, its right half under its left; the full-size sheets are in the bucket. The model
files are listed in [MODELS.md](MODELS.md), and the whole of it is told in
[the research PDF](../gausify-orbit-rs2-sharp-fusion-research.pdf). What is still to do is
kept in [NEXT.md](NEXT.md). A training host shows all of it as a gallery, each picture
with its note and each model with the pictures of its tests (`gallery.py`, `docs/host.md`).
Tests with SHARP in them are research only: its model's licence allows nothing else.

| Test | When (UTC) | What | Verdict | Cost | Pictures |
| --- | --- | --- | --- | --- | --- |
| [T04](T04_2026-12-05_0023_the-splat-against-the-video-s-frames/notes.md) | 2026-12-05 00:23 | the splat against the video's frames | baseline | about $0.41 | 4 |
| [T05](T05_2026-12-05_0233_five-trainings-tilted/notes.md) | 2026-12-05 02:33 | five trainings, tilted | baseline | about $1.05 | 2 |
| [T06](T06_2026-12-05_0240_sharp-alone-against-the-360-splat/notes.md) | 2026-12-05 02:40 | SHARP alone against the 360 splat | baseline | about $1.09 | 3 |
| [T07](T07_2026-12-05_0256_first-fusion-before-clean-up/notes.md) | 2026-12-05 02:56 | first fusion, before clean-up | worse | about $0.30 | 3 |
| [T08](T08_2026-12-05_0311_clean-up-and-the-first-mesh/notes.md) | 2026-12-05 03:11 | clean-up and the first mesh | better | about $0.14 | 4 |
| [T09](T09_2026-12-05_0319_the-shell/notes.md) | 2026-12-05 03:19 | the shell | better | about $0.12 | 4 |
| [T11](T11_2026-12-05_0424_hidden-layer-and-backdrop-colour-removed/notes.md) | 2026-12-05 04:24 | hidden layer and backdrop colour removed | better (the best one-frame result) | about $0.11 | 3 |
| [T12](T12_2026-12-05_0506_eight-sharp-frames-first-try/notes.md) | 2026-12-05 05:06 | eight SHARP frames, first try | worse | about $0.27 | 4 |
| [T13](T13_2026-12-05_0527_eight-frames-triangles-decide/notes.md) | 2026-12-05 05:27 | eight frames, triangles decide | about the same | about $0.17 | 3 |
| [T14](T14_2026-12-05_0536_eight-frames-one-wide-piece-a-frame/notes.md) | 2026-12-05 05:36 | eight frames, one wide piece a frame | better (the best eight-frame result before the gradient) | about $0.13 | 3 |
| [T15](T15_2026-12-05_0548_eight-frames-solid-pieces-a-bug/notes.md) | 2026-12-05 05:48 | eight frames, solid pieces (a bug) | worse (a mistake in the code) | about $0.15 | 2 |
| [T16](T16_2026-12-05_0555_gradient-and-claim-in-turn/notes.md) | 2026-12-05 05:55 | gradient and claim in turn | better (the gradient is the best eight-frame result so far; one frame is still cleaner) | about $0.20 (and a few cents for a run cancelled before its pictures) | 3 |
| [T17](T17_2026-12-05_0605_front-facing-only/notes.md) | 2026-12-05 06:05 | front-facing only | better (the best eight-frame result so far; one frame is still a little cleaner on the face) | about $0.17 | 3 |
| [T18](T18_2026-12-05_0808_where-the-pale-patches-come-from/notes.md) | 2026-12-05 08:08 | where the pale patches come from | baseline (a diagnosis: the cause is found) | about $0.13 | 2 |
| [T19](T19_2026-12-05_1113_the-app-s-host-job/notes.md) | 2026-12-05 11:13 | the app's host job | same as test 17 (it works from the app; not a better picture) | about $0.18 | 10 |
| [T20](T20_2026-12-05_1554_sixteen-frames/notes.md) | 2026-12-05 15:54 | sixteen frames | mixed (the stricter rule helps; sixteen frames do not) | about $0.29 | 10 |
| [T21](T21_2026-12-05_1619_the-dark-band-a-cross-fade-and-a-full-middle/notes.md) | 2026-12-05 16:19 | the dark band: a cross-fade and a full middle | did not work (the band is as it was) | about $0.30 | 7 |
| [T22](T22_2026-12-05_1633_the-dark-band-measured/notes.md) | 2026-12-05 16:33 | the dark band, measured | measured; its reading was wrong (see tests 23 and 24) | about $0.10 | 1 |
| [T23](T23_2026-12-05_1650_the-dark-band-a-second-tone-match/notes.md) | 2026-12-05 16:50 | the dark band: a second tone match | did not work (and showed where to look) | about $0.21 | 4 |
| [T24](T24_2026-12-05_1708_the-same-leather-from-two-cameras/notes.md) | 2026-12-05 17:08 | the same leather from two cameras | the cause measured; this run's fused files are broken (a bug of mine) | about $0.19 | 0 |
| [T25](T25_2026-12-05_2219_shine-sharp-changes-with-the-view/notes.md) | 2026-12-05 22:19 | shine: SHARP changes with the view | works (the dark band nearly gone; kept in the presets) | about $0.17 | 11 |
| [T26](T26_2026-12-05_2255_even-the-trained-splat-s-tone-from-cameras-all-round/notes.md) | 2026-12-05 22:55 | even: the trained splat's tone from cameras all round | better (the band's tone and its edge are gone; pale mottling where SHARP thins out). A setting, not in the presets yet | about $0.20 | 11 |
| [T27](T27_2026-12-06_0004_a-third-subject-the-grey-dragon-head/notes.md) | 2026-12-06 00:04 | a third subject: the grey dragon head | one frame on the face is better than the trained splat alone; eight frames all round are worse: ragged pale patches on the back, torn rims of the eyes | about $0.46 (and about $0.36 for two tries that stopped at the camera poses) | 14 |
| [T28](T28_2026-12-05_2304_a-second-subject-the-brown-dragon-bust/notes.md) | 2026-12-05 23:04 | a second subject: the brown dragon bust | the recipe does not carry over cleanly: the trained splat alone is the cleanest; SHARP covers 5% of the surface and its edges are ragged | about $0.55 | 9 |
| [T29](T29_2026-12-06_0007_a-fourth-subject-the-blue-character-a-whole-figure-on-a-dark-backdrop/notes.md) | 2026-12-06 00:07 | a fourth subject: the blue character, a whole figure on a dark backdrop | one frame is better than the trained splat alone from the front; eight frames all round are worse: a torn ornament, ragged scraps, on 5% of the surface | about $0.54 | 10 |
| [T30](T30_2026-12-06_0010_a-fifth-subject-the-fish-character-knitted-cloth-and-thin-fins/notes.md) | 2026-12-06 00:10 | a fifth subject: the fish character, knitted cloth and thin fins | the trained splat alone is the cleanest: it is already sharp. One frame adds a little head-on and smears 20° round; eight frames add small flaws on 5% of the surface | about $0.54 | 10 |
| [T31](T31_2026-12-06_0029_a-sixth-subject-the-green-creature-and-the-first-run-of-around/notes.md) | 2026-12-06 00:29 | a sixth subject: the green creature, and the first run of --around | the trained splat alone is the cleanest again. `--around` puts SHARP on four times as much of the surface (3% for 0.8%) and what it adds is ragged speckle: more of SHARP is not better. A negative result for the new setting | about $0.47 | 10 |
| [T32](T32_2026-12-06_0114_keep-the-winner-sharp-only-where-it-is-nearer-the-video-than-the-trained-splat/notes.md) | 2026-12-06 01:14 | keep the winner: SHARP only where it is nearer the video than the trained splat | as a filter, a negative result: held against the video from other angles, nearly none of SHARP wins, so the rule hands back the trained splat. As a measurement, worth having: wherever SHARP shows, the fused splat is 2 to 5 times farther from the video's frames than the trained splat alone | about $0.58 (two jobs of about 10 minutes) | 9 |
| [T33](T33_2026-12-06_0245_how-far-round-sharp-s-detail-holds-error-and-fine-contrast-by-angle/notes.md) | 2026-12-06 02:45 | how far round SHARP's detail holds: error and fine contrast by angle | a measurement, and the clearest so far. One SHARP frame does bring back fine detail (84% of the video frame's fine contrast for the trained splat's 63%) and it holds for about 10°; by 20° its error is 3 to 5 times the trained splat's and what looks like detail is speckle. Eight frames are 3 times off even from a frame's own angle, because every view shows the neighbouring frames' pieces from 20° or more off theirs | about $0.33 (one job of 11 minutes) | 1 |
| [T34](T34_2026-12-06_0340_sharp-as-a-start-the-video-as-the-judge/notes.md) | 2026-12-06 03:40 | SHARP as a start, the video as the judge | negative, and it closes the question for a splat file. Trained on the video, a splat that starts with SHARP's Gaussians ends where the trained splat alone ends (a little below, 0.1 to 0.5 dB): the 3 dB SHARP costs away from its frame are repaired within 1,000 steps, and SHARP's extra fine contrast goes in the first 500, even from SHARP's own frame (0.84 back to 0.64, the trained splat's 0.63) and even in a training that moves nothing by itself | about $1.25 (two jobs, 19 and about 22 minutes; the second because of a fault of mine in the first, see the notes) | 3 |
