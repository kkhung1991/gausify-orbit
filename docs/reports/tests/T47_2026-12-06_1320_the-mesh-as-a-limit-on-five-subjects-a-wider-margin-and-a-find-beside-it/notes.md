# T47 · The mesh as a limit on five subjects, a wider margin, and a find beside it

- **When:** 2026-12-06 13:20 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `f7209f8`
- **Cost:** about $0.60 (one job of 20 minutes, four subjects one after the other; said beforehand: about $0.80)
- **Verdict:** mixed, with a find. The tidy-up of test 46 at a margin of 1.5% takes a third to three quarters of the haze off on all five subjects, for about 0.3 dB at the orbit's height; at 3% it does next to nothing, good or bad. Only the grey dragon has much haze to lose. Beside it: the same 3,000 steps with nothing new in them make every splat they were run on a little sharper and no worse (fine contrast +0.03 to +0.04, PSNR +0.0 to +0.34 dB)
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run48-grey.log, run48-blue.log, run48-green.log, run48-brown.log (the numbers); above48/ in run27-grey, run29-blue, run31-green, run28-brown (the sheets); plain-finish.ply, limit-finish.ply, limit-03-finish.ply (MODELS.md, V)`

## Tested

The user chose to test the tidy-up more before anything is built into the app. Two questions from test 46: does a wider margin spare a subject whose mesh misses thin parts (the grey dragon lost 0.75 dB at 1.5%), and what does the finish do on the other three subjects. Grey dragon: the mesh as a limit at 3%. Blue character (from its default splat, frames sharpened), green creature and brown dragon (from their first trainings, frames as they are; they have no sharpened one): the limit at 1.5% and at 3%, and, to tell the limit's cost from the finish's own, the same 3,000 steps with nothing new in them. Measured as in tests 45 and 46.

## Settings

For each subject: `MESH_TUNE_START=/out/<run>/<splat> MESH_TUNES='plain-finish=…|limit-finish=… --hull /out/<run>/<mesh> --hull-margin 0.015|limit-03-finish=… --hull-margin 0.03' OFF_ORBIT_MESH=… OFF_ORBIT='default=…|finish with nothing new=…|limit at 1.5 percent=…|limit at 3 percent=…' SHEETS=above48 bash docs/reports/figures/subject_run.sh` (the finishes are `host/train_gsplat.py --start <splat> --steps 3000 --strategy default --growth-stop-iter 1`).

## Result

**Held-out PSNR at the orbit's height** (before; nothing new; limit 1.5%; limit 3%). Blue character: 27.44; 27.46; 27.72; 27.55. Green creature: 23.78; 24.07; 23.70; 24.04. Brown dragon: 28.74; 29.08; 28.82; 29.07. Grey dragon: 25.09; not run; 24.34; 24.79. Fish character (test 46): 27.05; not run; 26.95; not run. **Stray from 60° above** (the same order). Blue: 1.7%; 1.9%; 0.9%; 1.5%. Green: 2.9%; 3.3%; 2.2%; 3.2%. Brown: 2.3%; 2.4%; 1.5%; 2.35%. Grey: 14.1%; –; 3.5%; 8.3%. **The margin.** At 3% the finish is the finish with nothing new, to the second decimal, on three subjects: nearly all the haze lies within 3% of the picture's width of the outline. On the grey dragon, where it lies farther out, 3% takes 40% of it off for 0.3 dB (1.5%: 75% for 0.75 dB). **The cost of 1.5%**, against the finish with nothing new: +0.26 dB on the blue character, −0.37 on the green creature, −0.26 on the brown dragon. **Who needs it.** One subject of five: the grey dragon, whose fluff makes a cloud from above. On the others the haze is 2 to 3% of the outline, and the pictures of the four finishes cannot be told apart at the sheet's size. From 60° every one of them is still a guess on top: the blue character's cap, the brown dragon's crown. **The find.** The finish with nothing new in it (3,000 steps on with the classic strategy, no growth, none of MCMC's noise or its opacity and scale regularisers, positions at the training's last rate) changed: blue character, PSNR 27.44 → 27.46, fine contrast 0.946 → 0.984; green creature, 23.78 → 24.07, 0.756 → 0.799; brown dragon, 28.74 → 29.08, 0.726 → 0.758. (The fish's limit finish also went 0.939 → 0.983.) More steps of the MCMC training did not do that (test 34: nothing; test 39: +0.08 dB and +0.03 for 15,000 more steps). It also grows the haze a little (stray +0.1 to +0.4). Not yet looked at in close-ups: fine contrast can be grain. **So** the tidy-up is for fluffy subjects and wants the 1.5% margin; it need not be a default. The calm finish is the thing to look at next. **What it does not say.** The green creature and the brown dragon were finished from splats trained on frames that were not sharpened, the blue character from a sharpened one: the find holds for both, at different levels. One run each.

## Pictures

**T47-1_grey-dragon.jpg** · The default, the limit at 1.5% and the limit at 3%, from 60° below to 60° above.

![grey dragon](T47-1_grey-dragon.jpg)

**T47-2_blue-character.jpg** · The default, the finish with nothing new, the limit at 1.5% and at 3%.

![blue character](T47-2_blue-character.jpg)

**T47-3_brown-dragon.jpg** · The same four for the brown dragon.

![brown dragon](T47-3_brown-dragon.jpg)

**T47-4_green-creature.jpg** · The same four for the green creature.

![green creature](T47-4_green-creature.jpg)
