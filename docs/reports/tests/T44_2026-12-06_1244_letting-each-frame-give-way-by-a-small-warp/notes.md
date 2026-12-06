# T44 · Letting each frame give way by a small warp

- **When:** 2026-12-06 12:44 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `2ed6b3d`
- **Cost:** about $1.70 (two jobs: 27 minutes, cancelled when its fault showed, $0.80; and 30 minutes, $0.90; said beforehand: about $0.66 and $0.70)
- **Verdict:** worse. With each training frame allowed a small smooth warp of its own, the splat is no sharper to look at (fine contrast 0.811 to 0.828), fits the held-out frames 0.8 to 1.2 dB worse, and trains two to three times as long. The frames of this video differ by 1.4 pixels on average: that is not what blurs the splat. The option stays in the trainer, off
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run44-grey.log (the first run), run44b-grey.log (the numbers); run27-grey/steps-7000.ply, steps-7000-warp-8.ply, steps-7000-warp-16.ply, warp8.ply (the first run's: not to be used); run27-grey/sheets44-00001/, sheets44-00001-x2/`

## Tested

The user chose the idea I rated most likely to make the splat sharper. A trained splat keeps about three quarters to nine tenths of the frames' fine contrast, and the tests so far had taken resolution, the number of Gaussians and the steps off the list of causes (tests 34, 35); what was left was the video itself: the frames of a generated turnaround are not views of one solid object, and what they disagree on a rigid splat can only blur. So `--warp-opt`: for every training frame a low-resolution warp of the frame (8 or 16 control points a side, at most 8 pixels, the frame resampled and not the render), learned with the splat. To score fairly, each held-out frame is also scored after a fitted warp of its own (psnr_warped), for trainings with and without. Grey dragon head, frames sharpened by 100%.

## Settings

`V=2yd1dnp F=00001 RUN=run27-grey LOG=run44b-grey REUSE=1 SHEETS=sheets44 TRAIN_KEEP=1 TRAIN_STEPS=7000 SCORE_WARP=8 TRAININGS='sharpen-100=as-they-are=--sharpen 100|steps-7000=as-they-are=--sharpen 100|steps-7000-warp-8=as-they-are=--sharpen 100 --warp-opt 8|steps-7000-warp-16=as-they-are=--sharpen 100 --warp-opt 16' bash docs/reports/figures/subject_run.sh`. The first run: 15,000 steps, `--warp-opt 8`, the code as it was at ebc2715.

## Result

**A first hint, before any training**: the existing splats fit a held-out frame 1.4 dB better when the frame is given a fitted warp (the first training: 24.95 → 26.38 dB; the default: 25.08 → 26.48). So the frames do sit a little elsewhere than a rigid camera puts them. **The first run was mine to lose.** Nothing held what all the frames give way by together, and Adam moves a parameter that gets a gradient once in 206 steps by about twenty times its rate: every frame's warp ran to its limit (8.8 pixels on average, of 8 a side), the splat shrank under its own regularisers, and the held-out PSNR fell to 20.7 dB. Found after one training of 17 minutes; the job was cancelled during the next. Cured: each control point less its mean over the frames, a rate a twentieth of the first, and a small cost on giving way. **The second run**, 7,000 steps (PSNR on held-out frames with fitted cameras; fine contrast; PSNR after a fitted warp; seconds). Without: 24.54 dB; 0.811; 25.96; 143 s. Warp of 8×8 points: 23.72 dB; 0.828; 26.32; 487 s; the warps 1.43 pixels on average, 5.1 at most. 16×16: 23.37 dB; 0.828; 26.12; 346 s; 1.33 pixels, 6.3 at most. (The default at 15,000 steps: 25.08 dB; 0.841; 26.48.) **What it says.** The warps the training wants are small. With them the splat is where the warped frames agree, which the unwarped held-out frames do not thank it for (0.8 to 1.2 dB), and given the same freedom they gain a third of a dB at most. Fine contrast rises by 0.017, less than sharpening the frames by another 50% gives (test 37), and in the close-ups at twice the size the three trainings cannot be told apart. **So** disagreement of a few pixels between frames is not what holds the splat's sharpness down; the option costs time and gives nothing to see. **What it does not say.** One subject, 7,000 steps and not 15,000, one strength of the cost on warping. A warp cannot follow a frame whose detail differs in kind (another texture, not the same one moved), and that kind of disagreement is still a candidate.

## Pictures

**T44-1_twice-as-near.jpg** · The eye at twice the size, from the front frame and from 15° higher: the video's frame, SHARP alone, the first trained splat, the default (sharpen 100, 15,000 steps), and the three trainings of 7,000 steps: without a warp, 8×8 points, 16×16 points.

![twice as near](T44-1_twice-as-near.jpg)
