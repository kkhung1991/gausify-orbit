# T37 · How much to sharpen the frames, and the switch in the app

- **When:** 2026-12-06 06:52 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `c24f267`
- **Cost:** about $1.34 (two jobs at once, of 29 and 16 minutes: $0.86 and $0.48; said beforehand: about $1.20)
- **Verdict:** better. Sharpening the frames before the training raises the splat's fine contrast step by step with the strength, on a second subject too and by more (0.78 to 0.94), with the likeness within 0.3 dB and the same training time. No halo at the video's angles; from above the orbit thin streaks grow at 150% and 200%. In the trainer (`--sharpen`) and the app (Sharpen the frames: Off, Light, Normal, Strong), off by default
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run37-grey.log, run37-fish.log (the numbers); run27-grey/sharpen-50.ply, sharpen-100.ply, sharpen-150.ply, sharpen-200.ply, run30-fish/control.ply, sharpen-100.ply (MODELS.md, O); run27-grey/sheets37-00001/, sheets37-00001-x2/, run30-fish/sheets37-00055/, sheets37-00055-x2/`

## Tested

Test 35 found one thing that raised the splat's fine contrast: sharpening the frames first. One subject, one amount, and done with a separate script. Here it is the trainer's own option, `--sharpen <percent>`: the training frames are sharpened in memory before the first step (an unsharp mask of one pixel; on a cutout the matte stays as it is and its edge gets no rim); the 14 held-out frames are not, so every score is against the video itself. Run at 50, 100, 150 and 200% on the grey dragon head (the control is test 35's), and at 100% with a control of its own on the fish character, a whole figure with a knitted jumper. Everything else as in test 35: 15,000 steps from scratch on the 206 frames and the cameras of the subject's first training.

## Settings

`V=2yd1dnp F=00001 RUN=run27-grey LOG=run37-grey REUSE=1 SHEETS=sheets37 TRAIN_KEEP=1 TRAININGS='control=as-they-are=|sharpen-50=as-they-are=--sharpen 50|sharpen-100=as-they-are=--sharpen 100|sharpen-150=as-they-are=--sharpen 150|sharpen-200=as-they-are=--sharpen 200' bash docs/reports/figures/subject_run.sh`; the fish: `V=289x7b2 F=00055 RUN=run30-fish LOG=run37-fish TRAININGS='control=as-they-are=|sharpen-100=as-they-are=--sharpen 100'`. The chart: `docs/reports/figures/sharpen_chart_test37.mjs`.

## Result

**The numbers** (PSNR, SSIM, fine contrast; Gaussians). Grey dragon. Off: 25.15 dB, 0.934, 0.789; 320,125. 50%: 25.03 dB, 0.933, 0.813; 323,016. 100%: 25.11 dB, 0.933, **0.841**; 326,455. 150%: 25.02 dB, 0.933, 0.871; 328,759. 200%: 24.96 dB, 0.932, 0.903; 330,468. Fish character. Off: 27.35 dB, 0.940, 0.780; 362,831. 100%: 27.07 dB, 0.937, **0.939**; 366,368. Each training took 4.1 to 5.0 minutes, sharpened or not. **What it does.** The fine contrast rises by the same step for every 50% on the dragon, about 0.03, and by five times that on the fish, whose jumper and dungarees are all fine texture. The likeness to the unsharpened frames drops by 0.03 to 0.19 dB on the dragon, inside what two trainings differ by, and by 0.28 dB on the fish, just outside it: a sharpened splat is a little less like a frame that was not sharpened. (Test 35's 100% with another program's unsharp mask gave 0.829; the trainer's own gives 0.841, the two masks being about a tenth apart.) **To the eye.** At the video's own angles: firmer lids, iris rim and highlight on the dragon, a crisper knit on the fish; no rim or halo at any strength. From 15° above the orbit, where no frame is: thin streaks around the eye and the brow that grow with the strength, hardly there at 100%, plain at 150% and 200%. No new detail anywhere: the iris pattern and the skin's pores of the frame are in none of them. **In the app.** Train on → Sharpen the frames: Off, Light (50%), Normal (100%), Strong (150%), for the gsplat trainer; 200% is not offered. Off by default: both videos were generated and clean, and a filmed one has noise that sharpening raises too (NEXT.md).

## Pictures

**T37-1_the-numbers.jpg** · Fine contrast and likeness (PSNR) by how much the frames were sharpened, the grey dragon in blue and the fish character in orange, and the table: PSNR, SSIM, fine contrast, Gaussians, minutes of training.

![the numbers](T37-1_the-numbers.jpg)

**T37-2_grey-dragon-close.jpg** · From the front frame and from 15° higher (no frame of the video): the video's frame, SHARP alone, the first trained splat, the control, and frames sharpened by 50, 100, 150 and 200%. The edges firm up from left to right.

![grey dragon, close](T37-2_grey-dragon-close.jpg)

**T37-3_grey-dragon-twice-as-near.jpg** · The same, drawn at twice the size, the eye filling the picture. Top row, the video's angle: no halo at any strength. Bottom row, from above the orbit: streaks by the eye and the brow from 150%.

![grey dragon, twice as near](T37-3_grey-dragon-twice-as-near.jpg)

**T37-4_from-above-the-orbit.jpg** · The eye from 15° above the orbit, twice as near: control, 100%, 150%, 200%. The thin streaks around the brow's bump and the lid grow with the strength.

![from above the orbit](T37-4_from-above-the-orbit.jpg)

**T37-5_fish-character-close.jpg** · From the front frame and from 15° higher: the video's frame, SHARP alone, the first trained splat, the control, and frames sharpened by 100%. The jumper's knit and the dungarees' seams are crisper in the last.

![fish character, close](T37-5_fish-character-close.jpg)

**T37-6_fish-character-twice-as-near.jpg** · The same at twice the size, the cup and the hand: the sleeve's ribbing is firmer with sharpened frames; the cup's rim is as ragged from above as in the control.

![fish character, twice as near](T37-6_fish-character-twice-as-near.jpg)

**T37-7_in-the-app.jpg** · The training settings with Host: gsplat chosen: Sharpen the frames, set to Normal, under Refine cameras.

![in the app](T37-7_in-the-app.jpg)
