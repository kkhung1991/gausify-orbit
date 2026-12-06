# T39 · Quality presets with ratings, and the default for generated turnaround videos

- **When:** 2026-12-06 07:54 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `1774213`
- **Cost:** about $1.20 (two jobs at once, of 23 and 17 minutes: $0.68 and $0.50; said beforehand: about $1.30)
- **Verdict:** better. The app's quality presets are six now, each for one job and each with a measured rating: quality out of 5, minutes of training, quality per minute. The default, AI turnaround (15,000 steps, frames sharpened by 100%), gets 4.6 in 4.1 minutes; twice the steps (Maximum) add 0.08 dB and a little crispness for 8.5 minutes; a Quick look takes 0.9 minutes for 1 dB less; half the Gaussians (Light) halve the file for 0.14 dB
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run39-fish.log, run39-blue.log (the numbers); run30-fish/quick.ply, fast.ply, lean.ply, long.ply, run29-blue/sharpen-100.ply, quick.ply, fast.ply (MODELS.md, P); run30-fish/sheets39-00055/, sheets39-00055-x2/, run29-blue/sheets39-00027/, sheets39-00027-x2/`

## Tested

The user works mostly on generated turnaround videos of characters and asked for recommended presets with a rating, what each is good at and its speed for its quality, with a default that is very good and efficient. The app had the tests' recipe as its default and three presets from the browser's early days, none of them measured on the GPU host. So each candidate was trained from scratch on the fish character, on the same 206 frames and cameras, the frames sharpened by 100% (test 37): 5,000 steps at 1280 pixels with colours of degree 1 (a quick look), 7,000 steps, 15,000 steps (the recipe), 15,000 steps with 200,000 Gaussians at most instead of 400,000, and 30,000 steps. Three of them again on the blue character. Every splat is scored against the video's own frames at their own size, not sharpened: the 14 kept out of the training.

## Settings

`V=289x7b2 F=00055 RUN=run30-fish LOG=run39-fish REUSE=1 SHEETS=sheets39 TRAIN_KEEP=1 TRAININGS='control=as-they-are=|sharpen-100=as-they-are=--sharpen 100|quick=as-they-are=--sharpen 100 --steps 5000 --max-resolution 1280 --sh-degree 1|fast=as-they-are=--sharpen 100 --steps 7000|lean=as-they-are=--sharpen 100 --mcmc-cap 200000|long=as-they-are=--sharpen 100 --steps 30000' bash docs/reports/figures/subject_run.sh` (control and sharpen-100 are test 37's); the blue character: `V=281do1p F=00027 RUN=run29-blue LOG=run39-blue TRAININGS='sharpen-100=…|quick=…|fast=…'`. The chart: `docs/reports/figures/presets_chart_test39.mjs`. The presets: `src/lib/presets.ts`.

## Result

**The numbers**, fish character (PSNR, SSIM, fine contrast; Gaussians; minutes of training). Quick look: 26.02 dB, 0.928, 0.908; 371,863; 0.9. Fast: 26.67 dB, 0.934, 0.896; 365,254; 1.7. Light: 26.93 dB, 0.935, 0.897; 189,320; 3.0. AI turnaround: 27.07 dB, 0.937, **0.939**; 366,368; 4.1. Maximum: 27.15 dB, 0.938, 0.967; 373,580; 8.5. (Not sharpened, test 37: 27.35 dB, 0.940, 0.780; 4.2.) Blue character. Quick look: 26.25 dB, 0.917, 0.959; 0.9. Fast: 27.36 dB, 0.931, 0.894; 2.1. AI turnaround: 27.46 dB, 0.931, 0.946; 4.7. **What they say.** The likeness is nearly there at 7,000 steps and all there at 15,000: twice as many add 0.08 dB, less than two trainings differ by, and 0.03 of fine contrast, for twice the time. So the recipe stays the default. Half the Gaussians cost 0.14 dB and 0.04 of fine contrast, train a quarter faster and halve the file (29 MB for 56). The quick look is 1 dB short and shows it: softer spots on the cup, streaks on the cloth from above the orbit; its high fine contrast (0.91, and 0.96 on the blue character) is partly the grain of a training that has not settled, not detail, which is why the rating takes the likeness off it. **The rating.** Quality = 5 × the fine contrast kept, less a point for every dB behind the best preset: Quick look 3.4, Fast 4.0, Light 4.3, AI turnaround 4.6, Maximum 4.8. Per minute of training: 3.8, 2.4, 1.4, 1.1, 0.6. **In the app.** Quality → six cards: AI turnaround (default), Quick look, Fast, Light, Maximum, and Filmed video (the sharpest frame of each stretch, no sharpening; not measured: there is no filmed orbit yet). Each card says what it is best for and shows the three numbers. Choosing a preset now also sets the gsplat host's options (MCMC, refined cameras, Sharpen the frames), so the default trains with sharpened frames; changing one by hand shows the preset as custom. The older names carry over (Tested recipe, Preview, Quality).

## Pictures

**T39-1_the-numbers.jpg** · Fine contrast and likeness (PSNR) against the minutes of training, the fish character in orange and the blue character in blue, and the table with the quality out of 5 and the quality per minute.

![the numbers](T39-1_the-numbers.jpg)

**T39-2_in-the-app.jpg** · The Quality panel: six presets, AI turnaround the default, each with what it is best for and its quality, minutes and quality per minute.

![in the app](T39-2_in-the-app.jpg)

**T39-3_fish-character-close.jpg** · From the front frame and from 15° higher (no frame of the video): the video's frame, SHARP alone, the first trained splat, not sharpened (control), AI turnaround (sharpen 100), Quick look (quick), Fast, Light (lean) and Maximum (long).

![fish character, close](T39-3_fish-character-close.jpg)

**T39-4_fish-character-twice-as-near.jpg** · The same at twice the size, the cup and the hand. Quick look: softer spots on the cup, streaks on the dungarees from above. Maximum: the firmest ribbing on the sleeve.

![fish character, twice as near](T39-4_fish-character-twice-as-near.jpg)

**T39-5_blue-character-close.jpg** · From the front frame and from 15° higher: the video's frame, SHARP alone, the first trained splat, AI turnaround (sharpen 100), Quick look and Fast.

![blue character, close](T39-5_blue-character-close.jpg)

**T39-6_blue-character-twice-as-near.jpg** · The same at twice the size, the arm and the glove: the three trainings are hard to tell apart at the video's angle; from above the quick look is a little rougher.

![blue character, twice as near](T39-6_blue-character-twice-as-near.jpg)
