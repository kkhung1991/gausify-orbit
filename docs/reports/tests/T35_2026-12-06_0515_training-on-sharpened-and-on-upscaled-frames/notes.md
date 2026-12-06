# T35 · Training on sharpened and on upscaled frames

- **When:** 2026-12-06 05:15 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `f4cbe6c`
- **Cost:** about $5.00 (two jobs of 83 and 75 minutes, $2.49 and $2.25, and a third of 10 minutes, about $0.30, for the sharpened splats' pictures; the second job ran to its time limit with one training of three undone, see the notes)
- **Verdict:** sharpening works, upscaling does not. Frames sharpened before the training give a splat with more fine contrast (0.83 of the frames' own for 0.79) at the same likeness and in the same time. Frames at twice the size, by plain resampling or by Real-ESRGAN, give the same splat as the frames as they are, for five times the training time; so does room for three times the Gaussians
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run35-grey.log, run35b-grey.log, run35c-grey.log (the numbers); run27-grey/control.ply, sharpen.ply, more-gaussians.ply, lanczos2.ply, esrgan2.ply, esrgan2-then-sharpen.ply (MODELS.md, M); run27-grey/frames-*/00001.png (one frame each way); run27-grey/sheets35-00001/, sheets35-00001-x2/, sheets35c-00001/, sheets35c-00001-x2/`

## Tested

Test 34 left the trained splat at about three quarters of the frames' fine contrast and asked what sets that ceiling. Here, the frames themselves: the size they are trained at, and their sharpness. New for it: `docs/reports/figures/upscale_frames.py` makes the frames again (`lanczos2`: twice the size by plain resampling; `esrgan2`: twice the size by Real-ESRGAN x2plus, BSD-3; `sharpen`: an unsharp mask, radius one pixel of the original frame, amount 100%; steps joined with `+`), and `subject_run.sh` takes `TRAININGS`: trainings from scratch on such frames, on the cameras the first training refined. On the grey dragon head: 220 frames of 1292×1604, 206 trained on, 14 kept out. Six trainings of 15,000 steps: the control (frames as they are, room for 400,000 Gaussians); sharpen; more gaussians (frames as they are, room for 1,200,000, to tell the size of the frames from the number of Gaussians); lanczos2, esrgan2, and esrgan2 then sharpen (2584×3208, room for 1,200,000). Every splat is then scored the same way, whatever it trained on: against the video's own frames at their own size, the 14 kept out, their cameras fitted afresh (PSNR, SSIM, and the fine contrast of test 33: the render's mean step between neighbouring pixels, the frame's own taken as 1).

## Settings

`V=2yd1dnp F=00001 RUN=run27-grey LOG=run35-grey REUSE=1 SHEETS=sheets35 TRAININGS='control=as-they-are=|esrgan2=esrgan2=--mcmc-cap 1200000|lanczos2=lanczos2=--mcmc-cap 1200000|more-gaussians=as-they-are=--mcmc-cap 1200000' bash docs/reports/figures/subject_run.sh`; the second job: `LOG=run35b-grey TRAININGS='sharpen=sharpen=|esrgan2-then-sharpen=esrgan2+sharpen=--mcmc-cap 1200000|sharpen-then-esrgan2=sharpen+esrgan2=--mcmc-cap 1200000'`; the pictures of all of them: `LOG=run35c-grey SHEETS=sheets35c TRAIN_KEEP=1`. Each training: `--steps 15000 --sh-degree 2 --max-resolution 3840 --ssim-weight 0.2 --strategy mcmc --masked --eval-fit --eval-split-every 16`. The chart: `node docs/reports/figures/upscale_chart_test35.mjs out.png`.

## Result

**The numbers** (PSNR, SSIM, fine contrast; Gaussians; minutes of training). Control: 25.15 dB, 0.934, 0.789; 320,125; 4.9. Sharpen: 25.12 dB, 0.934, **0.829**; about 324,000; 4.9. More gaussians: 24.99 dB, 0.936, 0.794; 750,307; 9.3. Lanczos2: 25.05 dB, 0.933, 0.793; 746,161; 23.6. Esrgan2: 25.00 dB, 0.932, 0.786; 731,921; 23.5. Esrgan2 then sharpen: 24.92 dB, 0.930, **0.845**; 754,954; 23.5. (The first training of the subject, whose cameras these are: 24.95 dB, 0.932, 0.767.) **Sharpening.** The one change that moved the fine contrast: +0.04 at the frames' size, +0.06 on the upscaled frames, with the likeness to the video's unsharpened frames where it was (0.03 dB down at the frames' size, inside the 0.2 dB these 14 frames wobble by; 0.08 dB down on the upscaled ones). It costs nothing: same Gaussians, same time. What it is: a splat draws everything a little softer than the pictures it learned from, and sharpened pictures ask for a little more than is there, so the two cancel in part. It is contrast at edges, not new detail; pushed further it would make halos, and the amount here (100%, one pixel) is the only one tried. **Twice the size.** Nothing: by plain resampling 25.05 dB and 0.793, by Real-ESRGAN 25.00 dB and 0.786, the control 25.15 dB and 0.789. And nothing for more Gaussians either (24.99 dB, 0.794), so it was not for want of room. The splat trained on Real-ESRGAN's frames is not sharper than the one on plainly resampled frames: what the model invents differs from frame to frame and averages out over 206 of them, as SHARP's detail did in test 34. In the pictures, at the frames' size and twice as near, the control, lanczos2, esrgan2 and more gaussians cannot be told apart; the two sharpened trainings have slightly firmer edges at the eyelid and the iris's rim, and no detail the control has not. The cost is real: 23.5 minutes for 4.9, and 6.5 to 8 minutes more to upscale 220 frames. Four or eight times the size was not run: twice already gives nothing for five times the time. **What it means for the ceiling.** Not the frames' size and not the number of Gaussians. What is left of test 34's list: the cameras, and the video itself (generated frames that do not agree with one another at that scale). Sharpening does not lift that ceiling, it leans against the softening. **What it does not say.** One subject, one amount of sharpening, 14 held-out frames; scored at the frames' own size, where detail finer than a pixel of the original cannot show (the pictures twice as near are the check for that, and show none). **Faults of mine on the way.** I took a training at twice the size for 15 minutes; it takes 23.5, and the upscaling 6.5 to 8 more. So the second job could not fit its third training (sharpen then esrgan2) into its 75 minutes; I said I would stop it once the second had reported and did so only as its limit ran out: $2.25 for two trainings of three, where I had said about $1.35. And neither job drew the sharpened splats' pictures: a third, short one did.

## Pictures

**T35-1_the-numbers.jpg** · Fine contrast and likeness (PSNR) of the six trainings on the 14 held-out frames, the trainings on sharpened frames in orange, and the table: the frames each trained on, PSNR, SSIM, fine contrast, Gaussians, minutes of training.

![the numbers](T35-1_the-numbers.jpg)

**T35-2_the-frames.jpg** · One frame of the video five ways, the eye close: as it is, sharpened, twice the size by Real-ESRGAN, that then sharpened, and sharpened then Real-ESRGAN.

![the frames](T35-2_the-frames.jpg)

**T35-3_sharpened-close.jpg** · From the front frame and from 15° higher (no frame of the video): the video's frame, SHARP alone, the first trained splat, the control, sharpen, esrgan2, esrgan2 then sharpen, more gaussians. The two sharpened trainings have a slightly crisper lid and iris; the rest cannot be told apart.

![sharpened, close](T35-3_sharpened-close.jpg)

**T35-4_sharpened-twice-as-near.jpg** · The same, drawn at twice the size, the eye filling the picture. Sharpen and esrgan2 then sharpen: firmer edges at the lid, the iris's rim and the highlight; no detail the control has not.

![sharpened, twice as near](T35-4_sharpened-twice-as-near.jpg)

**T35-5_upscaled-close.jpg** · From the front frame and from 15° higher (no frame of the video): the video's frame, SHARP alone, the first trained splat, the control, esrgan2, lanczos2, more gaussians. The four trainings cannot be told apart.

![upscaled, close](T35-5_upscaled-close.jpg)

**T35-6_upscaled-twice-as-near.jpg** · The same, drawn at twice the size, the eye filling the picture: where detail finer than a pixel of the frame would show if the upscaled trainings had any. They have none.

![upscaled, twice as near](T35-6_upscaled-twice-as-near.jpg)
