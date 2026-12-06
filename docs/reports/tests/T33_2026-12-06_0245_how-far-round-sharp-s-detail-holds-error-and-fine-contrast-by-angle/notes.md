# T33 · how far round SHARP's detail holds: error and fine contrast by angle

- **When:** 2026-12-06 02:45 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `b5439c5`
- **Cost:** about $0.33 (one job of 11 minutes)
- **Verdict:** a measurement, and the clearest so far. One SHARP frame does bring back fine detail (84% of the video frame's fine contrast for the trained splat's 63%) and it holds for about 10°; by 20° its error is 3 to 5 times the trained splat's and what looks like detail is speckle. Eight frames are 3 times off even from a frame's own angle, because every view shows the neighbouring frames' pieces from 20° or more off theirs
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run33-grey.log (the numbers); run27-grey/one-frame-profile.ply, shine-profile.ply, loose-profile.ply (after keep-the-winner: the trained splat again, as K1 and K2)`

## Tested

The measurement test 32 lacked (`host/sharp_fuse.py`, commit 8713be0), on the grey dragon head, its trained splat and SHARP's splats reused. The fused splat as it is before any keep-the-winner, and the trained splat alone, are drawn from 72 of the video's frames and from SHARP's own, and compared with the real frame where SHARP's layer shows. Two numbers a camera, gathered by how far the camera is turned from the nearest frame SHARP was given: the **error** (mean difference of brightness to the frame, of full brightness), and the **fine contrast** (the mean step between neighbouring pixels, the frame's own taken as 1: under 1 is softer than the video, over 1 has more fine contrast than the video, which can only be noise). Three fusions: one frame (`shell`), eight frames (`gradient` with shine), eight frames with the looser front-facing rule (0.5).

## Settings

`V=2yd1dnp F=00001 RUN=run27-grey REUSE=1 SHEETS=none VARIANTS='one-frame-profile=--preset shell --frames 1 --winner 72|shine-profile=--preset gradient --frames 8 --winner 72|loose-profile=--preset gradient --frames 8 --facing 0.5 --winner 72' bash docs/reports/figures/subject_run.sh`. The chart: `node docs/reports/figures/by_angle_chart.mjs docs/reports/figures/by_angle_test33.json out.png`.

## Result

**One frame: the gain is real, and it is narrow.** At SHARP's own angle the trained splat has 63% of the frame's fine contrast and the fused splat 84%, at nearly the same error (0.0123 and 0.0136). Under 10° round: still 84%, the error 0.0179 for 0.0080 (2.2 times, both small). 10° to 20°: 0.0382 for 0.0116 (3.3 times). 20° to 40°: 0.0655 for 0.0120 (5.5 times), and the fine contrast passes the frame's own (1.05). Over 40°: 0.1064 for 0.0143 (7.4 times), fine contrast 1.21: more fine contrast than the video has is speckle. So SHARP's layer is worth having within about 10° of its frame, tolerable to 20°, and a loss beyond. **Eight frames: off from every angle.** Even from a frame's own angle the fused splat is off by 0.0446 for the trained 0.0139 (3.2 times), and it stays there all round (0.049 to 0.055). That is what one frame's row predicts: with frames 45° apart, any view shows its own frame's piece and the neighbours' pieces from 20° and more off theirs. The fine contrast is 96% of the frame's all round (72% trained): the detail is there, in the wrong place. The looser rule (three times the surface under SHARP) gives the same numbers: 0.044 to 0.052 for 0.012 to 0.013, fine contrast 0.94 to 0.97 for 0.70. **What it means.** The patches and ragged edges of eight frames (tests 27 to 31) are not a fault of the blending: a layer made from one photo is right for that photo's view only, and a splat file shows every Gaussian to every view. More frames cannot cure that in a file. Two ways are left: show SHARP's layer only to views near its frame (not possible in a standard splat file, possible in a viewer that fades a second layer by angle), or use SHARP's Gaussians as a start and train them on the video, which has the detail (the trained splat reaches only 63 to 73% of it). **What it does not say.** One subject. The cameras are mostly ones the trained splat was trained on, so its error is flattered. The first row has 2 cameras for one frame (SHARP's own and one of the video at the same angle), 11 for eight. With eight frames no camera is more than 40° from a frame. Each fusion 46 to 82 s.

## Pictures

**T33-1_by-angle.jpg** · Three fusions of the grey dragon, each with two charts and a table: the error against the video's frame and the fine contrast, for the trained splat alone and the fused splat, by how far the camera is turned from SHARP's nearest frame. One frame: fine from its own angle, 5 to 7 times off beyond 20°. Eight frames: 3 to 4 times off everywhere.

![by angle](T33-1_by-angle.jpg)
