# T21 · the dark band: a cross-fade and a full middle

- **When:** 2026-12-05 16:19 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `c2fae59`
- **Cost:** about $0.30
- **Verdict:** did not work (the band is as it was)
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run21/`

## Tested

A guess at test 20's dark band on the helmet, and two cures for it. The guess: with front-facing 0.9 a piece of SHARP never reaches its whole strength (the fade at its edge is as wide as the piece), and the trained splat's Gaussians under it are taken away whole all the same, so the dark inside of the subject shows through. Fix A (`d6e619e`): under a SHARP that is there in part, the trained Gaussians keep the share of their opacity that SHARP leaves: the two cross-fade. Fix B (`c2fae59`): the fade at a piece's edge is at most half as wide as the piece, so its middle is whole. Four fusions: both fixes with 8 and with 16 frames, fix A alone (8 frames), and both fixes at 0.7.

## Settings

`stage --front-frame 00004 --preset gradient --frames 8` (the preset has front-facing 0.9 since test 20), the same with `--frames 16`, the same with `--frames 8 --facing 0.7`; and fix A alone: the same command with the code at `d6e619e`.

## Result

**The band is as it was.** With the cross-fade alone, with both fixes, with 8 frames and with 16, the belt on the back of the helmet is as dark and as mottled as in test 20, with the same edge. The guess was wrong: this run does not say what the cause is (test 22 measures it). Nothing got worse either: the face is as in test 20 (the far eye's highlight still broken; with 16 frames both eyes'), and 0.7 still has its flecks. The two changes stay in the code: they are right in principle (a trained Gaussian is not taken away from under a SHARP that is half there) and harmless here. Counts and times: both fixes with 8 frames 552,491 Gaussians (319,297 of the trained splat's and 233,194 of SHARP's), 18 s; with 16 frames 737,910, 157 s (SHARP on sixteen frames first); the cross-fade alone 552,499; both fixes at 0.7 842,590. My mistake, and about $0.30: I fixed a cause I had not measured.

## Pictures

**T21-1_side-by-side-back.jpg** · The back frame 00114, close. Left to right: the video's frame, the trained splat, test 20's 8 frames with 0.9 before the fixes, the cross-fade only, both fixes with 8 frames, both fixes with 16 frames. The dark belt is in all four fusions.

![side by side, back](T21-1_side-by-side-back.jpg)

**T21-2_side-by-side-front.jpg** · The front frame 00004, close. Left to right: the video's frame, the trained splat, test 20's 8 frames with 0.9 before the fixes, the cross-fade only, both fixes with 8 frames, both fixes with 16 frames.

![side by side, front](T21-2_side-by-side-front.jpg)

**T21-3_close-up-back.jpg** · The back frame 00114, every column. Columns: the frame, then SHARP alone, the trained splat, test 20's 8 frames with front-facing 0.9 (before the fixes), the cross-fade only (8 frames, 0.9), both fixes (8 frames, 0.9), both fixes with 16 frames, both fixes with 8 frames and 0.7, and which frame gave which part (both fixes, 8 frames, 0.9; one flat colour a frame).

![close-up, back](T21-3_close-up-back.jpg)

**T21-4_turns-back.jpg** · The same as rows, turned left and right from the back frame.

![turns, back](T21-4_turns-back.jpg)

**T21-5_close-up-front.jpg** · The front frame 00004, every column.

![close-up, front](T21-5_close-up-front.jpg)

**T21-6_turns-front.jpg** · The same as rows, turned from the front frame.

![turns, front](T21-6_turns-front.jpg)

**T21-7_close-up-back-45.jpg** · Frame 00086, 45° round from the back, every column.

![close-up, back 45](T21-7_close-up-back-45.jpg)
