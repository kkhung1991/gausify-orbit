# T32 · keep the winner: SHARP only where it is nearer the video than the trained splat

- **When:** 2026-12-06 01:14 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `6537631`
- **Cost:** about $0.58 (two jobs of about 10 minutes)
- **Verdict:** as a filter, a negative result: held against the video from other angles, nearly none of SHARP wins, so the rule hands back the trained splat. As a measurement, worth having: wherever SHARP shows, the fused splat is 2 to 5 times farther from the video's frames than the trained splat alone
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run27-grey/ and run29-blue/ (shine-winner.ply, loose-winner.ply, one-frame-winner.ply, winner-*/ sheets; logs run32-grey.log and run29-blue.log)`

## Tested

A new setting, `--winner N` (`host/sharp_fuse.py`, commit 6537631), on the two subjects where one SHARP frame had helped most: the grey dragon head (test 27) and the blue character (test 29), their trained splats and SHARP's splats reused. After the fusion both splats, the fused one and the trained one alone, are drawn from N of the video's frames that are not SHARP's own (nor within 5° of the frame a Gaussian came from), and each is compared with the real frame, pixel by pixel, the difference blurred over about 1% of the width. Each of SHARP's Gaussians gets a score from −1 to 1: where it shows, is the fused picture nearer the frame than the trained one? Those that lose go, those that win stay, in between they fade; the trained Gaussians that had made way for the losers come back. Three fusions a subject with `--winner 36`: the `gradient` preset (eight frames, shine), the same with a looser front-facing rule (0.5: five times as much of SHARP to choose from), and the `shell` preset with one frame.

## Settings

`V=2yd1dnp F=00001 RUN=run27-grey REUSE=1 SHEETS=winner VARIANTS='shine=--preset gradient --frames 8|shine-winner=--preset gradient --frames 8 --winner 36|loose-winner=--preset gradient --frames 8 --facing 0.5 --winner 36|shell-one-frame=--preset shell --frames 1|one-frame-winner=--preset shell --frames 1 --winner 36' bash docs/reports/figures/subject_run.sh`, and the same with `V=281do1p F=00027 RUN=run29-blue`. `--winner-margin 0`, `--winner-width 0.01` (12 to 13 pixels).

## Result

**Nearly all of SHARP loses.** Grey dragon, eight frames with shine: where SHARP showed, the trained splat alone was off the 36 frames by 0.0157 of full brightness on average and the fused splat by 0.0526 (3.4 times); of SHARP's 146,778 Gaussians 18 win, 44 stay in part, 146,420 go, 296 no camera judged. Looser rule: 0.0132 against 0.0487 (3.7 times); of 518,684, 32 win and 78 stay in part. One frame: 0.0115 against 0.0623 (5.4 times); of 214,796, 4 win and 7 stay in part. Blue character: shine 0.0269 against 0.0572 (2.1 times), 77 of 56,525 win and 250 stay in part; looser 0.0285 against 0.0604 (2.1 times), 110 of 298,031 win and 1,062 stay in part; one frame 0.0198 against 0.0544 (2.7 times), 1 of 203,958 wins and 14 stay in part. After the rule the fused splats are off by 0.013 to 0.029, a hair above the trained splat alone (what is left of SHARP is the few hundred Gaussians no camera judged), and the files are the trained splat's size (43 to 48 MB). **In the pictures the three keep-the-winner splats are the trained splat**: soft and clean. They do take away what was wrong: the torn eye rims of the grey dragon's eight frames, the torn patch on the blue character's chest. They take the gain of one frame with it: head-on, `shell` with one frame is still the sharpest picture of both subjects (fur and eyes of the dragon, cloth of the character), and it is the one that scores worst. **Why the score and the eye disagree.** The score is the plain difference of brightness to frames the trained splat was itself trained on; it rewards a soft picture in the right place and punishes a sharp one a pixel or two out of place, and SHARP's layer, made from one frame, is a little out of place from every other. So this says how far SHARP is from the video off its own frame (2 to 5 times farther than the trained splat), not that it looks worse from its own side. It cannot say anything about views the video never took, from above or below, where the trained splat has nothing to go by either. The next commit (8713be0) adds what this run lacks: the same error by how far round from SHARP's nearest frame, and a count of fine contrast. Each fusion 13 to 20 s.

## Pictures

**T32-1_grey-dragon-front.jpg** · Grey dragon, the front frame 00001, close. The video's frame, the trained splat, 8 frames with shine; below: the same after keep-the-winner, one frame (shell), one frame after keep-the-winner. The two keep-the-winner pictures are the trained splat's.

![grey dragon, front](T32-1_grey-dragon-front.jpg)

**T32-2_grey-dragon-back.jpg** · Grey dragon, frame 00100, from behind, close. The video's frame, the trained splat, 8 frames with shine; below: the same after keep-the-winner, one frame (shell), one frame after keep-the-winner.

![grey dragon, back](T32-2_grey-dragon-back.jpg)

**T32-3_grey-dragon-close-up-front.jpg** · Grey dragon, the front frame 00001. Columns: the video's frame, SHARP alone, the trained splat, 8 frames with shine, shine after keep-the-winner, front-facing 0.5 after keep-the-winner, one frame (shell), one frame after keep-the-winner, which frame gave which part; below, 15° higher.

![grey dragon, close-up front](T32-3_grey-dragon-close-up-front.jpg)

**T32-4_grey-dragon-close-up-back.jpg** · Grey dragon, frame 00100. Columns: the video's frame, SHARP alone, the trained splat, 8 frames with shine, shine after keep-the-winner, front-facing 0.5 after keep-the-winner, one frame (shell), one frame after keep-the-winner, which frame gave which part; below, 15° higher.

![grey dragon, close-up back](T32-4_grey-dragon-close-up-back.jpg)

**T32-5_grey-dragon-turns.jpg** · Grey dragon turned 40° and 20° left and right from the front frame. Rows: SHARP alone from this frame, the trained splat, 8 frames with shine, shine after keep-the-winner, front-facing 0.5 after keep-the-winner, one frame (shell), one frame after keep-the-winner, which frame gave which part.

![grey dragon, turns](T32-5_grey-dragon-turns.jpg)

**T32-6_blue-character-front.jpg** · Blue character, the front frame 00027, close on the body. The video's frame, the trained splat, 8 frames with shine; below: the same after keep-the-winner, one frame (shell), one frame after keep-the-winner. Eight frames with shine tear a patch on the chest; keep-the-winner takes it away, with everything else of SHARP.

![blue character, front](T32-6_blue-character-front.jpg)

**T32-7_blue-character-15-higher.jpg** · Blue character from 15° above the front frame (no frame of the video): SHARP alone, the trained splat, 8 frames with shine; below: shine after keep-the-winner, one frame (shell), one frame after keep-the-winner.

![blue character, 15 higher](T32-7_blue-character-15-higher.jpg)

**T32-8_blue-character-close-up-front.jpg** · Blue character, the front frame 00027. Columns: the video's frame, SHARP alone, the trained splat, 8 frames with shine, shine after keep-the-winner, front-facing 0.5 after keep-the-winner, one frame (shell), one frame after keep-the-winner, which frame gave which part; below, 15° higher.

![blue character, close-up front](T32-8_blue-character-close-up-front.jpg)

**T32-9_blue-character-turns.jpg** · Blue character turned 40° and 20° left and right from the front frame. Rows: SHARP alone from this frame, the trained splat, 8 frames with shine, shine after keep-the-winner, front-facing 0.5 after keep-the-winner, one frame (shell), one frame after keep-the-winner, which frame gave which part.

![blue character, turns](T32-9_blue-character-turns.jpg)
