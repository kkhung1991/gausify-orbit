# T20 · sixteen frames

- **When:** 2026-12-05 15:54 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `0bf2ddf`
- **Cost:** about $0.29
- **Verdict:** mixed (the stricter rule helps; sixteen frames do not)
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run20/`

## Tested

Test 18's proposal: SHARP on sixteen frames round the orbit and a stricter front-facing rule (`--facing 0.9`), so that no piece is seen from far to the side and the pale patches on the back of the helmet go. Four fusions, to tell the two changes apart: 16 frames with 0.9, 16 frames with 0.7, 8 frames with 0.9, and 16 frames with 0.9 as `claim` (front first). Run with the app's stage (`host/sharp_fuse.py stage`), the frames chosen by the host; the first eight of the sixteen are test 19's eight.

## Settings

`stage --front-frame 00004 --preset gradient --frames 16 --facing 0.9`; the same with `--frames 16` alone (0.7); with `--frames 8 --facing 0.9`; and `--preset claim --frames 16 --facing 0.9`. The sixteen frames: 00004, 00119, 00162, 00070, 00137, 00189, 00041, 00095, 00083, 00056, 00149, 00024, 00205, 00107, 00126, 00175.

## Result

Half of the proposal holds. **The stricter rule helps, with eight frames as much as with sixteen.** At 0.9 the pale patches on the back of the helmet are gone, and so are the flecks beside the near eye and most of the ragged fringe at the helmet's edge. **Sixteen frames do not help.** At 0.7 they are worse than eight: more joins, more flecks and pale scuffs, on the helmet and the ears. At 0.9 the helmet looks the same as with eight, and the face is worse: more frames share the eyes, and the near eye's highlight breaks as well as the far eye's. Front first is the same as the gradient here. **What 0.9 costs:** SHARP is left only in a belt round the head at the camera's height (the orbit is level, so only there does a frame look at the surface from the front): 31,427 of the mesh's 200,000 triangles with eight frames, 40,114 with sixteen, against 82,450 with sixteen at 0.7. Above and below the belt it is the trained splat, softer. And on the helmet the belt is darker and mottled against the trained splat above it, with an edge that shows: a dark band where the pale patches were. Why SHARP's layer is darker there is not known; nearly all of the belt (27,357 of the 31,427 triangles) is where SHARP thins out into the trained splat, which may be it. Times on the host: the first job 155 s (SHARP on sixteen frames, the mesh, the fusion), then 30 s, 18 s and 29 s. So: 8 frames with 0.9 is cleaner than C1 on the face and has no pale patches, and has a dark band on the helmet instead; one frame (B1) is still the cleanest face. SHARP's model is licensed for research use only.

## Pictures

**T20-1_side-by-side-back.jpg** · The back frame 00114, close. Left to right (folded: the last three underneath): the video's frame, the trained splat, 8 frames with front-facing 0.7 (test 19), 8 frames with 0.9, 16 frames with 0.7, 16 frames with 0.9.

![side by side, back](T20-1_side-by-side-back.jpg)

**T20-2_side-by-side-front.jpg** · The front frame 00004, close. Left to right (folded: the last three underneath): the video's frame, the trained splat, 8 frames with front-facing 0.7 (test 19), 8 frames with 0.9, 16 frames with 0.7, 16 frames with 0.9.

![side by side, front](T20-2_side-by-side-front.jpg)

**T20-3_side-by-side-back-45.jpg** · Frame 00086, 45° round from the back, close. Left to right (folded: the last three underneath): the video's frame, the trained splat, 8 frames with front-facing 0.7 (test 19), 8 frames with 0.9, 16 frames with 0.7, 16 frames with 0.9.

![side by side, back 45](T20-3_side-by-side-back-45.jpg)

**T20-4_close-up-back.jpg** · The back frame 00114, every column. Columns: the frame, then SHARP alone, the trained splat, test 19's 8 frames with front-facing 0.7, 8 frames with 0.9, 16 frames with 0.7, 16 frames with 0.9, 16 frames with 0.9 front first, and which frame gave which part (16 frames, 0.9; one flat colour a frame).

![close-up, back](T20-4_close-up-back.jpg)

**T20-5_turns-back.jpg** · The same as rows, turned left and right from the back frame.

![turns, back](T20-5_turns-back.jpg)

**T20-6_tilts-back.jpg** · The same as rows, tilted up and down from the back frame.

![tilts, back](T20-6_tilts-back.jpg)

**T20-7_close-up-front.jpg** · The front frame 00004, every column.

![close-up, front](T20-7_close-up-front.jpg)

**T20-8_turns-front.jpg** · The same as rows, turned from the front frame.

![turns, front](T20-8_turns-front.jpg)

**T20-9_close-up-back-45.jpg** · Frame 00086, every column.

![close-up, back 45](T20-9_close-up-back-45.jpg)

**T20-10_turns-back-45.jpg** · The same as rows, turned from frame 00086.

![turns, back 45](T20-10_turns-back-45.jpg)
