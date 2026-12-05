# T26 · even: the trained splat's tone from cameras all round

- **When:** 2026-12-05 22:55 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `29f944c`
- **Cost:** about $0.20
- **Verdict:** better (the band's tone and its edge are gone; pale mottling where SHARP thins out). A setting, not in the presets yet
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run26/`

## Tested

What test 25 left of the dark band, and a cure that doesn't depend on knowing its cause: `--even N`. After the fused splat is put together it is rendered from N of the video's cameras round the subject, beside the trained splat. The difference, smoothed (over `--even-width` of the picture's width) where SHARP shows, is what SHARP's Gaussians there show too dark or too bright in the large from that side; each Gaussian takes the constant and the harmonics that fit those numbers from every camera that sees it (least squares, two rounds). What is finer than the smoothing stays SHARP's. Before it, a reading of test 25's numbers: SHARP's layer by itself is 18% darker than the trained splat in the helmet's belt even from frame 00119's own camera (0.259 against 0.317), and the fused splat shows 0.306 only because about a third of the light there comes from the trained splat's own Gaussians in front of the shell (its glossy haze). So the layer is not right from its own camera where the trained splat keeps haze in front of it: the tone was matched on SHARP's whole picture, and the fused picture is another. Five fusions: even from 36 cameras (smoothing 0.01 of the width, 16 pixels), finer (0.005), wider (0.02), without shine, and with front-facing 0.7.

## Settings

`stage --front-frame 00004 --preset gradient --frames 8 --even 36`; the same with `--even-width 0.005`, with `--even-width 0.02`, with `--no-shine`, and with `--facing 0.7`. SHARP's splats from test 23's run. Measured with `view_light.py` and `sharp_layers.py`.

## Result

**The tone is right now, the edge is not clean.** In the helmet's belt from straight behind (00114) the fused splat was 7% darker than the trained one (0.299 against 0.323) and is 3% darker (0.314); from 00119, 3.5% and now 1% (0.314 against 0.317); from 00105, a camera the fit did not use, 7.5% and now 4.4% (0.307 against 0.321). Over all that SHARP covers from 00114 it was 4% dark (0.320 against 0.334) and is 0.3% (0.333). The fit's own measure (how far the fused splat is off the trained one in the large, where SHARP shows, on average over the cameras): 0.041 of full brightness before and 0.020 after, and the same from nine cameras between the fit's (0.042 and 0.021): it holds between cameras. **In the pictures** the dark area with its arch-shaped upper edge is gone from straight behind and from 15° higher, and turned and tilted the helmet is more even. What shows instead, where SHARP's layer thins out into the trained splat at its upper edge: paler, mottled patches and a few flecks, and from 45° round (00086) a ragged darker patch at the left. There it is a draw with shine alone. **The width matters little**: finer (8 pixels) and wider (32 pixels) end within 1% of each other in the belt; wider is a little smoother to look at. **Shine still helps**: without it the fit starts from 0.090 off instead of 0.041 and ends at 0.021, and the belt at 0.310 instead of 0.314. **At front-facing 0.7** the belt is 4% dark (0.326 against 0.339, was 11.5%) and the pale scuffs of test 18 stay. The face is unchanged (0.400 against the trained splat's 0.399; it was 0.408). View pairs: the fused splat still follows the video (× 1.40 where the video has 1.35, 1.28 for 1.27, 0.87 for 0.78, 1.46 for 1.36, 1.32 for 1.38, 0.76 for 0.80, 1.15 for 1.16): two pairs are farther off than with shine alone, the absolute brightness nearer in all of them. Each fusion 21 to 23 s (31 s with the mesh), about 5 s of it the evening out. Not in the presets yet: the two new subjects (tests 27 and 28) are run with and without it first. Left to do: the mottling where SHARP is thin (its Gaussians there are few and faint, and take large corrections).

## Pictures

**T26-1_back-15-higher.jpg** · From 15° above the back frame 00114 (no frame of the video), close: the trained splat, shine alone, even; below: even finer, even wider, even with front-facing 0.7. The band and its edge are gone with even.

![back, 15 higher](T26-1_back-15-higher.jpg)

**T26-2_side-by-side-back.jpg** · The back frame 00114, close. The video's frame, the trained splat, test 25 (shine alone); below: even from 36 cameras, even over a wider scale (0.02), even without shine. The dark area is gone; pale mottling at the layer's upper edge.

![side by side, back](T26-2_side-by-side-back.jpg)

**T26-3_side-by-side-back-45.jpg** · Frame 00086, 45° round from the back, close. The video's frame, the trained splat, test 25 (shine alone); below: even from 36 cameras, even over a wider scale (0.02), even without shine. A draw: the pale spot in the middle is gone, a ragged darker patch at the left has come.

![side by side, back 45](T26-3_side-by-side-back-45.jpg)

**T26-4_turns-back-three-rows.jpg** · Turned 40° and 20° left and right from the back frame. Rows: the trained splat, test 25 (shine alone), even from 36 cameras.

![turns, back, three rows](T26-4_turns-back-three-rows.jpg)

**T26-5_tilts-back-three-rows.jpg** · Tilted 30° and 15° lower and higher from the back frame. Rows: the trained splat, test 25 (shine alone), even from 36 cameras.

![tilts, back, three rows](T26-5_tilts-back-three-rows.jpg)

**T26-6_close-up-back.jpg** · The back frame 00114, every column; below, 15° higher. Columns: the frame, SHARP alone, the trained splat, test 25 (shine alone), even from 36 cameras, even finer (0.005), even wider (0.02), even without shine, even with front-facing 0.7.

![close-up, back](T26-6_close-up-back.jpg)

**T26-7_close-up-back-45.jpg** · Frame 00086, every column.

![close-up, back 45](T26-7_close-up-back-45.jpg)

**T26-8_close-up-front.jpg** · The front frame 00004, every column. The face is unchanged.

![close-up, front](T26-8_close-up-front.jpg)

**T26-9_close-up-side.jpg** · Frame 00059, every column.

![close-up, side](T26-9_close-up-side.jpg)

**T26-10_turns-back.jpg** · Every row, turned from the back frame.

![turns, back](T26-10_turns-back.jpg)

**T26-11_tilts-back.jpg** · Every row, tilted from the back frame.

![tilts, back](T26-11_tilts-back.jpg)
