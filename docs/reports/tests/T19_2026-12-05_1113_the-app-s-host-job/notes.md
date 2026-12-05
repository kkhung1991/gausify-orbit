# T19 · the app's host job

- **When:** 2026-12-05 11:13 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `bb1c796`
- **Cost:** about $0.18
- **Verdict:** same as test 17 (it works from the app; not a better picture)
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run19/`

## Tested

Not a new method: the fusion as the app runs it. `host/setup.sh --sharp` installed SHARP on a fresh machine, the training host was started, and three jobs were sent to it by `host/sharp-client.mjs`, which uses the page's own code (`sharpRemote`): the three choices of Export → Detail from SHARP. The host picks the frames itself, by angle round the orbit from the front frame. What was not run: the Export panel clicked in a browser against a real host with SHARP (the panel is tested with a stand-in host, and the last two pictures here are screenshots of it, not results).

## Settings

All round: preset `gradient`, 8 frames, front frame 00004 (the host chose 00004, 00119, 00162, 00070, 00137, 00189, 00041, 00095). Front first: preset `claim`, the same 8 frames. Front: preset `shell`, 1 frame. 200,000 triangles.

## Result

All three jobs worked. Time on the host: All round 92 s (SHARP on eight frames, the mesh, the fusion; 810,405 Gaussians, 546,230 of them SHARP's), Front first 18 s (nothing sent again, SHARP's splats and the mesh kept from the job before; 795,690 Gaussians), Front 8 s (476,966 Gaussians). The 444 files of the project went up once. The pictures are test 17's, with the same flaws: the far eye broken, pale patches on the back of the helmet, flecks beside the near eye, and a ragged dark fringe at the helmet's edge that is if anything a little stronger than by hand (the host's eight frames are chosen by angle and are not the eight of test 17). Front first is about the same as All round. Front (one frame) is clean from the front and plain from the back, as B1; from the side, beyond the range one frame holds, the ear tuft and cheek streak. So the app makes what the tests made, no better and no worse. SHARP's model is licensed for research use only.

## Pictures

**T19-1_close-up-front.jpg** · The front frame 00004. Columns: the frame, then SHARP alone, the trained splat, test 17 by hand (eight frames, gradient), then the app's host job three times: All round with 8 frames, Front first with 8 frames, Front with 1 frame.

![close-up, front](T19-1_close-up-front.jpg)

**T19-2_tilts-front.jpg** · The same as rows, tilted up and down from the front frame.

![tilts, front](T19-2_tilts-front.jpg)

**T19-3_turns-front.jpg** · The same as rows, turned left and right from the front frame.

![turns, front](T19-3_turns-front.jpg)

**T19-4_close-up-back.jpg** · The back frame 00114. The same columns.

![close-up, back](T19-4_close-up-back.jpg)

**T19-5_tilts-back.jpg** · The same as rows, tilted from the back frame.

![tilts, back](T19-5_tilts-back.jpg)

**T19-6_turns-back.jpg** · The same as rows, turned from the back frame.

![turns, back](T19-6_turns-back.jpg)

**T19-7_close-up-side.jpg** · The side frame 00059, which none of the three used. The same columns.

![close-up, side](T19-7_close-up-side.jpg)

**T19-8_turns-side.jpg** · The same as rows, turned from the side frame.

![turns, side](T19-8_turns-side.jpg)

**T19-9_screenshot-the-panel.jpg** · A screenshot of the Export panel with Detail from SHARP set to All round. Not a result: the page with a stand-in host.

![screenshot, the panel](T19-9_screenshot-the-panel.jpg)

**T19-10_screenshot-advanced.jpg** · A screenshot of the panel's Advanced settings in their four groups. Not a result.

![screenshot, advanced](T19-10_screenshot-advanced.jpg)
