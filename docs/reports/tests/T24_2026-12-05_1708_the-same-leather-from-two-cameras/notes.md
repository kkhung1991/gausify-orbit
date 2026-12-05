# T24 · the same leather from two cameras

- **When:** 2026-12-05 17:08 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `1b98eb2`
- **Cost:** about $0.19
- **Verdict:** the cause measured; this run's fused files are broken (a bug of mine)
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run24/ (the fused files there are broken: not to be used)`

## Tested

Test 23's pictures said a piece of SHARP is right near its own camera and dark from 30° round. Measured here on the video itself, before any cure (`docs/reports/figures/view_light.py`): the points of the subject that one frame looks at from the front, inside a box on the helmet, are found again in a second frame through the trained splat's depth, and their brightness is read in both frames, in the trained splat from both cameras, and in test 21's fused splats. Seven pairs of frames, six on the helmet and one on the face. Then the cure, `--shine`, at front-facing 0.9, 0.7 and 0.5.

## Settings

`view_light.py <trained> --data … --images … --pairs 00095:00119,00095:00114,00119:00095,00119:00137,00070:00086,00137:00119,00004:00041 --box 0.38,0.34,0.62,0.56 --facing 0.9`, with test 21's two fused splats beside it.

## Result

**The leather itself is a third brighter from 45° round.** What frame 00095 looks at from the front is 0.260 bright in frame 00095 and 0.351 in frame 00119, 46° round: × 1.35, in the video's own frames. The other pairs on the helmet: × 1.27 (35° round), × 1.36, × 1.38 (31° round) in the direction the camera moves, and × 0.78, × 0.80 the other way. On the face, × 1.16 over 46°. The trained splat follows all of it to within a few percent (× 1.34, 1.25, 1.36, 1.38, 0.80, 0.76, 1.16): its colours change with the view, by its spherical harmonics. Test 21's fused splats don't (× 1.26, 1.19, 1.20, 1.15 where the surface does × 1.35, 1.27, 1.36, 1.38): SHARP's Gaussians have one colour each, their own frame's. So a piece of SHARP shows the leather as its own frame saw it, and beside the trained splat, which brightens as the view turns, it is a dark band; at front-facing 0.7, where pieces are also seen from the other side, the same thing made the pale patches of test 18. That is the cause tests 21, 22 and 23 were looking for. **The fused files of this run are broken, by my mistake**: adding `--shine` I moved the line that writes the Gaussians' sizes out of its loop, and every one of SHARP's Gaussians came out at size one (the pictures could not even be rendered: out of memory). The local tests did not check the sizes of what is written; they do now, and fail on that commit. Fixed in `82ddd5d`; the cure is test 25. `view_light` against gsplat's own spherical harmonics on the GPU: the same to 1.4e-6.
