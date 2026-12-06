# Models

The model files of the tests, gathered and named in one folder of the bucket:
`hf://buckets/kkshi91/gausify-orbit-runs/models/` (1.9 GB, too large for the
repository; a copy of this list is `README.md` there). The letter is the kind,
the number the order to look at them in, `T..` the test that made the file.
Splats are `.ply` (3D Gaussian Splatting); the mesh is `.ply`, `.obj` and `.glb`.

Everything with SHARP in it (B, C, E, F, G, H) is for research use only: SHARP's licence.

## Which one

| For | File | Why |
| --- | --- | --- |
| Showing the piece from its front | **B1** | One SHARP frame on the 360° splat. The sharpest face, no joins, holds to about 40° either way; the back is the plain 360° splat. The cleanest result so far. |
| Walking all round it | **C1** | Eight SHARP frames, gradient, front-facing only. SHARP's detail all round the head. Two known flaws: pale patches on the back of the helmet, and the far eye. |
| Walking all round it, the cleanest | **H1** | Eight frames, front-facing 0.9, shine (test 25): the app's All round as it is now. No pale patches, the face clean, and SHARP's detail changes with the view like the splat under it, so the dark band of G1 is nearly gone. SHARP only in a belt at the camera's height; the far eye's highlight is broken. |
| The same with the back of the helmet evened out | **I1** or **I2** | H1 with `--even 36` (test 26): the dark band on the back is gone in tone, turned and tilted it is the most even; close up, pale mottling where SHARP's layer ends. Try both beside H1. |
| The same without shine | **G1** | Eight frames, front-facing 0.9 (test 20). As H1, with a darker band on the back of the helmet. |
| Nothing wrong anywhere | **A1** | The 360° splat alone: softer, and no flaw of the fusion. |
| A subject other than the fox | **J**: its trained splat, or its `shell-one-frame.ply` | On five more subjects (tests 27 to 31) eight frames all round were worse than the trained splat alone. One frame helped where the trained splat was soft and the subject has fine texture (the grey dragon, the blue character), and not where it was sharp already (the brown dragon, the fish character) or the subject is smooth (the green creature). |

## A · The 360° splat alone (no SHARP)

| | File | Size | |
| --- | --- | --- | --- |
| A1 | `A_360-splat/A1_360-splat_trained-from-whole-video_T07.ply` | 52 MB | Trained from the whole video, 342,407 Gaussians. The base of every fusion. |
| A2 | `A_360-splat/A2_360-splat_three-times-the-gaussians_T06.ply` | 128 MB | The same video with three times the Gaussians. |

## B · One SHARP frame on the 360° splat

| | File | Size | |
| --- | --- | --- | --- |
| B1 | `B_one-sharp-frame/B1_BEST-FACE_one-frame_shell-0.4pct_T11.ply` | 72 MB | **Best face.** The front frame, shell 0.4%. Preset `shell`. |
| B2 | `B_one-sharp-frame/B2_one-frame_shell-1pct_T11.ply` | 73 MB | Shell 1%. |
| B3 | `B_one-sharp-frame/B3_one-frame_cleaned-no-shell_T08.ply` | 68 MB | Cleaned, no shell: before the shell. |
| B4 | `B_one-sharp-frame/B4_one-frame_no-clean-up_T07.ply` | 82 MB | The first fusion, no clean-up: smears when turned. For comparison. |

## C · Eight SHARP frames on the 360° splat

| | File | Size | |
| --- | --- | --- | --- |
| C1 | `C_eight-sharp-frames/C1_BEST-ALL-ROUND_gradient_front-facing-0.7_T17.ply` | 131 MB | The best all round until test 20 (see G1). Preset `gradient` with `--facing 0.7`. |
| C2 | `C_eight-sharp-frames/C2_claim-in-turn_front-facing-0.7_T17.ply` | 127 MB | Preset `claim` with `--facing 0.7`. Close to C1. |
| C3 | `C_eight-sharp-frames/C3_gradient_front-facing-0.5_T17.ply` | 154 MB | A looser front-facing rule: a little more SHARP, a few more flecks. |
| C4 | `C_eight-sharp-frames/C4_gradient_T16.ply` | 179 MB | Gradient without the front-facing rule: flecks. |
| C5 | `C_eight-sharp-frames/C5_claim-in-turn-faded_T16.ply` | 195 MB | Claim in turn without the rule: flecks. |
| C6 | `C_eight-sharp-frames/C6_hard-pieces_T14.ply` | 143 MB | Hard pieces: a clean face, flecks at the joins. |
| C7 | `C_eight-sharp-frames/C7_first-try-patchwork_T12.ply` | 166 MB | The first try: a patchwork. For comparison. |

## D · Mesh of the 360° splat

| | File | Size | |
| --- | --- | --- | --- |
| D1 | `D_mesh/D1_mesh_200k-triangles_T13.ply` | 5 MB | 200,000 triangles, a colour a vertex (`host/mesh.py`). |
| D1 | `D_mesh/D1_mesh_200k-triangles_T13.glb` | 5 MB | The same as glTF. As trained, not turned upright. |
| D1 | `D_mesh/D1_mesh_200k-triangles_T12.obj` | 15 MB | The same surface from the test before, as OBJ. |

## E · Diagnostics

| | File | Size | |
| --- | --- | --- | --- |
| E1 | `E_diagnostics/E1_sharp-layer-alone_of-C1_T17.ply` | 91 MB | The SHARP layer of C1 alone, without the 360° splat. |
| E2 | `E_diagnostics/E2_which-frame-colours_of-C1_T17.ply` | 91 MB | The same with one flat colour a frame: which frame gave which part. |
| E3 | `E_diagnostics/E3_raw-sharp_front-frame-00004_T12.ply` | 66 MB | SHARP's raw splat of the front frame. |
| E4 | `E_diagnostics/E4_raw-sharp_back-frame-00114_T12.ply` | 66 MB | SHARP's raw splat of the back frame. |

## F · Made by the app's host job (test 19)

Not copied to `models/`: they are in `run19/` of the same bucket. The same
recipes as B1, C1 and C2, the frames chosen by the host.

| | File | Size | |
| --- | --- | --- | --- |
| F1 | `run19/host-all-round-8.ply` | 123 MB | All round, 8 frames (preset `gradient` as it was, front-facing 0.7). As C1. |
| F2 | `run19/host-front-first-8.ply` | 121 MB | Front first, 8 frames (preset `claim` as it was, 0.7). As C2. |
| F3 | `run19/host-front-1.ply` | 72 MB | Front, 1 frame (preset `shell`). As B1. |

## G · The sixteen-frame test (test 20)

In `run20/` of the same bucket, not copied to `models/`.

| | File | Size | |
| --- | --- | --- | --- |
| G1 | `run20/8-frames-facing-0.9.ply` | 81 MB | 8 frames, gradient, front-facing 0.9: preset `gradient` as it is now. **No pale patches**; a darker band on the helmet. |
| G2 | `run20/16-frames-facing-0.9.ply` | 107 MB | 16 frames, 0.9. As G1 on the helmet; both eyes' highlights break. |
| G3 | `run20/16-frames-facing-0.9-front-first.ply` | 107 MB | The same as `claim`. As G2. |
| G4 | `run20/16-frames-facing-0.7.ply` | 205 MB | 16 frames, 0.7: more flecks than eight. For comparison. |
| G5 | `run20/16-frames-facing-0.9-which-frame.ply` | 61 MB | The SHARP layer of G2 alone, one flat colour a frame. |

## H · Shine (test 25)

In `run25/` of the same bucket, not copied to `models/`.

| | File | Size | |
| --- | --- | --- | --- |
| H1 | `run25/shine-facing-0.9.ply` | 80 MB | 8 frames, gradient, front-facing 0.9, shine: preset `gradient` as it is now. **The best all round.** |
| H2 | `run25/shine-facing-0.7.ply` | 122 MB | The same at 0.7: SHARP on twice the surface, no dark mottling, pale scuffs on the helmet and flecks beside the eye. |
| H3 | `run25/shine-facing-0.5.ply` | 143 MB | At 0.5: more of both. For comparison. |
| H4 | `run25/shine-facing-0.7-which-frame.ply` | 79 MB | The SHARP layer of H2 alone, one flat colour a frame. |

## I · Even (test 26)

In `run26/` of the same bucket, not copied to `models/`.

| | File | Size | |
| --- | --- | --- | --- |
| I1 | `run26/even-36.ply` | 80 MB | H1's settings with `--even 36`: the tone matched to the trained splat from 36 cameras round. The dark band's tone and edge gone; pale mottling where SHARP thins out. |
| I2 | `run26/even-36-wide.ply` | 80 MB | The same, measured over twice the width (`--even-width 0.02`): a little smoother. |
| I3 | `run26/even-36-fine.ply` | 80 MB | Over half the width (0.005). For comparison. |
| I4 | `run26/even-36-no-shine.ply` | 80 MB | Without shine: a little worse. For comparison. |
| I5 | `run26/even-36-facing-0.7.ply` | 122 MB | At front-facing 0.7: SHARP on twice the surface, the pale scuffs stay. |
| I6 | `run26/which-frame.ply` | 34 MB | The SHARP layer of I1 alone, one flat colour a frame. |

## J · Other subjects (tests 27 to 31)

One folder a subject in the same bucket, not copied to `models/`. Each holds
the same files: `train/splat_15000.ply` (the trained splat alone),
`shell-one-frame.ply` (preset `shell`, the front frame), `shine.ply` (preset
`gradient`, eight frames), `shine-even.ply` (the same with `--even 36`),
`which-frame.ply` (the SHARP layer of `shine.ply`, one flat colour a frame),
`mesh.ply`, `pred/` (SHARP's own splats of the eight frames), `sparse/0` (the
cameras) and `sheets-*/` (the pictures).

| | Folder | Subject | The one to look at |
| --- | --- | --- | --- |
| J1 | `run28-brown/` | Brown dragon bust (test 28) | `train/splat_15000.ply`: the trained splat is the cleanest. |
| J2 | `run27-grey/` | Grey dragon head (test 27) | `shell-one-frame.ply` (69 MB): the fur and the eyes are back on the face; the trained splat (47 MB) is soft. |
| J3 | `run29-blue/` | Blue character, whole figure (test 29) | `shell-one-frame.ply` (71 MB): cloth, skin and face sharper from the front; the trained splat is 48 MB. |
| J4 | `run30-fish/` | Fish character, whole figure (test 30) | `train/splat_15000.ply` (51 MB): already sharp; one frame smears 20° round. |
| J5 | `run31-green/` | Green creature, whole figure (test 31) | `train/splat_15000.ply`: the cleanest; a smooth figure gives SHARP little to add. Also here: `shine-around.ply` (40 MB), the first run of `--around`: four times the coverage, as ragged speckle. |

## K · Keep the winner (test 32)

In the two subjects' folders of the same bucket. `--winner 36` takes away
nearly all of SHARP, so these are the trained splat again, give or take a few
hundred Gaussians: kept for the record.

| | File | Size | |
| --- | --- | --- | --- |
| K1 | `run27-grey/shine-winner.ply` | 43 MB | Grey dragon, eight frames with shine, then keep the winner: 358 of SHARP's 146,778 Gaussians stay. |
| K2 | `run27-grey/one-frame-winner.ply` | 43 MB | Grey dragon, one frame, then keep the winner: 238 of 214,796 stay. |
| K3 | `run29-blue/shine-winner.ply` | 48 MB | Blue character, eight frames with shine, then keep the winner: 569 of 56,525 stay. |
| K4 | `run29-blue/one-frame-winner.ply` | 48 MB | Blue character, one frame, then keep the winner: 879 of 203,958 stay. |

## L · SHARP as a start, trained on the video (test 34)

In the grey dragon's folder of the same bucket. Each is a splat trained 4,000
more steps on the video (`host/train_gsplat.py --start`). All look like the
trained splat again: SHARP's detail does not survive the training. Kept for
the record; L1 and L7 have no SHARP in them.

| | File | Size | |
| --- | --- | --- | --- |
| L1 | `run27-grey/trained-longer.ply` | 56 MB | The control: the trained splat alone, 4,000 more steps (24.78 dB, fine contrast 0.78). |
| L2 | `run27-grey/shell-one-frame-trained-on.ply` | 61 MB | One SHARP frame laid on, then trained: 24.63 dB, 0.77 (laid on: 21.52 dB, 0.86). |
| L3 | `run27-grey/shine-trained-on.ply` | 58 MB | Eight SHARP frames laid on, then trained: 24.65 dB, 0.77 (laid on: 22.14 dB, 0.80). |
| L4 | `run27-grey/shine-trained-on-fast.ply` | 57 MB | As L3 with the positions at the full rate: 24.68 dB, 0.77. |
| L5 | `run27-grey/shell-one-frame-plain.ply` | 61 MB | As L2 in the gentle training (no noise, no relocation, no regularisers): 24.41 dB, 0.78. |
| L6 | `run27-grey/shine-plain.ply` | 56 MB | As L3 in the gentle training: 24.54 dB, 0.78. |
| L7 | `run27-grey/trained-longer-plain.ply` | 44 MB | The control in the gentle training: 24.90 dB, 0.78. |

## M · Trained on sharpened and on upscaled frames (test 35)

In the grey dragon's folder of the same bucket. Each is a training from
scratch, 15,000 steps, on the same frames made differently; no SHARP in any
of them. Scored against the video's own frames at their own size (PSNR,
fine contrast). M2 is the one to look at: the same splat as M1 with firmer
edges. The upscaled ones are M1 again at more than twice the size.

| | File | Size | |
| --- | --- | --- | --- |
| M1 | `run27-grey/control.ply` | 49 MB | The control: the frames as they are (25.15 dB, 0.789). |
| M2 | `run27-grey/sharpen.ply` | 49 MB | Frames sharpened first (unsharp mask, one pixel, 100%): 25.12 dB, 0.829. |
| M3 | `run27-grey/more-gaussians.ply` | 114 MB | Frames as they are, room for three times the Gaussians: 24.99 dB, 0.794. |
| M4 | `run27-grey/lanczos2.ply` | 113 MB | Frames at twice the size by plain resampling: 25.05 dB, 0.793. |
| M5 | `run27-grey/esrgan2.ply` | 111 MB | Frames at twice the size by Real-ESRGAN: 25.00 dB, 0.786. |
| M6 | `run27-grey/esrgan2-then-sharpen.ply` | 115 MB | Real-ESRGAN, then sharpened: 24.92 dB, 0.845. |

## N · Meshes of the grey dragon, and SHARP wrapped on them (test 36)

In the grey dragon's folder of the same bucket. `mesh36d/` has the meshes
(`.ply` with colours per vertex, and `.obj`); N2 is what the host's mesh
job now makes. The splats are SHARP wrapped on one mesh or the other:
alike for one frame, more SHARP and no better for eight.

| | File | Size | |
| --- | --- | --- | --- |
| N1 | `run27-grey/mesh36d/the-first-version.ply` | 5 MB | The mesh as it was: every view's points as they are. Roughness 17.8°, 9% of it outside the splat's outline. |
| N2 | `run27-grey/mesh36d/calm-2.ply` | 5 MB | The mesh as it is now: views fused in a grid, the depth of what is shown, calm 2. Roughness 9.2°, 1.2 thousandths behind the splat. |
| N3 | `run27-grey/mesh36d/fused.ply`, `calm-1.5.ply`, `calm-3.ply` | 5 MB each | Not calmed (15.8°), calm 1.5 (10.0°), calm 3 (8.0°). |
| N4 | `run27-grey/shell-wrap-first.ply` | 69 MB | One SHARP frame as a shell on N1 (the same as B/J's one-frame fusions). |
| N5 | `run27-grey/shell-wrap-calm2.ply` | 69 MB | The same on N2: the same numbers, the far eye a little cleaner from 40°. |
| N6 | `run27-grey/shine-wrap-first.ply` | 65 MB | Eight frames with shine on N1: 146,809 of SHARP's Gaussians. |
| N7 | `run27-grey/shine-wrap-new.ply` | 72 MB | The same on N2: 214,782 of SHARP's Gaussians, a little farther from the video, more ragged bits on the ears. |

`run21/` (the cross-fade and the full middle) and `run23/` (the second tone
match, four widths) hold the cures that did not work; `run23/pred/` has
SHARP's own splats of the eight frames. `run24/`'s fused files are broken (a
bug, fixed): not to be used.

Every other file of a test stays where the test put it, `run<number>/` in the
same bucket.

## O · Trained on frames sharpened by 50 to 200% (test 37)

Trainings from scratch as in M, the frames sharpened by the trainer itself
(`--sharpen`, what the app's **Sharpen the frames** sends). The numbers are
PSNR and fine contrast against the video's own frames, not sharpened. The
grey dragon's control is M1.

| | File | Size | |
| --- | --- | --- | --- |
| O1 | `run27-grey/sharpen-50.ply` | 49 MB | Light, 50%: 25.03 dB, 0.813. |
| O2 | `run27-grey/sharpen-100.ply` | 50 MB | Normal, 100%: 25.11 dB, 0.841. |
| O3 | `run27-grey/sharpen-150.ply` | 50 MB | Strong, 150%: 25.02 dB, 0.871; thin streaks from above the orbit. |
| O4 | `run27-grey/sharpen-200.ply` | 50 MB | 200%, not offered in the app: 24.96 dB, 0.903; more streaks. |
| O5 | `run30-fish/control.ply` | 55 MB | The fish character, frames as they are: 27.35 dB, 0.780. |
| O6 | `run30-fish/sharpen-100.ply` | 56 MB | The fish character, Normal, 100%: 27.07 dB, 0.939. |

## P · The presets' trainings (test 39)

Trainings from scratch as in O, the frames sharpened by 100%, each with what
one of the app's quality presets sets. PSNR and fine contrast against the
video's own frames, and the minutes of training on an L40S. The fish
character's AI turnaround is O6, its training without sharpening O5.

| | File | Size | |
| --- | --- | --- | --- |
| P1 | `run30-fish/quick.ply` | 34 MB | Quick look (5,000 steps at 1280 px, colours of degree 1): 26.02 dB, 0.908, 0.9 min. |
| P2 | `run30-fish/fast.ply` | 56 MB | Fast (7,000 steps): 26.67 dB, 0.896, 1.7 min. |
| P3 | `run30-fish/lean.ply` | 29 MB | Light (200,000 Gaussians at most): 26.93 dB, 0.897, 3.0 min. |
| P4 | `run30-fish/long.ply` | 57 MB | Maximum (30,000 steps): 27.15 dB, 0.967, 8.5 min. |
| P5 | `run29-blue/sharpen-100.ply` | 53 MB | The blue character, AI turnaround (15,000 steps): 27.46 dB, 0.946, 4.7 min. |
| P6 | `run29-blue/quick.ply` | 34 MB | The blue character, Quick look: 26.25 dB, 0.959, 0.9 min. |
| P7 | `run29-blue/fast.ply` | 55 MB | The blue character, Fast: 27.36 dB, 0.894, 2.1 min. |

## Q · Splats pressed flat, and the meshes made from them (test 38)

The grey dragon's trained splat after 3,000 more steps with its Gaussians
pressed flat along the surface, and meshes of it. The flat splats are for
making a mesh, not for looking at: a little farther from the video than the
trained one (24.95 dB, fine contrast 0.767). Roughness is the mean angle
between neighbouring triangles; covered is how much of the splat's outline
the mesh fills.

| | File | Size | |
| --- | --- | --- | --- |
| Q1 | `run27-grey/flat-normals.ply` | 38 MB | Pressed flat and turned to the surface (`--flatten 100 --normal-weight 0.05`): 24.57 dB, 0.774. What the host's mesh job now makes first, and throws away. |
| Q2 | `run27-grey/flat.ply` | 44 MB | Pressed flat only (`--flatten 100`): 25.11 dB, 0.791. Its mesh is hardly smoother than the trained splat's (9.0°). |
| Q3 | `run27-grey/flat-normals-moving.ply` | 37 MB | As Q1 with the Gaussians' places moving at the training's full rate (`--lr-mean 1.6e-4`): 24.19 dB, 0.759. Its mesh is no better than Q1's. |
| Q4 | `run27-grey/mesh38c/flat-with-normals-carve-0.15.ply` | 5 MB | **The mesh as the host makes it now**: Q1, a place cut away when 15% of the cameras see backdrop there. Roughness 5.6°, covered 0.958. Also as `.obj` beside it. |
| Q5 | `run27-grey/mesh38c/trained-splat.ply` | 5 MB | The mesh as it was (N2 again): 9.2°, covered 0.874. Also as `.obj` beside it. |
| Q6 | `run27-grey/mesh38c/flat-with-normals.ply`, `flat-with-normals-carve-0.05.ply`, `flat-with-normals-carve-0.4.ply`, `flat-with-normals-carving-off.ply`, `trained-splat-carving-off.ply` | 5 MB each | The carving by 3 cameras (6.9°, 0.898), by 11 (6.3°, 0.924), by 88 (5.3°, 0.956), off (5.3°, 0.955), and off on the trained splat (8.6°, 0.930). |
| Q7 | `run27-grey/mesh38c/host/mesh.ply` | 5 MB | The host's own mesh job end to end, pressing flat first, in 120 seconds; made while the carving was still by 3 cameras. Also as `.obj` beside it. |
| Q8 | `run27-grey/mesh38/`, `run27-grey/mesh38b/` | 5 MB each | What did not matter: a grid of 480 cells, a rim of 1 pixel, Poisson's depth 10, 256 depth planes, the mean depth, calm 3, 40 rounds of smoothing, and only the refined cameras. |

## R · SHARP wrapped on the new mesh (test 40)

The grey dragon again: SHARP on the trained splat, wrapped onto the first
mesh (what the presets use) or onto the new one (the splat pressed flat,
carved by 15% of the cameras; Q4's kind). SHARP: research use only. Error
against the video and fine contrast where SHARP shows, at SHARP's own
frames.

| | File | Size | |
| --- | --- | --- | --- |
| R1 | `run27-grey/shell-on-first-mesh.ply` | 69 MB | One frame as a shell on the first mesh: 0.0136, 0.84 (N4 again). |
| R2 | `run27-grey/shell-on-new-mesh.ply` | 71 MB | The same on the new mesh: 0.0128, 0.80. Alike to look at. |
| R3 | `run27-grey/shine-on-first-mesh.ply` | 65 MB | Eight frames with shine on the first mesh: 0.0446, 0.96 (N6 again). |
| R4 | `run27-grey/shine-on-new-mesh.ply` | 68 MB | The same on the new mesh: 0.0464, 0.92. No better. |

## S · The new mesh on the other subjects (test 41)

Each subject's trained splat pressed flat (`flat-normals.ply`, as Q1), and
its mesh as the host made it before test 38 and as it makes it now.
Roughness, and how much of the splat's outline the mesh fills.

| | File | Size | |
| --- | --- | --- | --- |
| S1 | `run30-fish/mesh41/now.ply` | 5 MB | The fish character: 5.1°, 0.980. `before.ply`: 9.2°, 0.927. Also as `.obj` beside it. |
| S2 | `run29-blue/mesh41/now.ply` | 5 MB | The blue character: 4.8°, 0.984. `before.ply`: 9.1°, 0.932. Also as `.obj` beside it. |
| S3 | `run31-green/mesh41/now.ply` | 5 MB | The green creature: 5.7°, 0.951. `before.ply`: 10.6°, 0.356, a lump of its middle. Also as `.obj` beside it. |
| S4 | `run28-brown/mesh41/now.ply` | 5 MB | The brown dragon: 4.4°, 0.977. `before.ply`: 8.3°, 0.956. Also as `.obj` beside it. |
| S5 | `run30-fish/flat-normals.ply`, `run29-blue/flat-normals.ply`, `run31-green/flat-normals.ply`, `run28-brown/flat-normals.ply` | 34 to 45 MB | The splats pressed flat, for the meshes only. |

## T · Finer settings of the mesh (test 42)

The grey dragon's pressed-flat splat (Q1) meshed eight ways, in
`run27-grey/mesh42/`.

| | File | Size | |
| --- | --- | --- | --- |
| T1 | `run27-grey/mesh42/now.ply` | 5 MB | Smooth, the default (calm 2): 5.6°. Also as `.obj` beside it. |
| T2 | `run27-grey/mesh42/calm-1.ply` | 5 MB | Detailed (calm 1): 6.5°, crisper frills, neck ribs and eye. Also as `.obj` beside it. |
| T3 | `run27-grey/mesh42/calm-0.ply` | 5 MB | As the splat (calm 0): 8.2°, faceted. Also as `.obj` beside it. |
| T4 | `run27-grey/mesh42/rim-1-calm-1.ply`, `cells-480-calm-1.ply`, `cells-480-calm-1-poisson-10.ply`, `all-four.ply` | 5 MB each | A rim of one pixel (6.9°), a grid of 480 cells (7.0°), with Poisson's depth 10 (7.4°), all of them (8.4°): no finer to look at than T2. |
| T5 | `run27-grey/mesh42/all-four-400k-triangles.ply` | 11 MB | All of them with 400,000 triangles: 6.4°, the same shape. Also as `.obj` beside it. |

## U · Smooth and Detailed on the other subjects (test 43)

Each subject's pressed-flat splat (S5) meshed with calm 2 (`smooth`), calm 1
(`detailed`, the default now) and calm 1 at the app's 50,000 triangles, in
each run's `mesh43/`. Roughness, and how much of the splat's outline the
mesh fills.

| | File | Size | |
| --- | --- | --- | --- |
| U1 | `run30-fish/mesh43/detailed.ply` | 5 MB | The fish character, Detailed: 5.5°, 0.982. `smooth.ply`: 5.1°, 0.980. Also as `.obj` beside it. |
| U2 | `run29-blue/mesh43/detailed.ply` | 5 MB | The blue character, Detailed: 5.6°, 0.985. `smooth.ply`: 4.8°, 0.984. Also as `.obj` beside it. |
| U3 | `run31-green/mesh43/detailed.ply` | 5 MB | The green creature, Detailed: 5.9°, 0.949. `smooth.ply`: 5.6°, 0.950. Also as `.obj` beside it. |
| U4 | `run28-brown/mesh43/detailed.ply` | 5 MB | The brown dragon, Detailed: 4.9°, 0.979. `smooth.ply`: 4.4°, 0.977. Also as `.obj` beside it. |
| U5 | `run30-fish/mesh43/detailed-50k-triangles.ply`, `run29-blue/mesh43/detailed-50k-triangles.ply`, `run31-green/mesh43/detailed-50k-triangles.ply`, `run28-brown/mesh43/detailed-50k-triangles.ply` | 1 MB each | Detailed at 50,000 triangles: the same shape and outline, facets from close. |

## V · Finishes for the views above and below, and frames that give way (tests 44 to 46)

The fish character's and the grey dragon's default splat (sharpened
frames, 15,000 steps) after 3,000 more steps one way or another, and the
grey dragon trained with a small warp for each frame. Held-out PSNR at the
orbit's height, and the opacity outside the mesh's outline from 60° above.

| | File | Size | |
| --- | --- | --- | --- |
| V1 | `run30-fish/limit-finish.ply` | 54 MB | The fish, the mesh as a limit from above and below: 26.95 dB (27.05 before), stray 1.0% (1.9%). |
| V2 | `run30-fish/hull-finish.ply` | 53 MB | The fish, held to the mesh: 26.60 dB, stray 0.15%. |
| V3 | `run30-fish/flat-finish.ply` | 51 MB | The fish, pressed flat: 26.91 dB, stray 0.9%. |
| V4 | `run27-grey/limit-finish.ply` | 46 MB | The grey dragon, the mesh as a limit: 24.34 dB (25.09 before), stray 3.5% (14.1%). |
| V5 | `run27-grey/hull-finish.ply` | 44 MB | The grey dragon, held to the mesh: 23.07 dB, stray 0.3%. |
| V6 | `run27-grey/flat-finish.ply` | 42 MB | The grey dragon, pressed flat: stray 9.6%. |
| V7 | `run27-grey/steps-7000-warp-8.ply` | 51 MB | The grey dragon, 7,000 steps, each frame with a warp of 8×8 points: 23.72 dB, fine contrast 0.828 (without: 24.54 dB, 0.811). No better to look at. |
| V8 | `run29-blue/plain-finish.ply` | 50 MB | The blue character, 3,000 steps on with nothing new: 27.46 dB (27.44 before), fine contrast 0.984 (0.946). Test 47. |
| V9 | `run29-blue/limit-finish.ply` | 49 MB | The blue character, the mesh as a limit at 1.5%: 27.72 dB, stray from 60° above 0.9% (1.7%). |
| V10 | `run28-brown/plain-finish.ply` | 48 MB | The brown dragon (first training, frames not sharpened), nothing new: 29.08 dB (28.74), fine contrast 0.758 (0.726). |
| V11 | `run31-green/plain-finish.ply` | 38 MB | The green creature (first training), nothing new: 24.07 dB (23.78), fine contrast 0.799 (0.756). |
| V12 | `run27-grey/limit-03-finish.ply` | 47 MB | The grey dragon, the mesh as a limit at 3%: 24.79 dB (25.09), stray 8.3% (14.1%). |
