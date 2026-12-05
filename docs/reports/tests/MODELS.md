# Models

The model files of the tests, gathered and named in one folder of the bucket:
`hf://buckets/kkshi91/gausify-orbit-runs/models/` (1.9 GB, too large for the
repository; a copy of this list is `README.md` there). The letter is the kind,
the number the order to look at them in, `T..` the test that made the file.
Splats are `.ply` (3D Gaussian Splatting); the mesh is `.ply`, `.obj` and `.glb`.

Everything with SHARP in it (B, C, E, F) is for research use only: SHARP's licence.

## Which one

| For | File | Why |
| --- | --- | --- |
| Showing the piece from its front | **B1** | One SHARP frame on the 360° splat. The sharpest face, no joins, holds to about 40° either way; the back is the plain 360° splat. The cleanest result so far. |
| Walking all round it | **C1** | Eight SHARP frames, gradient, front-facing only. SHARP's detail all round the head. Two known flaws: pale patches on the back of the helmet, and the far eye. |
| Nothing wrong anywhere | **A1** | The 360° splat alone: softer, and no flaw of the fusion. |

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
| C1 | `C_eight-sharp-frames/C1_BEST-ALL-ROUND_gradient_front-facing-0.7_T17.ply` | 131 MB | **Best all round.** Preset `gradient`. |
| C2 | `C_eight-sharp-frames/C2_claim-in-turn_front-facing-0.7_T17.ply` | 127 MB | Preset `claim`. Close to C1. |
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
| F1 | `run19/host-all-round-8.ply` | 123 MB | All round, 8 frames (preset `gradient`). As C1. |
| F2 | `run19/host-front-first-8.ply` | 121 MB | Front first, 8 frames (preset `claim`). As C2. |
| F3 | `run19/host-front-1.ply` | 72 MB | Front, 1 frame (preset `shell`). As B1. |

Every other file of a test stays where the test put it, `run<number>/` in the
same bucket.
