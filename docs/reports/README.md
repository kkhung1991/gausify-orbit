# Reports

| | |
|---|---|
| **[Gausify Orbit RS1: training on a GPU host](gausify-orbit-rs1-report.pdf)** (PDF) | What release RS1 adds, how the gsplat trainer was measured on a rented GPU, the results as charts and tables, before/after pictures, what has and has not been run, and next steps. Both research reports and the reference list are in its appendices. |
| **[SHARP on a 360° splat: research notes, RS2](gausify-orbit-rs2-sharp-fusion-research.pdf)** (PDF) | Tests 4 to 17 on putting Apple's one-photo splat on the splat trained from the whole video: which file to use, what works and what doesn't, the presets and settings, the models, and every test with its notes and pictures. Built from [`tests/`](tests/README.md) by `tests/research_pdf.py`. |
| [Faster splats need software, not VRAM](research/faster-gaussian-splat-training-options.md) | Research, 20 November 2026: training accelerators, memory on one and two GPUs, system RAM, trainers faster than gsplat, and 360° alternatives to single-image methods. |
| [Sharper orbit splats need robustness first](research/sharper-gaussian-splats-from-orbits.md) | Research, 4 December 2026: which changes to the trainer are worth building, in what order. Its recommendations are what the second round of GPU measurements tested. |

The measurements themselves are kept up to date in
[docs/host.md](../host.md#measured-on-a-gpu); the PDF is a snapshot of them
at RS1.

## RS2

What release RS2 adds to RS1, each written up in [docs/host.md](../host.md)
with what was measured and what wasn't run:

- **Cutout and poses on the host**
  ([section](../host.md#cutout-and-poses-on-the-host)): the frames go up
  once; RMBG through onnxruntime and COLMAP through pycolmap run on the
  host's GPU.
- **A real video, measured** ([section](../host.md#a-real-video)): a
  220-frame generated orbit on an A10G and an L40S, the poses step brought
  from minutes to seconds, cameras refined in training, and pictures of the
  splat from the frames' own angles and from off the orbit
  (`figures/video_dataset.py`, `host/sharp_fuse.py sheet`).
- **A mesh on the host** ([section](../host.md#a-mesh-on-the-host)):
  `host/mesh.py`, from the Export panel when a training host is set.
- **SHARP on the trained splat**
  ([section](../host.md#sharp-on-the-trained-splat)), research:
  Apple's one-photo splat laid as a thin shell on the 360° splat
  (`host/sharp_fuse.py`, `figures/splat_mesh.py`), and in the app as the
  Export panel's Detail from SHARP when the training host has SHARP
  ([section](../host.md#detail-from-sharp-on-the-host)). SHARP's model is
  licensed for research use only.

Every GPU test with pictures is filed in [`tests/`](tests/README.md): a folder a
test, named by its number, date and time, with notes and stamped pictures.

The model files are listed in [`tests/MODELS.md`](tests/MODELS.md). The RS1
report stays as it was; RS2's PDF is the research notes above.

## The before/after pictures

The GPU runs returned scores, not pictures. The pictures in section 4 of the
PDF were trained on a CPU with the scripts in [`figures/`](figures):

- `cpu_raster.py` is a small 3D Gaussian Splatting rasterizer in plain
  PyTorch that takes gsplat's arguments (projection with the perspective
  Jacobian, depth sorting, front-to-back blending in 16 px tiles, at most 768
  Gaussians per tile). It is slow and meant for thumbnails.
- `figs_run.py` runs `host/train_gsplat.py` with it on a small synthetic
  orbit, with the training cameras damaged or not, and saves the held-out
  views. Its header has the commands.

They show the effect of camera refinement at 320×240; they are not the
measurements.

## Datasets from a video

[`data/`](data) keeps test videos, and `figures/video_dataset.py` turns one
back into a training dataset where it is needed (a rented GPU, say): frames
by number with ffmpeg, the cutout as the app makes it (`host/cutout.py`),
and the cameras the app computed, or none, for a host that estimates them
itself (`host/poses.py`).
