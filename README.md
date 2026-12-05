<p align="center">
  <img src="assets/icon.png" width="112" alt="Gausify Orbit icon">
</p>

<h1 align="center">Gausify Orbit</h1>

<p align="center">
  Turn <b>orbit videos</b>, including AI-generated ones, into <b>Gaussian Splats</b>.<br>
  Runs 100% locally, in the browser on WebGPU, or trains on your own GPU server.
</p>

<p align="center">
  <a href="https://orbit.gausify.com"><img alt="Live demo" src="https://img.shields.io/badge/demo-orbit.gausify.com-ff9a4d?logo=googlechrome&logoColor=white"></a>
  <a href="https://github.com/obraia/gausify-orbit/actions/workflows/web.yml"><img alt="Web build" src="https://img.shields.io/github/actions/workflow/status/obraia/gausify-orbit/web.yml?branch=main&label=web%20build"></a>
  <a href="docs/web.md"><img alt="WebGPU" src="https://img.shields.io/badge/WebGPU-in%20the%20browser-005A9C?logo=webgpu&logoColor=white"></a>
  <img alt="Languages: English, Português, Español" src="https://img.shields.io/badge/i18n-en%20%7C%20pt--BR%20%7C%20es-8A2BE2">
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-yellow"></a>
</p>

<p align="center">
  <a href="https://orbit.gausify.com"><b>Try it in the browser</b></a> ·
  <a href="#run-it-locally">Run it locally</a> ·
  <a href="docs/web.md">How the web version works</a> ·
  <a href="LICENSE">MIT License</a>
</p>

<p align="center">
  <img src="assets/screenshot.png" width="900" alt="Gausify Orbit after a full run in the browser: the trained splat of a puppy in the 3D view with the camera orbit drawn above it, the SAM 2.1 cutout preview in the sidebar and the four completed stages (frames, cutout, camera poses, splat training) with their metrics">
</p>

---

Drop in a video that circles around a subject (a person, a product, a sculpture,
or a clip from a video model), and Gausify Orbit extracts the sharpest frames,
optionally cuts out the subject, recovers the camera poses, trains a 3D Gaussian
Splat with live previews and exports a compact `.sog`/`.ply` you can share
with a link. It doesn't need CUDA or an install: everything runs in the browser
on WebGPU. If you have a Linux machine with NVIDIA GPUs, training can run there
instead, with native Brush or gsplat, one video per GPU
([Train on a GPU host](#train-on-a-gpu-host)).

```
video ──► Frames ──────────► Masking ──────────► Poses ─────────────► Training ───────► splat.ply / .sog / .glb
          browser decode     (optional)          own SfM: AKAZE,       Brush (WASM)
          + sharpest frame   RMBG-1.4,           circular matching     on WebGPU;
          per window         SAM 2.1,            on the GPU, bundle    live previews
                             chroma key          adjustment
```

## Features

- **Orbit-aware frame selection:** samples N×K candidates across the chosen
  range and keeps the sharpest frame of each window, evenly spread around the
  orbit. Image sequences and folders work too.
- **Subject masking:** RMBG-1.4, SAM 2.1 video tracking with box/point prompts,
  a chroma key with despill for green and blue screens, or a mask video/image
  sequence you attach or generate with a ComfyUI workflow (an LTX 2.5 +
  IC-LoRA Alpha Gen one is in [`assets/workflows/`](assets/workflows/ltx-2.5-alpha-gen.json)). Masked training uses a random
  background, so no ghost silhouettes form around the subject, and edge colours
  are unmixed from the background, so no light fringe forms around hair. The
  optional **Reduce haze** keeps semi-transparent haze off the subject
  when it's seen from new angles.
- **Orbit-aware poses:** an incremental SfM built for orbits (AKAZE features,
  circular matching with long jumps on the GPU, bundle adjustment) that closes
  the orbit, plus inferred poses for frames it can't register. A second
  estimator, **COLMAP**, runs COLMAP's own SIFT and global mapper compiled to
  WebAssembly, with exact SIFT matching on the GPU
  ([colmap-wasm](https://github.com/obraia/colmap-wasm), on npm): steadier
  on AI-generated orbits, at the cost of more memory.
- **GPU training without CUDA:** [Brush](https://github.com/ArthurBrussee/brush),
  pinned to a fixed commit and patched, compiled to WASM + WebGPU. A live 3D viewer
  ([Spark](https://sparkjs.dev)) reloads snapshots as training goes.
- **Training on a GPU host (optional):** a **Train on** setting sends the
  Training stage to a Linux machine with NVIDIA GPUs: the same Brush, native on
  Vulkan, or [gsplat](https://github.com/nerfstudio-project/gsplat) on CUDA.
  Each job gets a GPU of its own, so two GPUs train two videos at once, and a
  headless batch runs a list of videos with one Chrome per GPU.
- **Optimized export:** PlayCanvas SOG v2 (lossless WebP textures, k-means SH
  palette), decimation that merges similar Gaussians, an opacity floor and
  SH band trimming. Typical output is 5–15× smaller than the raw `.ply`.
- **Mesh export:** a geometric fine-tune of the splat, depth maps fused
  into a sparse TSDF on the GPU, unseen holes closed, simplification and
  feature-preserving smoothing, then a UV atlas and the photos baked into its
  texture: a `.glb` that opens in the 3D view, Blender or three.js.
- **Share by link:** uploads the export to Cloudflare R2 and returns a private,
  expiring `/s/<id>` link with a QR code. It opens in a PlayCanvas viewer with
  touch controls and **VR/AR** (WebXR).
- **Retouch with ComfyUI:** renders the splat along new camera paths,
  restores the clip with a video model in your ComfyUI and fine-tunes the splat
  on the restored frames.
- **Project packages:** save and reopen a whole project as a `.gorbit` file,
  even halfway through a job.
- **UI in English, Portuguese (Brazil) and Spanish.**

## Getting started

Open **[orbit.gausify.com](https://orbit.gausify.com)** in a desktop Chrome or
Edge with WebGPU. The whole pipeline runs in your browser, and videos never
leave your machine. Projects are stored in the browser (OPFS), and the app
works offline after the first visit; Chrome and Edge can also install it as an
app.

### Run it locally

```bash
pnpm install
pnpm web:wasm      # clones Brush at the pinned commit, applies web/brush/*.patch, builds WASM (~5 min)
pnpm web:dev       # http://localhost:1440
```

`web:wasm` needs `rustup` and `wasm-pack`. It installs a side-by-side Rust
1.99 toolchain (Brush's Burn needs ≥ 1.95) without touching `stable`.

See **[docs/web.md](docs/web.md)** for the architecture, what had to be patched
to train in the browser, and benchmarks.

### Train on a GPU host

Training can also run on a Linux machine with NVIDIA GPUs, such as a server
you reach over SSH. On that machine:

```bash
pnpm host:setup    # checks the machine, builds native Brush, creates the gsplat environment, builds the app
pnpm host          # the training host and the app, on http://127.0.0.1:1441
```

On your computer, forward the port (`ssh -L 1441:localhost:1441 user@gpu-host`),
open `http://localhost:1441` and pick **Train on** in the advanced settings.
Frames, cutout and poses still run in your browser; training runs on the host
and its previews and splat come back to the page. On a slow laptop, **Cutout
and poses on the host** moves those two to the host's GPU as well: the
browser then only extracts the frames and uploads them once.

<p align="center">
  <img src="assets/host.png" width="900" alt="Gausify Orbit with training sent to a GPU host: the Train on setting with the host's address and GPU in the sidebar, and the training stage reporting native Brush on the host">
</p>

The setting is part of this repository's app; a deployment built from an
older version doesn't have it. See **[docs/host.md](docs/host.md)** for what
the setup installs and what it leaves to you (the NVIDIA driver and, for
gsplat, the CUDA toolkit), how GPUs are assigned, and headless batches.

## Usage

1. Drop a video into the window, or drop several images or a folder.
2. If the subject "melts" near the end of the orbit, select a stable range
   with **Start here / End here**.
3. Pick a preset and click **Generate splat**.

Each video gets a project folder in the browser's storage. To rerun only
part of the pipeline, for example with new training settings, use **Run from →
Training**, which reuses the existing frames and poses.

```
<video>_splat/
├── project.json     state (frames, metrics, result)
├── dataset/         Brush input: images/ + sparse/0/
├── masks/           subject masks (grayscale, 255 = subject)
├── dataset_alpha/   when masking: RGBA PNGs + images.bin with .png names
├── training/        intermediate snapshots (keeps the latest 2)
├── splat.ply        final result
└── export/          optimized exports (.sog / .ply / .glb)
```

Images dropped instead of a video are taken in natural name order (`frame2`
before `frame10`), which should follow the orbit. They're rotated according to
EXIF, resized to the preset's max side and must all share the same size, because
the SfM and Brush use a single camera.

## Documentation

| Topic | |
|---|---|
| [Pipeline design notes](docs/pipeline.md) | Why each stage works the way it does, masking methods, export format and measurements |
| [Web version](docs/web.md) | Browser architecture, Brush WASM patches, SAM 2.1, in-browser SfM, benchmarks, Cloudflare deployment |
| [Training on a GPU host](docs/host.md) | Native Brush or gsplat on a Linux machine's NVIDIA GPUs, the training host, GPU selection, headless batches |
| [RS2 notes](docs/reports/README.md#rs2) | What came after RS1: cutout, poses and a mesh on the host, faster poses, cameras refined in training, and SHARP laid on the trained splat (research) |
| [RS1 report](docs/reports/gausify-orbit-rs1-report.pdf) (PDF) | What the GPU host release adds and how its gsplat trainer measured on a rented GPU, with charts, before/after pictures and the research behind it ([more](docs/reports/README.md)) |
| [Share links](docs/sharing.md) | R2 storage, the WebXR viewer, expiry and limits, self-hosting the Worker |
| [Mesh export](docs/mesh.md) | Splat → GLB: geometric fine-tune, depth fusion, extraction, hole filling, smoothing, UV and texture bake, and why each choice |
| [Retouch with ComfyUI](docs/retouch.md) | Camera paths, reference rendering, ComfyUI integration and fine-tuning |
| [Development](docs/development.md) | Repository layout, benchmark scripts, tests |

## Tests

```bash
pnpm test:web    # pipeline, SfM, export, mesh, retouch, worker, training host
```

## Acknowledgements and third-party licenses

Gausify Orbit builds on great open-source work:
[Brush](https://github.com/ArthurBrussee/brush) (Apache-2.0),
[Spark](https://sparkjs.dev) (MIT),
[PlayCanvas](https://playcanvas.com) and
[splat-transform](https://github.com/playcanvas/splat-transform) (MIT),
[ONNX Runtime](https://onnxruntime.ai) (MIT),
[OpenCV.js](https://opencv.org) (Apache-2.0),
[Mediabunny](https://mediabunny.dev) (MPL-2.0),
[three.js](https://threejs.org) (MIT),
[meshoptimizer](https://github.com/zeux/meshoptimizer) (MIT) and
[xatlas](https://github.com/jpcy/xatlas) (MIT).
The SOG export is a port of the encoder in WebGaussian.

The segmentation models are downloaded on demand and keep their own licenses:

| Model | License |
|---|---|
| [SAM 2.1 tiny](https://github.com/facebookresearch/sam2) | Apache-2.0 |
| [RMBG-1.4](https://huggingface.co/briaai/RMBG-1.4) (BRIA AI) | **Non-commercial** (opt-in) |

RMBG-1.4 is only downloaded when you select it. Check its license before using
it in commercial work.

## License

[MIT](LICENSE) © Bryan Diniz
