# Training on a GPU host

Gausify Orbit runs in the browser, on the GPU of the machine the browser is
on. A Linux machine with NVIDIA GPUs, including one you only reach over SSH,
can do the training instead, in three ways. **Train on** (advanced settings →
Training) chooses between them:

| Train on | Where training runs | GPU API | The host needs |
|---|---|---|---|
| **This browser (WebGPU)** | Brush as WebAssembly, in the page | WebGPU (Vulkan on Linux) | Chrome on the host, for its GPUs to be the ones used |
| **Host: Brush (Vulkan)** | the same Brush, native, started by the training host | Vulkan | `pnpm host:setup --brush` |
| **Host: gsplat (CUDA)** | [gsplat](https://github.com/nerfstudio-project/gsplat), started by the training host | CUDA | `pnpm host:setup --gsplat` |

With the two host options, frames, cutout and poses still run in the browser
you are using (your laptop is fine); when the Training stage starts, the page
uploads the dataset to the host, shows its progress and previews, and
downloads the splat. Everything after that (export, mesh, retouch, share)
works as usual. **Cutout and poses on the host** moves those two stages to
the host as well, so the browser only extracts the frames
([below](#cutout-and-poses-on-the-host)).

None of them splits one training run across GPUs: an orbit is a small scene,
and one GPU trains it in minutes. Two GPUs train **two videos at once**: the
host gives each job its own GPU. In the app, "Process all" still handles one
video after another, so to keep both GPUs busy open the app in two tabs with
different videos, or use the [headless batch](#without-a-display-one-chrome-per-gpu).

## The training host

`host/server.mjs` is a small HTTP server (Node, no dependencies) that runs on
the machine with the GPUs, takes training jobs from the page and gives each
one a GPU.

```bash
pnpm host:setup --check     # what the machine has and what is missing
pnpm host:setup             # builds native Brush, the gsplat environment and the app; tests the trainers
pnpm host                   # the host and the app, on http://127.0.0.1:1441
```

`host/setup.sh` sets up what lives in this folder and tells you about the
rest:

| | Set up by `pnpm host:setup` | You install (it prints the command) |
|---|---|---|
| Both | the app's packages (`pnpm install`) | NVIDIA driver, Node 22.18+, pnpm, a C/C++ compiler |
| Native Brush | `host/bin/brush`, built from the pinned commit and patches (~15 min, once) | Rust (rustup) |
| gsplat | `host/.venv` with a PyTorch build matching the machine's CUDA toolkit, gsplat and its CUDA code compiled | Python 3 with venv, **the CUDA toolkit (`nvcc`)** |
| Cutout and poses on the host | `onnxruntime-gpu` (below 1.27: later ones are built for CUDA 13) and `pycolmap-cuda12` in the same `host/.venv` (skipped with a note when they don't install) | `libsm6 libice6 libx11-6 libxext6`, which COLMAP's package loads |
| The app | `dist-web`, the page with the **Train on** setting (Brush as WebAssembly, ~25 min, once; fetches `wasm-pack` with cargo) | Rust (rustup) |
| Headless Chrome per GPU | | Chrome, `mesa-vulkan-drivers`, `vulkan-tools` |

The driver is not enough for gsplat: it compiles its CUDA kernels on the
machine the first time it runs, which takes the CUDA toolkit. Native Brush
needs no CUDA at all, only the driver's Vulkan. `--apt` lets the script run
`sudo apt-get install` for the missing system packages (never the driver);
`--brush`, `--gsplat` and `--app` set up one part only. At the end it renders a
test image with gsplat on the GPU and prints what `node host/server.mjs
--check` sees. "Ready" means gsplat rendered on the GPU and the Brush binary
is built; Brush itself first touches the GPU in its first job.

Either trainer is enough; the page says which ones the host has. Native Brush
is built from the same pinned commit and patches as the browser's
(`scripts/build-brush-web.mjs`), so it takes every training option of the
app. `host/brush/*.patch` only goes into the native build: a plain progress
line, because Brush draws its progress bar on a terminal only.

### Reaching it from your computer

The host listens on loopback. From another computer, forward the port:

```bash
ssh -L 1441:localhost:1441 user@gpu-host
```

and open `http://localhost:1441`: once the app is built, the host serves it
on the same port, so the page and the host share an address and **Host
address** can stay at `http://localhost:1441`. The tunnel also keeps the page
a secure context, which WebGPU and the browser's storage require.

The **Train on** setting is part of this repository's app, so use a page
built from it: the one the host serves, `pnpm web:dev`, or your own
deployment. A page served over HTTPS can reach the host too, but only at
`http://localhost` (through the tunnel); browsers block plain HTTP to any
other address from a secure page, and Chrome may ask once for permission to
reach local devices. `--listen 0.0.0.0` exposes the port directly and
requires `--token <secret>`, entered as **Access token**.

### GPUs

GPUs come from `nvidia-smi`. **Host GPU** is *Automatic* (the first free GPU)
or a specific one. Each job has a GPU to itself (`--jobs-per-gpu` changes
that), and a job that finds them all busy waits in a queue, in order.
`--gpus 0,1` restricts the host to some of the machine's GPUs, for instance
to leave one to ComfyUI.

Cancelling or closing the page stops the job and frees its GPU at once. A
lost connection doesn't: the training goes on, the page keeps asking for it
and says so in the log, and when the connection is back within 10 minutes
the run carries on where the host has got to. After that the host stops the
job, since nobody is following it (`--abandon-after <seconds>` changes how
long; the page follows what the host says). The page has to stay open
meanwhile: the job belongs to it, and a reloaded page starts a new one.

Each trainer is confined to its GPU its own way, since two identical cards
only differ by address:

| Trainer | Pinned with |
|---|---|
| gsplat | `CUDA_VISIBLE_DEVICES=<GPU UUID>` |
| Native Brush | `CUBECL_WGPU_DEFAULT_DEVICE=DiscreteGpu(n)`, the n-th discrete GPU Vulkan lists (PCI order on NVIDIA, like `nvidia-smi`) |
| Chrome (`--gpu`, below) | Mesa's device-select layer: `DRI_PRIME=pci-0000_01_00_0` with `MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1`, from `mesa-vulkan-drivers` |

`CUDA_VISIBLE_DEVICES` has no effect on Vulkan, which is why Chrome and Brush
need the other two. `node host/server.mjs --check` verifies the Chrome one
with `vulkaninfo`: under each GPU's environment, Vulkan's first device must
be that GPU. To see which GPU a job landed on, watch `nvidia-smi` while it
trains.

### Cutout and poses on the host

On a laptop the cutout and the camera poses can take longer than the
training does on the host. With **Cutout and poses on the host** (under
**Train on**, off by default) they run there too:

| Stage | In the browser | On the host |
|---|---|---|
| Frames | here, always | |
| Cutout | RMBG-1.4 in WebGPU or WebAssembly | the same model through onnxruntime (`host/cutout.py`), with the same erosion and edge unmixing |
| Poses | the app's estimators (AKAZE, …) | COLMAP through pycolmap (`host/poses.py`): SIFT on the GPU, the app's own list of image pairs, COLMAP's incremental mapper |
| Pose check | here, always | |
| Training | | as before |

- **The frames go up once.** The host keeps them in a workspace for the
  project; the cutout, the poses and the training are jobs on the same
  files. Before each job the page compares what the host has (name and
  SHA-1) with the project and uploads only what changed, so running a stage
  again, or training again with other settings, uploads next to nothing.
  The masks and the cameras come back and are stored in the project, as if
  they had been made in the browser: the 3D views, the pose check and
  training in the browser work on them unchanged.
- **Each stage is a job** like a training: it takes a GPU, waits in the
  queue when they are busy, survives a lost connection the same way and
  stops when the page cancels or closes.
- **Only the RMBG cutout moves.** With the keyed (colour) cutout or with no
  cutout that stage stays in the browser, and so does everything on a host
  that lacks a package: the host says what it can do, and the setting shows
  what is missing.
- **The cameras are COLMAP's, not the app's.** Different features and a
  different mapper give slightly different cameras; the app's **Flat orbit**
  and **Fill in missing cameras** have no counterpart in COLMAP and are
  ignored (the log says so). Frames COLMAP can't register are left out, as
  with the app's estimators without filling in.
- **A long lens gets a second try.** COLMAP starts from an ordinary lens and
  finds the focal length itself. A turntable filmed or generated from far
  away has next to no perspective, and there that fails: on a smooth grey
  dragon head it placed 3 of 220 images, with a focal length ten times too
  long. When fewer than half of the images are placed, the mapper runs
  again on the same features and matches with the focal length held at
  4 × the picture's longer side, and may start again from another pair of
  images when a model stalls (the start is a matter of luck on such a
  subject: the same matches gave all the images one time and stalled at
  three the next). The largest model is kept, and the log says how many
  times COLMAP started. That placed 220 of 220 (0.999 px, 95 s on an L40S).
  The focal length is then the held one, not a measured one: 11.5° across
  there. `--focal-factor F` on the script holds another.
- The workspace is deleted when the page closes the project's last job or
  the host forgets it (as for an abandoned job); the page then uploads the
  frames again.

Measured on 220 frames of 1592×1300 (the scripts by themselves, in a
container), on two rented machines:

| | A10G, 4 CPU cores | L40S, 8 CPU cores |
|---|---|---|
| Cutout | 80 s with the model's download | 26 s |
| Poses: features, matching (GPU) | 15 s, 131 s | 8 s, 48 s |
| Poses: mapping (CPU), COLMAP's defaults | 1,172 s | 240 s |
| Poses: mapping, the script's settings | | 135 s |
| Cut-out training images from frames and masks | 153 s, one at a time | 28 s, on eight threads |
| Training, 15,000 steps | 831 s | 345 s |

COLMAP's mapper is the wait, and it runs on the CPU: the cores decide, not
the GPU. What was tried on it, on this video:

- **Less bundle adjustment** (the global one when the model has grown by
  half instead of a tenth, two rounds of refinement instead of five, one
  local round instead of two): 240 s to 135 s. The cameras end 0.2° from the
  defaults', where two runs of the defaults end 0.7° apart, and the splat
  trained from them scores the same (27.5 dB). These are the script's
  settings now; `--mapper-opt` sets them back.
- **Bundle adjustment on the GPU** (`--gpu-ba`): 246 s against 240 s.
  pycolmap-cuda12 4.2.1 doesn't do it; off.
- **Fewer features or fewer pairs** (4,096 features, 10 neighbours instead
  of 20): the same mapping time and the same cameras, within 0.2°.
- **The global mapper** (`--mapper global`): half the mapping time and wrong
  cameras, 5.7° on average and up to 72° from the incremental mapper's. Not
  offered in the app.

`node host/server.mjs --check` prints a line for each (`✓ cutout on the
host…`, `✓ poses on the host…`) or what is missing. The cutout model
(RMBG-1.4, 176 MB) is downloaded from Hugging Face at the first cutout, to
`~/.cache/gausify-orbit`. Both scripts also run by themselves:

```bash
host/.venv/bin/python host/cutout.py <images> <masks>
host/.venv/bin/python host/poses.py <dataset> --masks <masks> --window 20
```

### A mesh on the host

The app's mesh export ([docs/mesh.md](mesh.md)) re-fits the splat for
geometry and bakes the photos into a texture, in the browser's WebGPU: ten
to twenty minutes on a laptop. With a training host set, the Export panel's
**Mesh (GLB)** has **Build on the training host** (off by default), which
makes a plainer mesh on the host's GPU instead:

| | In the browser | On the host (`host/mesh.py`) |
|---|---|---|
| Splat | fine-tuned 4,000 steps with flatness and normal losses | fine-tuned 3,000 steps the same way (gsplat: `--flatten 100 --normal-weight 0.05`), when the project's frames are on the host; as trained otherwise |
| Depth | Brush, a quarter of the photo size | gsplat, the photos' size up to 1,600 px: the depth of what each view shows (not the mean of its blend), inside each frame's mask |
| Surface | TSDF fusion, marching cubes, hole filling | the views fused in a grid of 320 cells (a truncated signed distance; what 15% of the cameras see against the backdrop is cut away), calmed, then screened Poisson reconstruction (Open3D), which closes what no frame saw into one solid |
| After | simplification, smoothing, UV atlas | largest piece, Taubin smoothing, simplification |
| Colour | the photos baked into a texture, or per vertex | the splat's own colour, per vertex |
| Time | 10–20 minutes | 2 minutes on an L40S, most of it the fine-tune (18 seconds without it): 220 frames, 250,000 Gaussians, 200,000 triangles |

The page uploads the trained splat, the cameras, the masks and the frames
(what the host already has from the training stays), the host writes `mesh/mesh.ply`
and `mesh/mesh.obj` in the project's files, and the page turns the `.ply`
into the same `.glb` its own export writes: upright, centred, on the floor.
It is plainer than the browser's (fine fur and thin frills come out as
simple shapes) and has no texture: use it for a quick shape, a collision or print proxy, or as
the surface other steps work on ([SHARP on the trained
splat](#sharp-on-the-trained-splat)).

It needs Open3D next to gsplat (`pnpm host:setup` installs it; on Debian
and Ubuntu also `sudo apt install libegl1 libgl1 libgomp1 libusb-1.0-0`), and
`node host/server.mjs --check` prints `✓ mesh on the host…` or what is
missing. By itself:

```bash
# <project files>: sparse/0, splat.ply, optionally images/, masks/ and cameras_refined.json
host/.venv/bin/python host/mesh.py <project files> --triangles 200000 --calm 1 --carve 0.15 --flatten 3000
```

Two things make the surface, and both came out of test 38 (grey dragon
head, 220 frames; roughness is the mean angle between neighbouring
triangles, covered is how much of the splat's outline the mesh fills from
24 cameras, inside how much of the mesh's outline lies in the splat's):

| | Roughness | Covered | Inside |
|---|---|---|---|
| The splat as trained, 3 cameras enough to cut (before) | 9.2° | 0.874 | 0.992 |
| The splat as trained, nothing cut | 8.6° | 0.930 | 0.972 |
| Pressed flat, 3 cameras enough to cut | 6.9° | 0.898 | 0.987 |
| Pressed flat, `--carve 0.05` (11 cameras) | 6.3° | 0.924 | 0.979 |
| **Pressed flat, `--carve 0.15` (33 cameras; the default)** | **5.6°** | **0.958** | 0.967 |
| Pressed flat, nothing cut (`--carve 1`) | 5.3° | 0.955 | 0.967 |

- **`--flatten`**: steps of a fine-tune that presses each Gaussian flat
  along the surface and turns it to face the way the depth says, before
  the depth is rendered (the trainer's `--flatten` and `--normal-weight`,
  no new Gaussians). A splat trained for its pictures is a cloud of blobs,
  and its depth is cobbled at the blobs' size; pressed flat, an eye or a
  snout reads as a shape. It costs the pictures little (the dragon: 24.95
  to 24.57 dB on held-out frames) and that splat is thrown away after the
  mesh: the export's splat is the trained one. It needs the frames in
  `images/` and a GPU; `--flatten 0` skips it.
- **`--carve`**: with masks, a place that this share of the cameras see
  against the backdrop is cut away, whatever the depths say (it takes off
  floaters and fat edges). It was three cameras of 220, and the frames of
  a generated video do not agree with one another to the pixel: a band
  went missing along one side of every view (12% of the outline, frills
  and ear tips with it), and the edges of the masks were etched into the
  surface as ripples. At 15% the frills are back and the ripples gone, for
  2% more of the mesh outside the splat's outline, most of it at one ear
  that the video itself draws differently from different sides.

The same pair of changes on the other four subjects (test 41; before, then
now):

| | Roughness | Covered | Inside |
|---|---|---|---|
| Grey dragon | 9.2° → 5.6° | 0.874 → 0.958 | 0.992 → 0.967 |
| Brown dragon | 8.3° → 4.4° | 0.956 → 0.977 | 0.978 → 0.962 |
| Blue character | 9.1° → 4.8° | 0.932 → 0.984 | 0.987 → 0.968 |
| Fish character | 9.2° → 5.1° | 0.927 → 0.980 | 0.990 → 0.968 |
| Green creature | 10.6° → 5.7° | 0.356 → 0.951 | 0.903 → 0.925 |

The green creature's mesh was a lump of its middle before: the carving by
three cameras had cut it into pieces, and the largest piece is the mesh.

`--calm` is how far the surface is then smoothed, in cells of the grid.
With the splat pressed flat less of it is needed, and the Export panel has
it as **Surface** (test 42, the grey dragon): *Detailed* (1, the default
when the splat was pressed flat: 6.5°, crisper frill edges, neck ribs and
eye), *Smooth* (2: 5.6°; the default when the splat is meshed as it is,
whose blobs want more) and *As the splat* (0: 8.2°, faceted). A finer grid (480 cells), a finer Poisson
(depth 10), a rim of one pixel and twice the triangles add nothing that
can be seen to Detailed, and bring a ripple or two back: the splat's depth
holds no finer shape than that; fur as strands is not in it. On the other four subjects (test 43)
*Detailed* costs half a degree of roughness (4.4° to 5.6° → 4.9° to 5.9°)
and brings back a face, a braid, straps and scales, with the outline as
full as before; so it is the default. The app asks for 50,000 triangles
unless told otherwise, the tests for 200,000: the same shape and outline
at 50,000, with the facets showing from close. What a
splat shows is a surface of blobs, bumpy at the blobs' size from every
camera alike, so averaging the cameras does not take the bumps out; calming
the grid does. On the grey dragon head, before those two (test 36; roughness is the mean
angle between neighbouring triangles, the outline is the share of pixels
on which the mesh and the splat agree from 24 cameras, the last column how
far the mesh lies behind what the splat shows, in thousandths of the
subject's size):

| | Roughness | Outline | Behind the splat |
|---|---|---|---|
| `--method points` (the first version: every camera's points as they are) | 17.8° | 0.881 (and 9% of the mesh outside the splat's outline) | −0.3 |
| `--calm 0` | 15.8° | 0.878 | 0.8 |
| `--calm 2` (the default) | 9.2° | 0.868 | 1.2 |
| `--calm 3` | 8.0° | 0.862 | 1.2 |

Only the cells within four of the surface are calmed, among themselves:
blurred with the free space beyond, which has nothing to match it inside,
the surface moved in by two cells (6 thousandths at `--calm 3`) and thin
parts went. On the splat as trained, fur stays lumpy at any setting: the
splat is. That is what `--flatten` is for.

### Detail from SHARP on the host

Research, and only for research: Apple's
[SHARP](https://github.com/apple/ml-sharp) makes a detailed splat from one
photo, and its model's licence allows research use only. Whatever is
exported with it falls under that licence. It is never installed unless
asked for:

```bash
pnpm host:setup --sharp     # SHARP in host/.sharp (its own Python 3.13 and PyTorch), and its model
```

With that done and a training host set, the Export panel has **Detail from
SHARP** for the splat formats (SOG and PLY):

| Choice | What the host does | In the tests |
|---|---|---|
| **Off** | nothing: the splat as trained | A1 |
| **Front** | SHARP on the one frame named as the front, as a thin shell over the trained splat (preset `shell`) | B1: the sharpest face, no joins, good to about 40° either side |
| **All round** | SHARP on several frames round the subject, which share the surface with soft joins and each give only what they look at from the front (preset `gradient`) | H1 (G1 before test 25, C1 before test 20): detail in a belt round the subject at the cameras' height; an eye two frames share breaks |
| **Front first** | the same frames taking turns: the front one keeps all it holds, each next one what is left (preset `claim`) | G3 (C2 before): close to All round |

Under the choice the panel says **what to expect** of it before it is run:
a score from 1 to 5 for fine detail, coverage, clean edges, turned and
tilted views, tone and shine, and speed, with a ring where the trained
splat by itself stands, and a list of **what can go wrong**. Both follow
the choice, the frames and every advanced setting (`sharpRating` in
`src/lib/sharp.ts`): loosen the front-facing rule and coverage goes up and
clean edges down, turn shine off and the dark band is named. The scores
are a reading of the tests on six subjects, not a measurement of the video
at hand, and the panel says when the exact settings were never run. The
research PDF prints the same table.

**The quality presets** are what the tests settled on, each for one kind
of job, and the card of each says what it is best for and shows three
numbers: **quality** out of 5, **minutes** of training, and quality per
minute (★/min), the speed-to-quality ratio. The numbers are measured, not
estimated (tests 37 and 39, on an L40S, a generated turnaround video of 220
frames; the cutout and the poses come before the training and take the
same for every preset). Quality is 5 × the share of the
frames' fine contrast the splat keeps, less a point for every dB of
likeness (PSNR on frames kept out of the training) behind the best preset
(`presetQuality` in `src/lib/presets.ts`).

| Preset | What it sets | Quality | Minutes | ★/min | Best for |
| --- | --- | --- | --- | --- | --- |
| **AI turnaround** (default) | 15,000 steps, 1920 px, frames sharpened | 4.6 | 4.1 | 1.1 | generated turnaround videos of a character: nearly all of Maximum's quality in half its time |
| Quick look | 5,000 steps at 1280 px, colours of degree 1 | 3.4 | 0.9 | 3.8 | checking in a minute that a video reconstructs |
| Fast | 7,000 steps | 4.0 | 1.7 | 2.4 | trying many videos |
| Light | 15,000 steps, 200,000 Gaussians at most | 4.3 | 3.0 | 1.4 | a headset, a phone or a web page: half the file (29 MB for 56) |
| Maximum | 30,000 steps | 4.8 | 8.5 | 0.6 | a final version: the crispest, the likeness the same |
| Filmed video | the sharpest frame of each stretch, no sharpening | not measured | | | footage from a camera, whose noise sharpening would raise |

What is behind the stars, on the fish character (PSNR, fine contrast):
Quick look 26.02 dB, 0.91; Fast 26.67 dB, 0.90; Light 26.93 dB, 0.90; AI
turnaround 27.07 dB, 0.94; Maximum 27.15 dB, 0.97. The blue character, run
for three of them, agrees: Quick look 26.25 dB, 0.96 in 0.9 minutes; Fast
27.36 dB, 0.89 in 2.1; AI turnaround 27.46 dB, 0.95 in 4.7. A Quick look's
fine contrast is partly the grain of a training that has not settled, which
is why its likeness counts against it. Twice the steps of the default buy
0.08 dB, less than two trainings differ by, and a little more crispness;
frames at twice the size and three times the Gaussians bought nothing
(test 35).

**AI turnaround is the default**: 220 frames spread evenly, poses with a
window of 20, 15,000 steps, spherical harmonics of degree 2, 1920 pixels,
SSIM loss 0.2, and on a gsplat host MCMC, refined cameras and the frames
sharpened by 100% (*Sharpen the frames*: Normal). Choosing a preset sets
those three host options with it, and changing one of them by hand shows
the preset as custom. On a page that a gsplat host serves, the cutout and
the poses run on the host as well. A browser that had chosen a preset of
an older version keeps it under its new name (Tested recipe → AI
turnaround, Preview → Quick look, Quality → Maximum) and takes the
preset's host options once; a sharpening strength chosen by hand stays.
In the browser, with Brush, the same settings train slower and without
the sharpening, and the numbers on the cards are not the browser's.

**Frames** is how many frames SHARP runs on (4 to 16; eight and sixteen were
tested, and sixteen was no better: test 20),
**Front frame** the number of the frame that shows the subject's front,
counted from 1. The host takes that frame first, then each time the frame
whose camera is farthest in angle from all taken so far: the back, the
sides, what lies between. **Advanced** holds the fusion's own settings in
four groups (Surface, Clean-up, Between frames, Lining up), each starting at
its preset's value; they are the flags of [the research
script](#sharp-on-the-trained-splat), which says what each does. One worth knowing:
**Front-facing only** is 0.9 for All round and Front first since test 20.
At 0.7, as before, SHARP covers about twice the surface, with pale scuffs
on shiny parts and flecks beside the eyes; at 0.9 those go, and SHARP is
left in a belt at the cameras' height. And **Shine with the view** (on for
All round and Front first since test 25): SHARP's detail brightens and
darkens with the viewing angle as the trained splat does. Without it a
frame's piece on a shiny part is right from its own camera and a dark
patch from the side.

**Advanced** starts with the set-ups the tests ran as they stand, best
first by the tests' overall score (out of 5; the trained splat by itself
scores 4.1), each with what the tests saw of it and the numbers of those
tests. Four show at first: **Front, one frame** (3.6), **All round, tone
evened** (3.3: eight frames, and SHARP takes the trained splat's tone from
36 cameras round the subject, `--even 36`, which took the dark band off
glossy parts in test 26 and left pale mottling where SHARP thins out),
**All round** (3.1) and **Front first** (2.9). **Show all 14 tested
set-ups** adds the rest, the ones that lost included, so that what did not
work is there to try too: the thinner and thicker shell (3.6 both; one of
three thicknesses, test 9), Front kept further round (3.3), All round with
wider cover (3.1 at front-facing 0.7, 2.9 at 0.5), sixteen frames (2.9),
without shine (2.9), Front with no shell (2.7), and the two first
eight-frame set-ups, without the front-facing rule and with hard pieces
(2.6). One press fills in every setting below it; **Even the tone,
cameras** is among them. The list is `SHARP_SETUPS` in `src/lib/sharp.ts`;
`node docs/reports/tests/ratings.mjs` prints it.

The page uploads the frames, their masks, the cameras and the trained splat
(what the host has from the cutout, the poses and the training stays), and
the host (`host/sharp_fuse.py stage`, a job like the others, on one GPU):

1. has SHARP make its splat of each chosen frame, in SHARP's own Python
   environment, the model loaded once;
2. builds a mesh of the trained splat (200,000 triangles; the first
   version of [the mesh above](#a-mesh-on-the-host), every view's points as
   they are, which the presets were tuned on. `--wrap fused` takes the
   smoother one, `--wrap-calm` sets its calm. Test 36: one frame comes out
   the same on either; eight frames take half as much of SHARP again on the
   smooth one and lie a little farther from the video);
3. [fuses them](#sharp-on-the-trained-splat) and writes `sharp/fused.ply`.

The fused splat comes back and is exported like the trained one (reduced,
pruned, as SOG or PLY), as `splat_sharp-<preset>-<n>f`; **View in 3D** shows
it. SHARP's splats and the mesh stay on the host in `sharp/`, so another
choice on the same splat takes the fusion alone. It needs the subject's
cutout (masks) and camera poses.

On an L40S, on a splat of 342,407 Gaussians with 220 frames of 1,592 × 1,300
(test 19): All round with 8 frames took 92 s on the host, Front first after
it 18 s (the fusion alone), Front with one frame 8 s. The project's files go
up once.

Without the browser, for a project kept in a folder (`images/`, `masks/`,
`sparse/0/` with the cameras the training refined, `splat.ply`):

```bash
# through a running host, with the code the app uses
node host/sharp-client.mjs http://localhost:1441 <project folder> fused.ply --preset gradient --frames 8 --front 5
# or the stage by itself
host/.venv/bin/python host/sharp_fuse.py stage <project folder> --frames 8 --front-frame 00004 --preset gradient
```

### With gsplat

`host/train_gsplat.py` follows gsplat's reference trainer. It takes the app's
steps, SH degree, maximum splats, maximum resolution, SSIM, preview interval
and PSNR evaluation, and trains cutouts over a background colour drawn every
step, like the app's Brush. What it does for the result:

- **Splat growth: MCMC** (the default, chosen under **Train on**). MCMC
  keeps a fixed budget of Gaussians and moves the ones that die to where they
  are needed; here it places them where the render is still wrong, not just
  where Gaussians are already opaque (`--mcmc-parents error`, after
  [Budget-3DGS](https://github.com/BrunooCS/budget-3dgs)). The budget is the
  app's maximum splats, at most 1M, or 400k for cutouts (`--mcmc-cap`), since
  MCMC always fills it; short runs refine more often so that the budget fills
  early. **Classic** is 3DGS's densification (grow by gradient, prune, reset
  opacity), held to the maximum splats.
- **Refine cameras** (a switch under **Train on**, on by default): each
  training camera may move a little while the splat trains, and the finished
  splat is moved back into the frame of the dataset's cameras. Poses that
  are slightly off cost more quality than anything else measured here, and
  this wins nearly all of it back. The refined cameras come back with the
  splat and replace the project's (`dataset/sparse/0/images.bin`; the points
  stay), as after a pose check: the 3D view, retouch, the mesh export and the
  next training run all start from the cameras the splat was fitted to.
  Running the Poses stage again brings back the SfM ones. Frames held out
  for **Measure quality** aren't trained on, so their cameras stay as they
  were.
- **With refined cameras, PSNR is measured from fitted cameras.** The
  training cameras were corrected and the held-out ones never were, so seen
  from the dataset's poses a held-out frame is compared with a render that is
  a little beside it, and the score measures that camera's error instead of
  the splat (it can even fall while the splat gets better, as the splat
  settles on the corrected cameras). So before each measurement every
  held-out camera is fitted to the splat as it is, the splat left alone
  (`--eval-fit-steps 50`, a third of that once a camera has been fitted
  before), which is how `host/bench.py` scores and what papers on pose
  refinement do. The page shows that PSNR; the log also has the one from the
  cameras as given (`held-out views with their cameras as given`).
  `--eval-fit` does the same without refining the training cameras, to tell
  how much of a low score is the held-out cameras' own error.
- **Fine contrast beside PSNR and SSIM.** Every score also has `fine`: the
  render's mean step between neighbouring pixels on the held-out views, the
  frame's own taken as 1. Under 1 is softer than the video; over 1 is more
  fine contrast than the video has, which can only be noise. PSNR rewards a
  soft picture in the right place; this says how soft.
- **Going on from a splat file** (`--start <splat.ply>`, research: test 34).
  The file is a 3DGS `.ply` in the dataset's frame, such as a trained splat
  or one with SHARP laid on. All of its colours train from the first step,
  the positions at a tenth of the usual rate (`--lr-mean` to change it), the
  budget is at least the file's count, and there is a score before the
  first step. `--strategy default --growth-stop-iter 1` with it is a
  training that moves and thins nothing by itself. What it showed: a start
  with SHARP's Gaussians trains back to the trained splat alone, its extra
  detail gone within 500 steps.
- **Sharpen the frames** (under **Train on**: Off, Light, Normal, Strong;
  Normal with every preset but *Filmed video*; `--sharpen 50`, `100`, `150`
  on the trainer, where it is off unless asked for). The training
  frames are sharpened in memory before the first step: an unsharp mask of
  one pixel, by that many percent, a cutout's matte left as it is and its
  edge given no rim. Held-out frames are not sharpened, so the scores stay
  against the video itself. It adds no detail the frames do not have; it
  makes up for some of the softening a splat does, at no cost in time. On
  two generated videos (test 37; PSNR, fine contrast):

  | Frames sharpened by | Grey dragon head | Fish character |
  | --- | --- | --- |
  | off | 25.15 dB, 0.79 | 27.35 dB, 0.78 |
  | 50% (Light) | 25.03 dB, 0.81 | |
  | 100% (Normal) | 25.11 dB, 0.84 | 27.07 dB, 0.94 |
  | 150% (Strong) | 25.02 dB, 0.87 | |
  | 200% (not offered) | 24.96 dB, 0.90 | |

  At the video's own angles no rim or halo shows at any strength. From 15°
  above the orbit, where no frame is, thin streaks around the eye and the
  brow grow with the strength: hardly there at 100%, plain at 150% and 200%.
  Not tested on a filmed video, whose noise sharpening would raise too.
- **Sharpened or upscaled frames** (research: test 35).
  `docs/reports/figures/upscale_frames.py <images> <out> --how sharpen`
  writes the frames again, sharpened (an unsharp mask, one pixel, 100%);
  `lanczos2` and `esrgan2` write them at twice the size (plain resampling;
  Real-ESRGAN x2plus through `spandrel`, with `--weights`); steps join with
  `+`. On the grey dragon head, sharpened frames gave a splat with 0.83 of
  the frames' fine contrast for 0.79, at the same PSNR against the
  unsharpened frames and in the same time. Frames at twice the size, either
  way, and room for three times the Gaussians gave the same splat as the
  frames as they are, for five times the training time. Of these only the
  sharpening went into the trainer and the app (above).
- **Cutouts tie opacity to the matte**: besides training over a background
  colour drawn every step, the rendered opacity is pulled towards the mask
  (`--alpha-weight 0.1`).
- **A normalized frame.** Training happens with the cameras centred and their
  spread scaled to 1, and the splat is written back in the dataset's units.
  gsplat's learning rates, regularizers and near plane assume a scene of
  about that size, and an SfM model can come out at any scale.
- **Transparent Gaussians are left out** of the `.ply` (opacity at or below
  0.005, the ones a strategy treats as dead).
- **Fused SSIM** when the `fused-ssim` package is installed (`pnpm host:setup`
  tries; it is optional), several times faster than SSIM in PyTorch.

#### Measured on a GPU

Both strategies on a rented NVIDIA A10G (24 GB), gsplat 1.5.3: the synthetic
orbit of `scripts/web-bench/synth-orbit.py` (120 frames at 960×720, exact
poses), SH degree 1, 7 views held out and scored by `host/bench.py`. Time is
the whole process; "Gaussians" is what the `.ply` holds.

Full frame, 5,000 steps:

| | Time | Peak VRAM | Gaussians | PSNR | SSIM | LPIPS |
|---|---|---|---|---|---|---|
| Classic | 70 s | 1.1 GB | 75k | 42.03 dB | 0.9847 | 0.0197 |
| MCMC, 100k budget | 75 s | 1.1 GB | 97k | 39.88 dB | 0.9834 | 0.0241 |
| MCMC, 200k | 85 s | 1.1 GB | 188k | 40.97 dB | 0.9848 | 0.0204 |
| MCMC, 400k | 103 s | 1.1 GB | 356k | 41.83 dB | 0.9855 | 0.0185 |
| MCMC, 1M (default) | 154 s | 1.4 GB | 743k | 42.59 dB | 0.9859 | 0.0169 |

Cutout (the `--green` orbit with its masks), 5,000 steps:

| | Time | Peak VRAM | Gaussians | PSNR | SSIM | LPIPS |
|---|---|---|---|---|---|---|
| Classic | 66 s | 0.9 GB | 23k | 39.01 dB | 0.9848 | 0.0254 |
| MCMC, 100k | 81 s | 0.9 GB | 92k | 39.34 dB | 0.9878 | 0.0208 |
| MCMC, 200k | 93 s | 1.0 GB | 163k | 39.87 dB | 0.9887 | 0.0180 |
| MCMC, 400k (default) | 111 s | 1.2 GB | 258k | 40.18 dB | 0.9890 | 0.0165 |
| MCMC, 1M | 152 s | 1.6 GB | 326k | 40.09 dB | 0.9886 | 0.0164 |

Cutout, 15,000 steps: Classic 195 s, 49k, 40.11 dB, LPIPS 0.0194; MCMC with
200k 267 s, 153k, 40.43 dB, LPIPS 0.0172.

A second round measured options that a survey of recent work pointed to
(same card, scenes and steps; the cutout MCMC rows use the 400k budget):

| Clean cutout | Time | Gaussians | PSNR | LPIPS |
|---|---|---|---|---|
| MCMC, as above | 111 s | 258k | 40.18 dB | 0.0165 |
| + opacity tied to the matte | 112 s | 272k | 40.34 dB | 0.0159 |
| + placement by error | 130 s | 292k | 40.32 dB | 0.0160 |
| + both (the default now) | 128 s | 300k | 40.41 dB | 0.0155 |
| Classic + absolute gradients | 66 s | 19k | 39.05 dB | 0.0244 |
| Classic + absolute gradients + revised opacity | 66 s | 19k | 39.05 dB | 0.0247 |

Placement by error on the other tests: full frame at a 400k budget 41.83 →
**42.37 dB** (LPIPS 0.0185 → 0.0176) for 133 s against 103 s; cutout at 200k
39.87 → 39.94 dB. With one continuous tenth of the orbit held out instead of
scattered frames, Classic scored 36.84 dB, MCMC 38.81 dB and MCMC with
placement by error 38.93 dB.

Then the training views were damaged on purpose, the held-out ones left
exact: every training camera turned by a random angle and moved a little,
and every training image's brightness and tint changed by up to 8%. Before
scoring, each held-out camera is fitted to the finished splat and each render
colour-matched to its photo, for every row alike. Cutout, MCMC with the
defaults above, 5,000 steps:

| Training poses | No correction | Refined at 1e-4 | at 3e-4 (the rate used) | at 1e-3 |
|---|---|---|---|---|
| Exact | 40.61 dB | 40.73 dB | 40.68 dB | |
| Off by 0.1° | 36.30 dB, LPIPS 0.046 | 40.04 dB, LPIPS 0.017 | | |
| Off by 0.3° | 28.5 dB* | 39.58 dB, LPIPS 0.019 | **39.66 dB**, LPIPS 0.019 | 39.51 dB |
| Off by 1° | 21.0 dB* | 29.3 dB* | **37.76 dB**, LPIPS 0.028 | 37.87 dB |

\* From the round before, with the earlier defaults and a colour-matching
step that also shifted the black around the subject; those rows read a
little low. Lower rates did worse there too (0.3°: 30.6 dB at 1e-5, 33.4 dB
at 3e-5). Classic on exact poses: 39.47 dB, 39.59 dB refined. Exposure
compensation changed nothing with or without refinement (28.57 against
28.54 dB; 33.44 against 33.41 dB).

Refining has a side effect that those scores hide. Nothing ties the refined
cameras to where they started, so cameras and splat slide, turn and scale
together: seen from the held-out cameras exactly as the dataset has them, the
exact-pose run scored 37.28 dB at 3e-4, against 40.4 dB unrefined. The
trainer undoes that before writing the splat: it fits the similarity that
takes the refined cameras back onto the dataset's and moves the Gaussians by
it. With that step, as posed:

| Training poses | Unrefined | Refined at 3e-4, moved back |
|---|---|---|
| Exact | 40.41 dB | 39.62 dB |
| Off by 0.1° | 35.27 dB | 39.33 dB |
| Off by 0.3° | | 38.54 dB |
| Off by 1° | | 32.92 dB |

So on poses that are exactly right, refining costs 0.8 dB as posed (and
nothing with the cameras fitted: 40.66 against 40.63 dB); at a tenth of a
degree it gains 4 dB. The damaged rows are judged from the exact held-out
cameras, which the dataset's own damaged cameras only match on average, so
part of what they lose is the test's and not the splat's.

The same results as charts, with before/after pictures and the research that
led to them, are in the [RS1 report](reports/gausify-orbit-rs1-report.pdf).

What they say, for this one scene:

- Wrong poses are the big loss, and refining the cameras wins nearly all of
  it back: a tenth of a degree, about what SfM is off by on a clean orbit,
  costs 4 dB uncorrected and 0.6 dB refined; a third of a degree 12 dB and
  1 dB; a full degree 20 dB and 3 dB. On exact poses it costs up to 0.8 dB,
  but no real video has those, so the switch is on by default; turn it off
  for a dataset whose poses are known to be exact.
- Tying opacity to the matte and placing Gaussians by error each add a
  little on the cutout and add up; placement by error gives most on a full
  frame at a small budget, where it brings 400k Gaussians close to what 1M
  scored. Both are the default now.
- Absolute gradients, revised opacity and exposure compensation changed
  nothing measurable here. They stay available as options of
  `train_gsplat.py` (`--absgrad`, `--revised-opacity`, `--exposure-opt`),
  off. Exposure compensation may still matter on real footage: this test
  colour-matches before scoring, and random brightness errors average out.
- On a cutout MCMC is ahead at every budget and stops gaining around 400k:
  with 1M, two thirds of the Gaussians ended transparent. Hence that default.
- On a full frame Classic is the economical one: MCMC needs the whole 1M and
  twice the time to pass it, by half a dB, with ten times the Gaussians.
  Choose Classic there when size and time matter more than the last bit.
- Three times the steps bought 0.5 dB (MCMC) to 1.1 dB (Classic) on the cutout.
- Memory is nowhere near a limit: 1.6 GB at most, on a 24 GB card.

It is a clean synthetic scene at half the resolution of a 1920 px job, its
damage is random where a generated video's is not, and every figure is one
run, so real videos, and generated ones above all, may rank differently: run `host/bench.py` on one of yours. The fused SSIM kernel
first failed to build in that container (pip built it against another
PyTorch); built against the installed one, as the setup script now does, it
took the default cutout run from 129 s to 97 s at the same score (40.41 dB).
The other runs used SSIM in PyTorch. gsplat 1.6 was not measured.

##### A real video

One generated turntable video (`docs/reports/data/2yd1dnx`: 10 s, 1592×1300,
a very long lens, about 5,400 px of focal length) went through the same
trainer on the A10G at full size: 220 frames cut out, MCMC, cameras refined,
15,000 steps, every 16th frame held out.

| Cameras from | PSNR, held-out cameras fitted | PSNR as posed | SSIM | Training |
|---|---|---|---|---|
| The app (AKAZE, 1.07 px) | 27.85 dB | 21.14 dB | 0.942 | 831 s |
| The host's COLMAP (0.75 px) | 27.52 dB | 21.07 dB | 0.939 | 828 s |

| Step | 3,000 | 6,000 | 9,000 | 12,000 | 15,000 |
|---|---|---|---|---|---|
| Fitted (app's cameras) | 23.15 | 24.87 | 26.54 | 27.61 | 27.85 |
| As posed | 21.79 | 21.93 | 21.63 | 21.24 | 21.14 |

- As posed, the score sits near 21 dB from the first measurement and
  drifts down while the splat gains almost 5 dB: with refined training
  cameras it measures how far the untouched held-out cameras are from
  them, not the splat. This is the video that had shown 20.8 dB in the
  app before the held-out cameras were fitted.
- The two sets of cameras end 0.3 dB apart, on held-out frames that are
  nearly but not exactly the same, in one run each: no difference to
  speak of. They are not the same cameras, though: aligned to each other
  they differ by 1.2° on average and up to 4.4°, which a lens this long
  leaves open and the refinement takes up.
- Both runs filled the 400,000 budget and wrote about 343,000 Gaussians.
- Around the orbit the held-out views score from 33 dB at the front to
  21 dB behind the head. The frames the splat was trained on score the
  same there as the held-out ones (28.1 dB on average for both), and four
  fifths of the error of a back view sits in a tenth of the subject's
  pixels, the ears and the outline: the generated ears don't hold their
  place from frame to frame, and no rigid splat matches all of them. There
  the limit is the video, not the cameras or the splat.

`train_gsplat.py --eval-save <folder>` writes what the scores are made
from: each held-out frame beside the splat from its fitted camera;
`off_orbit.jpg`, the splat from 15° and 30° below and above the orbit; and
`scores.json`, with every training frame's score from its own camera and
the Gaussians' shapes. `docs/reports/figures/compare_runs.py` puts several
trainings' pictures on one sheet. On this video, one orbit at one height,
15° holds up and 30° smears over the top of the head and under the chin,
which no frame ever showed.

What was tried against those two weaknesses, 15,000 steps each on an L40S
(two trainings at a time, so the times aren't comparable):

| | Held-out PSNR | Worst third of the views | Needles |
|---|---|---|---|
| As it is | 28.10 dB | 23.46 dB | 31% |
| `--erank-reg 0.01` | 27.91 dB | 23.36 dB | 0% |
| `--erank-reg 0.1` | 27.85 dB | 23.31 dB | 0% |
| `--sh-degree 1` instead of 2 | 27.82 dB | 23.26 dB | 30% |
| `--pose-opt-lr 1e-3` instead of 3e-4 | 27.35 dB | 23.29 dB | 25% |
| 1,200,000 Gaussians, 30,000 steps | 26.89 dB | 23.37 dB | 35% |

- **Needles** are Gaussians stretched along one axis (effective rank under
  1.2): they fit the frames they were trained on and can show as streaks
  from elsewhere. `--erank-reg`, the penalty of Hyung et al. 2024, removes
  them all for 0.2 dB, and the tilted views look the same with and without
  in still pictures. Off by default.
- **Three times the Gaussians for twice as long** fits its training frames
  0.3 dB better and the held-out ones 1.2 dB worse, and is no sharper in a
  close-up: what blurs this splat is 220 frames that don't quite agree,
  not a lack of Gaussians.
- **The first training frame** scored 22 dB between neighbours at 32: its
  camera was the one held fixed while the others were refined. Every
  camera is refined now.

Two later tries at the same two weaknesses, on generated turnarounds:

- **Letting each frame give way** (`--warp-opt`, test 44). If the frames
  disagree by a few pixels here and there, a rigid splat can only blur
  what they disagree on; so each training frame got a small smooth warp
  of its own, learned with the splat (8 or 16 control points a side, 8
  pixels at most, less what all frames share). On the grey dragon, 7,000
  steps: fine contrast 0.811 → 0.828, held-out PSNR 24.5 → 23.7 dB (the
  held-out frames are not warped), 26.0 → 26.3 dB when they are given the
  same freedom, and two to three times the training time. The warps stay
  small (1.4 pixels on average), and the close-ups cannot be told apart.
  What blurs the splat is not frames a few pixels apart. Off by default.
- **From above and below** (tests 45 and 46). A turnaround is one orbit
  at one height: from 30° up or down the splat grows a haze round it, and
  by 60° a tenth of what it shows lies outside the subject (the grey
  dragon; `docs/reports/figures/off_orbit.py` holds a splat against the
  mesh from there: *stray*, opacity outside the mesh's outline). The
  needle penalty and plainer colours change nothing of that. Pressing the
  Gaussians flat (a finish of 3,000 steps, `--flatten 100 --normal-weight
  0.05`) takes a third to a half of it off. Showing the trainer the mesh
  from above and below (`--hull mesh.ply`: 64 cameras of the orbit swung
  20° to 70° up or down, the opacity held to the mesh's outline and the
  depth to the mesh's) takes nearly all of it off, at the price of the
  frames' own view where the mesh is not the subject: 0.6 dB on the fish
  character, 2 dB on the grey dragon. As a limit only (`--hull-margin
  0.015`: opacity counts only clear of the mesh's outline) it takes half
  to three quarters off for 0.1 dB and 0.75 dB. It tidies where the
  subject is; what the top of a head looks like, no frame said, and it
  stays a guess.

Apple's SHARP makes a splat from one photo, and was run on single frames of
this video for comparison (`host/sharp_fuse.py`; its model is licensed for
research only). From the frame's own camera it is nearly
the frame itself, sharper than the trained splat, which has to average the
frames; 15° off it the head bends, and at 30° it is a relief with the
backdrop standing behind it. The trained splat keeps its shape from
everywhere.

###### SHARP on the trained splat

Research: the two can be put together, SHARP's detail on the trained
splat's shape (`host/sharp_fuse.py`). SHARP's model is licensed for research
use only, and so is anything made with it. In the app it is the Export
panel's [Detail from SHARP](#detail-from-sharp-on-the-host); this is what
that does, and the steps one by one as the tests ran them
(`docs/reports/figures/sharp_view.py` is the same script under its first
name):

```bash
# one-photo splats of a few frames, in SHARP's own Python environment (host/.sharp/venv/bin/python)
python host/sharp_fuse.py predict <frame.png> <focal px> <sharp.ply> [<frame.png> <sharp.ply> ...]
# a mesh of the trained splat (host/mesh.py on a training's folder)
python docs/reports/figures/splat_mesh.py <training's --out> <masks> <mesh folder> --data <dataset>
# the fusion: fused.ply (both) and sharp_wrapped.ply (SHARP's part alone)
python host/sharp_fuse.py fuse <sharp.ply> <mask.png> [<sharp.ply> <mask.png> ...] \
  <training's --out> <out folder> --data <dataset> --masks <masks> --mesh <mesh folder>/mesh.ply --side-on 0.4 --lift 0.004 \
  [--blend 0.1 --facing 0.9] [--claim]
# or by name: --preset shell | gradient | claim   (sharp_fuse.py presets lists them and every setting)
# all of it in one go, on a project's files: sharp_fuse.py stage (above)
```

What `fuse` does with each SHARP splat, in order:

1. **Lines the pictures up.** SHARP's picture of the frame is registered on
   the trained splat's picture from the same camera (a fraction of a pixel
   here: 0.04 to 0.42 px), and its colours are scaled, smoothly across the
   frame, to the trained splat's (0.99 on average here).
2. **Wraps it onto the shape.** Along each line of sight SHARP's depth is
   scaled to reach the mesh of the trained splat (`--mesh`; without it, the
   splat's own blended depth, which blurs where an ear ends). Before, SHARP's
   shape is off by 3 to 5% of the distance; after, by 0.4 to 0.6%.
3. **Throws away what isn't the subject's visible surface:** outside the
   frame's mask or any other frame's (`--masks`), nearly transparent, too
   large, far from the surface after wrapping, on a surface seen from the
   side (`--side-on`, the least cosine kept: 0.4 keeps what the frame sees
   within 66° of face-on), SHARP's second layer (it makes two Gaussians a
   pixel, one behind the visible one, often backdrop-coloured), and
   backdrop-coloured ones where the trained splat isn't.
4. **Lays them flat** on the mesh's faces, a little off the surface
   (`--lift`, a fraction of the subject's size: 0.004 here). The trained
   splat stays underneath, less the Gaussians that would reach through the
   shell, so nothing is missing where SHARP has nothing.
5. **With several frames,** decides triangle by triangle of the mesh which
   frame's Gaussians stay. By itself: the frame that looks at the triangle
   most nearly along the line from the middle of the subject, among those
   that see it, with hard edges between the pieces. The three settings that
   came out of the tests:
   - `--blend 0.1`, a gradient instead of edges. Where two frames have the
     same triangle, each gives its Gaussians a share *w* of their opacity
     (1 − (1 − α)^*w*, the shares adding up to one), more to the frame that
     looks at it straighter; and the edge of what a frame kept fades (over
     `blend` × a quarter of the picture's shorter side, 32 pixels here), so
     SHARP thins out into the trained splat instead of stopping.
   - `--facing 0.9`, front-facing only. A frame holds a triangle only where
     the line from the middle of the subject out through it points at the
     frame's camera within that cosine (26°; 0.7, which the presets had
     until test 20, is 45°). What no frame holds is the trained splat's.
   - `--claim`, the frames take turns, in the order given. The first takes
     all it holds, each next one only what no earlier frame has taken.
6. **Lets SHARP change with the view** (`--shine`, in the presets with
   several frames). One of SHARP's Gaussians has one colour, its frame's;
   the surface hasn't: the helmet's leather is a third brighter from 45°
   round, in the video's own frames (test 24). So each of SHARP's
   Gaussians takes the trained splat's spherical harmonics above the
   constant, blended as its frame sees them at its pixel, and its own
   colour is set so that from its frame's camera it shows what it showed.
   From anywhere else it changes as the trained splat beside it does.

What the pictures showed, test by test, is in
[`docs/reports/tests/`](reports/tests/README.md) (tests 7 to 26), a folder a
test with notes and stamped pictures; the same as one PDF, with which file
to use, is [the research notes](reports/gausify-orbit-rs2-sharp-fusion-research.pdf)
(the tests after 28 in [a second file](reports/gausify-orbit-rs2-sharp-fusion-research-part-2.pdf)),
and the model files are listed in [`MODELS.md`](reports/tests/MODELS.md). In short, on the generated orbit of
[A real video](#a-real-video), with SHARP of one frame and of eight frames
around the head:

| | Result |
| --- | --- |
| One frame, no clean-up (test 7) | As crisp as SHARP at the frame's angle; smears and streaks from any other |
| One frame, clean-up, mesh, shell (tests 8 to 11) | Holds at 40° turns and 30° tilts; the cleanest result so far (`run11/fused-lift-0.004.ply`) |
| Eight frames, a frame a Gaussian or a triangle (tests 12, 13) | Worse than one frame: a patchwork |
| Eight frames, one wide piece a frame, hard edges (test 14) | The face is clean; flecks at the joins, the far eye broken |
| Eight frames, gradient or claim in turn (test 16) | Smoother joins; the flecks stay: scraps of frames far to the side |
| Eight frames, gradient, front-facing only 0.7 (test 17) | Wide clean pieces, clean ears, few flecks; pale patches on the back of the helmet (`run17/fused-8-frames-gradient-facing-0.7.ply`) |
| Eight frames, gradient, front-facing only 0.9 (test 20) | No pale patches, no flecks beside the eye; SHARP only in a belt at the cameras' height, darker on the helmet; the presets' value now (`run20/8-frames-facing-0.9.ply`) |
| Sixteen frames (test 20) | No better than eight: more joins at 0.7, the near eye broken too at 0.9 |
| The dark band at 0.9: a cross-fade under SHARP, a full middle of each piece, a second tone match (tests 21, 23) | None of them: the band as it was. Each frame's piece is right from its own camera (test 23) |
| The same leather in two frames (test 24) | A third brighter from 45° round, in the video itself; the trained splat follows, SHARP's one colour a Gaussian can't |
| Eight frames, gradient, 0.9, shine (test 25) | The dark band nearly gone: even from 45° round, turned and tilted; from straight behind 7% darker where it was 12%. The presets now (`run25/shine-facing-0.9.ply`) |
| The same, evened out from 36 cameras round (`--even 36`, test 26) | The band's tone and its arch-shaped edge gone: from straight behind 3% darker where it was 7%, over all SHARP covers 0.3%. Where SHARP thins out, pale mottling and a few flecks instead. A setting, not in the presets yet (`run26/even-36.ply`) |

What isn't solved: from straight behind, a faint darker area is left on
the helmet where SHARP's belt lies (7% dark: SHARP's layer is darker there
than the trained splat even from its own frame's camera, under the trained
splat's own glossy haze, which stays in front of it). `--even` takes most of
it away (test 26) and leaves pale mottling where SHARP thins out into the
trained splat. At front-facing 0.7, pale scuffs on the helmet and flecks beside
the eye, with shine too; SHARP only in a belt at the cameras' height, the
orbit being level; and an eye that two frames
share, since the iris sits under a clear dome and each frame sees it at a
different place on the surface. On the face, one frame of SHARP is still a
little cleaner than eight.

The options that are patches to Brush don't exist there: **Reduce haze** and
the experimental opacity, volume and contribution options are ignored, and
the log says so. The pose check, mesh export and retouch fine-tuning keep
using Brush in the browser whatever this setting says.

`GSPLAT_SOURCE=main pnpm host:setup --gsplat` installs gsplat's development
branch (1.6) instead of the PyPI release (1.5.3), for its faster kernels. The
trainer's logic is checked against both; only the release was run on a GPU.

`python host/smoke_gsplat.py <dataset>` runs the trainer on a machine without
a GPU, with gsplat's CUDA parts replaced by stand-ins: it checks the logic
(loading, normalization, both strategies, export), not image quality.

## Comparing the trainers on your GPU

Which trainer and which settings give the best splat for your videos is a
measurement, and `host/bench.py` makes it one command. It holds out one image
in every eight, trains each trainer on the rest with the same settings, then
renders the held-out views from every result with one renderer and scores
them:

```bash
# a dataset to test on: frames and poses of one video, without training
WEB_FS_ANY=1 pnpm web:dev &
node scripts/web-bench/headless.mjs video "http://localhost:1440/?video=/@fs$HOME/orbits/a.mp4" --no-train --out ~/bench/a

pnpm host:bench ~/bench/a/dataset --out ~/bench/a-results --steps 7000
```

```
trainer         time   VRAM    Gaussians  file    PSNR      SSIM    LPIPS
brush           …      …       …          …       …         …       …
gsplat-mcmc     …      …       …          …       …         …       …
gsplat-classic  …      …       …          …       …         …       …
```

Time is the trainer's whole process; VRAM is the GPU's peak above what was
in use before; the splats stay in `<out>/<trainer>/` to be opened and looked
at, which matters as much as the scores. `--masks ~/bench/a/masks` trains and
scores the cutout (run the video with `--mask sam2` to have masks). `--only`
picks trainers, `--gpu` the card, and the `CONFIGS` table at the top of the
script takes more variants (another budget, more steps). LPIPS appears when
`pip install lpips` was done in `host/.venv`. Every splat is scored as
gsplat's standard rasterizer shows it, the way a viewer would, which can cost
a trainer whose own renderer differs slightly.

## Without a display: one Chrome per GPU

`scripts/web-bench/headless.mjs` drives the app in headless Chrome, and on
Linux it starts Chrome on Vulkan. `--gpu N` runs that Chrome on the N-th GPU,
and `scripts/host-batch.mjs` uses it to work through a list of videos with
one Chrome per GPU:

```bash
WEB_FS_ANY=1 pnpm web:dev &               # the app, with access to local files
node scripts/host-batch.mjs ~/orbits/*.mp4 --out ~/splats -- --preset turnaround --mask sam2
```

Each video's project (frames, poses, `splat.ply`) lands in
`<out>/<video name>/`. `--backend brush` or `--backend gsplat` sends the
training of each one to the training host (`pnpm host` running), on the same
GPU as its Chrome; the default trains in Chrome itself. Options after `--` go
to `headless.mjs` (preset, masking, steps, `--export`…). Chrome comes from
`CHROME`, or `google-chrome`/`chromium` on the `PATH`.

To use the app interactively with Chrome on the host, any remote desktop
works. If `chrome://gpu` shows WebGPU disabled, start Chrome with
`--enable-unsafe-webgpu --enable-features=Vulkan`.

## As a Hugging Face Space

`host/space/` holds a `Dockerfile` and a `README.md` that make a Docker
Space out of the app and its training host: the Space serves the page, and
on GPU hardware the page trains with gsplat on the Space's GPU (it offers
that by itself: the host tells the page which trainer it has). Put the two
files at the root of a new Docker Space, private if it is for you alone;
the image builds from this repository (`GAUSIFY_REF` in the Dockerfile picks
the commit).

- **Free CPU hardware:** the app works and trains in your browser, as on any
  static host.
- **GPU hardware** (Settings → Space hardware): bills while the Space runs,
  so set a sleep time on the same page. At each start the Space compiles
  gsplat's CUDA code and the fused-ssim kernel for its GPU
  (`host/space/start.sh`, a few minutes, visible under Logs → Container as
  `[warm-up]` lines); the page is up meanwhile, and a job started early
  waits for the compile. They are not compiled into the image because
  Hugging Face's build machines run out of memory doing it.
- **Detail from SHARP** needs SHARP in the image, and it is left out unless
  the Dockerfile's `WITH_SHARP` is set to 1: its model may be used for
  research only, and it adds several GB (its own Python and PyTorch, and the
  model) and some minutes to the build.
- The server runs with `--behind-proxy`: no token, because Hugging Face
  decides who reaches a private Space. Don't make such a Space public: anyone
  could then train on your GPU.
- A private Space signs the page in when it is opened from huggingface.co
  (`?__sign=…` in the address, answered with a cookie), so the app's
  service worker lets that request through to the network instead of
  opening the page from its offline cache. A browser that still holds the
  service worker of a build from before that fix shows *The host refused
  the request* with Hugging Face's 404 page: remove the site's stored data
  for the Space's `….hf.space` address once, and open the Space again.

## The gallery

A host can show the research tests as a gallery, at `/gallery.html` of its
own address (the app links to it from its top bar when the host serves the
app, and under the host's address in the settings otherwise):

- **Tests:** every test filed under `docs/reports/tests/`, newest first.
  A test's page has its verdict, what was tested, the settings and the
  result, and its pictures, each with its note under it. A picture opens
  large with the note beside it; a click on it shows it at full size, the
  arrow keys go through the test's pictures.
- **Models:** every model file of `docs/reports/tests/MODELS.md`, by group
  and by subject, with *Which one* on top. A model's page has its note, and
  the pictures of the tests it belongs to. Where the file is on the host, a
  splat opens in 3D (the shared-link viewer, VR and AR on a headset
  included) and any file downloads.

`docs/reports/tests/gallery.py` writes the index, `gallery.json`
(`file_test.py` runs it each time a test is filed); `--thumbs` adds small
pictures for the lists, `--files <folder>` the sizes of the model files in
that folder and the view each opens in, from the cameras of its run.

The host finds the tests in this checkout. The model files are too large for
the repository: `--gallery <folder>` (or `GAUSIFY_GALLERY`) names a folder
that holds them as `MODELS.md` names them. If that folder has a `gallery/`
with an index of its own, the tests are read from there instead, so that a
test filed since the host was built shows without a new build. The host
sends only what the index names, and asks for its access token as for
everything else.

**On the private Space** the folder is the private bucket, attached to the
Space read-only at `/data` (Space settings, or `huggingface_hub`'s
`set_space_volumes` with `Volume(type="bucket", source="<bucket>",
mount_path="/data", read_only=True)`); the Space's image sets `GAUSIFY_GALLERY=/data`. Filling the bucket's `gallery/`
is one small CPU job with the bucket mounted at `/out`:

```
git clone --depth 1 https://github.com/kkhung1991/gausify-orbit repo
rm -rf /tmp/g && cp -r repo/docs/reports/tests /tmp/g
python /tmp/g/gallery.py --files /out --thumbs
mkdir -p /out/gallery && cp -r /tmp/g/. /out/gallery/
```

Run it again after filing a test. Everything with SHARP in it stays for
research use only, in the gallery as anywhere.

## What has been run, and what hasn't

Developed on a machine without a GPU, on software Vulkan (Mesa's llvmpipe,
Chrome's SwiftShader), plus two jobs on a rented A10G for the gsplat trainer:

- **Host: Brush.** The whole path ran: the app in headless Chrome on Linux
  did frames and poses (40/40 cameras on a synthetic orbit), uploaded the
  dataset, native Brush trained it and the splat came back with its previews
  and PSNR. Native Brush builds from the pinned commit with every patch.
- **The gallery.** Ran in headless Chrome against the host with a stand-in
  bucket (the real tests, two small made-up splats): the lists, a test's
  and a model's page, the large picture with its note, full size, the keys,
  the 3D viewer on a model and a download. With an access token only the
  host's side is tested (`host/host.test.ts`), not the page.
- **Host: gsplat.** Ran on a rented NVIDIA A10G: gsplat's CUDA code compiled
  (about 4.5 minutes, once), `--self-test` passed, and both growth strategies
  trained full-frame and cutout datasets, scored by `host/bench.py`
  ([Measured on a GPU](#measured-on-a-gpu)). That was the trainer and the
  benchmark by themselves, in a container: `host/setup.sh` on a real machine
  and GPU selection were not part of it (the host server starting gsplat
  ran later, in the Space below).
  `host/smoke_gsplat.py` checks the trainer's logic without a GPU.
- **This browser, on Linux.** Headless Chrome with the Vulkan flags gets a
  WebGPU adapter and the pipeline runs to the end, `host-batch.mjs` included.
  On SwiftShader the in-browser training ends with a wrong result, though
  (PSNR 7 dB where native Brush reaches 18 dB with the same poses and
  settings). That training path is unchanged and had only ever run on Metal,
  so whether it is the software renderer or Linux Vulkan in general is open.
- **The host itself:** API, queue, cancellation, abandoned jobs and the
  return of refined cameras, with a stand-in trainer (`pnpm test:web`,
  `host/host.test.ts`). The app was run end to end against a stand-in
  gsplat: the cameras it sent back ended up, value for value, in the
  project's `images.bin`. Every training
  option the app sends, cutouts and Reduce haze included, was passed through
  the host into the real Brush binary.
- **The benchmark:** `host/bench.py` ran with native Brush, unmasked and
  masked, scoring with a stand-in renderer; its gsplat runs and its real
  scores need a GPU.
- **The Space:** the image was built and started without a GPU, as the
  Space's user: the page and the API answer, and `start.sh` compiled gsplat's
  CUDA code and fused-ssim into places that user can write. Then a private
  Space on an A10G ran it for real: a 220-frame cutout of a generated video
  (1592×1300, 10 s) went from the page through the host server into gsplat
  (MCMC, cameras refined) and its previews came back up to step 25,000 of
  30,000, when the browser's connection dropped and the host, as it then
  did after 90 s, stopped the job. That is the first run of the host server
  with the real gsplat on a GPU, and of a video that isn't synthetic.
- **Cutout and poses on the host:** `host/cutout.py` and `host/poses.py`
  ran on the A10G on that video, with onnxruntime and COLMAP on CUDA, and
  gsplat trained from what they made
  ([A real video](#a-real-video)). The host server giving them a GPU, the
  frames uploaded once and the page's side are tested with stand-ins
  (`host/host.test.ts`); the page driving the real scripts through the
  host has not run, nor has `host/setup.sh` installing them on a machine.
- **A mesh on the host:** `host/mesh.py` ran on an L40S on that video's
  trained splat, from project files laid out as the server keeps them
  (14 s; 99,435 vertices, 200,000 triangles, 87 of its edges not between
  two triangles). The server's mesh job and the page's side are tested with
  a stand-in (`host/host.test.ts`), the app builds, and
  `host/smoke_gsplat.py` checks the surface on a ball of Gaussians without a
  GPU; the Export panel's switch has not been clicked in a browser against a
  real host, and `host/setup.sh` installing Open3D has not run on a machine.
- **SHARP on the trained splat:** `sharp_fuse.py fuse` (then `sharp_view.py`) ran on an L40S on
  that video, one frame and eight (tests 7 to 17 in
  [`docs/reports/tests/`](reports/tests/README.md)); its steps are checked
  without a GPU on a ball of Gaussians. One subject, one video; nothing was
  scored, the pictures were looked at.
- **Detail from SHARP on the host:** on an L40S, `host/setup.sh --sharp`
  installed SHARP and fetched its model, the server reported the stage
  ready, and `host/sharp-client.mjs` (the page's own code) ran All round,
  Front first and Front through it on that video (test 19; the pictures
  are test 17's, flaws included). The server's job and the page's side are
  also tested with a stand-in (`host/host.test.ts`). The Export panel's
  section has not been clicked in a browser against a real host with SHARP.
- **Not run at all:** native Brush and Chrome on an NVIDIA GPU, and GPU
  selection on a real two-GPU machine (all three mechanisms).

`host/setup.sh` ran here as far as a machine without a GPU allows: the
checks, the Brush build, and the gsplat environment up to its GPU test.

So on the real machine: run `pnpm host:setup`, then train one
video with each option and compare the three splats and their PSNR (turn on
**Measure quality**) before relying on any of them.

`node host/server.mjs --fake` adds a trainer that needs no GPU, for working
on the integration.
