#!/usr/bin/env python3
"""Apple's SHARP, a splat from one photo, put onto the splat trained from the video.

    python host/sharp_fuse.py stage <project files> [--frames 8] [--front-frame <frame>] [--preset shell|gradient|claim] [settings]
    python host/sharp_fuse.py predict <frame> <focal px> <out.ply> [<frame> <out.ply> ...]
    python host/sharp_fuse.py fuse <sharp.ply> <mask.png> [<sharp.ply> <mask.png> ...] <the trained splat> <out folder> --data <dataset> [--masks <folder>] [--mesh <mesh.ply>] [--preset shell|gradient|claim] [settings]
    python host/sharp_fuse.py presets      the presets and every setting, by what it is about
    python host/sharp_fuse.py sheet <frame> <sharp.ply> <out folder> <label>=<the trained splat> ... --data <dataset>

SHARP (github.com/apple/ml-sharp) runs in its own Python environment, which
`pnpm host:setup --sharp` makes in host/.sharp. Its model is licensed for
research use only, so everything made with it here is too.

`stage` is the whole of it as a job of the training host (docs/host.md), on
the project's files as the host keeps them: `images/`, `masks/`, `sparse/0`
and the trained splat, `splat.ply`. It picks --frames frames spread round
the subject (--front-frame first, then the one farthest from every frame taken so
far: the back, the sides, what lies between), has SHARP make its splat of
each, builds a mesh of the trained splat (host/mesh.py) and fuses them with
the preset's settings: `gradient` unless told otherwise, `shell` with one
frame. Written to `<project files>/sharp/`: `fused.ply`, the trained splat
with SHARP's detail on it; `sharp_wrapped.ply`, `sharp_frames.ply` and
`mesh.ply`; and `pred/`, SHARP's own splat of each frame. Those and the mesh
are kept, so trying another preset takes the fusion's seconds alone. It
prints one JSON object per line: `progress` (phases `sharp`, `mesh`, `fuse`,
`writing`), `log`, and a last `result`.

"The trained splat" is a training's --out folder (its last `splat_*.ply`,
with `cameras_refined.json` when it trained with --pose-opt), a folder with
`splat.ply`, or a .ply in the dataset's frame.

`predict` runs SHARP (github.com/apple/ml-sharp, in its own Python
environment; its model is licensed for research only) on one frame of the
video, with the focal length the poses found instead of SHARP's guess from
the photo's metadata.

`fuse` puts SHARP's splat of a frame (the mask's name says which) onto the
splat trained from the whole video. SHARP's is the whole photo, backdrop
included, with a shape guessed from that one photo; so its Gaussians outside
the frame's cutout mask are dropped, and the rest slide along their rays
from the camera until SHARP's surface lies on the trained splat's (by the
ratio of the two depths, smoothed within each layer of depth, so that an
ear is not pulled towards the head behind it; SHARP's fine relief stays).
Each is then laid flat on that surface: SHARP's Gaussians face their
photo's camera and smear from above or below, a disc on the surface
doesn't, and from the frame's own camera it covers the same pixels. What
SHARP leaves around the subject goes too: Gaussians on surfaces seen from
nearly side-on (the rims of ears, where it stretches them towards whatever
is behind), ones that still hang in front of or behind the trained
surface, ones too large or reaching over the outline, the nearly
transparent, SHARP's second layer (it makes two Gaussians a pixel, the
second behind what the frame shows: its guess at the hidden side, often in
the backdrop's colour), and any in the backdrop's colour where the trained
splat, which never saw the backdrop, has another. With --masks, every frame's mask carves both splats:
a Gaussian outside the subject's outline in more than a tenth of the
training frames is dropped, SHARP's or the trained splat's own haze.
With --mesh (a closed mesh of the trained splat, from host/mesh.py),
SHARP is wrapped onto the mesh instead of the splat's blended depth, its
Gaussians lie flat on the mesh's faces, and what is far from the mesh goes:
SHARP's on either side, the trained splat's outside it. --side-on is the
least cosine of the angle a surface is seen at for SHARP's Gaussians on it
to be kept: 0.5 keeps the half of the subject the frame sees best.
With --lift, SHARP's Gaussians lie on a shell that far off the surface
(a fraction of the subject's size) and the trained splat stays underneath,
less only the Gaussians that would reach through the shell: no hole where
SHARP has none, and the two layers follow the same shape.

With several frames (a SHARP splat and a mask for each), every bit of
surface takes its Gaussians from the frame that sees it most face-on: one
frame's give way where another has its own, in view and at a better angle
(with --mesh: each triangle of the mesh takes its Gaussians from the one
frame that looks at it most nearly from straight outside the subject, so
that each frame gives one wide piece; `sharp_frames.ply` shows which, a
flat colour a frame). With --blend (and --mesh) there are no edges: where
two frames have the same triangle each gives its Gaussians a share of
their opacity, and where SHARP ends it thins out into the trained splat
instead of stopping. --blend is the width of the passage: the edge of what
a frame kept fades over that × a quarter of the picture's shorter side, and
between two frames it is how much nearer to straight outside (a difference
of cosines) leaves the other frame a tenth. With --claim (and --mesh) the
frames take turns instead, in the order given: the first takes all it
holds, each next one only what no earlier frame has taken; with --blend
those edges fade too. --facing (with either) lets a frame have only what it
looks at from the front: the cosine, at least, between its line of sight
and the line from the middle of the subject out through the surface; what
no frame has is the trained splat's. That edge fades over --blend of the
cosine, and over no more than half of what the rule leaves, so that a piece
is whole in its middle. Where SHARP is there in part, the trained splat's
Gaussians under it keep the share of their opacity SHARP leaves: the two
cross-fade (taken away whole from under a SHARP that is not whole, they let
the inside of the subject show through: test 20's dark band).

Before any of it SHARP's picture of the frame is laid on the trained
splat's (a shift of a few pixels at most), and SHARP's colours take the
trained splat's tone, smoothed like the depths: the frame has its own
light, the trained splat the whole video's, and the seam would show.
With `--tone` what is kept after the clean-up takes that tone a second
time, shown by itself and over a finer scale: on glossy parts the large,
faint Gaussians that go carry the gloss, and what is left shows a fifth
darker than the frame (test 22).
With `--shine` SHARP's Gaussians change with the view as the trained splat
does where they lie: they take its spherical harmonics above the constant,
blended as their frame sees them, and their own colour is set so that
from that frame's camera they show what they showed. A frame's colours
are right from its own camera only: leather shines more from the side,
and a piece showed dark from 30° round (test 23).
With `--even N` the fused splat is then looked at from N of the video's
cameras round the subject beside the trained one, and SHARP's Gaussians
take what they show too dark or too bright in the large from each: a
frame's tone is matched from its own camera, and this matches it from all
of them. What is finer than `--even-width` of the picture stays SHARP's.
Written in the trained splat's frame: `sharp_wrapped.ply`, SHARP's
Gaussians alone, and `fused.ply`, the trained splat with them in place of
its own front surface as that frame sees it.

`sheet` renders SHARP's splat and each trained one (a .ply alone is in the
same frame as the folder before it, and seen with its cameras) from the frame's own
camera and from around it, and writes

- `tilts.jpg`: one row per splat, the frame first, then 30° and 15° lower,
  the same angle, 15° and 30° higher;
- `turns.jpg`: the same going 40° and 20° to the left and to the right;
- `detail.jpg`: the middle of the picture at the video's own resolution,
  from the frame's camera and from 15° higher.

SHARP keeps a photo's colours in linear light and its .ply in sRGB, so its
Gaussians are blended as SHARP's own renderer does: decoded, blended,
encoded again.
"""

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mesh import depth_map, normals_from_depth, read_ply, w2c_of  # noqa: E402  shared with the mesh stage

TILTS = (-30, -15, 0, 15, 30)
TURNS = (-40, -20, 20, 40)
C0 = 0.28209479177387814


NOTE = [lambda line: print(line, flush=True)]


def note(line):
    """A line about what is going on: printed, or said as the host's stages say theirs."""
    NOTE[0](line)


def predict(frames, focal, outs):
    """SHARP's splat of each frame, written to the path of `outs` it is
    paired with; the model is loaded once. In SHARP's own Python environment."""
    from pathlib import Path

    import torch
    from PIL import Image
    from sharp.cli.predict import DEFAULT_MODEL_URL, predict_image
    from sharp.models import PredictorParams, create_predictor
    from sharp.utils.gaussians import save_ply

    if isinstance(frames, str):
        frames, outs = [frames], [outs]
    state = torch.hub.load_state_dict_from_url(DEFAULT_MODEL_URL, progress=False)
    devices = (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]
    predictor = at = None
    for frame, out in zip(frames, outs):
        image = np.asarray(Image.open(frame).convert("RGB"))
        for device in devices:
            try:
                if at != device:
                    predictor = create_predictor(PredictorParams())
                    predictor.load_state_dict(state)
                    predictor.eval().to(device)
                    at = device
                gaussians = predict_image(predictor, image, focal, torch.device(device))
                break
            except RuntimeError as e:
                print(f"sharp on {device}: {str(e).splitlines()[0][:200]}", flush=True)
                devices, predictor, at = devices[1:], None, None
        else:
            raise SystemExit("SHARP ran on neither the GPU nor the CPU")
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        save_ply(gaussians, focal, image.shape[:2], Path(out))
        print(f"sharp: {gaussians.mean_vectors.shape[1]:,} Gaussians from {image.shape[1]}×{image.shape[0]} on {device}, focal {focal:.0f} px ({os.path.basename(frame)})", flush=True)


def to_linear(srgb):
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def to_srgb(linear):
    import torch

    return torch.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear.clamp_min(1e-8) ** (1 / 2.4) - 0.055)


def load_splat(path, device, linear):
    """What gsplat's rasterizer takes. `linear`: the colours are sRGB values
    without view dependence, to be blended in linear light (SHARP's)."""
    import torch

    p = read_ply(path)
    column = lambda *names: torch.from_numpy(np.stack([p[n] for n in names], 1).astype(np.float32)).to(device)
    dc = column("f_dc_0", "f_dc_1", "f_dc_2")
    rest = sorted((n for n in p if n.startswith("f_rest_")), key=lambda n: int(n[7:]))
    if linear:
        colors, degree = torch.from_numpy(to_linear(np.clip(dc.cpu().numpy() * C0 + 0.5, 0, 1)).astype(np.float32)).to(device), None
    else:
        k = len(rest) // 3
        # The file keeps each channel's coefficients together.
        colors = torch.cat([dc[:, None, :], column(*rest).reshape(-1, 3, k).permute(0, 2, 1)], 1) if k else dc[:, None, :]
        degree = round(math.sqrt(k + 1)) - 1
    return dict(
        means=column("x", "y", "z"),
        quats=torch.nn.functional.normalize(column("rot_0", "rot_1", "rot_2", "rot_3"), dim=-1),
        scales=torch.exp(column("scale_0", "scale_1", "scale_2")),
        opacities=torch.sigmoid(column("opacity"))[:, 0],
        colors=colors,
        sh_degree=degree,
        linear=linear,
    )


def looked_at(cameras):
    """The point nearest to every camera's viewing ray."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for m in cameras:
        R, centre = m[:3, :3], -m[:3, :3].T @ m[:3, 3]
        across = np.eye(3) - np.outer(R[2], R[2])
        A += across
        b += across @ centre
    return np.linalg.solve(A + 1e-8 * np.eye(3), b)


def swung(w2c, pivot, degrees, sideways=False):
    """The camera raised by `degrees` on a circle around `pivot`, still
    looking at it (host/train_gsplat.py's off_orbit); `sideways`, moved to
    its right instead."""
    R, t = w2c[:3, :3], w2c[:3, 3]
    centre = -R.T @ t
    x, y, z = R[1] if sideways else R[0]
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    turn = lambda deg: np.eye(3) + math.sin(math.radians(deg)) * K + (1 - math.cos(math.radians(deg))) * (K @ K)
    rises = float((turn(1.0) @ (centre - pivot) + pivot - centre) @ (R[0] if sideways else -R[1])) > 0
    Rm = turn(degrees if rises else -degrees)
    out = np.eye(4)
    out[:3, :3] = R @ Rm.T
    out[:3, 3] = R @ (pivot - Rm.T @ pivot) + t
    return out


def shoot(splat, w2c, K, width, height, rasterize, grey=0.5):
    """[H, W, 3] in sRGB, over grey."""
    import torch

    device = splat["means"].device
    background = torch.full((1, 3), float(to_linear(np.float64(grey))) if splat["linear"] else grey, device=device)
    image = rasterize(
        means=splat["means"],
        quats=splat["quats"],
        scales=splat["scales"],
        opacities=splat["opacities"],
        colors=splat["colors"],
        viewmats=torch.as_tensor(w2c, dtype=torch.float32, device=device)[None],
        Ks=torch.as_tensor(K, dtype=torch.float32, device=device)[None],
        width=width,
        height=height,
        sh_degree=splat["sh_degree"],
        backgrounds=background,
        packed=False,
        # SHARP's renderer adds no blur to the projected Gaussians; the
        # trainer's splats were fitted with gsplat's usual 0.3 pixels.
        eps2d=0.0 if splat["linear"] else 0.3,
    )[0][0][..., :3]
    return (to_srgb(image) if splat["linear"] else image).clamp(0, 1)


def view_basis(towards, k):
    """[N, 0, 3, 8 or 15]: the spherical harmonics above the constant (as
    many of them as `k` holds whole degrees of) along `towards` ([N, 3],
    unit, from the camera to the Gaussian), as gsplat evaluates them."""
    import torch

    x, y, z = towards.unbind(-1)
    basis = []
    if k >= 3:
        basis += [-0.4886025119029199 * y, 0.4886025119029199 * z, -0.4886025119029199 * x]
    if k >= 8:
        basis += [1.0925484305920792 * x * y, -1.0925484305920792 * y * z, 0.31539156525252005 * (2 * z * z - x * x - y * y), -1.0925484305920792 * x * z, 0.5462742152960396 * (x * x - y * y)]
    if k >= 15:
        basis += [
            -0.5900435899266435 * y * (3 * x * x - y * y), 2.890611442640554 * x * y * z, -0.4570457994644658 * y * (4 * z * z - x * x - y * y), 0.3731763325901154 * z * (2 * z * z - 3 * x * x - 3 * y * y),
            -0.4570457994644658 * x * (4 * z * z - x * x - y * y), 1.445305721320277 * z * (x * x - y * y), -0.5900435899266435 * x * (x * x - 3 * y * y),
        ]
    return torch.stack(basis, -1) if basis else torch.zeros(len(towards), 0, device=towards.device)


def view_light(coefficients, towards):
    """[N, 3]: what spherical harmonics above the constant ([N, k, 3], k
    = 0, 3, 8 or 15 of them, as a trained splat has) add to a colour seen
    along `towards` ([N, 3], unit, from the camera to the Gaussian)."""
    basis = view_basis(towards, coefficients.shape[1])
    return (basis[:, :, None] * coefficients[:, : basis.shape[1]]).sum(1)


def even_out(fused, count, trained, views, between, K, width, height, rasterize, sigma, passes=2, ridge=0.01):
    """The last `count` Gaussians of `fused` (SHARP's) with the trained
    splat's tone from every camera in `views`: [count, 1 + k, 3], their
    colours as load_splat() has them, changed, and what was measured.

    From each camera the fused splat and the trained one are rendered, and
    the difference, smoothed over `sigma` pixels where SHARP shows, is what
    SHARP's Gaussians there show too dark or too bright in the large from
    that side (divided by how much of the picture there is theirs: the
    trained splat's haze in front of them is not theirs to correct). Each
    Gaussian then has one such number from every camera that sees it, and
    takes the constant and the harmonics that fit them best (least
    squares; `ridge` keeps what the cameras don't pin down, the change
    with height when they are all on one ring, near nothing). What is
    finer than `sigma` stays SHARP's own. `between`: cameras the fit
    doesn't use, to measure it on."""
    import torch

    device = fused["means"].device
    first = len(fused["means"]) - count
    means = fused["means"][first:]
    colors = fused["colors"].clone()
    k = view_basis(means[:1], colors.shape[1] - 1).shape[1]
    theirs = torch.zeros(len(fused["means"]), 1, device=device)
    theirs[first:] = 1
    taps = torch.arange(-int(3 * sigma), int(3 * sigma) + 1, device=device, dtype=torch.float32)
    kernel = torch.exp(-(taps**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    blur = lambda x: torch.nn.functional.conv2d(torch.nn.functional.conv2d(x[None, None], kernel[None, None, None, :], padding=(0, len(taps) // 2)), kernel[None, None, :, None], padding=(len(taps) // 2, 0))[0, 0]
    f, cx, cy = float(K[0, 0]), float(K[0, 2]), float(K[1, 2])

    def look(w2c):
        """What the fused splat is off by in the large, where SHARP shows,
        from one camera; and SHARP's Gaussians it sees, with their pixels."""
        now = dict(fused, colors=colors)
        want, have = shoot(trained, w2c, K, width, height, rasterize), shoot(now, w2c, K, width, height, rasterize)
        depth, alpha, share = depth_map(now, w2c, K, width, height, rasterize, extra=theirs)
        _, alpha_trained = depth_map(trained, w2c, K, width, height, rasterize)
        share = share[..., 0] * alpha
        there = ((alpha_trained > 0.9) & (alpha > 0.9) & (share > 0.5)).float()
        known = blur(there).clamp_min(1e-6)
        off = torch.stack([blur((want - have)[..., c] * there) for c in range(3)], -1) / known[..., None]
        gain = blur(share * there) / known
        R, t = torch.as_tensor(w2c[:3, :3], dtype=torch.float32, device=device), torch.as_tensor(w2c[:3, 3], dtype=torch.float32, device=device)
        cam = means @ R.T + t
        z = cam[:, 2]
        u = torch.round(cam[:, 0] / z.clamp_min(1e-9) * f + cx - 0.5).long()
        v = torch.round(cam[:, 1] / z.clamp_min(1e-9) * f + cy - 0.5).long()
        inside = (z > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        u, v = u.clamp(0, width - 1), v.clamp(0, height - 1)
        visible = inside & (there[v, u] > 0) & ((depth[v, u] / z.clamp_min(1e-9) - 1).abs() < 0.02)
        towards = torch.nn.functional.normalize(means + R.T @ t, dim=-1)  # from the camera, at -R.T @ t, to the Gaussian
        return off, gain, there, u, v, visible, towards

    def measure(cameras):
        """How far off the fused splat is in the large, where SHARP shows:
        on average over the cameras, and from the worst of them."""
        each = []
        for w2c in cameras:
            off, _, there, *_ = look(w2c)
            if float(there.sum()) > 0:
                each.append(float((off.abs().mean(-1) * there).sum() / there.sum()))
        return (sum(each) / len(each), max(each)) if each else (0.0, 0.0)

    before, before_between = measure(views), measure(between)
    seen_from = torch.zeros(count, device=device)
    for _ in range(passes):
        A = torch.zeros(count, 1 + k, 1 + k, device=device, dtype=torch.float64)
        b = torch.zeros(count, 1 + k, 3, device=device, dtype=torch.float64)
        seen_from = torch.zeros(count, device=device)
        for w2c in views:
            off, gain, _, u, v, visible, towards = look(w2c)
            basis = (torch.cat([torch.ones(count, 1, device=device), view_basis(towards, k)], 1) * visible[:, None]).double()
            wanted = (off / gain.clamp_min(0.5)[..., None])[v, u].clamp(-0.25, 0.25).double()
            A += basis[:, :, None] * basis[:, None, :]
            b += basis[:, :, None] * wanted[:, None, :]
            seen_from += visible.float()
        # The constant is free to go where the cameras agree; the harmonics are held near what they were.
        hold = torch.full((1 + k,), ridge, device=device, dtype=torch.float64)
        hold[0] = 1e-4
        A += torch.diag(hold)[None] * (seen_from.double()[:, None, None] + 1)
        change = torch.linalg.solve(A, b).float()
        colors[first:, 0] += change[:, 0] / C0
        colors[first:, 1 : 1 + k] += change[:, 1:]
    after, after_between = measure(views), measure(between)
    return colors[first:], dict(before=before, after=after, before_between=before_between, after_between=after_between, seen=int((seen_from > 0).sum()), harmonics=k)


def judge(fused, count, trained, views, K, width, height, rasterize, sigma, eyes=None, normals=None, apart=5.0, regions=None, score=True):
    """Which is nearer to the video where SHARP shows, the fused splat or
    the trained one alone: for each of the last `count` Gaussians of
    `fused` (SHARP's) a score from -1 (the trained splat alone) to 1 (the
    fused one), from how many cameras it was judged, what was measured, and
    where (for a second call, with `regions`, that only measures another
    fused splat in the same places).

    `views`: (world to camera, load) of frames of the video; load() gives
    the frame's picture ([H, W, 3], sRGB) and where the subject is in it,
    a little inside its outline ([H, W], bool). From each camera both
    splats are rendered and held against the frame; the two errors,
    summed over `sigma` pixels where SHARP shows, go to SHARP's Gaussians
    seen there. A Gaussian's own frame cannot judge it (SHARP made it
    from that picture: it is right there by construction), nor a camera
    within `apart` degrees of it (`eyes`: each Gaussian's own camera;
    `normals`: the surface it lies on, which a judging camera must see
    from the front). `score` off: only the measuring.

    What is measured, where SHARP shows, in all (`trained`, `fused`: the
    mean difference from the frame, of full brightness) and for each view
    (`views`: the same two, and `detail`: how much fine contrast each of
    the frame, the trained splat and the fused one has there, the mean
    step between neighbouring pixels)."""
    import torch

    device = fused["means"].device
    first = len(fused["means"]) - count
    means = fused["means"][first:]
    theirs = torch.zeros(len(fused["means"]), 1, device=device)
    theirs[first:] = 1
    taps = torch.arange(-int(3 * sigma), int(3 * sigma) + 1, device=device, dtype=torch.float32)
    kernel = torch.exp(-(taps**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    blur = lambda x: torch.nn.functional.conv2d(torch.nn.functional.conv2d(x[None, None], kernel[None, None, None, :], padding=(0, len(taps) // 2)), kernel[None, None, :, None], padding=(len(taps) // 2, 0))[0, 0]
    f, cx, cy = float(K[0, 0]), float(K[0, 2]), float(K[1, 2])
    gain, total, seen = (torch.zeros(count, device=device) for _ in range(3))
    off_trained = off_fused = pixels = 0.0
    kept, each = [], []

    def detail(image, where):
        grey = image.mean(-1)
        steps = (grey[:, 1:] - grey[:, :-1]).abs()[:-1] + (grey[1:] - grey[:-1]).abs()[:, :-1]
        return float((steps * where[:-1, :-1]).sum() / where[:-1, :-1].sum().clamp_min(1))

    for i, (w2c, load) in enumerate(views):
        picture, subject = load()
        shot_trained, shot_fused = shoot(trained, w2c, K, width, height, rasterize), shoot(fused, w2c, K, width, height, rasterize)
        err_trained = (shot_trained - picture).abs().mean(-1)
        err_fused = (shot_fused - picture).abs().mean(-1)
        if regions is not None:
            there = regions[i].to(device).float()
        else:
            depth, alpha, share = depth_map(fused, w2c, K, width, height, rasterize, extra=theirs)
            _, alpha_trained = depth_map(trained, w2c, K, width, height, rasterize)
            there = (subject & (alpha_trained > 0.9) & (alpha > 0.9) & (share[..., 0] * alpha > 0.2)).float()
            kept.append((there > 0).cpu())
        off_trained += float((err_trained * there).sum())
        off_fused += float((err_fused * there).sum())
        pixels += float(there.sum())
        each.append(dict(pixels=float(there.sum()), trained=float((err_trained * there).sum()), fused=float((err_fused * there).sum()), detail=[detail(image, there) for image in (picture, shot_trained, shot_fused)]))
        if regions is not None or not score or float(there.sum()) == 0:
            continue
        better, both = blur((err_trained - err_fused) * there), blur((err_trained + err_fused) * there)
        R, t = torch.as_tensor(w2c[:3, :3], dtype=torch.float32, device=device), torch.as_tensor(w2c[:3, 3], dtype=torch.float32, device=device)
        cam = means @ R.T + t
        z = cam[:, 2]
        u = torch.round(cam[:, 0] / z.clamp_min(1e-9) * f + cx - 0.5).long()
        v = torch.round(cam[:, 1] / z.clamp_min(1e-9) * f + cy - 0.5).long()
        inside = (z > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        u, v = u.clamp(0, width - 1), v.clamp(0, height - 1)
        to_eye = torch.nn.functional.normalize(-(R.T @ t) - means, dim=-1)
        cos = (normals * to_eye).sum(-1)
        own = (torch.nn.functional.normalize(eyes - means, dim=-1) * to_eye).sum(-1) >= math.cos(math.radians(apart))
        visible = inside & (there[v, u] > 0) & ((depth[v, u] / z.clamp_min(1e-9) - 1).abs() < 0.02) & (cos > 0.2) & ~own
        weight = cos.clamp_min(0) * visible
        gain += weight * better[v, u]
        total += weight * both[v, u]
        seen += visible.float()
    measured = dict(trained=off_trained / max(pixels, 1.0), fused=off_fused / max(pixels, 1.0), pixels=int(pixels), views=each)
    return gain / total.clamp_min(1e-6), seen, measured, kept


def write_ply(path, names, rows):
    header = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(rows)}\n" + "".join(f"property float {n}\n" for n in names) + "end_header\n"
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(np.ascontiguousarray(rows, "<f4").tobytes())


def flattened(covariance, normal, ray, thickness):
    """Each Gaussian ([N, 3, 3]) as a disc in the plane across `normal`,
    `thickness` thick: slid there along `ray`, the line of sight, so that
    from the camera it covers what it covered."""
    import torch

    eye = torch.eye(3, device=covariance.device)
    Q = eye - ray[:, :, None] * normal[:, None, :] / (normal * ray).sum(-1)[:, None, None]
    return Q @ covariance @ Q.transpose(1, 2) + thickness[:, None, None] ** 2 * normal[:, :, None] * normal[:, None, :]


def matrices_of(quats):
    """[N, 3, 3] from (w, x, y, z) rows."""
    import torch

    w, x, y, z = torch.nn.functional.normalize(quats, dim=-1).unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


def quats_of(R):
    """(w, x, y, z) rows from [N, 3, 3] rotations, numpy."""
    q = np.sqrt(np.maximum(0, np.stack([1 + R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2], 1 + R[:, 0, 0] - R[:, 1, 1] - R[:, 2, 2], 1 - R[:, 0, 0] + R[:, 1, 1] - R[:, 2, 2], 1 - R[:, 0, 0] - R[:, 1, 1] + R[:, 2, 2]], 1))) / 2
    # The largest component is the well-conditioned one: the others take their size from it.
    big = q.argmax(1)
    plus = lambda i, j: (R[:, i, j] + R[:, j, i]) / 4
    minus = lambda i, j: (R[:, i, j] - R[:, j, i]) / 4
    cases = [
        np.stack([q[:, 0], minus(2, 1) / q[:, 0].clip(1e-12), minus(0, 2) / q[:, 0].clip(1e-12), minus(1, 0) / q[:, 0].clip(1e-12)], 1),
        np.stack([minus(2, 1) / q[:, 1].clip(1e-12), q[:, 1], plus(0, 1) / q[:, 1].clip(1e-12), plus(0, 2) / q[:, 1].clip(1e-12)], 1),
        np.stack([minus(0, 2) / q[:, 2].clip(1e-12), plus(0, 1) / q[:, 2].clip(1e-12), q[:, 2], plus(1, 2) / q[:, 2].clip(1e-12)], 1),
        np.stack([minus(1, 0) / q[:, 3].clip(1e-12), plus(0, 2) / q[:, 3].clip(1e-12), plus(1, 2) / q[:, 3].clip(1e-12), q[:, 3]], 1),
    ]
    out = np.choose(big[:, None], cases)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def offset_between(a, b, mask, reach=3):
    """(dx, dy), pixels: how far picture `a` must move to lie on `b` where
    the mask is, searched over `reach` pixels each way and refined to a
    fraction of one; None when the best is at the edge of the search."""
    import torch

    ga, gb = a.mean(-1), b.mean(-1)
    m = mask.float().clone()
    m[:reach], m[-reach:], m[:, :reach], m[:, -reach:] = 0, 0, 0, 0
    errors = torch.zeros(2 * reach + 1, 2 * reach + 1)
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            errors[dy + reach, dx + reach] = float((((torch.roll(ga, (dy, dx), (0, 1)) - gb) ** 2) * m).sum() / m.sum().clamp_min(1))
    y, x = divmod(int(errors.argmin()), 2 * reach + 1)
    if not (0 < y < 2 * reach and 0 < x < 2 * reach):
        return None
    fine = lambda before, here, after: 0.5 * float(before - after) / max(float(before - 2 * here + after), 1e-12)
    return x - reach + fine(errors[y, x - 1], errors[y, x], errors[y, x + 1]), y - reach + fine(errors[y - 1, x], errors[y, x], errors[y + 1, x])


def mesh_scene(path):
    """A mesh ready for rays (Open3D), the length of its bounding box's
    diagonal, and whether it has an inside: all but a thousandth of its
    edges between two triangles. (Simplifying a mesh leaves a few that
    aren't; inside and outside are told by counting crossings along three
    rays, which a few such edges don't upset.)"""
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(path)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return scene, float(np.linalg.norm(mesh.get_max_bound() - mesh.get_min_bound())), len(mesh.get_non_manifold_edges(allow_boundary_edges=False)) <= 0.001 * len(mesh.triangles)


def triangles_of(path):
    """A mesh's triangles, numpy: [T, 3] their middles and [T, 3] their unit
    normals, pointing out of the mesh (the way most of them point away from
    its middle)."""
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(path)
    mesh.compute_triangle_normals()
    centres, normals = np.asarray(mesh.vertices)[np.asarray(mesh.triangles)].mean(1), np.asarray(mesh.triangle_normals)
    if np.median(((centres - (centres.min(0) + centres.max(0)) / 2) * normals).sum(1)) < 0:
        normals = -normals
    return centres.astype(np.float32), normals.astype(np.float32)


def mesh_view(scene, w2c, K, width, height, ids=False):
    """What a camera sees of a mesh, numpy: [H, W] the distance along the
    camera's axis (0 where the mesh isn't) and [H, W, 3] the surface's unit
    normals in the camera's frame, turned towards the camera. With `ids`,
    also [H, W] which triangle each pixel sees (-1 where none)."""
    import open3d as o3d

    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    rays = np.stack([(xs + 0.5 - K[0, 2]) / K[0, 0], (ys + 0.5 - K[1, 2]) / K[1, 1], np.ones_like(xs)], -1)
    R, t = np.asarray(w2c)[:3, :3], np.asarray(w2c)[:3, 3]
    origin = np.broadcast_to(-R.T @ t, rays.shape)
    hit = scene.cast_rays(o3d.core.Tensor(np.concatenate([origin, rays @ R], -1).astype(np.float32)))
    # The rays are one long along the camera's axis: their length to the hit is its depth.
    depth = hit["t_hit"].numpy()
    depth = np.where(np.isfinite(depth), depth, 0).astype(np.float32)
    normal = hit["primitive_normals"].numpy() @ R.T
    away = (normal * rays).sum(-1) > 0
    normal[away] = -normal[away]
    if ids:
        return depth, normal.astype(np.float32), np.where(depth > 0, hit["primitive_ids"].numpy().astype(np.int64), -1)
    return depth, normal.astype(np.float32)


# The settings the tests arrived at (docs/reports/tests), by name: what
# `fuse --preset <name>` stands for. A setting given beside it wins.
PRESETS = {
    "shell": (
        "SHARP as a thin shell over the trained splat, hard edges. With one frame, the cleanest result so far (test 11); with several, each frame one wide piece (test 14).",
        dict(side_on=0.4, lift=0.004),
    ),
    "gradient": (
        "Several frames, no edges: frames share where they overlap, SHARP thins out into the trained splat, and a frame has only what it looks at from the front. The best with eight frames (test 17; front-facing 0.9 since test 20, 0.7 before; --shine since test 25).",
        dict(side_on=0.4, lift=0.004, blend=0.1, facing=0.9, shine=True),
    ),
    "claim": (
        "As gradient, but the frames take turns in the order given: the first keeps all it holds, the next ones only what is left. For a subject with one side that matters most; give that frame first (test 17).",
        dict(side_on=0.4, lift=0.004, blend=0.1, facing=0.9, shine=True, claim=True),
    ),
}

# Every setting of `fuse`, by what it is about: (flag, fuse()'s argument, kind, what it does).
SETTINGS = {
    "Surface: where SHARP's Gaussians lie": [
        ("--mesh", "mesh", str, "A mesh of the trained splat (host/mesh.py) to wrap SHARP onto. Without it, the splat's own blurred depth; --blend, --facing and --claim need it."),
        ("--lift", "lift", float, "How far off the surface the shell lies, as a share of the subject's size. 0: no shell, SHARP takes the trained splat's place. Tested: 0.002, 0.004 (kept), 0.01."),
        ("--side-on", "side_on", float, "The least cosine between a surface and the frame's line of sight for SHARP to be kept there. 0.25 keeps to 76° from face-on, 0.4 (kept) to 66°."),
        ("--beyond", "beyond", float, "What lies farther than this share of the mesh's size from the mesh goes. 0.04."),
    ],
    "Clean-up: what of SHARP is thrown away": [
        ("--masks", "masks", str, "The folder of every frame's mask: what falls outside the subject's outline in other frames goes."),
        ("--outside", "outside", float, "In what share of the frames a Gaussian may fall outside the outline and stay. 0.1."),
        ("--edge", "edge", int, "Pixels: how far inside the frame's own outline SHARP is trusted, and the largest Gaussian kept. 4."),
        ("--hidden", "hidden", float, "SHARP's second layer: what lies behind its own front by more than this share of the distance goes. 0.01."),
        ("--spill", "spill", float, "How near the backdrop's colour a Gaussian must be to go, where the trained splat isn't that colour. 0.10."),
        ("--shine", "shine", bool, "SHARP's Gaussians change with the view as the trained splat does there: they take its spherical harmonics. A frame's colours are right from its own camera only, and leather, brighter from the side, showed a third darker from 45° round (tests 24, 25). In the presets with several frames."),
        ("--even", "even", int, "SHARP's Gaussians take the trained splat's tone from this many of the video's cameras round the subject, not from their own frame's alone: what the fused splat shows too dark or too bright in the large from each of them goes into their colours and into how these change with the view. 0: not at all."),
        ("--even-width", "even_width", float, "Over what share of the picture's width that is measured; what is finer stays SHARP's own. 0.01."),
        ("--winner", "winner", int, "SHARP stays only where it wins: the fused splat and the trained one alone are both held against this many of the video's own frames round the subject (never a Gaussian's own frame, nor one within 5° of it), and SHARP's Gaussians go where the trained splat alone is nearer to the video; the trained splat's that made way for them come back. 0: not at all. Needs the frames (--images). In no preset yet."),
        ("--winner-margin", "winner_margin", float, "By how much SHARP must win, from -1 to 1: the share of the two errors' sum by which the trained splat's is the larger. 0: at a tie half of SHARP stays; whole from 0.05 on, none under -0.05."),
        ("--winner-width", "winner_width", float, "Over what share of the picture's width the two errors are compared. 0.01."),
        ("--images", "images", str, "The folder of the video's frames, which --winner judges by."),
        ("--measure", "measure", int, "Only the measuring of --winner, by this many frames, and nothing thrown away: the trained splat's and the fused one's error against the video and their fine contrast, by how far round from SHARP's nearest frame."),
        ("--also", "also", str, "Other splats to measure in the same places, as name=file with commas between: what a training that went on from the fused splat (host/train_gsplat.py --start) made of it."),
        ("--tone", "tone", float, "What is kept takes the trained splat's tone again, over this share of the picture's width. 0: not at all. Tested 0.1 to 0.004: nothing to see, what is kept was within 2% already (test 23)."),
    ],
    "Several frames: which frame gives which part": [
        ("--blend", "blend", float, "A gradient instead of edges; its width. 0: hard edges. 0.1 (kept): edges fade over a fortieth of the picture's shorter side."),
        ("--facing", "facing", float, "A frame has only what it looks at from the front: the least cosine between its line of sight and the line from the middle of the subject out through the surface. 0: no limit. Tested: 0.5, 0.7 (pale patches and flecks from pieces seen too far from the side), 0.9 (kept: clean, but SHARP only in a belt at the cameras' height; test 20)."),
        ("--claim", "claim", bool, "The frames take turns in the order given instead of sharing."),
        ("--around", "around", bool, "--facing measured round the turntable's axis only: a frame has the strip of the subject in front of it, top to bottom, instead of a patch at its own height. The plain rule left SHARP on 5% and 9% of two busts' surfaces, as scattered patches (tests 27, 28). In no preset yet."),
    ],
    "Lining up: rarely worth touching": [
        ("--smooth", "smooth", float, "Over what share of the picture's width SHARP's depth is fitted to the surface: the surface's shape in the large, SHARP's in the small. 0.03."),
        ("--layers", "layers", int, "Into how many layers of depth that fit is split, so an ear and the head behind it are fitted apart. 12."),
        ("--reach", "reach", int, "Pixels by which the other frames' masks are widened before they carve. 6."),
        ("--front", "front", float, "Without --lift: how far behind SHARP's surface, as a share of the distance, the trained splat makes way. 0.03."),
    ],
}


def fuse_options(args):
    """`fuse`'s settings out of its arguments: (settings, the arguments left)."""
    known = {flag: (name, kind) for group in SETTINGS.values() for flag, name, kind, _ in group}
    options, given, left, i = {}, {}, [], 0
    while i < len(args):
        if args[i] == "--preset":
            if args[i + 1] not in PRESETS:
                raise SystemExit(f"--preset is one of: {', '.join(PRESETS)}")
            options.update(PRESETS[args[i + 1]][1])
            i += 2
        elif args[i].startswith("--no-") and known.get("--" + args[i][5:], (None, None))[1] is bool:
            given[known["--" + args[i][5:]][0]] = False  # a preset's switch, turned off
            i += 1
        elif args[i] in known:
            name, kind = known[args[i]]
            given[name] = True if kind is bool else kind(args[i + 1])
            i += 1 if kind is bool else 2
        else:
            left.append(args[i])
            i += 1
    return {**options, **given}, left


def presets_text():
    lines = ["Presets (fuse --preset <name>; a setting given beside it wins):", ""]
    for name, (what, settings) in PRESETS.items():
        flags = " ".join(flag if kind is bool else f"{flag} {settings[arg]}" for group in SETTINGS.values() for flag, arg, kind, _ in group if arg in settings)
        lines += [f"  {name}", f"      {what}", f"      = {flags}", ""]
    lines.append("Settings:")
    for group, entries in SETTINGS.items():
        lines += ["", f"  {group}"]
        for flag, _, kind, what in entries:
            lines.append(f"    {flag + ('' if kind is bool else ' <' + ('file' if kind is str else 'number') + '>'):<20} {what}")
    return "\n".join(lines)


def trained_of(folder, data):
    """The trained splat's file and its cameras, {a frame's name without its
    ending: world to camera}. `folder` is a training's --out folder (its last
    `splat_*.ply`, and `cameras_refined.json` when it trained with
    --pose-opt), the project's files as the training host keeps them
    (`splat.ply`), or a .ply itself. Without refined cameras beside the
    splat, the cameras are the dataset's own (`sparse/0`): the app's project
    keeps the refined ones there."""
    import train_gsplat as tg

    if os.path.isdir(folder):
        numbered = sorted(n for n in os.listdir(folder) if n.startswith("splat_") and n.endswith(".ply"))
        ply = os.path.join(folder, numbered[-1] if numbered else "splat.ply")
    else:
        ply, folder = folder, os.path.dirname(os.path.abspath(folder))
    refined = os.path.join(folder, "cameras_refined.json")
    if os.path.exists(refined):
        return ply, {os.path.splitext(c["name"])[0]: w2c_of(c["q"], c["t"]) for c in json.load(open(refined))["images"]}
    return ply, {os.path.splitext(name)[0]: w2c for name, _, w2c in tg.read_images(os.path.join(data, "sparse", "0", "images.bin"))}


def frames_round(cameras, count, front=None):
    """`count` of the frames, spread round the subject: the front one (the
    first of the video when none is named), then each time the frame whose
    camera is farthest in angle from every one taken so far: the back, the
    sides, what lies between. Which is also the order --claim takes them in."""
    stems = sorted(cameras)
    if front is None:
        front = stems[0]
    elif front not in cameras:
        same = [s for s in stems if s.lstrip("0") == os.path.splitext(str(front))[0].lstrip("0")]
        if not same:
            raise SystemExit(f"{front} is not a frame with a camera: they run from {stems[0]} to {stems[-1]}")
        front = same[0]
    centre = looked_at(cameras.values())
    towards = np.stack([-(cameras[s][:3, :3].T @ cameras[s][:3, 3]) - centre for s in stems])
    towards /= np.linalg.norm(towards, axis=1, keepdims=True).clip(1e-9)
    taken = [stems.index(front)]
    nearest = towards @ towards[taken[0]]  # the cosine to the nearest frame taken
    while len(taken) < min(count, len(stems)):
        taken.append(int(np.argmin(nearest)))
        nearest = np.maximum(nearest, towards @ towards[taken[-1]])
    return [stems[i] for i in taken]


def fuse(sharp_ply, mask_path, folder, out, data, masks=None, mesh=None, rasterize=None, device="cuda", smooth=0.03, edge=4, front=0.03, outside=0.1, reach=6, layers=12, side_on=0.25, beyond=0.04, lift=0.0, hidden=0.01, spill=0.10, blend=0.0, claim=False, facing=0.0, around=False, tone=0.0, shine=False, even=0, even_width=0.01, winner=0, winner_margin=0.0, winner_width=0.01, measure=0, also="", images=None, more=(), progress=None):
    import torch
    from PIL import Image

    import train_gsplat as tg

    if rasterize is None:
        from gsplat.rendering import rasterization as rasterize
    frames = [(sharp_ply, mask_path), *more]
    read_mask = lambda path: torch.from_numpy(np.asarray(Image.open(path).convert("L")) > 127).to(device)
    height, width = read_mask(mask_path).shape
    camera = next(iter(tg.read_cameras(os.path.join(data, "sparse", "0", "cameras.bin")).values()))
    f = camera["fx"] * width / camera["width"]
    K = np.array([[f, 0, camera["cx"] * width / camera["width"]], [0, f, camera["cy"] * height / camera["height"]], [0, 0, 1]])
    trained_path, cameras = trained_of(folder, data)
    own = read_ply(trained_path)
    names = list(own)

    def pixels(means, K):
        """Each point's pixel in the frame, and whether it has one."""
        z = means[:, 2]
        u = torch.round(means[:, 0] / z.clamp_min(1e-9) * K[0, 0] + K[0, 2] - 0.5).long()
        v = torch.round(means[:, 1] / z.clamp_min(1e-9) * K[1, 1] + K[1, 2] - 0.5).long()
        inside = (z > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        return u.clamp(0, width - 1), v.clamp(0, height - 1), inside

    with torch.no_grad():
        trained = load_splat(trained_path, device, linear=False)
        scene = extent = closed = None
        if mesh:
            scene, extent, closed = mesh_scene(mesh)
            rise = lift * extent
        else:
            spread = torch.quantile(trained["means"][:: max(1, len(trained["means"]) // 200_000)], torch.tensor([0.01, 0.99], device=device), dim=0)
            rise = lift * float((spread[1] - spread[0]).norm())

        # Every frame's mask, from its own camera: what lies outside the
        # subject's outline (a few pixels wider) in too many of them is
        # in neither splat's subject.
        wide = []
        if masks:
            for name, m in sorted(cameras.items()):
                if os.path.exists(os.path.join(masks, name + ".png")):
                    wide.append((torch.nn.functional.max_pool2d(read_mask(os.path.join(masks, name + ".png")).float()[None, None], 2 * reach + 1, stride=1, padding=reach)[0, 0] > 0.5, m))

        def carve(points):
            misses = torch.zeros(len(points), device=device)
            for outline, m in wide:
                Rm, tm = torch.as_tensor(m[:3, :3], dtype=torch.float32, device=device), torch.as_tensor(m[:3, 3], dtype=torch.float32, device=device)
                pu, pv, p_inside = pixels(points @ Rm.T + tm, torch.as_tensor(K, device=device))
                misses += (~(p_inside & outline[pv, pu])).float()
            return misses > outside * max(1, len(wide))

        # And the mesh itself: SHARP's Gaussians belong on it, and the
        # trained splat's own not far outside it (fur and whiskers are;
        # haze in a hollow that every outline covers isn't).
        far_off = lambda points, both_sides: torch.zeros(len(points), dtype=torch.bool, device=device)
        if mesh:
            import open3d as o3d

            distance_to = (lambda q: scene.compute_signed_distance(q, nsamples=3)) if closed else scene.compute_distance
            away = lambda points: torch.from_numpy(distance_to(o3d.core.Tensor(points.cpu().numpy().astype(np.float32))).numpy()).to(device)
            far_off = lambda points, both_sides: (away(points).abs() if both_sides else away(points)) > beyond * extent if (both_sides or closed) else torch.zeros(len(points), dtype=torch.bool, device=device)
        gone = carve(trained["means"])
        if masks:
            note(f"fuse: {len(wide)} frames' masks carve away {int(gone.sum()):,} of the trained splat's {len(gone):,} Gaussians")
        if mesh:
            off_own = far_off(trained["means"], False)
            note(f"fuse: {int((off_own & ~gone).sum()):,} more are over {100 * beyond:.0f}% of the mesh's size outside it" + ("" if closed else " (the mesh has no inside to speak of: the trained splat's are left alone)"))
            gone = gone | off_own

        def wrap(sharp_ply, mask_path):
            """SHARP's Gaussians of one frame that stay, wrapped onto the
            surface, in the trained splat's frame."""
            stem = os.path.splitext(os.path.basename(mask_path))[0]
            mask = read_mask(mask_path)
            w2c = cameras[stem]
            sharp = load_splat(sharp_ply, device, linear=True)
            # SHARP's camera looks through the middle of its photo; the frame's
            # needn't. And the two pictures of the frame, SHARP's and the
            # trained splat's from its refined camera, are laid on each other:
            # SHARP's Gaussians move as many pixels as its picture is off.
            sharp["means"][:, 0] += sharp["means"][:, 2] * (width / 2 - K[0, 2]) / f
            sharp["means"][:, 1] += sharp["means"][:, 2] * (height / 2 - K[1, 2]) / f
            seen_trained, seen_sharp = shoot(trained, w2c, K, width, height, rasterize), shoot(sharp, np.eye(4), K, width, height, rasterize)
            moved = offset_between(seen_sharp, seen_trained, mask)
            if moved and max(abs(moved[0]), abs(moved[1])) > 0.05:
                sharp["means"][:, 0] += sharp["means"][:, 2] * moved[0] / f
                sharp["means"][:, 1] += sharp["means"][:, 2] * moved[1] / f
                seen_sharp = shoot(sharp, np.eye(4), K, width, height, rasterize)
            note(f"fuse {stem}: SHARP's picture of the frame " + (f"lies {moved[0]:+.2f}, {moved[1]:+.2f} pixels from the trained splat's, and is moved onto it" if moved else "is more than 2 pixels from the trained splat's: left where it is"))
            depth_trained, alpha_trained = depth_map(trained, w2c, K, width, height, rasterize)
            depth_sharp, alpha_sharp = depth_map(sharp, np.eye(4), K, width, height, rasterize)
            # The surface SHARP is wrapped onto: the trained splat's blended
            # depth or, with a mesh of it, the mesh this camera sees, which has
            # an edge where an ear ends and the splat's depth has a blur.
            target, known, normal_mesh, triangle = depth_trained, alpha_trained > 0.5, None, None
            if mesh:
                depth_mesh, normal_mesh, triangle = (torch.from_numpy(a).to(device) for a in mesh_view(scene, w2c, K, width, height, ids=True))
                target, known = torch.where(depth_mesh > 0, depth_mesh, depth_trained), known | (depth_mesh > 0)
                note(f"fuse {stem}: the mesh covers {100 * float(((depth_mesh > 0) & mask).sum() / mask.sum().clamp_min(1)):.1f}% of the subject in this frame; where both are, it lies {100 * float((depth_mesh / depth_trained.clamp_min(1e-9) - 1).abs()[(depth_mesh > 0) & mask & (alpha_trained > 0.5)].median()):.2f}% of the distance from the splat's own depth (median)")
            # Where both splats show the subject: how much farther the trained
            # splat's surface is than SHARP's, in the trained splat's units.
            both = (mask & known & (alpha_sharp > 0.5)).float()
            surface = target
            if lift > 0:
                # A shell a little off the surface for SHARP to lie on, the
                # trained splat staying underneath: as far along each line of
                # sight as takes it `rise` from the surface.
                slant = normals_from_depth(target, f, K[0, 2], K[1, 2])[1]
                if mesh:
                    ys, xs = torch.meshgrid(torch.arange(height, device=device, dtype=torch.float32), torch.arange(width, device=device, dtype=torch.float32), indexing="ij")
                    sight = torch.nn.functional.normalize(torch.stack([(xs + 0.5 - K[0, 2]) / f, (ys + 0.5 - K[1, 2]) / f, torch.ones_like(xs)], -1), dim=-1)
                    slant = torch.where(depth_mesh > 0, -(normal_mesh * sight).sum(-1), slant)
                target = target - rise / slant.clamp_min(0.3)
            ratio = target / depth_sharp.clamp_min(1e-9)
            middle = float(ratio[both > 0].median())
            # Smoothed over a few percent of the picture, counting only where it
            # is known: the trained splat's shape in the large, SHARP's in the small.
            sigma = max(1.0, smooth * width)
            taps = torch.arange(-int(3 * sigma), int(3 * sigma) + 1, device=device, dtype=torch.float32)
            kernel = torch.exp(-taps**2 / (2 * sigma**2))
            kernel = kernel / kernel.sum()
            blur = lambda x: torch.nn.functional.conv2d(torch.nn.functional.conv2d(x[None, None], kernel[None, None, None, :], padding=(0, len(taps) // 2)), kernel[None, None, :, None], padding=(len(taps) // 2, 0))[0, 0]
            weight = blur(both)
            smoothed = torch.where(weight > 1e-3, blur(ratio * both) / weight.clamp_min(1e-6), torch.full_like(ratio, middle))
            # ... and within layers of the trained depth only: an ear and the
            # head behind it are neighbours in the picture and not in space,
            # and SHARP's guess of the gap between them needn't be the splat's.
            if int(both.sum()) < 16:
                note(f"fuse {stem}: SHARP's splat and the trained one show nothing of the subject in common in this frame: it is left out")
                return None
            low, high = torch.quantile(target[both > 0][:: max(1, int(both.sum()) // 200_000)], torch.tensor([0.01, 0.99], device=device))
            level = ((target - low) / (high - low).clamp_min(1e-9)).clamp(0, 1) * (layers - 1)
            top, bottom = torch.zeros_like(ratio), torch.zeros_like(ratio)
            for layer in range(layers):
                share = (1 - (level - layer).abs()).clamp_min(0)
                top += share * blur(ratio * share * both)
                bottom += share * blur(share * both)
            smoothed = torch.where(bottom > 1e-3, top / bottom.clamp_min(1e-6), smoothed)
            relief = (ratio / smoothed)[both > 0]
            # The same for colour: SHARP's has the one frame's light, the trained
            # splat's the whole video's. SHARP keeps its detail and takes the
            # trained splat's tone, a few percent of the picture at a time.
            fitted = torch.stack([torch.where(weight > 1e-3, blur(seen_trained[..., c] * both) / blur(seen_sharp[..., c] * both).clamp_min(1e-4), torch.ones_like(weight)) for c in range(3)], -1).clamp(0.6, 1.6)
            note(f"fuse {stem}: SHARP's colours × {', '.join(f'{float(fitted[..., c][both > 0].mean()):.3f}' for c in range(3))} (red, green, blue, on average; from {float(fitted[both > 0].min()):.2f} to {float(fitted[both > 0].max()):.2f}) to match the trained splat's")
            note(f"fuse {stem}: SHARP's depths × {middle:.4f} reach the trained splat; before wrapping its shape is off by {100 * float((ratio[both > 0] / middle - 1).abs().median()):.1f}% of the distance (median), after by {100 * float((relief - 1).abs().median()):.2f}%")

            # SHARP's Gaussians on the subject, a few pixels in from its outline
            # (at the outline they hang between the subject and the backdrop).
            shrunk = lambda r: -torch.nn.functional.max_pool2d(-mask.float()[None, None], 2 * r + 1, stride=1, padding=r)[0, 0] > 0.5
            inner = shrunk(edge)
            u, v, inside = pixels(sharp["means"], torch.as_tensor(K, device=device))
            on_subject = inside & inner[v, u] & (weight[v, u] > 1e-3)
            # Not the ones that are nearly transparent, nor those whose own
            # extent (two standard deviations, in pixels) reaches the outline
            # or is larger than any detail of a photo: SHARP's smears.
            radius = 2 * sharp["scales"].max(-1).values / sharp["means"][:, 2].clamp_min(1e-9) * f
            fits = radius <= edge
            for r in (8, 16, 32):
                fits = fits | ((radius <= r) & shrunk(r)[v, u])
            solid = sharp["opacities"] > 0.05
            # SHARP makes two Gaussians a pixel: the second lies behind what the
            # frame shows, its guess at what is hidden, often in the backdrop's
            # colour. Only the ones at SHARP's own front stay ...
            in_front = sharp["means"][:, 2] <= depth_sharp[v, u] * (1 + hidden)
            # ... and none that has the backdrop's colour (what the frame shows
            # well outside the mask) where the trained splat, which never saw
            # the backdrop, hasn't.
            away_from_subject = torch.nn.functional.max_pool2d(mask.float()[None, None], 41, stride=1, padding=20)[0, 0] < 0.5
            own_colour = torch.ones_like(solid)
            if int(away_from_subject.sum()) > 100:
                backdrop = seen_sharp[away_from_subject].median(0).values
                like_backdrop = (to_srgb(sharp["colors"]) - backdrop).norm(dim=-1)
                own_colour = ~((like_backdrop < spill) & ((seen_trained[v, u] - backdrop).norm(dim=-1) - like_backdrop > 0.6 * spill))
            # Nor those that, wrapped, still aren't on the trained surface: by
            # a few times what the wrapping leaves of the two shapes' difference.
            slack = max(0.005, 4 * float((relief - 1).abs().median()))
            on_surface = ((sharp["means"][:, 2] * smoothed[v, u]) / target[v, u].clamp_min(1e-9) - 1).abs() < slack
            # Nor those on a surface this frame sees from nearly side-on: there
            # SHARP has little to go by, and at the rim of an ear the "surface"
            # is its stretch to whatever lies behind. The surface is SHARP's
            # own, wrapped, a little smoothed.
            fine = torch.exp(-torch.arange(-4, 5, device=device, dtype=torch.float32) ** 2 / (2 * 1.5**2))
            fine = fine / fine.sum()
            soften = lambda x: torch.nn.functional.conv2d(torch.nn.functional.conv2d(x[None, None], fine[None, None, None, :], padding=(0, 4)), fine[None, None, :, None], padding=(4, 0))[0, 0]
            shown = (alpha_sharp > 0.5).float()
            wrapped_depth = depth_sharp * smoothed
            normal, facing = normals_from_depth(soften(wrapped_depth * shown) / soften(shown).clamp_min(1e-6), f, K[0, 2], K[1, 2])
            face_on = facing[v, u] >= side_on
            if mesh:
                # The mesh knows the surface's direction from every frame, not
                # from SHARP's one: the Gaussians lie flat on the mesh.
                towards = torch.nn.functional.normalize(sharp["means"], dim=-1)
                on_mesh = (depth_mesh > 0)[v, u]
                lie = torch.where(on_mesh[:, None], normal_mesh[v, u], normal[v, u])
                face_on = face_on & (~on_mesh | (-(lie * towards).sum(-1) >= side_on))
            else:
                lie = normal[v, u]
            keep = on_subject & fits & solid & on_surface & face_on & in_front & own_colour
            count = lambda m: f"{int((on_subject & ~m).sum()):,}"
            note(f"fuse {stem}: of SHARP's {int(on_subject.sum()):,} Gaussians on the subject, dropped as too large or over the outline {count(fits)}, nearly transparent {count(solid)}, more than {100 * slack:.2f}% of the distance off the trained surface {count(on_surface)}, on a surface seen from the side {count(face_on)}, behind SHARP's own front {count(in_front)}, backdrop-coloured where the trained splat isn't {count(own_colour)}")
            k = smoothed[v, u][keep]
            R, t = torch.as_tensor(w2c[:3, :3], dtype=torch.float32, device=device), torch.as_tensor(w2c[:3, 3], dtype=torch.float32, device=device)
            # Along its ray, and as much larger as it is farther: the frame's
            # own view of it doesn't change.
            placed = sharp["means"][keep] * k[:, None]
            means = (placed - t) @ R
            # Laid flat on the surface, a tenth as thick as it is wide.
            size = sharp["scales"][keep] * k[:, None]
            turn = matrices_of(sharp["quats"][keep])
            covariance = flattened(turn @ torch.diag_embed(size**2) @ turn.transpose(1, 2), lie[keep], torch.nn.functional.normalize(placed, dim=-1), 0.1 * size.mean(-1))
            spread, axes = torch.linalg.eigh(covariance.double())
            axes[:, :, 0] *= torch.sign(torch.linalg.det(axes))[:, None]
            scales = torch.log(spread.clamp_min(1e-20).sqrt()).float()
            axes = (R.double().T @ axes).cpu().numpy()  # in the trained splat's frame

            carved = carve(means) if masks else torch.zeros(len(means), dtype=torch.bool, device=device)
            off = far_off(means, True)
            if masks or mesh:
                note(f"fuse {stem}: the frames' masks carve away {int(carved.sum()):,} more of SHARP's Gaussians" + (f", and {int((off & ~carved).sum()):,} are over {100 * beyond:.0f}% of the mesh's size from it" if mesh else ""))
            stay = ~(carved | off)
            keep[keep.clone()] = stay
            raw = read_ply(sharp_ply)
            keep_np = keep.cpu().numpy()
            dc, opacity = np.stack([raw[f"f_dc_{i}"][keep_np] for i in range(3)], 1), raw["opacity"][keep_np]
            tint = fitted[v, u][keep]
            if tone > 0 and int(keep.sum()):
                # What is kept is not all of SHARP's picture: the large, faint
                # and floating Gaussians that went carry light of their own
                # (the gloss of leather: without them it shows a fifth darker,
                # test 22). So what is kept is shown by itself, as it will lie
                # in the fused splat, and takes the trained splat's tone again,
                # over a finer scale: SHARP's detail, the trained splat's light.
                colour = torch.from_numpy(np.clip((dc * C0 + 0.5), 0, 1).astype(np.float32)).to(device) * tint
                kept = dict(means=means[stay], quats=torch.from_numpy(quats_of(axes[stay.cpu().numpy()]).astype(np.float32)).to(device), scales=torch.exp(scales[stay]), opacities=torch.sigmoid(torch.from_numpy(opacity.astype(np.float32)).to(device)))
                _, shows, own_light = depth_map(kept, w2c, K, width, height, rasterize, extra=colour.clamp(0, 1))
                there = ((shows > 0.5) & mask).float()
                fine_sigma = max(1.0, tone * width)
                fine_taps = torch.arange(-int(3 * fine_sigma), int(3 * fine_sigma) + 1, device=device, dtype=torch.float32)
                fine_kernel = torch.exp(-fine_taps**2 / (2 * fine_sigma**2))
                fine_kernel = fine_kernel / fine_kernel.sum()
                finely = lambda x: torch.nn.functional.conv2d(torch.nn.functional.conv2d(x[None, None], fine_kernel[None, None, None, :], padding=(0, len(fine_taps) // 2)), fine_kernel[None, None, :, None], padding=(len(fine_taps) // 2, 0))[0, 0]
                known = finely(there)
                again = torch.stack([torch.where(known > 1e-3, finely(seen_trained[..., c] * there) / finely(own_light[..., c] * there).clamp_min(1e-4), torch.ones_like(known)) for c in range(3)], -1).clamp(0.5, 2.0)
                if int(there.sum()):
                    grey = again.mean(-1)[there > 0]
                    note(f"fuse {stem}: what is kept of SHARP shows the subject {float((own_light.mean(-1) * there).sum() / (seen_trained.mean(-1) * there).sum().clamp_min(1e-6)):.3f} times as bright as the trained splat does; its colours × {float(grey.mean()):.3f} on average (a tenth of the picture under {float(torch.quantile(grey[:: max(1, len(grey) // 200000)], 0.1)):.2f}, a tenth over {float(torch.quantile(grey[:: max(1, len(grey) // 200000)], 0.9)):.2f}), over {fine_sigma:.0f} pixels, to take the trained splat's tone again")
                tint = tint * again[v, u][keep]
            light = {}
            if shine and trained["colors"].shape[1] > 1 and int(keep.sum()):
                # SHARP's colours are one frame's: right from its camera,
                # and from no other where the surface shines (leather is
                # brighter from the side). The trained splat knows how each
                # bit of surface changes with the view: its harmonics above
                # the constant, blended as this frame sees them, go to
                # SHARP's Gaussians there, and their own colour is set so
                # that from this frame's camera nothing changes.
                k = trained["colors"].shape[1] - 1
                _, _, changing = depth_map(trained, w2c, K, width, height, rasterize, extra=trained["colors"][:, 1:, :].reshape(len(trained["colors"]), 3 * k))
                solid_there = (alpha_trained > 0.5).float()
                changing = torch.stack([soften(changing[..., c] * solid_there) for c in range(3 * k)], -1) / soften(solid_there).clamp_min(1e-6)[..., None]
                harmonics = changing[v, u][keep].reshape(-1, k, 3)
                eye = -(R.T @ t)
                from_here = view_light(harmonics, torch.nn.functional.normalize(means[stay] - eye, dim=-1))
                note(f"fuse {stem}: SHARP's Gaussians take the trained splat's {k} harmonics a colour; from this frame they add {float(from_here.mean()):+.3f} to a colour on average (a tenth under {float(torch.quantile(from_here.mean(-1)[:: max(1, len(from_here) // 200000)], 0.1)):+.3f}, a tenth over {float(torch.quantile(from_here.mean(-1)[:: max(1, len(from_here) // 200000)], 0.9)):+.3f}), which their own colour gives back")
                # As the file keeps them: each channel's coefficients together.
                light = dict(rest=harmonics.permute(0, 2, 1).reshape(-1, 3 * k).cpu().numpy(), shift=from_here.cpu().numpy())
            return dict(**light, 
                stem=stem, R=R, t=t, total=len(keep_np), means=means[stay], scales=scales[stay], axes=axes[stay.cpu().numpy()],
                normals=(lie[keep] @ R), u=u[keep], v=v[keep], tint=tint.cpu().numpy(),
                dc=dc, opacity=opacity,
                inner=inner, target=target, seen=surface, limit=target if lift > 0 else torch.maximum(depth_trained, surface) * (1 + front),
                triangle=triangle[v, u][keep] if triangle is not None else torch.full((int(keep.sum()),), -1, device=device),
            )

        parts = []
        for i, frame in enumerate(frames):
            part = wrap(*frame)
            if part is not None:
                parts.append(part)
            if progress:
                progress(i + 1, len(frames))
        if not parts:
            raise SystemExit("fuse: none of the frames could be laid on the trained splat")

        def cover(part):
            """Where in its frame a part's Gaussians are, a little widened."""
            covered = torch.zeros(height, width, device=device)
            covered[part["v"], part["u"]] = 1.0
            return torch.nn.functional.max_pool2d(covered[None, None], 5, stride=1, padding=2)[0, 0] > 0.5

        soft = bool(mesh) and (blend > 0 or claim or facing > 0)
        if soft:
            # A frame's hold on each triangle of the mesh, from 0 to 1: 1
            # well inside what the frame kept of it, falling to 0 at the
            # edge of that (over `blend` × a quarter of the picture's
            # shorter side, in pixels; without --blend it is 1 or 0). Then
            # either
            #   --claim: the frames take turns, in the order given. A frame
            #   takes what it holds of each triangle, and the next ones only
            #   what is left: what a frame has claimed, no later frame
            #   touches;
            #   or (--blend alone) each frame gets a share, more to the
            #   frame that looks at the triangle from straight outside:
            #   `blend` is also how much nearer to straight outside (a
            #   difference of cosines) leaves the other frame a tenth.
            # With --facing a frame holds only what it looks at from the
            # front: where the line from the middle of the subject through
            # the triangle points at the frame's camera within that cosine
            # (fading over `blend` more).
            # A Gaussian's opacity follows its frame's share of its
            # triangle, so where SHARP as a whole ends it thins out into the
            # trained splat instead of stopping.
            middle, faces_to = (torch.from_numpy(a).to(device) for a in triangles_of(mesh))
            # --around: both lines flattened into the plane the cameras go
            # round in, so only the angle round the turntable's axis counts.
            # The axis is that plane's normal, fitted to the cameras of the
            # frames given (three at least). On the axis itself (the top of
            # a head) nothing is in front of any frame, and no frame holds it.
            flat = lambda v: v
            if around and len(parts) >= 3:
                eyes = torch.stack([-(part["R"].T @ part["t"]) for part in parts])
                axis = torch.linalg.svd(eyes - eyes.mean(0)).Vh[-1]
                flat = lambda v: v - (v @ axis)[:, None] * axis
            outwards = torch.nn.functional.normalize(flat(middle - (middle.min(0).values + middle.max(0).values) / 2), dim=-1)
            fade = max(2, round(blend * min(width, height) / 4)) if blend > 0 else 0
            hold = torch.zeros(len(parts), len(middle), device=device)
            straight = torch.zeros(len(parts), len(middle), device=device)
            for i, part in enumerate(parts):
                eye = -(part["R"].T @ part["t"])
                cam = middle @ part["R"].T + part["t"]
                pu, pv, p_inside = pixels(cam, torch.as_tensor(K, device=device))
                reach_to = torch.nn.functional.max_pool2d(part["seen"][None, None], 3, stride=1, padding=1)[0, 0]
                to_camera = torch.nn.functional.normalize(eye - middle, dim=-1)
                # SHARP has a Gaussian every few pixels of the frame, not one a pixel: cover() closes the gaps.
                filled = cover(part).float()
                if fade:
                    # Half of the pixels around are covered at the edge, all of them `fade` pixels inside it.
                    inside = ((torch.nn.functional.avg_pool2d(filled[None, None], 2 * fade + 1, stride=1, padding=fade, count_include_pad=True)[0, 0] - 0.5) * 2).clamp(0, 1) * filled
                    inside = inside * inside * (3 - 2 * inside)
                else:
                    inside = filled
                has = p_inside & (cam[:, 2] <= reach_to[pv, pu] + 0.01 * extent) & ((faces_to * to_camera).sum(-1) > 0.1)
                straight[i] = (outwards * torch.nn.functional.normalize(flat(eye - middle), dim=-1)).sum(-1)
                hold[i, has] = inside[pv, pu][has]
                if facing > 0:
                    # Only what the frame looks at from the front: scraps of a frame far to the side, filling
                    # small holes in another's piece, look worse there than the trained splat underneath.
                    # The edge of that fades over `blend` of the cosine, and over no more than half of what the
                    # rule leaves (0.9 leaves 0.1): a piece is whole in its middle however strict the rule.
                    front_on = ((straight[i] - facing) / min(blend, (1 - facing) / 2)).clamp(0, 1) if fade else (straight[i] >= facing).float()
                    hold[i] = hold[i] * front_on * front_on * (3 - 2 * front_on)
            if claim:
                share, left = torch.zeros_like(hold), torch.ones(len(middle), device=device)
                for i in range(len(parts)):
                    share[i] = hold[i] * left
                    left = left * (1 - hold[i])
            else:
                share = torch.softmax(torch.where(hold > 0, straight * (math.log(9) / max(blend, 1e-3)) + torch.log(hold.clamp_min(1e-6)), torch.full_like(hold, -1e9)), 0) * (hold > 0)
                share = share * hold.amax(0)
            total = share.sum(0)
            note(f"fuse: {int((hold > 0).any(0).sum()):,} of the mesh's {len(middle):,} triangles carry SHARP ({'the frames claim them in turn' if claim else 'shared by how straight each frame looks at them'}{', measured round the axis' if around and len(parts) >= 3 else ''}; edges fade over {fade} pixels); on {int(((share > 0.1).sum(0) > 1).sum()):,} two frames or more blend, and on {int(((total > 0.02) & (total < 0.98)).sum()):,} SHARP thins out into the trained splat")
            for i, part in enumerate(parts):
                on_mesh = part["triangle"] >= 0
                tri = part["triangle"].clamp_min(0)
                weight = torch.where(on_mesh, share[i, tri], torch.ones(len(tri), device=device))
                stay = weight >= 0.02
                note(f"fuse {part['stem']}: {int((~stay).sum()):,} of its {len(stay):,} Gaussians are left to other frames, {int((stay & (weight < 0.98)).sum()):,} are shared or thinned")
                stay_np = stay.cpu().numpy()
                for key in ("means", "scales", "normals", "u", "v", "triangle"):
                    part[key] = part[key][stay]
                for key in ("axes", "tint", "dc", "opacity", "rest", "shift"):
                    if key not in part:
                        continue
                    part[key] = part[key][stay_np]
                # A share w of a Gaussian's opacity a: 1 - (1 - a)^w, so that shares adding up to one cover as the whole would.
                part["weight"] = weight[stay]
                part["strength"] = torch.where(on_mesh, total[tri], torch.ones(len(tri), device=device))[stay].clamp(0, 1)
                alpha = 1 / (1 + np.exp(-part["opacity"].astype(np.float64)))
                thinned = np.clip(1 - (1 - alpha) ** part["weight"].cpu().numpy().astype(np.float64), 1e-6, 1 - 1e-6)
                part["opacity"] = np.log(thinned / (1 - thinned)).astype(np.float32)
        elif len(parts) > 1:
            # Each bit of surface from the frame that sees it most face-on:
            # a Gaussian goes when another frame has its own there, in view
            # (not behind something) and at a better angle.
            covers = [cover(part) for part in parts]
            centres = [-(part["R"].T @ part["t"]) for part in parts]
            # With a mesh the triangles decide, each for all the frames at
            # once: a triangle's Gaussians come from one frame, the one that
            # looks at it most nearly along the line from the middle of the
            # subject, among those that see it and have Gaussians around
            # it. That gives each frame one wide piece of the subject
            # instead of a patchwork: which way a crease of the mesh faces
            # changes from one triangle to the next, and so did the frame.
            owner = None
            if mesh:
                middle, faces_to = (torch.from_numpy(a).to(device) for a in triangles_of(mesh))
                outwards = torch.nn.functional.normalize(middle - (middle.min(0).values + middle.max(0).values) / 2, dim=-1)
                score = torch.full((len(parts), len(middle)), -2.0, device=device)
                for i, part in enumerate(parts):
                    cam = middle @ part["R"].T + part["t"]
                    pu, pv, p_inside = pixels(cam, torch.as_tensor(K, device=device))
                    # In sight: no farther than the mesh this frame sees there (or a pixel beside, the surface sloping within one).
                    reach_to = torch.nn.functional.max_pool2d(part["seen"][None, None], 3, stride=1, padding=1)[0, 0]
                    # A frame can have a triangle when it faces the frame (an
                    # ear is thinner than any margin of depth), and when the
                    # frame's Gaussians are all around it: at the ragged edge
                    # of what a frame kept, it would take a triangle and
                    # leave it bare.
                    to_camera = torch.nn.functional.normalize(centres[i] - middle, dim=-1)
                    # (SHARP has a Gaussian every few pixels of the frame, not one a pixel: covers[] closes the gaps first.)
                    solid = torch.nn.functional.avg_pool2d(covers[i].float()[None, None], 5, stride=1, padding=2)[0, 0] >= 0.6
                    has = p_inside & solid[pv, pu] & (cam[:, 2] <= reach_to[pv, pu] + 0.01 * extent) & ((faces_to * to_camera).sum(-1) > 0.1)
                    score[i, has] = (outwards * to_camera).sum(-1)[has]
                owner = score.argmax(0)
                note(f"fuse: {int((score > -2).any(0).sum()):,} of the mesh's {len(middle):,} triangles carry SHARP, each from the frame that looks at it most nearly from straight outside; {int(((score > -2).sum(0) > 1).sum()):,} were seen by more than one")
            for i, part in enumerate(parts):
                cos = lambda centre: (part["normals"] * torch.nn.functional.normalize(centre - part["means"], dim=-1)).sum(-1)
                mine, bettered = cos(centres[i]), torch.zeros(len(part["means"]), dtype=torch.bool, device=device)
                for j, other in enumerate(parts):
                    if j != i:
                        cam = part["means"] @ other["R"].T + other["t"]
                        pu, pv, p_inside = pixels(cam, torch.as_tensor(K, device=device))
                        in_view = p_inside & covers[j][pv, pu] & (cam[:, 2] <= other["target"][pv, pu] * 1.01)
                        bettered |= in_view & (cos(centres[j]) > mine)
                if owner is not None:
                    on_mesh = part["triangle"] >= 0
                    mine_to_keep = (owner[part["triangle"].clamp_min(0)] == i) | ~(score > -2).any(0)[part["triangle"].clamp_min(0)]
                    bettered = torch.where(on_mesh, ~mine_to_keep, bettered)
                part["bettered"] = bettered
            for part in parts:
                stay = ~part.pop("bettered")
                note(f"fuse {part['stem']}: {int((~stay).sum()):,} of its {len(stay):,} Gaussians give way to a frame that sees their surface more face-on")
                stay_np = stay.cpu().numpy()
                for key in ("means", "scales", "normals", "u", "v", "triangle"):
                    part[key] = part[key][stay]
                for key in ("axes", "tint", "dc", "opacity", "rest", "shift"):
                    if key not in part:
                        continue
                    part[key] = part[key][stay_np]

        # The trained splat's front surface as each frame sees it, which
        # SHARP's Gaussians take the place of where they cover it: under
        # the ones that were dropped, the trained splat stays. With a shell
        # (--lift) it stays under SHARP's too, but for what would reach
        # through the shell.
        # Where SHARP is there in part (shared out, or thinning out at its
        # edge) the two cross-fade: the trained splat's Gaussians keep the
        # share of their opacity that SHARP, all frames together, leaves.
        # Taking them away whole from under a SHARP that is not whole lets
        # the inside of the subject show through (test 20's dark band).
        def make_way(won=False):
            """Which of the trained splat's Gaussians go whole, and what
            share of its opacity each of the others keeps. `won`: after
            --winner, SHARP's hold counts by what was left of it."""
            replaced = torch.zeros_like(gone)
            left = torch.ones(len(gone), device=device)
            for part in parts:
                covered = cover(part)
                cam = trained["means"] @ part["R"].T + part["t"]
                tu, tv, t_inside = pixels(cam, torch.as_tensor(K, device=device))
                nearest = cam[:, 2] - trained["scales"].max(-1).values if lift > 0 else cam[:, 2]
                under = t_inside & covered[tv, tu] & (nearest <= part["limit"][tv, tu])
                if soft or won:
                    hold = part["strength"] if soft else torch.ones(len(part["u"]), device=device)
                    strength = torch.zeros(height, width, device=device)
                    strength[part["v"], part["u"]] = hold * part["win"] if won else hold
                    strength = torch.nn.functional.max_pool2d(strength[None, None], 5, stride=1, padding=2)[0, 0]
                    left = torch.where(under, torch.minimum(left, 1 - strength[tv, tu]), left)
                else:
                    replaced |= under
            if soft or won:
                replaced = left <= 0.02
                left = left.clamp_min(0.02)
            return replaced, left

        replaced, left = make_way()
        if soft:
            note(f"fuse: under SHARP {int((replaced & ~gone).sum()):,} of the trained splat's Gaussians make way whole, and {int(((left < 0.98) & ~replaced & ~gone).sum()):,} fade by what SHARP covers of them")
        if lift > 0:
            note(f"fuse: SHARP lies {rise:.4f} ({100 * lift:.1f}% of the subject's size) off the surface; the trained splat stays underneath but for the {int((replaced & ~gone).sum()):,} Gaussians that reach through")
        replaced = replaced | gone

    col = lambda name: names.index(name)
    sheets = []
    for part in parts:
        rows = np.zeros((len(part["means"]), len(names)), np.float32)
        rows[:, col("x") : col("x") + 3] = part["means"].cpu().numpy()
        for i in range(3):
            rows[:, col(f"f_dc_{i}")] = (np.clip((part["dc"][:, i] * C0 + 0.5) * part["tint"][:, i], 0, 1) - 0.5) / C0  # sRGB, as the trained splat's colours are
            if "shift" in part:
                rows[:, col(f"f_dc_{i}")] -= part["shift"][:, i] / C0  # from its own frame's camera the harmonics give it back
            rows[:, col(f"scale_{i}")] = part["scales"][:, i].cpu().numpy()
        if "rest" in part:
            for j in range(part["rest"].shape[1]):
                rows[:, col(f"f_rest_{j}")] = part["rest"][:, j]
        rows[:, col("opacity")] = part["opacity"]
        rows[:, col("rot_0") : col("rot_0") + 4] = quats_of(part["axes"])
        sheets.append(rows)
        note(f"fuse {part['stem']}: {len(rows):,} of SHARP's {part['total']:,} Gaussians are kept")
    share_of = lambda logit, w: (lambda thinned: np.log(thinned / (1 - thinned)))(np.clip(1 - (1 - 1 / (1 + np.exp(-logit.astype(np.float64)))) ** w, 1e-6, 1 - 1e-6))  # a share w of an opacity a: 1 - (1 - a)^w

    def put(replaced, left, fades):
        """sharp_wrapped.ply, sharp_frames.ply and fused.ply out of `sheets`: SHARP's rows, and the trained splat's."""
        rows = np.concatenate(sheets)
        os.makedirs(out, exist_ok=True)
        write_ply(os.path.join(out, "sharp_wrapped.ply"), names, rows)
        if len(parts) > 1:
            # Which frame each of them came from, as a splat to look at: one flat colour a frame.
            hues = np.array([[230, 60, 60], [240, 160, 40], [220, 220, 50], [70, 190, 70], [60, 200, 210], [70, 100, 230], [160, 80, 220], [230, 90, 180]], np.float32) / 255
            tinted = rows.copy()
            for name in names:
                if name.startswith("f_rest_"):
                    tinted[:, col(name)] = 0
            tinted[:, col("f_dc_0") : col("f_dc_0") + 3] = np.concatenate([np.broadcast_to((hues[k % len(hues)] - 0.5) / C0, (len(one), 3)) for k, one in enumerate(sheets)])
            write_ply(os.path.join(out, "sharp_frames.ply"), names, tinted)
        rest = np.stack([own[n] for n in names], 1)
        if parts and fades:
            share = left.cpu().numpy().astype(np.float64)
            rest[:, col("opacity")] = np.where(share < 0.98, share_of(rest[:, col("opacity")], share), rest[:, col("opacity")]).astype(np.float32)
        rest = rest[~replaced.cpu().numpy()]
        write_ply(os.path.join(out, "fused.ply"), names, np.concatenate([rest, rows]))
        return rows, rest

    rows, rest = put(replaced, left, soft)
    judged_by = winner if winner > 0 else measure
    if judged_by > 0 and len(rows):
        # Both splats against the video's own frames: to keep SHARP only where it wins (--winner), or only to measure (--measure).
        pictures = {}
        for n in sorted(os.listdir(images)) if images and os.path.isdir(images) else []:
            pictures.setdefault(os.path.splitext(n)[0], os.path.join(images, n))
        given = {part["stem"] for part in parts}
        judges = [name for name in sorted(cameras) if name in pictures and name not in given and (not masks or os.path.exists(os.path.join(masks, name + ".png")))]
        if not judges:
            note("fuse: --winner and --measure have no frame of the video to judge by (--images, with cameras, other than the frames SHARP was given): left out")
        else:
            step = max(1.0, len(judges) / judged_by)
            judges = [judges[int(i * step)] for i in range(min(judged_by, len(judges)))]

            def frame_of(name):
                def load():
                    picture = torch.from_numpy(np.asarray(Image.open(pictures[name]).convert("RGB").resize((width, height), Image.LANCZOS), np.float32) / 255).to(device)
                    subject = torch.ones(height, width, dtype=torch.bool, device=device)
                    if masks:
                        outline = torch.from_numpy(np.asarray(Image.open(os.path.join(masks, name + ".png")).convert("L").resize((width, height), Image.NEAREST)) > 127).to(device)
                        subject = -torch.nn.functional.max_pool2d(-outline.float()[None, None], 2 * edge + 1, stride=1, padding=edge)[0, 0] > 0.5
                    return picture, subject

                return cameras[name], load

            views = [frame_of(name) for name in judges]
            sigma = max(1.0, winner_width * width)
            with torch.no_grad():
                eyes = torch.cat([(-(part["R"].T @ part["t"])).expand(len(part["means"]), 3) for part in parts])
                lie = torch.cat([part["normals"] for part in parts])
                first = load_splat(os.path.join(out, "fused.ply"), device, linear=False)
                score, seen, before, regions = judge(first, len(rows), trained, views, K, width, height, rasterize, sigma, eyes, lie, score=winner > 0)
                # The same two errors by how far round from SHARP's nearest frame the judging camera is, SHARP's own
                # frames (0°, which judge nothing) among them: how far a frame's detail holds, as a number.
                theirs = [frame_of(stem) for stem in sorted(given) if stem in pictures]
                at_own, own_regions = judge(first, len(rows), trained, theirs, K, width, height, rasterize, sigma, score=False)[2:]
                centre = looked_at(cameras.values())
                towards = lambda m: (lambda d: d / max(np.linalg.norm(d), 1e-9))(-(m[:3, :3].T @ m[:3, 3]) - centre)
                turned = lambda m: min(math.degrees(math.acos(float(np.clip(towards(m) @ towards(cameras[stem]), -1, 1)))) for stem in given)
                bins = [("at SHARP's own frames", -1, 0.5), ("under 10° from one", 0.5, 10), ("10° to 20°", 10, 20), ("20° to 40°", 20, 40), ("over 40°", 40, 361)]
                angles = [turned(m) for m, _ in theirs + views]

                def by_angle(own, others, words):
                    profile = []
                    for label, low, high in bins:
                        inside = [one for angle, one in zip(angles, own["views"] + others["views"]) if low <= angle < high and one["pixels"] > 0]
                        if inside:
                            n = sum(one["pixels"] for one in inside)
                            fine = [sum(one["detail"][j] * one["pixels"] for one in inside) / n for j in range(3)]
                            profile.append(f"{label} ({len(inside)} frame{'s' if len(inside) > 1 else ''}): " + words(sum(one["trained"] for one in inside) / n, sum(one["fused"] for one in inside) / n, fine[1] / max(fine[0], 1e-9), fine[2] / max(fine[0], 1e-9)))
                    return "; ".join(profile)

                note("fuse: against the video by how far round from SHARP's nearest frame, where SHARP shows: " + by_angle(at_own, before, lambda off_t, off_f, fine_t, fine_f: f"the trained splat off by {off_t:.4f}, the fused by {off_f:.4f}; fine contrast, the frame's taken as 1: trained {fine_t:.2f}, fused {fine_f:.2f}"))
                # Other splats in the same places (--also): what a training that went on from the fused splat made of it.
                for one in [a for a in also.split(",") if a]:
                    label, _, path = one.rpartition("=")
                    if not os.path.exists(path):
                        note(f"fuse: --also has no file {path}: left out")
                        continue
                    other = load_splat(path, device, linear=False)
                    at_theirs = judge(other, len(rows), trained, theirs, K, width, height, rasterize, sigma, regions=own_regions, score=False)[2]
                    at_others = judge(other, len(rows), trained, views, K, width, height, rasterize, sigma, regions=regions, score=False)[2]
                    note(f"fuse: {(label or os.path.basename(path)).replace('-', ' ')}, in the same places: " + by_angle(at_theirs, at_others, lambda off_t, off_f, fine_t, fine_f: f"off by {off_f:.4f}, fine contrast {fine_f:.2f}"))
                    del other
            if winner > 0:
                with torch.no_grad():
                    x = ((score - winner_margin) / 0.1 + 0.5).clamp(0, 1)
                    won = torch.where(seen > 0, x * x * (3 - 2 * x), torch.ones_like(x))  # what no camera judged stays
                    start = 0
                    for part in parts:
                        part["win"] = won[start : start + len(part["means"])]
                        start += len(part["means"])
                    replaced, left = make_way(True)
                    replaced = replaced | gone
                shares, start = won.cpu().numpy().astype(np.float64), 0
                for k in range(len(sheets)):
                    w = shares[start : start + len(sheets[k])]
                    start += len(sheets[k])
                    sheets[k][:, col("opacity")] = share_of(sheets[k][:, col("opacity")], w).astype(np.float32)
                    sheets[k] = sheets[k][w >= 0.02]
                was = len(rows)
                rows, rest = put(replaced, left, True)
                with torch.no_grad():
                    after = judge(load_splat(os.path.join(out, "fused.ply"), device, linear=False), len(rows), trained, views, K, width, height, rasterize, sigma, regions=regions)[2] if len(rows) else before
                judged = seen > 0
                note(f"fuse: held against {len(views)} of the video's frames (none of them SHARP's own), over {sigma:.0f} pixels. Where SHARP showed, the trained splat alone was off the frames by {before['trained']:.4f} of full brightness on average and the fused splat by {before['fused']:.4f}; of SHARP's {was:,} Gaussians {int((judged & (won >= 0.98)).sum()):,} win and stay whole, {int((judged & (won >= 0.02) & (won < 0.98)).sum()):,} stay in part, {int((judged & (won < 0.02)).sum()):,} lose and go, and {int((~judged).sum()):,} no camera judged (they stay). After that the fused splat is off by {after['fused']:.4f} in the same places")
    if even > 0 and len(rows):
        # The fused splat as it is, seen from cameras all round, against
        # the trained one: SHARP's Gaussians take what is missing.
        ordered = [cameras[name] for name in sorted(cameras)]
        step = max(1.0, len(ordered) / even)
        views = [ordered[int(i * step)] for i in range(min(even, len(ordered)))]
        between = [ordered[int((i + 0.5) * step) % len(ordered)] for i in range(0, len(views), max(1, len(views) // 8))] if step >= 2 else []
        with torch.no_grad():
            changed, found = even_out(load_splat(os.path.join(out, "fused.ply"), device, linear=False), len(rows), trained, views, between, K, width, height, rasterize, max(1.0, even_width * width))
        changed = changed.cpu().numpy()
        k = (changed.shape[1] - 1) if any(n.startswith("f_rest_") for n in names) else 0
        for i in range(3):
            rows[:, col(f"f_dc_{i}")] = changed[:, 0, i]
            for j in range(k):
                rows[:, col(f"f_rest_{i * k + j}")] = changed[:, 1 + j, i]  # each channel's coefficients together
        write_ply(os.path.join(out, "sharp_wrapped.ply"), names, rows)
        write_ply(os.path.join(out, "fused.ply"), names, np.concatenate([rest, rows]))
        note(f"fuse: evened out from {len(views)} cameras round the subject, over {max(1.0, even_width * width):.0f} pixels ({found['seen']:,} of SHARP's {len(rows):,} Gaussians are seen from one at least; a constant and {found['harmonics']} harmonics a colour). Where SHARP shows, the fused splat was off the trained one in the large by {found['before'][0]:.4f} of full brightness on average (from the worst camera {found['before'][1]:.4f}), and is by {found['after'][0]:.4f} ({found['after'][1]:.4f})" + (f"; from {len(between)} cameras between those, {found['before_between'][0]:.4f} ({found['before_between'][1]:.4f}) before and {found['after_between'][0]:.4f} ({found['after_between'][1]:.4f}) after" if between else ""))
    note(f"fuse: {len(rows):,} of SHARP's Gaussians from {len(parts)} frame{'s' if len(parts) > 1 else ''}; {int(replaced.sum()):,} of the trained splat's {len(replaced):,} make way; fused.ply has {len(rest) + len(rows):,}")
    return dict(sharp=len(rows), trained=len(rest), gaussians=len(rest) + len(rows))


def sheet(frame, sharp_ply, out, runs, data, rasterize=None, device="cuda", tile=640, crop=720):
    import torch
    from PIL import Image, ImageDraw, ImageFont

    import train_gsplat as tg

    if rasterize is None:
        from gsplat.rendering import rasterization as rasterize
    try:
        font = ImageFont.load_default(size=22)
    except TypeError:
        font = ImageFont.load_default()
    os.makedirs(out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(frame))[0]
    photo = Image.open(frame).convert("RGB")
    width, height = photo.size
    picture = lambda image: Image.fromarray((image * 255).round().byte().cpu().numpy())

    camera = next(iter(tg.read_cameras(os.path.join(data, "sparse", "0", "cameras.bin")).values()))
    scale = width / camera["width"]
    K = np.array([[camera["fx"] * scale, 0, camera["cx"] * scale], [0, camera["fy"] * scale, camera["cy"] * scale], [0, 0, 1]])

    rows = []  # (label, {tilt: image})
    with torch.no_grad():
        sharp = load_splat(sharp_ply, device, linear=True)
        # SHARP's splat is in its photo's camera: the camera at the origin,
        # looking along +z. What it looks at: the Gaussians around the
        # middle of the picture, at their middle depth.
        m = sharp["means"]
        near = (m[:, 2] > 0) & ((m[:, 0] / m[:, 2]).abs() < 0.1 * width / K[0, 0]) & ((m[:, 1] / m[:, 2]).abs() < 0.1 * height / K[1, 1]) & (sharp["opacities"] > 0.5)
        pivot = np.array([0, 0, float(m[near if bool(near.any()) else m[:, 2] > 0, 2].median())])
        # SHARP's own intrinsics put the centre in the middle of the picture.
        K_sharp = np.array([[K[0, 0], 0, width / 2], [0, K[1, 1], height / 2], [0, 0, 1]])
        views = lambda splat, w2c, pivot, K: {
            **{deg: shoot(splat, swung(w2c, pivot, deg), K, width, height, rasterize) for deg in TILTS},
            **{("turn", deg): shoot(splat, swung(w2c, pivot, deg, sideways=True), K, width, height, rasterize) for deg in TURNS},
        }
        rows.append((f"SHARP, from this one frame ({m.shape[0]:,} Gaussians)", views(sharp, np.eye(4), pivot, K_sharp)))
        del sharp
        cameras = None
        for label, path in runs:
            if os.path.isdir(path):
                ply, cameras = trained_of(path, data)
                if stem not in cameras:
                    raise SystemExit(f"{stem} is not a training frame of {path}: it has {len(cameras)} others")
            elif cameras is None:
                raise SystemExit(f"{path}: a .ply needs a training's folder before it, for its cameras")
            else:
                ply = path
            splat = load_splat(ply, device, linear=False)
            rows.append((f"{label} ({splat['means'].shape[0]:,} Gaussians)", views(splat, cameras[stem], looked_at(cameras.values()), K)))
            del splat

    def write(name, cells, w, h, captions=()):
        """cells: rows of (label, PIL image or None); a caption per row goes
        along its lower edge."""
        page = Image.new("RGB", (w * max(len(r) for r in cells), h * len(cells)), (128, 128, 128))
        draw = ImageDraw.Draw(page)

        def text(x, y, words):
            draw.text((x + 1, y + 1), words, fill=(0, 0, 0), font=font)
            draw.text((x, y), words, fill=(255, 255, 255), font=font)

        for r, row in enumerate(cells):
            for c, (words, image) in enumerate(row):
                if image is not None:
                    page.paste(image, (c * w, r * h))
            for c, (words, image) in enumerate(row):
                text(c * w + 10, r * h + 8, words)
        for r, words in enumerate(captions):
            text(w + 10, (r + 1) * h - 34, words)
        page.save(os.path.join(out, name), quality=92)

    small = lambda image: image.resize((tile, round(tile * height / width)), Image.LANCZOS)
    name_of = lambda deg: "same angle" if deg == 0 else f"{abs(deg)}° {'higher' if deg > 0 else 'lower'}"
    write("tilts.jpg", [[(f"the video's frame ({stem})", small(photo))] + [(name_of(deg), small(picture(images[deg]))) for deg in TILTS] for label, images in rows], tile, round(tile * height / width), [label for label, _ in rows])

    side = lambda deg: f"{abs(deg)}° to the {'right' if deg > 0 else 'left'}"
    write("turns.jpg", [[(side(deg), small(picture(images[("turn", deg)]))) for deg in TURNS[:2]] + [("same angle", small(picture(images[0])))] + [(side(deg), small(picture(images[("turn", deg)]))) for deg in TURNS[2:]] for label, images in rows], tile, round(tile * height / width), [label for label, _ in rows])

    crop = min(crop, width, height)
    left, top = (width - crop) // 2, (height - crop) // 2
    cut = lambda image: image.crop((left, top, left + crop, top + crop))
    write(
        "detail.jpg",
        [[("the video's frame", cut(photo))] + [(label.split(" (")[0], cut(picture(images[0]))) for label, images in rows], [("15° higher: no frame of the video", None)] + [(label.split(" (")[0], cut(picture(images[15]))) for label, images in rows]],
        crop,
        crop,
    )
    print(f"sheets for frame {stem}: {', '.join(label for label, _ in rows)}")


def stage(argv, rasterize=None, device=None):
    """SHARP's detail on the project's trained splat, start to end, as a job
    of the training host: see the top of this file. `rasterize` and `device`
    are for tests without a GPU."""
    import argparse
    import subprocess

    import train_gsplat as tg

    given, rest = fuse_options(argv)
    parser = argparse.ArgumentParser(prog="sharp_fuse.py stage", description="SHARP's detail on the project's trained splat.")
    parser.add_argument("data", help="the project's files: images/, masks/, sparse/0 and splat.ply")
    parser.add_argument("--frames", type=int, default=8, help="how many frames SHARP is run on, spread round the subject")
    parser.add_argument("--front-frame", default=None, help="the frame that shows the subject's front (default: the first); --front is a setting of the fusion")
    parser.add_argument("--splat", default=None, help="the trained splat (default: <data>/splat.ply)")
    parser.add_argument("--out", default=None, help="where fused.ply goes (default: <data>/sharp)")
    parser.add_argument("--triangles", type=int, default=200_000, help="of the mesh SHARP is wrapped onto")
    parser.add_argument("--wrap", choices=["points", "fused"], default="points", help="how the mesh SHARP is wrapped onto is made (host/mesh.py): points, the first version, which the presets were tuned on; fused, the views reconciled in a grid first: smoother, and nearer to what the splat shows")
    parser.add_argument("--wrap-splat", default=None, help="with --wrap fused: the splat the mesh is made of, when not the trained one (one pressed flat first, as host/mesh.py's own job makes; test 40)")
    parser.add_argument("--wrap-calm", type=float, default=None, help="with --wrap fused: how far, in cells of its grid, the mesh is calmed (host/mesh.py's --calm; default 2)")
    parser.add_argument("--sharp-python", default=os.path.join(HERE, ".sharp", "venv", "bin", "python"), help="the Python of SHARP's own environment")
    args = parser.parse_args(rest)
    data, out = args.data, args.out or os.path.join(args.data, "sharp")
    NOTE[0] = lambda line: tg.say(t="log", line=line)
    preset = argv[argv.index("--preset") + 1] if "--preset" in argv else ("gradient" if args.frames > 1 else "shell")
    options = {**PRESETS[preset][1], **given}
    for ours in ("mesh", "masks", "images"):
        options.pop(ours, None)

    splat = args.splat or os.path.join(data, "splat.ply")
    _, cameras = trained_of(splat, data)
    sizes = tg.read_cameras(os.path.join(data, "sparse", "0", "cameras.bin"))
    files = {os.path.splitext(name)[0]: (name, sizes[cam_id]) for name, cam_id, _ in tg.read_images(os.path.join(data, "sparse", "0", "images.bin"))}
    usable = {stem: m for stem, m in cameras.items() if stem in files and os.path.exists(os.path.join(data, "images", files[stem][0])) and os.path.exists(os.path.join(data, "masks", stem + ".png"))}
    if not usable:
        raise SystemExit("no frame has its picture in images/, its mask in masks/ and a camera in sparse/0")
    stems = frames_round(usable, max(1, args.frames), args.front_frame)
    note(f"sharp: preset {preset}, {len(stems)} frame{'s' if len(stems) > 1 else ''} of {len(usable)}, in this order: {', '.join(stems)}")
    for stale in ("fused.ply", "sharp_wrapped.ply", "sharp_frames.ply"):
        if os.path.exists(os.path.join(out, stale)):
            os.remove(os.path.join(out, stale))

    # 1. SHARP's splat of each frame, in SHARP's own environment. One made
    # before, from the same picture with the same focal length, is kept.
    from PIL import Image

    def stamp(path, more):
        info = os.stat(path)
        return dict(size=info.st_size, time=info.st_mtime_ns, **more)

    def fresh(made, stamp_now):
        try:
            return os.path.exists(made) and json.load(open(made + ".json")) == stamp_now
        except (OSError, ValueError):
            return False

    todo, stamps = [], {}
    for stem in stems:
        frame = os.path.join(data, "images", files[stem][0])
        with Image.open(frame) as picture:
            focal = files[stem][1]["fx"] * picture.width / files[stem][1]["width"]
        stamps[stem] = stamp(frame, dict(focal=round(focal, 3)))
        if not fresh(os.path.join(out, "pred", stem + ".ply"), stamps[stem]):
            todo.append((stem, frame, focal))
    tg.say(t="progress", phase="sharp", i=len(stems) - len(todo), n=len(stems))
    if todo:
        if not os.path.exists(args.sharp_python):
            raise SystemExit(f"SHARP isn't installed on this host ({args.sharp_python} is missing): run `pnpm host:setup --sharp`")
        done = len(stems) - len(todo)
        # One run of SHARP per focal length: the frames of one video share theirs.
        for focal in sorted({round(f, 3) for _, _, f in todo}):
            batch = [(stem, frame) for stem, frame, f in todo if round(f, 3) == focal]
            command = [args.sharp_python, "-u", os.path.abspath(__file__), "predict", batch[0][1], str(focal), os.path.join(out, "pred", batch[0][0] + ".ply")]
            for stem, frame in batch[1:]:
                command += [frame, os.path.join(out, "pred", stem + ".ply")]
            run = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            last = []
            for line in run.stdout:
                line = line.rstrip()
                if not line:
                    continue
                last = (last + [line])[-12:]
                if line.startswith("sharp: "):
                    done += 1
                    tg.say(t="progress", phase="sharp", i=done, n=len(stems))
                    note(line)
                elif line.startswith("sharp on "):
                    note(line)
            if run.wait() != 0:
                raise SystemExit("SHARP failed: " + " | ".join(last[-4:]))
        for stem, _, _ in todo:
            with open(os.path.join(out, "pred", stem + ".ply.json"), "w") as f:
                json.dump(stamps[stem], f)

    # 2. The mesh SHARP is wrapped onto: of this trained splat, kept from one job to the next.
    import torch

    import mesh as host_mesh

    if rasterize is None:
        from gsplat.rendering import rasterization as rasterize
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    mesh_path = os.path.join(out, "mesh.ply")
    # ... as long as its cameras and the masks it was cut with are the same ones.
    mesh_stamp = stamp(splat, dict(triangles=max(1000, args.triangles), cameras=os.stat(os.path.join(data, "sparse", "0", "images.bin")).st_mtime_ns, masks=max(os.stat(os.path.join(data, "masks", n)).st_mtime_ns for n in os.listdir(os.path.join(data, "masks")))))
    if args.wrap != "points":
        mesh_stamp["wrap"] = args.wrap
        mesh_stamp["calm"] = 2.0 if args.wrap_calm is None else max(0.0, args.wrap_calm)
        # The carving's share of the cameras changed with test 38: a mesh kept from before is made again.
        mesh_stamp["carve"] = 0.15
        if args.wrap_splat:
            mesh_stamp["of"] = [os.path.abspath(args.wrap_splat), os.stat(args.wrap_splat).st_mtime_ns]
    if fresh(mesh_path, mesh_stamp):
        note("sharp: the mesh of this trained splat is here from before")
    else:
        step = [0]

        def depth_done(i, n):
            if i == n or i - step[0] >= max(1, n // 50):
                step[0] = i
                tg.say(t="progress", phase="mesh", i=i, n=n)

        surface, points, seen = host_mesh.surface(host_mesh.load_splat(args.wrap_splat if args.wrap == "fused" and args.wrap_splat else splat, device), host_mesh.project_views(data, device), rasterize, triangles=mesh_stamp["triangles"], progress=depth_done, method=args.wrap, **({"calm": mesh_stamp["calm"], "carve": mesh_stamp["carve"]} if args.wrap == "fused" else {}))
        os.makedirs(out, exist_ok=True)
        host_mesh.write_mesh_ply(mesh_path, surface)
        with open(mesh_path + ".json", "w") as f:
            json.dump(mesh_stamp, f)
        note(f"sharp: a mesh of {len(surface.triangles):,} triangles from {seen} frames to wrap SHARP onto{' (the views fused in a grid)' if args.wrap == 'fused' else ''}{' of ' + os.path.basename(args.wrap_splat) if args.wrap == 'fused' and args.wrap_splat else ''}")
        del surface
        if device == "cuda":
            torch.cuda.empty_cache()

    # 3. The fusion itself.
    tg.say(t="progress", phase="fuse", i=0, n=len(stems))
    pairs = [(os.path.join(out, "pred", stem + ".ply"), os.path.join(data, "masks", stem + ".png")) for stem in stems]
    made = fuse(*pairs[0], splat, out, data, masks=os.path.join(data, "masks"), images=os.path.join(data, "images"), mesh=mesh_path, rasterize=rasterize, device=device, more=pairs[1:], progress=lambda i, n: tg.say(t="progress", phase="fuse", i=i, n=n), **options)
    tg.say(t="progress", phase="writing", i=1, n=1)
    tg.say(t="result", preset=preset, frames=stems, settings=options, bytes=os.path.getsize(os.path.join(out, "fused.ply")), backend=f"SHARP · gsplat · {device} · host", **made)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["presets"]:
        print(presets_text())
    elif argv[:1] == ["predict"] and len(argv) >= 4 and len(argv) % 2 == 0:
        predict([argv[1], *argv[4::2]], float(argv[2]), [argv[3], *argv[5::2]])
    elif argv[:1] == ["stage"] and len(argv) > 1:
        stage(argv[1:])
    elif argv[:1] in (["sheet"], ["fuse"]) and "--data" in argv:
        data = argv[argv.index("--data") + 1]
        rest = [a for i, a in enumerate(argv[1:]) if a != "--data" and argv[i] != "--data"]
        if argv[0] == "fuse":
            options, rest = fuse_options(rest)
            pairs = [(rest[i], rest[i + 1]) for i in range(0, len(rest) - 2, 2)]
            fuse(*pairs[0], rest[-2], rest[-1], data, more=pairs[1:], **options)
        else:
            sheet(rest[0], rest[1], rest[2], [a.split("=", 1) for a in rest[3:]], data)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
