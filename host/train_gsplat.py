#!/usr/bin/env python3
"""gsplat (CUDA) trainer of the Gausify Orbit training host (docs/host.md).

Trains a COLMAP dataset as the app lays it out (images/ + sparse/0, RGBA
images when the subject is cut out) and writes splats in the 3DGS .ply layout
the app reads. host/server.mjs starts it with one GPU visible
(CUDA_VISIBLE_DEVICES) and reads its output: one JSON object per line.

  python host/train_gsplat.py --data <dataset> --out <folder> --steps 7000
      [--sh-degree 1] [--max-splats 2000000] [--max-resolution 1920]
      [--ssim-weight 0.2] [--export-every 2500] [--eval-split-every 0]
      [--lr-mean 1.6e-4] [--growth-stop-iter N] [--masked] [--seed 42]
      [--strategy mcmc|default] [--mcmc-cap N] [--absgrad] [--revised-opacity]
      [--pose-opt] [--exposure-opt]
  python host/train_gsplat.py --self-test     renders a test image on the GPU

Follows gsplat's examples/simple_trainer.py. What it does for the result:

- Trains in a normalized frame (cameras centred, their spread scaled to 1)
  and writes the splat back in the dataset's own units: gsplat's learning
  rates, regularizers and near plane assume a scene of about that size, and
  an SfM model can come out at any scale.
- Strategy "mcmc" (default): gsplat's MCMCStrategy with a fixed budget of
  Gaussians (1M, or 400k for cutouts). On the test orbits of docs/host.md it
  gave the best scores of the two, at about twice the time and several times
  the Gaussians. "default" keeps the classic densification (grow by gradient,
  prune, reset), which was the more economical on a full frame.
- Gaussians that end up transparent are left out of the .ply.
- Uses the fused-ssim CUDA kernel when that package is installed.
- Masked runs train over a background colour drawn every step, like the
  app's Brush (MASKED_BACKGROUND in web/src/pipeline/train-config.ts): on a
  fixed colour, semi-transparent layers outside the silhouette cost nothing.
"""

import argparse
import json
import math
import os
import struct
import sys
import time

import numpy as np


PLAIN = False  # --self-test: messages for a person, not for the host


def say(**event):
    print(event.get("line", "") if PLAIN else json.dumps(event), flush=True)


# ---------- COLMAP binary model ----------

# model id → (name, number of parameters, number of focal lengths)
CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3, 1),
    1: ("PINHOLE", 4, 2),
    2: ("SIMPLE_RADIAL", 4, 1),
    3: ("RADIAL", 5, 1),
    4: ("OPENCV", 8, 2),
}


class Reader:
    def __init__(self, path):
        with open(path, "rb") as f:
            self.data = f.read()
        self.o = 0

    def take(self, fmt):
        size = struct.calcsize(fmt)
        values = struct.unpack_from(fmt, self.data, self.o)
        self.o += size
        return values

    def string(self):
        end = self.data.index(b"\0", self.o)
        s = self.data[self.o:end].decode("utf-8")
        self.o = end + 1
        return s


def read_cameras(path):
    """camera id → dict(width, height, fx, fy, cx, cy)."""
    r = Reader(path)
    cameras = {}
    (count,) = r.take("<Q")
    for _ in range(count):
        cam_id, model = r.take("<Ii")
        width, height = r.take("<QQ")
        if model not in CAMERA_MODELS:
            raise ValueError(f"camera model {model} is not supported (pinhole and radial models only)")
        name, n_params, n_focal = CAMERA_MODELS[model]
        p = r.take(f"<{n_params}d")
        fx, fy = (p[0], p[0]) if n_focal == 1 else (p[0], p[1])
        cx, cy = p[n_focal], p[n_focal + 1]
        distortion = p[n_focal + 2:]
        if any(abs(k) > 1e-6 for k in distortion):
            say(t="log", line=f"camera {cam_id} ({name}) has lens distortion, which is ignored: undistort the images for best results")
        cameras[cam_id] = dict(width=width, height=height, fx=fx, fy=fy, cx=cx, cy=cy)
    return cameras


def read_images(path):
    """[(name, camera id, world→camera 4×4)], by name."""
    r = Reader(path)
    images = []
    (count,) = r.take("<Q")
    for _ in range(count):
        (_image_id,) = r.take("<I")
        qw, qx, qy, qz = r.take("<4d")
        t = r.take("<3d")
        (cam_id,) = r.take("<I")
        name = r.string()
        (n_points,) = r.take("<Q")
        r.o += 24 * n_points
        n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz) or 1.0
        qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
        m = np.eye(4, dtype=np.float64)
        m[:3, :3] = [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
            [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
            [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)],
        ]
        m[:3, 3] = t
        images.append((name, cam_id, m))
    images.sort(key=lambda im: im[0])
    return images


def read_points(path):
    """(xyz [N,3] float32, rgb [N,3] uint8); empty arrays without the file."""
    if not os.path.exists(path):
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
    r = Reader(path)
    (count,) = r.take("<Q")
    xyz = np.zeros((count, 3), np.float32)
    rgb = np.zeros((count, 3), np.uint8)
    for i in range(count):
        (_point_id,) = r.take("<Q")
        xyz[i] = r.take("<3d")
        rgb[i] = r.take("<3B")
        (_error,) = r.take("<d")
        (track,) = r.take("<Q")
        r.o += 8 * track
    return xyz, rgb


# ---------- dataset ----------


def load_dataset(data, max_resolution, masked):
    """Views of the dataset: name, uint8 image [H,W,3 or 4], K [3,3], world→camera."""
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image

    model = os.path.join(data, "sparse", "0")
    cameras = read_cameras(os.path.join(model, "cameras.bin"))

    def load(entry):
        name, cam_id, w2c = entry
        path = os.path.join(data, "images", name)
        if not os.path.exists(path):
            return name
        cam = cameras[cam_id]
        with Image.open(path) as im:
            im.load()
            # Premultiplied while resizing, so transparent pixels don't bleed in.
            im = im.convert("RGBa") if masked and "A" in im.getbands() else im.convert("RGB")
            scale = min(1.0, max_resolution / max(im.size))
            if scale < 1.0:
                im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.LANCZOS)
            pixels = np.array(im.convert("RGBA") if im.mode == "RGBa" else im)
        height, width = pixels.shape[:2]
        # The images may be smaller than the model's camera (downscaled datasets).
        sx, sy = width / cam["width"], height / cam["height"]
        K = np.array([[cam["fx"] * sx, 0, cam["cx"] * sx], [0, cam["fy"] * sy, cam["cy"] * sy], [0, 0, 1]], np.float32)
        return dict(name=name, image=pixels, K=K, w2c=w2c.astype(np.float32))

    # Decoding and resizing release the GIL: a few threads cut the wait
    # before the first step at 1920 px.
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        loaded = list(pool.map(load, read_images(os.path.join(model, "images.bin"))))
    views = []
    for v in loaded:
        if isinstance(v, str):
            say(t="log", line=f"{v} is in the model but not in images/: skipped")
        else:
            views.append(v)
    if len(views) < 3:
        raise ValueError(f"only {len(views)} posed images found in {data}")
    return views


def split_views(views, eval_split_every):
    """Holds out one view in every `eval_split_every` (0 or 1 = none)."""
    if eval_split_every <= 1:
        return views, []
    train = [v for i, v in enumerate(views) if i % eval_split_every != 0]
    held = [v for i, v in enumerate(views) if i % eval_split_every == 0]
    return (train, held) if len(train) >= 3 else (views, [])


def camera_extent(views):
    """Largest distance of a camera from the cameras' centre."""
    centres = np.stack([-v["w2c"][:3, :3].T @ v["w2c"][:3, 3] for v in views])
    return float(np.linalg.norm(centres - centres.mean(0), axis=1).max()), centres


def normalize_scene(views, xyz):
    """Moves the cameras' centre to the origin and scales their spread to 1,
    in place for the views; returns (points in that frame, centre, scale).
    A point x of the dataset is (x - centre) * scale there."""
    extent, centres = camera_extent(views)
    centre = centres.mean(0).astype(np.float32)
    scale = 1.0 / max(extent, 1e-6)
    for v in views:
        R, t = v["w2c"][:3, :3], v["w2c"][:3, 3]
        # Camera space is scaled along with the world, which leaves the
        # projection (and so the intrinsics) unchanged.
        v["w2c"][:3, 3] = scale * (R @ centre + t)
    return ((xyz - centre) * scale).astype(np.float32), centre, scale


# ---------- model ----------

SH_C0 = 0.28209479177387814


def knn_scale(points, k=3, chunk=4096):
    """Mean distance to the k nearest neighbours, per point."""
    import torch

    out = torch.empty(points.shape[0], device=points.device)
    for i in range(0, points.shape[0], chunk):
        d = torch.cdist(points[i:i + chunk], points)
        out[i:i + chunk] = d.topk(min(k + 1, points.shape[0]), largest=False).values[:, 1:].mean(1)
    return out


def create_splats(xyz, rgb, sh_degree, device, seed, init_opacity=0.1, init_scale=1.0, max_points=None):
    """Gaussians from the sparse points, in the normalized frame."""
    import torch

    g = torch.Generator().manual_seed(seed)
    if len(xyz) < 16:
        # No sparse points: a cloud inside the cameras' orbit.
        n = 20_000
        xyz_t = torch.rand(n, 3, generator=g) - 0.5
        rgb_t = torch.rand(n, 3, generator=g)
    else:
        xyz_t = torch.from_numpy(xyz).float()
        rgb_t = torch.from_numpy(rgb).float() / 255.0
    if max_points is not None and xyz_t.shape[0] > max_points:
        keep = torch.randperm(xyz_t.shape[0], generator=g)[:max_points]
        xyz_t, rgb_t = xyz_t[keep], rgb_t[keep]
    xyz_t = xyz_t.to(device)
    n = xyz_t.shape[0]
    scales = torch.log((knn_scale(xyz_t) * init_scale).clamp_min(1e-7))[:, None].repeat(1, 3)
    quats = torch.zeros(n, 4, device=device)
    quats[:, 0] = 1.0
    opacities = torch.logit(torch.full((n,), float(init_opacity), device=device))
    sh0 = ((rgb_t.to(device) - 0.5) / SH_C0)[:, None, :]
    shN = torch.zeros(n, (sh_degree + 1) ** 2 - 1, 3, device=device)
    return torch.nn.ParameterDict({
        "means": torch.nn.Parameter(xyz_t),
        "scales": torch.nn.Parameter(scales),
        "quats": torch.nn.Parameter(quats),
        "opacities": torch.nn.Parameter(opacities),
        "sh0": torch.nn.Parameter(sh0),
        "shN": torch.nn.Parameter(shN),
    })


def write_ply(path, params, centre, scale, min_opacity=0.0):
    """3DGS .ply in the dataset's units: logit opacity, log scales, SH with
    all of a channel's coefficients together. Gaussians at or below
    `min_opacity` are left out (what the strategies would prune or move: they
    add nothing to a render). Written beside the target and renamed, so a
    reader never sees half a file. Returns the number of Gaussians written."""
    import torch

    with torch.no_grad():
        keep = torch.sigmoid(params["opacities"]) > min_opacity
        if not bool(keep.any()):
            keep = torch.ones_like(keep)
        n = int(keep.sum())
        # Back out of the normalized frame: x = x' / scale + centre.
        means = params["means"][keep] / scale + torch.as_tensor(centre, device=keep.device)
        scales = params["scales"][keep] - math.log(scale)
        rest = params["shN"][keep].permute(0, 2, 1).reshape(n, -1)
        quats = torch.nn.functional.normalize(params["quats"][keep], dim=-1)
        cols = torch.cat([means, params["sh0"][keep].reshape(n, 3), rest, params["opacities"][keep][:, None], scales, quats], dim=1)
        data = cols.detach().float().cpu().numpy().astype("<f4")
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"]
    names += [f"f_rest_{i}" for i in range(rest.shape[1])]
    names += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    header = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {n}\n" + "".join(f"property float {p}\n" for p in names) + "end_header\n"
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.tobytes())
    os.replace(tmp, path)
    return n


# ---------- losses ----------


def ssim(a, b, window=11, sigma=1.5):
    """Mean SSIM of two [1,3,H,W] images in 0–1."""
    import torch
    import torch.nn.functional as F

    window = min(window, a.shape[-1], a.shape[-2])
    window -= 1 - window % 2
    x = torch.arange(window, device=a.device, dtype=a.dtype) - window // 2
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel = (g[:, None] * g[None, :]).expand(3, 1, window, window).contiguous()
    blur = lambda t: F.conv2d(t, kernel, groups=3)
    mu_a, mu_b = blur(a), blur(b)
    var_a = blur(a * a) - mu_a ** 2
    var_b = blur(b * b) - mu_b ** 2
    cov = blur(a * b) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))).mean()


def target_over(image, background):
    """[H,W,3] float target from a uint8 view image; RGBA goes over `background`."""
    pixels = image.float() / 255.0
    if pixels.shape[-1] == 4:
        alpha = pixels[..., 3:4]
        return pixels[..., :3] * alpha + background * (1.0 - alpha)
    return pixels


# ---------- training ----------


def rotation_6d(d6):
    """[..., 6] → rotation matrices [..., 3, 3] (Zhou et al., the continuous
    6D representation): Gram-Schmidt on two vectors."""
    import torch
    import torch.nn.functional as F

    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    return torch.stack((b1, b2, torch.cross(b1, b2, dim=-1)), dim=-2)


def make_refiners(n_views, steps, device, poses, exposure):
    """Per training view, what is learned beside the splat to absorb what the
    dataset gets wrong, as gsplat's and Inria's trainers do:
    - poses: a small rigid correction of each camera (SfM is off by a
      fraction of a degree, and more on generated videos, which doubles
      contours);
    - exposure: an affine colour transform of each render (frames of a video
      drift in brightness and tint; without it the splat bakes the drift in
      as view-dependent haze).
    Both start as "no change", only act in training, and are not exported.
    Returns (apply_pose, apply_exposure, optimizers, schedulers); the first
    two are None when off."""
    import torch

    optimizers, schedulers, apply_pose, apply_exposure = [], [], None, None
    if poses:
        delta = torch.nn.Parameter(torch.zeros(n_views, 9, device=device))
        identity = torch.tensor([1.0, 0, 0, 0, 1, 0], device=device)

        def apply_pose(w2c, index):
            # The correction acts in the camera's own frame: w2c' = D⁻¹ · w2c.
            D = torch.eye(4, device=device)
            D[:3, :3] = rotation_6d(delta[index, 3:] + identity)
            D[:3, 3] = delta[index, :3]
            return torch.linalg.inv(D) @ w2c

        opt = torch.optim.Adam([delta], lr=1e-5, weight_decay=1e-6)
        optimizers.append(opt)
        schedulers.append(torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.01 ** (1.0 / steps)))
    if exposure:
        affine = torch.nn.Parameter(torch.eye(3, 4, device=device)[None].repeat(n_views, 1, 1))

        def apply_exposure(image, index):
            return image @ affine[index, :, :3].T + affine[index, :, 3]

        opt = torch.optim.Adam([affine], lr=1e-3)
        optimizers.append(opt)
        schedulers.append(torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.1 ** (1.0 / steps)))
    return apply_pose, apply_exposure, optimizers, schedulers


def make_ssim(device):
    """(function, name) for the SSIM of the loss: the fused CUDA kernel of
    Taming-3DGS when it is installed, several times faster than convolutions
    in PyTorch, which is the fallback."""
    if str(device).startswith("cuda"):
        try:
            from fused_ssim import fused_ssim

            return (lambda a, b: fused_ssim(a, b, padding="valid")), "fused"
        except ImportError:
            pass
    return ssim, "PyTorch"


def mcmc_schedule(steps, growth_stop, n_start, cap):
    """Start, stop and interval of MCMC's refinement. Each refinement moves
    dead Gaussians and adds 5% more, so from a sparse SfM cloud the budget
    takes dozens of them to fill: gsplat's every 100 steps suits 30k-step
    runs, and shorter runs refine more often so that the budget is reached
    in the first 60% of the window and has time to settle."""
    stop = growth_stop if growth_stop is not None else steps * 25 // 30
    stop = max(2, min(stop, steps))
    start = min(500, max(1, stop // 10))
    needed = math.ceil(math.log(cap / n_start) / math.log(1.05)) if cap > n_start else 0
    every = 100 if needed == 0 else max(10, min(100, int(0.6 * (stop - start) / needed)))
    return start, stop, every


def train(args, rasterize=None, device="cuda"):
    import torch

    if rasterize is None:
        from gsplat.rendering import rasterization as rasterize
    from gsplat.strategy import DefaultStrategy, MCMCStrategy

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    steps = max(1, args.steps)
    mcmc = args.strategy == "mcmc"

    views = load_dataset(args.data, args.max_resolution, args.masked)
    train_views, eval_views = split_views(views, args.eval_split_every)
    say(t="dataset", train=len(train_views), eval=len(eval_views))
    xyz, rgb = read_points(os.path.join(args.data, "sparse", "0", "points3D.bin"))
    xyz, centre, world_scale = normalize_scene(views, xyz)
    # As in gsplat's trainer: the cameras' spread (1 after normalizing) × 1.1.
    scene_scale = 1.1
    for v in views:
        v["image"] = torch.from_numpy(v["image"]).to(device)
        v["K"] = torch.from_numpy(v["K"]).to(device)
        v["w2c"] = torch.from_numpy(v["w2c"]).to(device)

    cap = max(1000, min(args.max_splats, args.mcmc_cap)) if mcmc else args.max_splats
    # gsplat's MCMC preset starts from smaller, more opaque Gaussians.
    params = create_splats(xyz, rgb, args.sh_degree, device, args.seed, init_opacity=0.5 if mcmc else 0.1, init_scale=0.1 if mcmc else 1.0, max_points=cap)

    lrs = {"means": args.lr_mean * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    optimizers = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15) for k, lr in lrs.items()}
    means_schedule = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / steps))

    if mcmc:
        start, stop, every = mcmc_schedule(steps, args.growth_stop_iter, params["means"].shape[0], cap)
        strategy = MCMCStrategy(cap_max=cap, refine_start_iter=start, refine_stop_iter=stop, refine_every=every, verbose=False)
        strategy.check_sanity(params, optimizers)
        state = strategy.initialize_state()
        grow_threshold = None
    else:
        # 3DGS grows for the first half of 30k steps and resets opacity every
        # 3k; shorter runs keep the proportions.
        stop = args.growth_stop_iter if args.growth_stop_iter is not None else steps // 2
        stop = max(1, min(stop, steps))
        strategy = DefaultStrategy(
            verbose=False,
            # AbsGS: split by the sum of absolute pixel gradients, which
            # doesn't cancel out on fine texture; it needs a higher threshold.
            absgrad=args.absgrad,
            grow_grad2d=0.0008 if args.absgrad else 0.0002,
            revised_opacity=args.revised_opacity,
            refine_start_iter=min(500, max(1, stop // 5)),
            refine_stop_iter=stop,
            refine_every=100 if stop >= 1000 else max(1, stop // 10),
            reset_every=3000 if stop > 3000 else stop + 1,
        )
        strategy.check_sanity(params, optimizers)
        state = strategy.initialize_state(scene_scale=scene_scale)
        grow_threshold = strategy.grow_grad2d
    sh_interval = min(1000, max(1, steps // 10))
    loss_ssim, ssim_name = make_ssim(device)
    for i, v in enumerate(train_views):
        v["index"] = i
    apply_pose, apply_exposure, extra_optimizers, extra_schedulers = make_refiners(len(train_views), steps, device, args.pose_opt, args.exposure_opt)
    extras = [name for name, on in (("absolute gradients", args.absgrad and not mcmc), ("revised opacity", args.revised_opacity and not mcmc), ("camera refinement", args.pose_opt), ("exposure compensation", args.exposure_opt)) if on]
    say(t="log", line=f"strategy: {'MCMC, budget ' + format(cap, ',') if mcmc else 'classic densification, up to ' + format(cap, ',')} Gaussians; growth until step {stop}; SSIM: {ssim_name}{'; ' + ', '.join(extras) if extras else ''}")

    def render(view, sh_degree, background=None, training=False):
        height, width = view["image"].shape[:2]
        w2c = apply_pose(view["w2c"], view["index"]) if training and apply_pose else view["w2c"]
        return rasterize(
            means=params["means"],
            quats=params["quats"],
            scales=torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]),
            colors=torch.cat([params["sh0"], params["shN"]], dim=1),
            viewmats=w2c[None],
            Ks=view["K"][None],
            width=width,
            height=height,
            sh_degree=sh_degree,
            backgrounds=background[None] if background is not None else None,
            packed=False,
            absgrad=training and args.absgrad and not mcmc,
        )

    def evaluate(step):
        if not eval_views:
            return
        psnrs, ssims = [], []
        with torch.no_grad():
            black = torch.zeros(3, device=device)
            for v in eval_views:
                colors, _, _ = render(v, args.sh_degree, black if args.masked else None)
                out = colors[0].clamp(0, 1)
                gt = target_over(v["image"], black)
                mse = torch.mean((out - gt) ** 2).clamp_min(1e-10)
                psnrs.append(float(-10 * torch.log10(mse)))
                ssims.append(float(ssim(out.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])))
        say(t="eval", iter=step, psnr=sum(psnrs) / len(psnrs), ssim=sum(ssims) / len(ssims))

    def export(step):
        path = os.path.join(args.out, f"splat_{step:0{len(str(steps))}d}.ply")
        written = write_ply(path, params, centre, world_scale, min_opacity=args.min_opacity)
        say(t="snapshot", iter=step)
        return written

    started = time.time()
    last_report = 0.0
    order = []
    written = 0
    for step in range(1, steps + 1):
        if not order:
            order = list(np.random.permutation(len(train_views)))
        view = train_views[order.pop()]
        background = torch.rand(3, device=device) if args.masked else None
        colors, _alphas, info = render(view, min(args.sh_degree, (step - 1) // sh_interval), background, training=True)
        out = colors[0]
        if apply_exposure:
            out = apply_exposure(out, view["index"])
        gt = target_over(view["image"], background)
        loss = torch.abs(out - gt).mean()
        if args.ssim_weight > 0:
            loss = (1 - args.ssim_weight) * loss + args.ssim_weight * (1 - loss_ssim(out.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]))
        if mcmc:
            # What makes MCMC's Gaussians die where they aren't needed, to be
            # moved to where they are.
            loss = loss + args.opacity_reg * torch.sigmoid(params["opacities"]).mean() + args.scale_reg * torch.exp(params["scales"]).mean()
        else:
            strategy.step_pre_backward(params, optimizers, state, step, info)
        loss.backward()
        for opt in [*optimizers.values(), *extra_optimizers]:
            opt.step()
            opt.zero_grad(set_to_none=True)
        means_schedule.step()
        for schedule in extra_schedulers:
            schedule.step()
        if mcmc:
            strategy.step_post_backward(params, optimizers, state, step, info, lr=means_schedule.get_last_lr()[0])
        else:
            # At the cap the strategy only prunes.
            strategy.grow_grad2d = grow_threshold if params["means"].shape[0] < cap else float("inf")
            strategy.step_post_backward(params, optimizers, state, step, info, packed=False)
            # One refinement can nearly double the count: back to the cap,
            # dropping the most transparent.
            excess = params["means"].shape[0] - cap
            if excess > 0:
                from gsplat.strategy.ops import remove

                drop = torch.zeros(params["means"].shape[0], dtype=torch.bool, device=device)
                drop[torch.argsort(params["opacities"].detach())[:excess]] = True
                remove(params=params, optimizers=optimizers, state=state, mask=drop)

        if not math.isfinite(float(loss.detach())):
            raise RuntimeError(f"the loss became {float(loss.detach())} at step {step}")
        now = time.time()
        if step == steps or (step % 10 == 0 and now - last_report >= 0.2):
            last_report = now
            say(t="step", iter=step, splats=int(params["means"].shape[0]))
        if step % args.export_every == 0 or step == steps:
            evaluate(step)
            written = export(step)
    total = int(params["means"].shape[0])
    if written < total:
        say(t="log", line=f"{total - written:,} transparent Gaussians left out of the splat ({written:,} written)")
    say(t="done", iter=steps, seconds=time.time() - started)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=7000)
    p.add_argument("--sh-degree", type=int, default=1)
    p.add_argument("--max-splats", type=int, default=2_000_000)
    p.add_argument("--max-resolution", type=int, default=1920)
    p.add_argument("--ssim-weight", type=float, default=0.2)
    p.add_argument("--export-every", type=int, default=0)
    p.add_argument("--eval-split-every", type=int, default=0)
    p.add_argument("--lr-mean", type=float, default=1.6e-4)
    p.add_argument("--growth-stop-iter", type=int, default=None)
    p.add_argument("--masked", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--strategy", choices=["mcmc", "default"], default="mcmc")
    # MCMC always fills its budget, so it is capped apart from --max-splats
    # (the app's upper bound for strategies that grow by need). Default: 1M,
    # or 400k for cutouts, where a larger budget measured no better and left
    # two thirds of the Gaussians transparent (docs/host.md).
    p.add_argument("--mcmc-cap", type=int, default=None)
    p.add_argument("--opacity-reg", type=float, default=0.01)
    p.add_argument("--scale-reg", type=float, default=0.01)
    # Opacity at or below which a Gaussian is left out of the .ply; gsplat's
    # strategies treat those as dead.
    p.add_argument("--min-opacity", type=float, default=0.005)
    # Classic strategy only.
    p.add_argument("--absgrad", action="store_true")
    p.add_argument("--revised-opacity", action="store_true")
    # Learned per training view, to absorb pose and colour errors of the dataset.
    p.add_argument("--pose-opt", action="store_true")
    p.add_argument("--exposure-opt", action="store_true")
    args = p.parse_args(argv)
    if args.export_every <= 0:
        args.export_every = args.steps
    if args.mcmc_cap is None:
        args.mcmc_cap = 400_000 if args.masked else 1_000_000
    return args


def ready():
    """Imports torch and gsplat and makes sure gsplat's CUDA code is compiled
    (it compiles on first use, with the CUDA toolkit's nvcc). Returns
    (torch, gsplat), or None after saying what is missing."""
    try:
        import torch
        import gsplat
    except ImportError as e:
        say(t="log", line=f"{e}: run pnpm host:setup")
        return None
    if not torch.cuda.is_available():
        say(t="log", line="torch sees no CUDA device: gsplat trains on NVIDIA GPUs only")
        return None
    from gsplat.cuda import _backend

    if _backend._C is None:
        say(t="log", line="gsplat has no compiled CUDA code: it needs the CUDA toolkit (nvcc) and g++; see pnpm host:setup")
        return None
    return torch, gsplat


def self_test():
    """Renders and back-propagates a few Gaussians on the GPU: what
    host/setup.sh runs to know the trainer really works here."""
    global PLAIN
    PLAIN = True
    mods = ready()
    if not mods:
        return 1
    torch, gsplat = mods
    from gsplat.rendering import rasterization

    device = "cuda"
    n = 256
    means = torch.nn.Parameter((torch.rand(n, 3, device=device) - 0.5) * 2)
    quats = torch.nn.functional.normalize(torch.randn(n, 4, device=device), dim=-1)
    view = torch.eye(4, device=device)
    view[2, 3] = 4.0
    K = torch.tensor([[64.0, 0, 32], [0, 64.0, 32], [0, 0, 1]], device=device)
    image, alpha, _ = rasterization(
        means=means, quats=quats, scales=torch.full((n, 3), 0.05, device=device), opacities=torch.full((n,), 0.5, device=device),
        colors=torch.rand(n, 3, device=device), viewmats=view[None], Ks=K[None], width=64, height=64, packed=False,
    )
    image.sum().backward()
    if not (float(alpha.sum()) > 0 and means.grad is not None and bool(torch.isfinite(means.grad).all())):
        print("gsplat rendered an empty image")
        return 1
    print(f"gsplat {gsplat.__version__}, torch {torch.__version__} (CUDA {torch.version.cuda}) on {torch.cuda.get_device_name(0)}: rendering and gradients work")
    return 0


def main():
    if "--self-test" in sys.argv[1:]:
        return self_test()
    args = parse_args()
    mods = ready()
    if not mods:
        return 1
    torch, gsplat = mods
    say(t="log", line=f"gsplat {gsplat.__version__} on {torch.cuda.get_device_name(0)}")
    try:
        train(args)
    except torch.cuda.OutOfMemoryError:
        say(t="log", line="out of GPU memory: lower the max resolution or the maximum number of splats")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
