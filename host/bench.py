#!/usr/bin/env python3
"""Compares the host's trainers on one dataset, on this machine's GPU.

Holds out one image in every few, trains each trainer on the rest with the
same settings, then renders the held-out views from every resulting .ply with
one renderer (gsplat's) and scores them. Prints a table and writes bench.json
next to the splats, which stay in <out>/<trainer>/ to be looked at.

  python host/bench.py <dataset> --out <folder>
      [--masks <folder>] [--steps 7000] [--max-resolution 1920]
      [--sh-degree 1] [--max-splats 1000000] [--ssim-weight 0.2]
      [--holdout 8] [--gpu 0] [--only brush,gsplat-mcmc,gsplat-classic]
      [--perturb-poses 0.3] [--perturb-exposure 0.08] [--holdout-arc 0.1]
      [--align-eval N] [--color-correct] [--brush host/bin/brush]

- <dataset>: images/ + sparse/0 as the app lays it out, e.g. the dataset/
  folder of a project copied out by `headless.mjs video … --no-train --out`.
- --masks: the project's masks/ folder (<image name>.png, 255 = subject), to
  train and score the cutout instead of the whole frame.
- --only takes trainer names, each optionally followed by options of its
  trainer after colons: "gsplat-mcmc:--pose-opt:--exposure-opt".
- --perturb-poses and --perturb-exposure damage the training views only (the
  held-out ones stay exact), to see how a trainer copes with what real and
  generated videos get wrong: every training camera is turned by a random
  angle of that many degrees (standard deviation) and moved by a matching
  fraction of the orbit's size, and every training image's brightness and
  tint are changed by up to that fraction.
- --holdout-arc holds out one continuous stretch of the orbit (that fraction
  of the frames) instead of one frame in every few: the splat is then judged
  where it has to extrapolate, not between two training frames a few degrees
  apart.
- A splat trained on damaged or refined cameras sits in a slightly different
  frame from the exact held-out cameras, and one trained on drifting colours
  may carry a common tint. Scoring that as error would punish the very
  options that cope best. So with --perturb-poses each held-out camera is
  first nudged to fit the finished splat (--align-eval steps, 100 by
  default then), and with --perturb-exposure each render gets the affine
  colour map that fits its photo best (--color-correct), as gsplat's and
  Lookaround's evaluations do. Both apply to every trainer alike.
- Run it with the Python of host/.venv (it needs gsplat for the scoring), on
  an idle GPU, after `pnpm host:setup` (which compiles gsplat's CUDA code,
  so that doesn't count against the first run).

What the numbers mean:
- time: the trainer's whole process, loading the dataset included.
- VRAM: the GPU's peak memory use during the run, above what was in use
  before it (nvidia-smi, sampled twice a second).
- PSNR / SSIM (higher is better), and LPIPS (lower is better) when the
  `lpips` package is installed: held-out views rendered with gsplat's
  standard rasterizer. A splat is thus judged as a standard viewer shows it,
  not as its own trainer's renderer does; that can cost a trainer whose
  renderer differs a little.
"""

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_gsplat as tg  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# name → how to run it. Add a line to try another setting, e.g.
#   "gsplat-mcmc-500k": dict(kind="gsplat", args=["--strategy", "mcmc", "--mcmc-cap", "500000"]),
CONFIGS = {
    "brush": dict(kind="brush", args=[]),
    "gsplat-mcmc": dict(kind="gsplat", args=["--strategy", "mcmc"]),
    "gsplat-classic": dict(kind="gsplat", args=["--strategy", "default"]),
    # Not run unless named in --only: MCMC with a fixed budget.
    "gsplat-mcmc-100k": dict(kind="gsplat", args=["--strategy", "mcmc", "--mcmc-cap", "100000"]),
    "gsplat-mcmc-200k": dict(kind="gsplat", args=["--strategy", "mcmc", "--mcmc-cap", "200000"]),
    "gsplat-mcmc-400k": dict(kind="gsplat", args=["--strategy", "mcmc", "--mcmc-cap", "400000"]),
}
DEFAULT = ["brush", "gsplat-mcmc", "gsplat-classic"]

# The background the app's Brush trains cutouts over (train-config.ts).
MASKED_BRUSH = ["--background-color", "0.5", "0.5", "0.5", "--background-noise-strength", "0.5"]


# ---------- dataset ----------


def image_records(path):
    """images.bin as [(name, head bytes, tail bytes)]: the record is
    head + name + NUL + tail."""
    with open(path, "rb") as f:
        data = f.read()
    (count,) = struct.unpack_from("<Q", data, 0)
    o, records = 8, []
    for _ in range(count):
        head = data[o:o + 64]  # id, qvec, tvec, camera id
        end = data.index(b"\0", o + 64)
        name = data[o + 64:end].decode("utf-8")
        (points,) = struct.unpack_from("<Q", data, end + 1)
        stop = end + 1 + 8 + 24 * points
        records.append((name, head, data[end + 1:stop]))
        o = stop
    return records


def write_records(path, records):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(records)))
        for name, head, tail in records:
            f.write(head + name.encode("utf-8") + b"\0" + tail)


def perturb_pose(head, rng, degrees, shift):
    """An images.bin record head with its camera turned by a random rotation
    (`degrees`: standard deviation of the angle) and moved by a random offset
    (`shift`: standard deviation per axis, in scene units), both in the
    camera's own frame."""
    image_id, qw, qx, qy, qz, tx, ty, tz, camera = struct.unpack("<I4d3dI", head)
    R = np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
        [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
        [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)],
    ])
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = np.radians(rng.normal(0, degrees))
    X = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    D = np.eye(3) + np.sin(angle) * X + (1 - np.cos(angle)) * X @ X
    R2 = D @ R
    t2 = D @ np.array([tx, ty, tz]) + rng.normal(0, shift, 3)
    w = np.sqrt(max(0.0, 1 + R2[0, 0] + R2[1, 1] + R2[2, 2])) / 2
    if w > 1e-6:
        q = [w, (R2[2, 1] - R2[1, 2]) / (4 * w), (R2[0, 2] - R2[2, 0]) / (4 * w), (R2[1, 0] - R2[0, 1]) / (4 * w)]
    else:  # a half turn: never from a small perturbation of a valid pose, but stay defined
        q = [qw, qx, qy, qz]
    q = np.array(q) / np.linalg.norm(q)
    return struct.pack("<I4d3dI", image_id, *q, *t2, camera)


def camera_centre_spread(records):
    """Largest distance of a camera from the cameras' centre."""
    centres = []
    for _, head, _ in records:
        _, qw, qx, qy, qz, tx, ty, tz, _ = struct.unpack("<I4d3dI", head)
        R = np.array([
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
            [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
            [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)],
        ])
        centres.append(-R.T @ np.array([tx, ty, tz]))
    centres = np.array(centres)
    return float(np.linalg.norm(centres - centres.mean(0), axis=1).max())


def split_dataset(data, out, holdout, masks=None, perturb_poses=0.0, perturb_exposure=0.0, holdout_arc=0.0):
    """<out>/train and <out>/eval: the dataset without and with only one image
    in every `holdout` (by name order). With `masks`, images become RGBA PNGs
    with the mask as alpha, like the app's dataset_alpha. The perturbations
    (see the top of the file) go into the training views only."""
    from PIL import Image

    rng = np.random.default_rng(0)

    model = os.path.join(data, "sparse", "0")
    records = sorted(image_records(os.path.join(model, "images.bin")), key=lambda r: r[0])
    records = [r for r in records if os.path.exists(os.path.join(data, "images", r[0]))]
    if holdout_arc <= 0 and len(records) < 2 * holdout:
        raise SystemExit(f"{len(records)} posed images are too few to hold out one in {holdout}")
    parts = {"train": [], "eval": []}
    spread = camera_centre_spread(records)
    for folder in ("train", "eval"):
        shutil.rmtree(os.path.join(out, folder), ignore_errors=True)
    arc = range(len(records) // 3, len(records) // 3 + max(2, round(holdout_arc * len(records)))) if holdout_arc > 0 else None
    for i, (name, head, tail) in enumerate(records):
        part = "eval" if (i in arc if arc is not None else i % holdout == holdout // 2) else "train"
        folder = os.path.join(out, part, "images")
        os.makedirs(folder, exist_ok=True)
        source = os.path.abspath(os.path.join(data, "images", name))
        gain = None
        if part == "train":
            if perturb_poses > 0:
                # 0.3° comes with 0.5% of the orbit's size, about what the
                # app's SfM is off by on a clean orbit (docs/web.md).
                head = perturb_pose(head, rng, perturb_poses, spread * 0.005 * perturb_poses / 0.3)
            if perturb_exposure > 0:
                gain = (1 + rng.uniform(-perturb_exposure, perturb_exposure)) * (1 + rng.uniform(-perturb_exposure / 4, perturb_exposure / 4, 3))
        rgb = None
        if masks or gain is not None:
            rgb = Image.open(source).convert("RGB")
            if gain is not None:
                rgb = Image.fromarray(np.clip(np.asarray(rgb, np.float32) * gain, 0, 255).astype(np.uint8))
        if masks:
            stem = os.path.splitext(name)[0]
            mask = os.path.join(masks, stem + ".png")
            if not os.path.exists(mask):
                raise SystemExit(f"no mask for {name} in {masks}")
            alpha = Image.open(mask).convert("L").resize(rgb.size, Image.BILINEAR)
            name = stem + ".png"
            rgb.putalpha(alpha)
            rgb.save(os.path.join(folder, name))
        elif rgb is not None:
            name = os.path.splitext(name)[0] + ".png"
            rgb.save(os.path.join(folder, name))
        else:
            os.symlink(source, os.path.join(folder, name))
        parts[part].append((name, head, tail))
    for part, recs in parts.items():
        sparse = os.path.join(out, part, "sparse", "0")
        os.makedirs(sparse, exist_ok=True)
        write_records(os.path.join(sparse, "images.bin"), recs)
        for name in ("cameras.bin", "points3D.bin"):
            if os.path.exists(os.path.join(model, name)):
                shutil.copyfile(os.path.join(model, name), os.path.join(sparse, name))
    return os.path.join(out, "train"), os.path.join(out, "eval"), len(parts["train"]), len(parts["eval"])


# ---------- GPU ----------


def nvidia(query, index=None):
    cmd = ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"] + (["-i", str(index)] if index is not None else [])
    try:
        return [line.strip() for line in subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=True).stdout.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        return None


def gpu_env(kind, index):
    """One GPU for the trainer, as host/gpus.mjs pins them."""
    rows = nvidia("index,uuid")
    if not rows:
        return {}
    gpus = sorted((int(r.split(",")[0]), r.split(",")[1].strip()) for r in rows)
    ordinal = next((i for i, g in enumerate(gpus) if g[0] == index), None)
    if ordinal is None:
        raise SystemExit(f"no GPU {index} (nvidia-smi lists {', '.join(str(g[0]) for g in gpus)})")
    if kind == "gsplat":
        return {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpus[ordinal][1]}
    return {"CUBECL_WGPU_DEFAULT_DEVICE": f"DiscreteGpu({ordinal})"}


class VramWatch:
    """Peak memory in use on a GPU while it runs, in MB above the start."""

    def __init__(self, index):
        self.index, self.peak, self.stop = index, None, threading.Event()
        first = nvidia("memory.used", index)
        self.base = float(first[0]) if first else None
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self.stop.wait(0.5):
            now = nvidia("memory.used", self.index)
            if now:
                self.peak = max(self.peak or 0.0, float(now[0]))

    def __enter__(self):
        if self.base is not None:
            self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()

    @property
    def used(self):
        return None if self.base is None or self.peak is None else max(0.0, self.peak - self.base)


# ---------- trainers ----------


def trainer_command(config, a, train_dir, out, masked):
    if config["kind"] == "brush":
        cmd = [a.brush, train_dir, "--total-train-iters", str(a.steps), "--sh-degree", str(a.sh_degree), "--max-splats", str(a.max_splats),
               "--max-resolution", str(a.max_resolution), "--ssim-weight", str(a.ssim_weight),
               "--export-every", str(a.steps), "--export-path", out, "--export-name", "splat_{iter}.ply"]
        return cmd + (MASKED_BRUSH if masked else []) + config["args"], {"RUST_LOG": "brush_cli=info"}
    cmd = [sys.executable, "-u", os.path.join(HERE, "train_gsplat.py"), "--data", train_dir, "--out", out, "--steps", str(a.steps),
           "--sh-degree", str(a.sh_degree), "--max-splats", str(a.max_splats), "--max-resolution", str(a.max_resolution),
           "--ssim-weight", str(a.ssim_weight), "--export-every", str(a.steps), "--eval-split-every", "0"]
    return cmd + (["--masked"] if masked else []) + config["args"], {}


def run_trainer(name, config, a, train_dir, out, masked):
    """Trains; returns (seconds, peak VRAM in MB or None, path of the .ply)."""
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    cmd, env = trainer_command(config, a, train_dir, out, masked)
    env = {**os.environ, **env, **gpu_env(config["kind"], a.gpu)}
    started = time.time()
    with VramWatch(a.gpu) as watch, open(os.path.join(out, "train.log"), "w") as log:
        code = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    seconds = time.time() - started
    plys = sorted(f for f in os.listdir(out) if f.startswith("splat_") and f.endswith(".ply"))
    if code != 0 or not plys:
        with open(os.path.join(out, "train.log")) as f:
            tail = "".join(f.readlines()[-8:])
        raise RuntimeError(f"{name} failed (exit {code}); the end of {out}/train.log:\n{tail}")
    return seconds, watch.used, os.path.join(out, plys[-1])


# ---------- scoring ----------


def read_ply(path):
    """A 3DGS .ply as numpy arrays, whatever the order of its properties."""
    with open(path, "rb") as f:
        data = f.read()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:end].decode("ascii", "replace").split("\n")
    count = int(next(line for line in header if line.startswith("element vertex")).split()[-1])
    props = [line.split() for line in header if line.startswith("property")]
    if any(p[1] != "float" for p in props):
        raise ValueError(f"{path}: only float properties are supported")
    names = [p[2] for p in props]
    rows = np.frombuffer(data, "<f4", count * len(names), end).reshape(count, len(names))
    col = lambda *keys: np.stack([rows[:, names.index(k)] for k in keys], 1)
    rest = sum(n.startswith("f_rest_") for n in names)
    return dict(
        means=col("x", "y", "z"), scales=col("scale_0", "scale_1", "scale_2"), quats=col("rot_0", "rot_1", "rot_2", "rot_3"),
        opacities=col("opacity")[:, 0], sh0=col("f_dc_0", "f_dc_1", "f_dc_2"),
        # All of a channel's coefficients together in the file: [N, 3, K] → [N, K, 3].
        shN=col(*[f"f_rest_{i}" for i in range(rest)]).reshape(count, 3, rest // 3).transpose(0, 2, 1) if rest else np.zeros((count, 0, 3), np.float32),
    )


def fit_camera(render, w2c, target, steps, device):
    """The camera near `w2c` from which the frozen splat looks most like
    `target` [H, W, 3]: a small rigid correction, by gradient descent on L1."""
    import torch

    delta = torch.zeros(9, device=device, requires_grad=True)
    identity = torch.tensor([1.0, 0, 0, 0, 1, 0], device=device)
    # Translation in units of the camera's distance from the world origin,
    # so one learning rate suits a scene of any scale.
    reach = float(torch.linalg.norm(w2c[:3, 3])) or 1.0
    optimizer = torch.optim.Adam([delta], lr=1e-3)

    def camera():
        D = torch.eye(4, device=device)
        D[:3, :3] = tg.rotation_6d(delta[3:] + identity)
        D[:3, 3] = delta[:3] * reach
        return torch.linalg.inv(D) @ w2c

    best, best_loss = w2c, float("inf")
    for _ in range(steps + 1):
        current = camera()
        loss = torch.abs(render(current) - target).mean()
        if float(loss.detach()) < best_loss:
            best, best_loss = current.detach(), float(loss.detach())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return best


def fit_colors(image, target, weight=None):
    """`image` [H, W, 3] through the affine colour map that brings it closest
    to `target` (least squares; `weight` [H, W] picks the pixels that count)."""
    import torch

    x = torch.cat([image.reshape(-1, 3), torch.ones(image.shape[0] * image.shape[1], 1, device=image.device)], 1)
    y = target.reshape(-1, 3)
    if weight is not None:
        keep = weight.reshape(-1) > 0.5
        if int(keep.sum()) >= 16:
            x_fit, y_fit = x[keep], y[keep]
        else:
            x_fit, y_fit = x, y
    else:
        x_fit, y_fit = x, y
    solution = torch.linalg.lstsq(x_fit, y_fit).solution
    fitted = (x @ solution).reshape(image.shape)
    # On a cutout only the subject is mapped: the offset of the map would
    # tint the black around it, which is no error of the splat's.
    return fitted if weight is None else torch.where(weight[..., None] > 0.5, fitted, image)


def score(ply, views, masked, rasterize, device, lpips_net=None, align_steps=0, color_correct=False):
    """Mean PSNR, SSIM and LPIPS (None without the package) of `views`
    rendered from the splat."""
    import torch

    g = {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in read_ply(ply).items()}
    colors = torch.cat([g["sh0"][:, None, :], g["shN"]], dim=1)
    degree = int(round(colors.shape[1] ** 0.5)) - 1
    black = torch.zeros(3, device=device)
    psnr, ssim, lp, posed = [], [], [], []
    for v in views:
        height, width = v["image"].shape[:2]

        def render(w2c):
            return rasterize(
                means=g["means"], quats=g["quats"], scales=torch.exp(g["scales"]), opacities=torch.sigmoid(g["opacities"]), colors=colors,
                viewmats=w2c[None], Ks=v["K"][None], width=width, height=height, sh_degree=degree,
                backgrounds=black[None] if masked else None, packed=False,
            )[0][0]

        target = tg.target_over(v["image"], black)
        matte = v["image"][..., 3].float() / 255.0 if v["image"].shape[-1] == 4 else None
        w2c = fit_camera(render, v["w2c"], target, align_steps, device) if align_steps > 0 else v["w2c"]
        with torch.no_grad():
            if align_steps > 0:
                # Also from the camera exactly as the dataset has it: what the
                # app's viewer and its retouch step would see.
                as_posed = render(v["w2c"])
                if color_correct:
                    as_posed = fit_colors(as_posed, target, matte)
                posed.append(float(-10 * torch.log10(torch.mean((as_posed.clamp(0, 1) - target) ** 2).clamp_min(1e-10))))
            image = render(w2c)
            if color_correct:
                image = fit_colors(image, target, matte)
            out = image.clamp(0, 1).permute(2, 0, 1)[None]
            gt = target.permute(2, 0, 1)[None]
            psnr.append(float(-10 * torch.log10(torch.mean((out - gt) ** 2).clamp_min(1e-10))))
            ssim.append(float(tg.ssim(out, gt)))
            if lpips_net is not None:
                lp.append(float(lpips_net(out * 2 - 1, gt * 2 - 1)))
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    return mean(psnr), mean(ssim), mean(lp), int(g["means"].shape[0]), mean(posed)


def table(results):
    cell = lambda v, fmt: "—" if v is None else format(v, fmt)
    # "as posed": PSNR from the held-out cameras exactly as given, shown when
    # the other columns come from cameras fitted to the splat.
    posed = any(r.get("psnr_as_posed") is not None for r in results)
    rows = [["trainer", "time", "VRAM", "Gaussians", "file", "PSNR", "SSIM", "LPIPS"] + (["as posed"] if posed else [])]
    for r in results:
        if "error" in r:
            rows.append([r["name"], "failed"] + [""] * (len(rows[0]) - 2))
            continue
        rows.append([r["name"], f"{r['seconds']:.0f} s", "—" if r["vram_mb"] is None else f"{r['vram_mb'] / 1024:.1f} GB", f"{r['gaussians']:,}",
                     f"{r['file_mb']:.0f} MB", cell(r["psnr"], ".2f") + " dB", cell(r["ssim"], ".4f"), cell(r["lpips"], ".4f")]
                    + ([cell(r.get("psnr_as_posed"), ".2f") + " dB"] if posed else []))
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip() for row in rows)


def main(argv=None, rasterize=None, device="cuda"):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("data")
    p.add_argument("--out", required=True)
    p.add_argument("--masks")
    p.add_argument("--steps", type=int, default=7000)
    p.add_argument("--max-resolution", type=int, default=1920)
    p.add_argument("--sh-degree", type=int, default=1)
    p.add_argument("--max-splats", type=int, default=1_000_000)
    p.add_argument("--ssim-weight", type=float, default=0.2)
    p.add_argument("--holdout", type=int, default=8)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--only")
    p.add_argument("--perturb-poses", type=float, default=0.0)
    p.add_argument("--perturb-exposure", type=float, default=0.0)
    p.add_argument("--holdout-arc", type=float, default=0.0)
    p.add_argument("--align-eval", type=int, default=None)
    p.add_argument("--color-correct", action="store_true")
    p.add_argument("--brush", default=os.path.join(HERE, "bin", "brush"))
    a = p.parse_args(argv)
    names = a.only.split(",") if a.only else DEFAULT
    configs = {}
    for name in names:
        base, *options = name.split(":")
        if base not in CONFIGS:
            raise SystemExit(f"unknown trainer {base} (there are: {', '.join(CONFIGS)})")
        configs[name] = dict(kind=CONFIGS[base]["kind"], args=CONFIGS[base]["args"] + options)

    import torch

    if rasterize is None:
        if not tg.ready():
            raise SystemExit("the scoring needs gsplat on a CUDA GPU: run this with host/.venv/bin/python after pnpm host:setup")
        from gsplat.rendering import rasterization as rasterize
    lpips_net = None
    try:
        import lpips

        lpips_net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    except Exception:  # not installed, or its weights can't be fetched
        pass

    masked = bool(a.masks)
    os.makedirs(a.out, exist_ok=True)
    train_dir, eval_dir, n_train, n_eval = split_dataset(a.data, a.out, a.holdout, a.masks, a.perturb_poses, a.perturb_exposure, a.holdout_arc)
    align_steps = a.align_eval if a.align_eval is not None else (100 if a.perturb_poses > 0 else 0)
    color_correct = a.color_correct or a.perturb_exposure > 0
    damaged = [
        "held out: one continuous arc" if a.holdout_arc > 0 else "",
        f"training poses off by {a.perturb_poses}°" if a.perturb_poses else "", f"training exposure off by up to {a.perturb_exposure:.0%}" if a.perturb_exposure else "",
        "held-out cameras fitted to each splat" if align_steps else "", "renders colour-matched before scoring" if color_correct else "",
    ]
    print(f"{n_train} training views, {n_eval} held out · {a.steps} steps at up to {a.max_resolution} px · SH {a.sh_degree}{' · cutout' if masked else ''}{''.join(' · ' + d for d in damaged if d)}", flush=True)
    views = tg.load_dataset(eval_dir, a.max_resolution, masked)
    for v in views:
        v["image"] = torch.from_numpy(v["image"]).to(device)
        v["K"] = torch.from_numpy(v["K"]).to(device)
        v["w2c"] = torch.from_numpy(v["w2c"]).to(device)

    results = []
    for name in names:
        print(f"{name} …", flush=True)
        try:
            seconds, vram, ply = run_trainer(name, configs[name], a, train_dir, os.path.join(a.out, name.replace(":", "")), masked)
            psnr, ssim, lp, count, posed = score(ply, views, masked, rasterize, device, lpips_net, align_steps, color_correct)
            results.append(dict(name=name, seconds=seconds, vram_mb=vram, gaussians=count, file_mb=os.path.getsize(ply) / 2**20, psnr=psnr, ssim=ssim, lpips=lp, psnr_as_posed=posed, ply=ply))
        except Exception as e:  # one trainer failing shouldn't lose the others
            print(f"  {e}", flush=True)
            results.append(dict(name=name, error=str(e)))
    with open(os.path.join(a.out, "bench.json"), "w") as f:
        json.dump(dict(settings=vars(a), train_views=n_train, eval_views=n_eval, results=results), f, indent=1)
    print("\n" + table(results))
    print(f"\nSplats and logs are in {a.out}; bench.json has the numbers.")
    return results


if __name__ == "__main__":
    main()
