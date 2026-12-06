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
      [--finish 3000] [--pose-opt] [--pose-opt-lr 3e-4] [--eval-fit] [--eval-fit-steps 50] [--exposure-opt] [--warp-opt 8] [--warp-reach 8] [--alpha-weight 0.1]
      [--mcmc-parents error|opacity] [--start <splat.ply>] [--cameras <cameras_refined.json>]
  python host/train_gsplat.py --self-test     renders a test image on the GPU

Follows gsplat's examples/simple_trainer.py. What it does for the result:

- Trains in a normalized frame (cameras centred, their spread scaled to 1)
  and writes the splat back in the dataset's own units: gsplat's learning
  rates, regularizers and near plane assume a scene of about that size, and
  an SfM model can come out at any scale.
- Strategy "mcmc" (default): gsplat's MCMC with a fixed budget of Gaussians
  (1M, or 400k for cutouts), placing new ones where the render is still
  wrong. On the test orbits of docs/host.md it gave the best scores, at
  about twice the time and several times the Gaussians of "default", the
  classic densification (grow by gradient, prune, reset).
- Cutouts also tie the rendered opacity to the matte.
- --pose-opt lets each training camera move a little: on poses off by a
  third of a degree it won back nearly all of the lost quality. The splat is
  then moved back into the dataset's cameras' frame before it is written.
- Gaussians that end up transparent are left out of the .ply.
- --start goes on from a splat file in the dataset's frame (one this
  trainer wrote, or one made from it, such as host/sharp_fuse.py's
  fused.ply) instead of the sparse points: its Gaussians as they are, all
  of their colours from the first step, positions moving at a tenth of the
  usual rate, and the score of the start itself as evaluation 0. With the
  cameras the first training refined in sparse/0, --pose-opt is not needed.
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


def with_cameras(views, path):
    """The views a cameras_refined.json lists (what a training with
    --pose-opt wrote: its training views), each with the camera it gives;
    the rest, held out of that training and never refined, are left out."""
    with open(path) as f:
        listed = {os.path.splitext(c["name"])[0]: c for c in json.load(f)["images"]}
    kept = []
    for v in views:
        c = listed.get(os.path.splitext(v["name"])[0])
        if c is None:
            continue
        qw, qx, qy, qz = np.asarray(c["q"], np.float64) / np.linalg.norm(c["q"])
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
            [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
            [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)],
        ]
        w2c[:3, 3] = c["t"]
        kept.append({**v, "w2c": w2c})
    if len(kept) < 3:
        raise ValueError(f"{path} lists only {len(kept)} of the dataset's images")
    return kept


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


def read_splat(path):
    """A 3DGS .ply as `write_ply` writes one: (property names, [N, P] float32)."""
    with open(path, "rb") as f:
        raw = f.read()
    mark = b"end_header\n"
    end = raw.find(mark)
    if end < 0:
        raise ValueError(f"{path} is not a .ply")
    header = raw[:end].decode("ascii", "replace").split("\n")
    elements = [line.split() for line in header if line.startswith("element ")]
    properties = [line.split() for line in header if line.startswith("property ")]
    if "format binary_little_endian 1.0" not in header or len(elements) != 1 or elements[0][1] != "vertex" or any(len(q) != 3 or q[1] != "float" for q in properties):
        raise ValueError(f"{path} is not a splat as this trainer writes one (binary, one element, float properties)")
    count, names = int(elements[0][2]), [q[2] for q in properties]
    return names, np.frombuffer(raw, "<f4", count * len(names), end + len(mark)).reshape(count, len(names))


def start_splats(path, sh_degree, centre, scale, device):
    """The Gaussians of a splat file in the dataset's frame, in the normalized
    frame: what a training goes on from (--start). Colours beyond `sh_degree`
    are dropped, missing ones start at zero; rows with a number that isn't
    finite are left out."""
    import torch

    names, rows = read_splat(path)
    rows = rows[np.isfinite(rows).all(1)]
    column = lambda *wanted: torch.from_numpy(np.ascontiguousarray(rows[:, [names.index(n) for n in wanted]])).float().to(device)
    n = rows.shape[0]
    rest = sorted((name for name in names if name.startswith("f_rest_")), key=lambda name: int(name[7:]))
    have, want = len(rest) // 3, (sh_degree + 1) ** 2 - 1
    shN = torch.zeros(n, want, 3, device=device)
    if have and want:
        # The file keeps each channel's coefficients together.
        shN[:, : min(have, want)] = column(*rest).reshape(n, 3, have).permute(0, 2, 1)[:, : min(have, want)]
    return torch.nn.ParameterDict({
        "means": torch.nn.Parameter((column("x", "y", "z") - torch.as_tensor(centre, device=device)) * scale),
        "scales": torch.nn.Parameter(column("scale_0", "scale_1", "scale_2") + math.log(scale)),
        "quats": torch.nn.Parameter(torch.nn.functional.normalize(column("rot_0", "rot_1", "rot_2", "rot_3"), dim=-1)),
        "opacities": torch.nn.Parameter(column("opacity")[:, 0].clamp(-12, 12)),
        "sh0": torch.nn.Parameter(column("f_dc_0", "f_dc_1", "f_dc_2")[:, None, :]),
        "shN": torch.nn.Parameter(shN),
    })


def fit_similarity(source, target):
    """(s, R, t) with target ≈ s · R · source + t in the least-squares sense
    (Umeyama), for points [N, 3]; None when the points don't span a plane
    (collinear cameras: the rotation about their line is then anyone's guess)."""
    source, target = np.asarray(source, np.float64), np.asarray(target, np.float64)
    mu_s, mu_t = source.mean(0), target.mean(0)
    a, b = source - mu_s, target - mu_t
    U, S, Vt = np.linalg.svd(b.T @ a / len(source))
    if S[1] < 1e-6 * max(S[0], 1e-12):
        return None
    sign = np.diag([1.0, 1.0, np.sign(np.linalg.det(U) * np.linalg.det(Vt))])
    R = U @ sign @ Vt
    s = float(np.trace(np.diag(S) @ sign) / (a ** 2).sum(1).mean())
    return s, R, mu_t - s * R @ mu_s


def quat_from_matrix(R):
    """(w, x, y, z) of a rotation matrix."""
    t = np.trace(R)
    if t > 0:
        w = math.sqrt(1 + t) / 2
        return np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    r = math.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) / 2
    q = np.zeros(4)
    q[0] = (R[k, j] - R[j, k]) / (4 * r)
    q[1 + i], q[1 + j], q[1 + k] = r, (R[j, i] + R[i, j]) / (4 * r), (R[k, i] + R[i, k]) / (4 * r)
    return q


def move_splat(means, scales, quats, shN, similarity):
    """The Gaussians carried along by x → s · R · x + t: positions, log scales,
    rotations (w, x, y, z) and the colours' first directional band. The higher
    bands are left as they are: the frames this corrects differ by a fraction
    of a degree, far below what those bands resolve."""
    import torch

    s, R, t = similarity
    R_t = torch.as_tensor(R, dtype=means.dtype, device=means.device)
    means = s * means @ R_t.T + torch.as_tensor(t, dtype=means.dtype, device=means.device)
    scales = scales + math.log(s)
    w0, x0, y0, z0 = (float(c) for c in quat_from_matrix(R))
    w, x, y, z = quats.unbind(-1)
    quats = torch.stack([w0 * w - x0 * x - y0 * y - z0 * z, w0 * x + x0 * w + y0 * z - z0 * y, w0 * y - x0 * z + y0 * w + z0 * x, w0 * z + x0 * y - y0 * x + z0 * w], -1)
    if shN.shape[1] >= 3:
        # Band 1 is a vector per colour channel: (−c3, −c1, c2) in x, y, z.
        v = torch.stack([-shN[:, 2], -shN[:, 0], shN[:, 1]], 1)
        v = torch.einsum("ij,njc->nic", R_t, v)
        shN = torch.cat([torch.stack([-v[:, 1], v[:, 2], -v[:, 0]], 1), shN[:, 3:]], 1)
    return means, scales, quats, shN


def dataset_pose(w2c, similarity, centre, scale):
    """A camera of the normalized training frame, as COLMAP stores one in the
    dataset's own frame: ((w, x, y, z), t), world to camera. `similarity`
    (x → s · R · x + t, or None) first takes the frame the camera is in back
    to the normalized frame of the dataset, as `move_splat` does the splat."""
    W = np.asarray(w2c, np.float64)
    s, R, t = similarity if similarity is not None else (1.0, np.eye(3), np.zeros(3))
    rotation = W[:3, :3] @ R.T
    # Camera space scales along with the world, which no picture can tell.
    translation = (s * W[:3, 3] - rotation @ t) / scale - rotation @ np.asarray(centre, np.float64)
    return quat_from_matrix(rotation), translation


def write_ply(path, params, centre, scale, min_opacity=0.0, similarity=None):
    """3DGS .ply in the dataset's units: logit opacity, log scales, SH with
    all of a channel's coefficients together. Gaussians at or below
    `min_opacity` are left out (what the strategies would prune or move: they
    add nothing to a render). `similarity` first moves the splat (see
    `move_splat`), in the normalized frame. Written beside the target and
    renamed, so a reader never sees half a file. Returns the number of
    Gaussians written."""
    import torch

    with torch.no_grad():
        keep = torch.sigmoid(params["opacities"]) > min_opacity
        if not bool(keep.any()):
            keep = torch.ones_like(keep)
        n = int(keep.sum())
        means, scales, quats, shN = params["means"][keep], params["scales"][keep], params["quats"][keep], params["shN"][keep]
        if similarity is not None:
            means, scales, quats, shN = move_splat(means, scales, quats, shN, similarity)
        # Back out of the normalized frame: x = x' / scale + centre.
        means = means / scale + torch.as_tensor(centre, device=keep.device)
        scales = scales - math.log(scale)
        rest = shN.permute(0, 2, 1).reshape(n, -1)
        quats = torch.nn.functional.normalize(quats, dim=-1)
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


def fine_steps(image):
    """How much fine contrast a picture [H, W, 3] has: the steps between
    neighbouring pixels' brightness, summed."""
    grey = image[..., :3].mean(-1)
    return float((grey[:, 1:] - grey[:, :-1]).abs().sum() + (grey[1:] - grey[:-1]).abs().sum())


def sharpened(image, percent, sigma=1.0):
    """A uint8 view image [H, W, 3 or 4] with an unsharp mask on its colour:
    each pixel moved away from the blur of its neighbourhood (a Gaussian of
    `sigma` pixels) by `percent` hundredths of their difference. In a cutout
    the blur is of the subject's pixels only, by their alpha, so the edge of
    the matte gets no rim; the alpha stays as it is."""
    import torch

    reach = max(1, int(3 * sigma + 0.5))
    taps = torch.arange(-reach, reach + 1, device=image.device, dtype=torch.float32)
    kernel = torch.exp(-(taps**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()

    def blur(planes):  # [C, H, W]
        planes = torch.nn.functional.pad(planes[:, None], (reach, reach, reach, reach), mode="replicate")
        planes = torch.nn.functional.conv2d(planes, kernel.view(1, 1, 1, -1))
        return torch.nn.functional.conv2d(planes, kernel.view(1, 1, -1, 1))[:, 0]

    colour = image[..., :3].float().permute(2, 0, 1)
    if image.shape[-1] == 4:
        alpha = image[..., 3].float()[None] / 255.0
        soft = blur(colour * alpha) / blur(alpha).clamp_min(1e-4)
        soft = torch.where(alpha > 0, soft, colour)
    else:
        soft = blur(colour)
    out = image.clone()
    out[..., :3] = (colour + (percent / 100.0) * (colour - soft)).round().clamp(0, 255).permute(1, 2, 0).to(image.dtype)
    return out


def target_over(image, background):
    """[H,W,3] float target from a uint8 view image; RGBA goes over `background`."""
    pixels = image.float() / 255.0
    if pixels.shape[-1] == 4:
        alpha = pixels[..., 3:4]
        return pixels[..., :3] * alpha + background * (1.0 - alpha)
    return pixels


# ---------- training ----------


SH_C1 = 0.4886025119029199
SH_C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396)
SH_C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154, -0.4570457994644658, 1.445305721320277, -0.5900435899266435)


def eval_sh(degree, dirs, coeffs):
    """Colours [N, 3] of spherical-harmonics coefficients [N, K, 3] seen along
    unit directions [N, 3], in 3DGS's convention (and gsplat's: the --self-test
    compares the two), with the +0.5 and the clamp gsplat applies."""
    import torch

    x, y, z = dirs.unbind(-1)
    c = coeffs
    out = SH_C0 * c[:, 0]
    if degree >= 1:
        out = out + SH_C1 * (-y[:, None] * c[:, 1] + z[:, None] * c[:, 2] - x[:, None] * c[:, 3])
    if degree >= 2:
        xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
        out = out + (SH_C2[0] * xy[:, None] * c[:, 4] + SH_C2[1] * yz[:, None] * c[:, 5] + SH_C2[2] * (2 * zz - xx - yy)[:, None] * c[:, 6]
                     + SH_C2[3] * xz[:, None] * c[:, 7] + SH_C2[4] * (xx - yy)[:, None] * c[:, 8])
        if degree >= 3:
            out = out + (SH_C3[0] * (y * (3 * xx - yy))[:, None] * c[:, 9] + SH_C3[1] * (xy * z)[:, None] * c[:, 10]
                         + SH_C3[2] * (y * (4 * zz - xx - yy))[:, None] * c[:, 11] + SH_C3[3] * (z * (2 * zz - 3 * xx - 3 * yy))[:, None] * c[:, 12]
                         + SH_C3[4] * (x * (4 * zz - xx - yy))[:, None] * c[:, 13] + SH_C3[5] * (z * (xx - yy))[:, None] * c[:, 14]
                         + SH_C3[6] * (x * (xx - 3 * yy))[:, None] * c[:, 15])
    return torch.clamp_min(out + 0.5, 0.0)


class GuidedMCMC:
    """3DGS-MCMC with its Gaussians placed where the image is still wrong.

    MCMC moves dead Gaussians next to live "parents" and, below its budget,
    adds 5% more; it picks parents in proportion to opacity, which piles
    Gaussians onto what is already well reconstructed. Here a parent is
    picked in proportion to the render error that varies inside its
    footprint, the part its single colour can't cancel: edges, texture, thin
    structures. Everything else is MCMC as gsplat does it.

    The method and its bookkeeping are Budget-3DGS's residual-variance
    relocation (github.com/BrunooCS/budget-3dgs, MIT, © 2026 Bruno Corcuera
    Sánchez), which measured +0.4 to +0.6 dB over MCMC at budgets of 50k to
    200k. The sums come from five extra render channels whose per-Gaussian
    values are zero: they add nothing to the image or to any other gradient,
    and their own gradient is, per Gaussian, the sum over its pixels of
    blending weight × a per-pixel field.
    """

    CHANNELS = 5

    def __init__(self, cap, start, stop, every, device, min_opacity=0.005, noise_lr=5e5):
        import torch

        self.cap, self.start, self.stop, self.every = cap, start, stop, every
        self.min_opacity, self.noise_lr = min_opacity, noise_lr
        self.binoms = torch.tensor([[math.comb(n, k) if k <= n else 0 for k in range(51)] for n in range(51)], dtype=torch.float32, device=device)
        self.score = None

    @staticmethod
    def fields(residual):
        """[H, W, 5] per-pixel fields for a residual [H, W, 3]: r, |r|², 1."""
        import torch

        return torch.cat([residual, residual.square().sum(-1, keepdim=True), torch.ones_like(residual[..., :1])], -1)

    def accumulate(self, grad):
        """One view's sums [N, 5] (the gradient of the extra channels)."""
        import torch

        with torch.no_grad():
            mass = grad[:, 4]
            # Σw|r|² − |Σw r|² / Σw: the weighted variance of the residual
            # inside the footprint, times its weight.
            unexplained = (grad[:, 3] - grad[:, :3].square().sum(-1) / mass.clamp_min(1e-6)).clamp_min(0)
            self.score = unexplained if self.score is None or self.score.shape != unexplained.shape else self.score + unexplained

    def step(self, params, optimizers, step, lr):
        import torch
        from gsplat.strategy import ops

        with torch.no_grad():
            if self.start < step < self.stop and step % self.every == 0:
                n = params["means"].shape[0]
                # The floor keeps Gaussians no view has reached from making
                # the weights sum to zero.
                weights = (self.score if self.score is not None and self.score.shape[0] == n else torch.zeros(n, device=params["means"].device)) + 1e-12
                dead = torch.sigmoid(params["opacities"]) <= self.min_opacity
                dead_idx, alive_idx = dead.nonzero(as_tuple=True)[0], (~dead).nonzero(as_tuple=True)[0]
                if len(dead_idx) and len(alive_idx):
                    parents = alive_idx[torch.multinomial(weights[alive_idx], len(dead_idx), replacement=True)]
                    self._split(params, optimizers, ops, parents, dead_idx)
                n = params["means"].shape[0]
                grow = min(self.cap, int(1.05 * n)) - n
                if grow > 0:
                    self._split(params, optimizers, ops, torch.multinomial(weights, grow, replacement=True), None)
                self.score = None
            ops.inject_noise_to_position(params=params, optimizers=optimizers, state={}, scaler=lr * self.noise_lr)

    def _split(self, params, optimizers, ops, parents, slots):
        """MCMC's split, which preserves what the parent rendered: into
        `slots` (dead Gaussians), or appended when `slots` is None."""
        import torch

        eps = torch.finfo(torch.float32).eps
        opacity, scales = torch.sigmoid(params["opacities"]), torch.exp(params["scales"])
        new_opacity, new_scales = ops.compute_relocation(opacities=opacity[parents], scales=scales[parents], ratios=torch.bincount(parents)[parents] + 1, binoms=self.binoms)
        new_opacity = new_opacity.clamp(self.min_opacity, 1 - eps)

        def param_fn(name, p):
            if name == "opacities":
                p[parents] = torch.logit(new_opacity)
            elif name == "scales":
                p[parents] = torch.log(new_scales)
            if slots is None:
                return torch.nn.Parameter(torch.cat([p, p[parents]]), requires_grad=p.requires_grad)
            p[slots] = p[parents]
            return torch.nn.Parameter(p, requires_grad=p.requires_grad)

        def optimizer_fn(key, v):
            # Adam's moments as in the 3DGS-MCMC reference: copies appended
            # start at zero and leave their parents alone, a relocation
            # resets the parents. Resetting parents while growing cost
            # Budget-3DGS about 0.8 dB on one scene.
            if slots is None:
                return torch.cat([v, torch.zeros((len(parents), *v.shape[1:]), device=v.device)])
            v[parents] = 0
            return v

        ops._update_param_with_optimizer(param_fn, optimizer_fn, params, optimizers)


def rotation_6d(d6):
    """[..., 6] → rotation matrices [..., 3, 3] (Zhou et al., the continuous
    6D representation): Gram-Schmidt on two vectors."""
    import torch
    import torch.nn.functional as F

    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    return torch.stack((b1, b2, torch.cross(b1, b2, dim=-1)), dim=-2)


def fit_camera(render, w2c, target, steps, device):
    """The camera near `w2c` from which the frozen splat looks most like
    `target` [H, W, 3]: a small rigid correction, by gradient descent on L1.
    Only the correction is differentiated: no gradient is left on the splat."""
    import torch

    delta = torch.zeros(9, device=device, requires_grad=True)
    identity = torch.tensor([1.0, 0, 0, 0, 1, 0], device=device)
    # Translation in units of the camera's distance from the world origin,
    # so one learning rate suits a scene of any scale.
    reach = float(torch.linalg.norm(w2c[:3, 3])) or 1.0
    optimizer = torch.optim.Adam([delta], lr=1e-3)

    def camera():
        D = torch.eye(4, device=device)
        D[:3, :3] = rotation_6d(delta[3:] + identity)
        D[:3, 3] = delta[:3] * reach
        return torch.linalg.inv(D) @ w2c

    best, best_loss = w2c, float("inf")
    with torch.enable_grad():
        for _ in range(steps + 1):
            current = camera()
            loss = torch.abs(render(current) - target).mean()
            if float(loss.detach()) < best_loss:
                best, best_loss = current.detach(), float(loss.detach())
            delta.grad = torch.autograd.grad(loss, delta)[0]
            optimizer.step()
    return best


def warped(image, field, reach):
    """`image` [H, W, C] resampled by a small smooth warp: `field` [2, c, c]
    (x and y, any size) is squashed to within `reach` pixels and stretched
    over the picture. All zeros: the picture as it is."""
    import torch
    import torch.nn.functional as F

    H, W = image.shape[:2]
    flow = F.interpolate(torch.tanh(field)[None], size=(H, W), mode="bicubic", align_corners=True)[0]
    ys, xs = torch.linspace(-1, 1, H, device=image.device), torch.linspace(-1, 1, W, device=image.device)
    grid = torch.stack([xs[None, :] + flow[0] * (2 * reach / max(W - 1, 1)), ys[:, None] + flow[1] * (2 * reach / max(H - 1, 1))], dim=-1)
    return F.grid_sample(image.permute(2, 0, 1)[None], grid[None], mode="bicubic", padding_mode="border", align_corners=True)[0].permute(1, 2, 0)


def make_warps(n_views, steps, device, cells, reach=8.0):
    """Per training view, a small smooth warp of its frame, learned beside
    the splat (--warp-opt): the frames of a generated video are not views of
    one solid object, a detail sits a few pixels elsewhere from one frame to
    the next, and no camera correction moves an ear by itself. What the
    frames disagree on, a rigid splat can only blur; with each frame allowed
    to give way by a few pixels, smoothly (`cells` control points a side, at
    most `reach` pixels), it need not. The frame is what is resampled, not
    the render: resampling softens a little, and a softened render would be
    trained sharper than its frame to make up for it. Starts as "no
    change", acts only in training, and is not exported.
    What all the frames would give way by together is taken out (each point
    of the warp, less its mean over the frames): that is no disagreement
    between them, only the splat somewhere else or another size, and left
    in, every frame ran to the limit while the splat shrank under its
    regularisers (test 44: 8.8 of 8 pixels on average, 4 dB lost).
    Returns (apply_warp(target, index), optimizer, scheduler, sizes, cost);
    sizes() is the mean and the largest shift learned, in pixels, and
    cost(index) what that frame's warp adds to the loss: giving way is not
    free."""
    import torch

    fields = torch.nn.Parameter(torch.zeros(n_views, 2, cells, cells, device=device))
    own = lambda index: fields[index] - fields.mean(dim=0)

    def apply_warp(target, index):
        return warped(target, own(index), reach)

    def cost(index):
        return (torch.tanh(own(index)) ** 2).mean()

    def sizes():
        with torch.no_grad():
            shift = reach * torch.tanh(fields - fields.mean(dim=0, keepdim=True)).norm(dim=1)
            return float(shift.mean()), float(shift.max())

    # A frame comes round once in as many steps as there are frames, and
    # Adam then moves its warp by some twenty times the rate (the momentum
    # of that one step, over a second moment that has all but forgotten the
    # last): 0.002 is a twentieth of the reach a visit.
    optimizer = torch.optim.Adam([fields], lr=0.002)
    # Not before the splat has its shape: a warp would fit the blur.
    warm = max(1, min(2000, steps // 5))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / warm) * 0.1 ** (step / steps))
    return apply_warp, optimizer, scheduler, sizes, cost


def fit_warp(image, target, cells, reach, steps):
    """`target` [H, W, 3] warped (as `warped` does) to lie on `image` as well
    as a small smooth warp can: for scoring a held-out frame the way the
    training frames were fitted. Returns the warped target."""
    import torch

    field = torch.zeros(2, cells, cells, device=image.device, requires_grad=True)
    optimizer = torch.optim.Adam([field], lr=0.05)
    image = image.detach()
    best, best_loss = target, float(torch.abs(image - target).mean())
    with torch.enable_grad():
        for _ in range(steps):
            moved = warped(target, field, reach)
            loss = torch.abs(image - moved).mean()
            if float(loss.detach()) < best_loss:
                best, best_loss = moved.detach().clamp(0, 1), float(loss.detach())
            field.grad = torch.autograd.grad(loss, field)[0]
            optimizer.step()
    return best


def make_refiners(n_views, steps, device, poses, exposure, pose_lr=3e-4):
    """Per training view, what is learned beside the splat to absorb what the
    dataset gets wrong, as gsplat's and Inria's trainers do:
    - poses: a small rigid correction of each camera (SfM is off by a
      fraction of a degree, and more on generated videos, which doubles
      contours);
    - exposure: an affine colour transform of each render (frames of a video
      drift in brightness and tint; without it the splat bakes the drift in
      as view-dependent haze).
    Both start as "no change", only act in training, and are not exported.
    The first view keeps its colours: without a fixed one the colours can
    trade a common tint with the splat. Every camera is refined, the first
    too: held where the dataset has it, it was the one frame whose own pose
    error stayed (22 dB among neighbours at 32 on a real video,
    docs/host.md), and the cameras drifting together is undone when the
    splat is written (`drift` in `train`). The pose rate warms up over the
    first steps, while the Gaussians are still too sparse to tell a wrong
    pose from a missing surface.
    Returns (apply_pose, apply_exposure, optimizers, schedulers); the first
    two are None when off."""
    import torch

    optimizers, schedulers, apply_pose, apply_exposure = [], [], None, None
    free = torch.ones(n_views, device=device)
    free[0] = 0.0
    if poses:
        delta = torch.nn.Parameter(torch.zeros(n_views, 9, device=device))
        identity = torch.tensor([1.0, 0, 0, 0, 1, 0], device=device)

        def apply_pose(w2c, index):
            # The correction acts in the camera's own frame: w2c' = D⁻¹ · w2c.
            D = torch.eye(4, device=device)
            D[:3, :3] = rotation_6d(delta[index, 3:] + identity)
            D[:3, 3] = delta[index, :3]
            return torch.linalg.inv(D) @ w2c

        opt = torch.optim.Adam([delta], lr=pose_lr, weight_decay=1e-6)
        warm = max(1, min(1000, steps // 10))
        optimizers.append(opt)
        schedulers.append(torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1.0, (step + 1) / warm) * 0.01 ** (step / steps)))
    if exposure:
        affine = torch.nn.Parameter(torch.eye(3, 4, device=device)[None].repeat(n_views, 1, 1))
        affine.register_hook(lambda g: g * free[:, None, None])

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


def hull_views(mesh_path, views, centre, scale, count, device, shrink=2, seed=0):
    """Where the subject is, from where no frame looks: `count` cameras of
    the orbit swung 20° to 70° up or down around the point the cameras look
    at, each with what a mesh of the subject (host/mesh.py: a closed solid)
    shows from there, at 1/`shrink` of the frames' size: its outline and its
    depth. The mesh comes in the dataset's frame and is taken to the
    training's. Returns a list of {w2c, K, width, height, solid, depth}."""
    import open3d as o3d
    import torch

    mesh = o3d.io.read_triangle_mesh(mesh_path)
    if not len(mesh.triangles):
        raise SystemExit(f"--hull: {mesh_path} has no triangles")
    vertices = ((np.asarray(mesh.vertices) - np.asarray(centre, np.float64)) * scale).astype(np.float32)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(vertices), o3d.core.Tensor(np.asarray(mesh.triangles).astype(np.uint32)))
    cameras = [v["w2c"].detach().cpu().numpy().astype(np.float64) for v in views]
    # The point nearest to every camera's viewing ray.
    A, b = np.zeros((3, 3)), np.zeros(3)
    for m in cameras:
        R, eye = m[:3, :3], -m[:3, :3].T @ m[:3, 3]
        across = np.eye(3) - np.outer(R[2], R[2])
        A, b = A + across, b + across @ eye
    pivot = np.linalg.solve(A + 1e-8 * np.eye(3), b)
    rng = np.random.default_rng(seed)
    out = []
    for k in range(count):
        at = (k * len(views)) // count
        v, w2c = views[at], cameras[at]
        R, t = w2c[:3, :3], w2c[:3, 3]
        x, y, z = R[0]  # the camera's right, in the world: what it swings around
        cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        deg = math.radians((20 + 50 * rng.random()) * (1 if k % 2 else -1))
        turn = np.eye(3) + math.sin(deg) * cross + (1 - math.cos(deg)) * (cross @ cross)
        swung = np.eye(4)
        swung[:3, :3] = R @ turn.T
        swung[:3, 3] = R @ (pivot - turn.T @ pivot) + t
        K = v["K"].detach().cpu().numpy().astype(np.float64).copy()
        K[:2] /= shrink
        height, width = v["image"].shape[0] // shrink, v["image"].shape[1] // shrink
        ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
        rays = np.stack([(xs + 0.5 - K[0, 2]) / K[0, 0], (ys + 0.5 - K[1, 2]) / K[1, 1], np.ones_like(xs)], -1)
        origin = np.broadcast_to(-swung[:3, :3].T @ swung[:3, 3], rays.shape)
        # The rays are one long along the camera's axis: their length to the hit is its depth.
        depth = scene.cast_rays(o3d.core.Tensor(np.concatenate([origin, rays @ swung[:3, :3]], -1).astype(np.float32)))["t_hit"].numpy()
        solid = np.isfinite(depth)
        out.append({
            "w2c": torch.as_tensor(swung, dtype=torch.float32, device=device), "K": torch.as_tensor(K, dtype=torch.float32, device=device), "width": width, "height": height,
            "solid": torch.as_tensor(solid, device=device), "depth": torch.as_tensor(np.where(solid, depth, 0).astype(np.float32), device=device),
        })
    return out


def effective_rank(log_scales):
    """1 for a line, 2 for a disc, 3 for a ball: exp of the entropy of each
    Gaussian's variances as shares of their sum."""
    import torch

    share = torch.softmax(2 * log_scales, dim=-1)
    return torch.exp(-(share * torch.log(share.clamp_min(1e-12))).sum(-1))


def train(args, rasterize=None, device="cuda"):
    import torch

    if rasterize is None:
        from gsplat.rendering import rasterization as rasterize
    from gsplat.strategy import DefaultStrategy, MCMCStrategy

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    steps = max(1, args.steps)
    # The last `finish` of the steps are quiet (--finish): everything that
    # shapes the training is laid out over the ones before them.
    finish = max(0, min(args.finish, steps - 1))
    main = steps - finish
    mcmc = args.strategy == "mcmc"

    views = load_dataset(args.data, args.max_resolution, args.masked)
    if args.cameras:
        views = with_cameras(views, args.cameras)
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
    if args.sharpen > 0:
        # A splat draws a little softer than the pictures it learned from:
        # pictures a little sharper than they are lean against that. The
        # held-out frames stay as they are, so the scores are against the
        # video itself.
        for v in train_views:
            v["image"] = sharpened(v["image"], args.sharpen)
        say(t="log", line=f"the {len(train_views)} training frames are sharpened by {args.sharpen:g}% (an unsharp mask of one pixel){'; the held-out frames stay as they are' if eval_views else ''}")

    cap = max(1000, min(args.max_splats, args.mcmc_cap)) if mcmc else args.max_splats
    # From a splat that is in place already, positions move at a tenth of the
    # rate that takes sparse points to a splat.
    lr_mean = args.lr_mean if args.lr_mean is not None else (1.6e-5 if args.start else 1.6e-4)
    # gsplat's MCMC preset starts from smaller, more opaque Gaussians.
    if args.start:
        params = start_splats(args.start, args.sh_degree, centre, world_scale, device)
        # What is there stays: the budget is at least that.
        cap = max(cap, params["means"].shape[0])
        say(t="log", line=f"going on from the {params['means'].shape[0]:,} Gaussians of {os.path.basename(args.start)}: all of their colours from the first step, positions at {lr_mean:g}")
    else:
        params = create_splats(xyz, rgb, args.sh_degree, device, args.seed, init_opacity=0.5 if mcmc else 0.1, init_scale=0.1 if mcmc else 1.0, max_points=cap)

    lrs = {"means": lr_mean * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    optimizers = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15) for k, lr in lrs.items()}
    means_schedule = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / main))

    guided = None
    if mcmc:
        start, stop, every = mcmc_schedule(main, args.growth_stop_iter, params["means"].shape[0], cap)
        strategy = MCMCStrategy(cap_max=cap, refine_start_iter=start, refine_stop_iter=stop, refine_every=every, verbose=False)
        strategy.check_sanity(params, optimizers)
        state = strategy.initialize_state()
        grow_threshold = None
        if args.mcmc_parents == "error":
            guided = GuidedMCMC(cap, start, stop, every, device)
    else:
        # 3DGS grows for the first half of 30k steps and resets opacity every
        # 3k; shorter runs keep the proportions.
        stop = args.growth_stop_iter if args.growth_stop_iter is not None else main // 2
        stop = max(1, min(stop, main))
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
    # The colours' directional bands come in one by one, except on a splat that has them.
    sh_interval = min(1000, max(1, main // 10)) if not args.start else 0
    loss_ssim, ssim_name = make_ssim(device)
    for i, v in enumerate(train_views):
        v["index"] = i
    apply_pose, apply_exposure, extra_optimizers, extra_schedulers = make_refiners(len(train_views), main, device, args.pose_opt, args.exposure_opt, args.pose_opt_lr)
    apply_warp = warp_sizes = None
    if args.warp_opt > 0:
        apply_warp, warp_optimizer, warp_scheduler, warp_sizes, warp_cost = make_warps(len(train_views), main, device, args.warp_opt, args.warp_reach)
        extra_optimizers, extra_schedulers = [*extra_optimizers, warp_optimizer], [*extra_schedulers, warp_scheduler]
    hull = hull_views(args.hull, train_views, centre, world_scale, args.hull_views, device) if args.hull else []
    alpha_weight = args.alpha_weight if args.masked else 0.0
    extras = [name for name, on in (
        ("error-guided placement", guided is not None), ("absolute gradients", args.absgrad and not mcmc), ("revised opacity", args.revised_opacity and not mcmc),
        (f"camera refinement at {args.pose_opt_lr:g}", args.pose_opt), ("held-out cameras fitted before scoring", (args.pose_opt or args.eval_fit) and bool(eval_views)), ("exposure compensation", args.exposure_opt), (f"each frame may give way by a smooth warp, {args.warp_opt}×{args.warp_opt} points, up to {args.warp_reach:g} px", args.warp_opt > 0), (f"opacity loss {alpha_weight:g}", alpha_weight > 0), (f"needle penalty {args.erank_reg:g}", args.erank_reg > 0),
        ((f"nothing beyond a mesh's outline (by {args.hull_margin:g} of the width)" if args.hull_margin > 0 else "a mesh's outline and depth") + f" from {len(hull)} places above and below the orbit, weight {args.hull_weight:g}" + (f", plain colours there {args.hull_plain:g}" if args.hull_plain > 0 else ""), bool(hull)), (f"the last {finish:,} steps quiet", finish > 0), (f"flat Gaussians {args.flatten:g}", args.flatten > 0), (f"normals along the depth's slope {args.normal_weight:g}", args.normal_weight > 0),
    ) if on]
    say(t="log", line=f"strategy: {'MCMC, budget ' + format(cap, ',') if mcmc else 'classic densification, up to ' + format(cap, ',')} Gaussians; growth until step {stop}; SSIM: {ssim_name}{'; ' + ', '.join(extras) if extras else ''}")

    def render(view, sh_degree, background=None, training=False, probe=None):
        """(image, alpha, info); with `probe` ([N, k] zeros), the image carries
        k more channels blended with the same weights as the colours."""
        height, width = view["image"].shape[:2]
        w2c = apply_pose(view["w2c"], view["index"]) if training and apply_pose else view["w2c"]
        colors = torch.cat([params["sh0"], params["shN"]], dim=1)
        if probe is not None:
            # The colours are worked out here, so that the extra channels can
            # ride along with them in one rasterization.
            eye = -w2c[:3, :3].T @ w2c[:3, 3]
            dirs = torch.nn.functional.normalize(params["means"] - eye, dim=-1)
            colors = torch.cat([eval_sh(sh_degree, dirs, colors), probe], dim=-1)
            if background is not None:
                background = torch.cat([background, torch.zeros(probe.shape[1], device=device)])
            sh_degree = None
        return rasterize(
            means=params["means"],
            quats=params["quats"],
            scales=torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]),
            colors=colors,
            viewmats=w2c[None],
            Ks=view["K"][None],
            width=width,
            height=height,
            sh_degree=sh_degree,
            backgrounds=background[None] if background is not None else None,
            packed=False,
            absgrad=training and args.absgrad and not mcmc,
        )

    def hull_agreement(h):
        """From a place no frame looks from (hull_views): how far the splat's
        opacity is from the mesh's outline, and its depth from the mesh's
        where both have the subject; with --hull-plain, also how far its
        colours there are from each Gaussian's one colour, the bands of
        direction having learnt nothing about that side."""
        scales, opacities = torch.exp(params["scales"]), torch.sigmoid(params["opacities"])
        cam_z = (params["means"] @ h["w2c"][:3, :3].T + h["w2c"][:3, 3])[:, 2:3]
        shot = lambda colors, degree: rasterize(
            means=params["means"], quats=params["quats"], scales=scales, opacities=opacities, colors=colors,
            viewmats=h["w2c"][None], Ks=h["K"][None], width=h["width"], height=h["height"], sh_degree=degree, packed=False,
        )
        image, alpha, _ = shot(cam_z, None)
        shown, solid = alpha[0, ..., 0], h["solid"].float()
        if args.hull_margin > 0:
            # Only what is clear of the mesh's outline counts, by a margin
            # for what the mesh has wrong: haze, streaks and floaters go,
            # and the subject is left as the frames made it. (Held to the
            # outline itself, and to the mesh's depth, the grey dragon lost
            # 2 dB from its own frames: test 46.)
            reach = max(1, round(args.hull_margin * h["width"]))
            beyond = torch.nn.functional.max_pool2d(solid[None, None], 2 * reach + 1, stride=1, padding=reach)[0, 0] < 0.5
            loss = (shown * beyond).mean()
        else:
            loss = torch.abs(shown - solid).mean()
            both = h["solid"] & (shown.detach() > 0.5)
            if bool(both.any()):
                depth = image[0, ..., 0] / shown.clamp_min(1e-6)
                loss = loss + (torch.abs(depth - h["depth"])[both]).mean() / scene_scale
        if args.hull_plain > 0 and args.sh_degree > 0:
            banded = shot(torch.cat([params["sh0"], params["shN"]], dim=1), args.sh_degree)[0][0]
            plain = shot(params["sh0"], 0)[0][0].detach()
            loss = loss + args.hull_plain * torch.abs(banded - plain).mean()
        return loss

    def normal_agreement(view):
        """How far the Gaussians' own normals (their thinnest axis) are from
        the slope of the depth they render together, at half the frame's
        size: 0 when every one of them lies along the surface they all make
        (the normal consistency of 2D Gaussian Splatting)."""
        height, width = view["image"].shape[0] // 2, view["image"].shape[1] // 2
        w2c = apply_pose(view["w2c"], view["index"]).detach() if apply_pose else view["w2c"]
        K = view["K"].clone()
        K[:2] = K[:2] * 0.5
        scales = torch.exp(params["scales"])
        w, x, y, z = torch.nn.functional.normalize(params["quats"], dim=-1).unbind(-1)
        axes = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)
        thin = scales.argmin(-1)
        normal = axes[torch.arange(len(thin), device=device), :, thin] @ w2c[:3, :3].T
        cam = params["means"] @ w2c[:3, :3].T + w2c[:3, 3]
        normal = normal * -torch.sign((normal * cam).sum(-1, keepdim=True)).detach()  # towards the camera
        image, alpha, _ = rasterize(
            means=params["means"], quats=params["quats"], scales=scales, opacities=torch.sigmoid(params["opacities"]), colors=torch.cat([normal, cam[:, 2:3]], -1),
            viewmats=w2c[None], Ks=K[None], width=width, height=height, sh_degree=None, packed=False,
        )
        shown = alpha[0, ..., 0]
        depth = image[0, ..., 3] / shown.clamp_min(1e-6)
        ys, xs = torch.meshgrid(torch.arange(height, device=device, dtype=torch.float32), torch.arange(width, device=device, dtype=torch.float32), indexing="ij")
        points = torch.stack([(xs + 0.5 - K[0, 2]) / K[0, 0] * depth, (ys + 0.5 - K[1, 2]) / K[1, 1] * depth, depth], -1)
        du, dv = torch.zeros_like(points), torch.zeros_like(points)
        du[:, 1:-1] = points[:, 2:] - points[:, :-2]
        dv[1:-1] = points[2:] - points[:-2]
        slope = torch.nn.functional.normalize(torch.linalg.cross(du, dv), dim=-1)
        slope = slope * -torch.sign((slope * points).sum(-1, keepdim=True)).detach()
        # Away from the outline, where the depth is a blend with nothing.
        inner = -torch.nn.functional.max_pool2d(-(shown.detach() > 0.5).float()[None, None], 5, stride=1, padding=2)[0, 0] > 0.5
        if not bool(inner.any()):
            return shown.sum() * 0
        return ((shown - (image[0, ..., :3] * slope).sum(-1)) * inner).sum() / inner.sum()

    def drift():
        """Where refining left the cameras, as the similarity that takes that
        frame back to the dataset's. Nothing ties the refined cameras to
        where they started: they and the splat can slide, turn and scale
        together, and what the app does afterwards (showing the cameras,
        retouch, the pose check) uses the dataset's cameras."""
        if not apply_pose:
            return None
        with torch.no_grad():
            centre_of = lambda w2c: (-w2c[:3, :3].T @ w2c[:3, 3]).cpu().numpy()
            refined = [centre_of(apply_pose(v["w2c"], v["index"])) for v in train_views]
            return fit_similarity(refined, [centre_of(v["w2c"]) for v in train_views])

    eval_fix = {}  # per held-out view, the correction its last fit found
    fit_eval = bool(apply_pose) or args.eval_fit

    def evaluate(step):
        """PSNR and SSIM of the held-out views. With camera refinement, each
        held-out camera is first fitted to the splat as it is, the splat left
        alone: the training cameras were corrected and these never were, so
        from the dataset's poses the score would measure their error and not
        the splat. `psnr_as_posed` is that score, for comparison."""
        if not eval_views:
            return
        psnrs, ssims, posed, giving = [], [], [], []
        fit_warps = args.eval_fit_warp or args.warp_opt
        fine_out = fine_frame = 0.0
        pictures, used = {}, []
        black = torch.zeros(3, device=device)
        background = black if args.masked else None
        moved = drift()
        for i, v in enumerate(eval_views):
            w2c = v["w2c"]
            if moved:
                # The held-out camera, seen from the frame the splat is in
                # until it is exported: x → s·R·x + t goes back.
                s_d, R_d, t_d = moved
                R_d, t_d = torch.as_tensor(R_d, dtype=torch.float32, device=device), torch.as_tensor(t_d, dtype=torch.float32, device=device)
                w2c = v["w2c"].clone()
                w2c[:3, 3] = (v["w2c"][:3, :3] @ t_d + v["w2c"][:3, 3]) / s_d
                w2c[:3, :3] = v["w2c"][:3, :3] @ R_d
            gt = target_over(v["image"], black)
            shot = lambda camera: render({**v, "w2c": camera}, args.sh_degree, background)[0][0]
            psnr_of = lambda image: float(-10 * torch.log10(torch.mean((image.clamp(0, 1) - gt) ** 2).clamp_min(1e-10)))
            with torch.no_grad():
                out = shot(w2c)
                posed.append(psnr_of(out))
            if fit_eval:
                # A camera fitted at the last evaluation starts from there
                # and needs fewer steps.
                again = i in eval_fix
                start = eval_fix[i] @ w2c if again else w2c
                fitted = fit_camera(shot, start, gt, max(1, args.eval_fit_steps // 3) if again else args.eval_fit_steps, device)
                with torch.no_grad():
                    refit = shot(fitted)
                    if psnr_of(refit) >= posed[-1]:
                        out = refit
                        eval_fix[i] = fitted @ torch.linalg.inv(w2c)
            psnrs.append(psnr_of(out))
            if fit_warps:
                # The same splat against the frame given way by a small
                # smooth warp, as a training frame may with --warp-opt: what
                # is left is what the splat lacks, not where the frame put it.
                gave = fit_warp(out[..., :3].clamp(0, 1), gt, fit_warps, args.warp_reach, args.eval_fit_steps)
                giving.append(float(-10 * torch.log10(torch.mean((out[..., :3].clamp(0, 1) - gave) ** 2).clamp_min(1e-10))))
            with torch.no_grad():
                ssims.append(float(ssim(out.clamp(0, 1).permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])))
                fine_out, fine_frame = fine_out + fine_steps(out.clamp(0, 1)), fine_frame + fine_steps(gt)
                if args.eval_save:
                    # The frame and the splat from the camera it was scored
                    # from, side by side; a cutout over grey, where a dark
                    # subject shows better than over the black it is scored on.
                    from PIL import Image

                    grey = torch.full((3,), 0.5, device=device) if args.masked else None
                    camera = eval_fix[i] @ w2c if i in eval_fix else w2c
                    pair = torch.cat([target_over(v["image"], grey), render({**v, "w2c": camera}, args.sh_degree, grey)[0][0][..., :3].clamp(0, 1)], dim=1)
                    os.makedirs(args.eval_save, exist_ok=True)
                    stem = os.path.splitext(v["name"])[0]
                    Image.fromarray((pair * 255).round().byte().cpu().numpy()).save(os.path.join(args.eval_save, stem + ".jpg"), quality=88)
                    pictures[stem] = {"psnr": psnrs[-1], "ssim": ssims[-1], "psnr_as_posed": posed[-1]}
                    used.append((v, camera))
        with torch.no_grad():
            shown = torch.sigmoid(params["opacities"]) > args.min_opacity
            rank = effective_rank(params["scales"][shown])
            shapes = {"mean_rank": float(rank.mean()), "needles": float((rank < 1.2).float().mean())} if rank.numel() else {}
        if pictures:
            # The training frames from their refined cameras as well: a frame
            # the splat can't match even after training on it disagrees with
            # the others (a subject that moved, a generated video that isn't
            # one solid object), which held-out scores alone can't tell from
            # a splat that fails between its frames.
            fitted_train = {}
            with torch.no_grad():
                for v in train_views:
                    image = render(v, args.sh_degree, background, training=True)[0][0][..., :3]
                    if apply_exposure:
                        image = apply_exposure(image, v["index"])
                    fitted_train[os.path.splitext(v["name"])[0]] = float(-10 * torch.log10(torch.mean((image.clamp(0, 1) - target_over(v["image"], black)) ** 2).clamp_min(1e-10)))
            with open(os.path.join(args.eval_save, "scores.json"), "w") as f:
                json.dump({"iter": step, "shapes": shapes, "views": pictures, "train": fitted_train}, f, indent=1)
            with torch.no_grad():
                off_orbit(used)
        if shapes:
            say(t="log", line=f"shapes at step {step}: effective rank {shapes['mean_rank']:.2f} on average (1 a line, 2 a disc, 3 a ball), {100 * shapes['needles']:.0f}% needles (under 1.2)")
        mean = lambda xs: sum(xs) / len(xs)
        # `fine`: the splat's fine contrast over the frames' own. Under 1 it
        # is softer than the video; over 1 it has detail the video hasn't.
        fine = fine_out / max(fine_frame, 1e-9)
        more = {"psnr_as_posed": mean(posed)} if fit_eval else {}
        if giving:
            more["psnr_warped"] = mean(giving)
        if warp_sizes:
            more["warp_mean_px"], more["warp_max_px"] = (round(x, 2) for x in warp_sizes())
        say(t="eval", iter=step, psnr=mean(psnrs), ssim=mean(ssims), fine=fine, **more)

    def off_orbit(used, tilts=(-30, -15, 0, 15, 30), width=640):
        """Views the video doesn't have, as one sheet: the cameras of four
        held-out frames swung down and up around the point the cameras look
        at, each row beside the frame itself. Nothing to score there, but it
        is where a splat that only fits its own frames shows."""
        from PIL import Image, ImageDraw, ImageFont

        try:
            font = ImageFont.load_default(size=22)
        except TypeError:  # Pillow before 10.1
            font = ImageFont.load_default()
        eye = torch.eye(3, device=device)
        R = torch.stack([w[:3, :3] for _, w in used])
        centres = -(R.transpose(1, 2) @ torch.stack([w[:3, 3] for _, w in used])[..., None])[..., 0]
        # The point nearest to every camera's viewing ray.
        across = eye[None] - R[:, 2, :, None] * R[:, 2, None, :]
        pivot = torch.linalg.solve(across.sum(0) + 1e-8 * eye, (across @ centres[..., None]).sum(0))[:, 0]
        grey = torch.full((3,), 0.5, device=device) if args.masked else None
        tile = lambda image: Image.fromarray((image.clamp(0, 1) * 255).round().byte().cpu().numpy())
        rows = []
        for k in sorted({round(j * len(used) / 4) % len(used) for j in range(4)}):
            v, w2c = used[k]
            Rv, tv, centre = w2c[:3, :3], w2c[:3, 3], centres[k]
            x, y, z = Rv[0].tolist()  # the camera's right, in the world: what it swings around
            K = torch.tensor([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=torch.float32, device=device)
            turn = lambda deg: eye + math.sin(math.radians(deg)) * K + (1 - math.cos(math.radians(deg))) * (K @ K)
            # Which way is up for this camera: its own -y.
            rises = float(((turn(1.0) @ (centre - pivot) + pivot - centre) * -Rv[1]).sum()) > 0
            images = [("the video's frame", tile(target_over(v["image"], grey)))]
            for deg in tilts:
                Rm = turn(deg if rises else -deg)
                swung = w2c.clone()
                swung[:3, :3] = Rv @ Rm.T
                swung[:3, 3] = Rv @ (pivot - Rm.T @ pivot) + tv
                label = "the splat, same angle" if deg == 0 else f"the splat, {abs(deg)}° {'higher' if deg > 0 else 'lower'}"
                images.append((label, tile(render({**v, "w2c": swung}, args.sh_degree, grey)[0][0][..., :3])))
            rows.append((os.path.splitext(v["name"])[0], images))
        height = round(width * rows[0][1][0][1].height / rows[0][1][0][1].width)
        sheet = Image.new("RGB", (width * (len(tilts) + 1), height * len(rows)), (128, 128, 128))
        draw = ImageDraw.Draw(sheet)
        for r, (name, images) in enumerate(rows):
            for c, (label, image) in enumerate(images):
                sheet.paste(image.resize((width, height), Image.LANCZOS), (c * width, r * height))
                text = f"{label} ({name})" if c == 0 else label
                draw.text((c * width + 11, r * height + 9), text, fill=(0, 0, 0), font=font)
                draw.text((c * width + 10, r * height + 8), text, fill=(255, 255, 255), font=font)
        sheet.save(os.path.join(args.eval_save, "off_orbit.jpg"), quality=90)

    def export(step):
        path = os.path.join(args.out, f"splat_{step:0{len(str(steps))}d}.ply")
        written = write_ply(path, params, centre, world_scale, min_opacity=args.min_opacity, similarity=drift())
        say(t="snapshot", iter=step)
        return written

    if args.start:
        # What the start scores by itself, before a step is taken.
        evaluate(0)
    started = time.time()
    last_report = 0.0
    order = []
    written = 0
    for step in range(1, steps + 1):
        if not order:
            order = list(np.random.permutation(len(train_views)))
        view = train_views[order.pop()]
        quiet = step > main
        if quiet and step == main + 1:
            # The quiet steps: the Gaussians that are there, fitted with
            # nothing moving them about. No Gaussian is born, moved or
            # shaken, MCMC's pull towards small and faint ones is off (it is
            # what lets Gaussians die to be put elsewhere, and it holds the
            # picture a little soft: test 48), the cameras stay, and the
            # positions settle from a rate a tenth of the training's first.
            for group in optimizers["means"].param_groups:
                group["lr"] = 1.6e-5 * scene_scale
            means_schedule = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / finish))
        background = torch.rand(3, device=device) if args.masked else None
        probe = torch.zeros(params["means"].shape[0], GuidedMCMC.CHANNELS, device=device, requires_grad=True) if guided and step < stop else None
        colors, alphas, info = render(view, min(args.sh_degree, (step - 1) // sh_interval) if sh_interval else args.sh_degree, background, training=True, probe=probe)
        out = colors[0][..., :3]
        if apply_exposure:
            out = apply_exposure(out, view["index"])
        gt = target_over(view["image"], background)
        matte = view["image"][..., 3].float() / 255.0 if view["image"].shape[-1] == 4 else None
        if apply_warp:
            # The frame and its matte give way together.
            both = apply_warp(gt if matte is None else torch.cat([gt, matte[..., None]], dim=-1), view["index"])
            gt = both[..., :3].clamp(0, 1)
            matte = None if matte is None else both[..., 3].clamp(0, 1)
        loss = torch.abs(out - gt).mean()
        if args.ssim_weight > 0:
            loss = (1 - args.ssim_weight) * loss + args.ssim_weight * (1 - loss_ssim(out.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]))
        if alpha_weight > 0 and matte is not None:
            # The colours alone leave the subject's opacity loose where the
            # random background happens to match: tie it to the matte.
            loss = loss + alpha_weight * torch.abs(alphas[0, ..., 0] - matte).mean()
        if apply_warp and args.warp_reg > 0:
            loss = loss + args.warp_reg * warp_cost(view["index"])
        if probe is not None:
            # Worth zero, and leaves every other gradient as it was.
            loss = loss + (colors[0][..., 3:] * GuidedMCMC.fields((out - gt).detach())).sum()
        if quiet:
            pass
        elif mcmc:
            # What makes MCMC's Gaussians die where they aren't needed, to be
            # moved to where they are.
            loss = loss + args.opacity_reg * torch.sigmoid(params["opacities"]).mean() + args.scale_reg * torch.exp(params["scales"]).mean()
        else:
            strategy.step_pre_backward(params, optimizers, state, step, info)
        if args.erank_reg > 0 and step > main // 4:
            # Grows without bound as a Gaussian nears a line (rank 1) and is
            # zero from a disc (rank 2) on.
            loss = loss + args.erank_reg * torch.clamp(-torch.log(effective_rank(params["scales"]) - 1 + 1e-5), min=0).mean()
        if hull and step % 4 == 0:
            loss = loss + args.hull_weight * hull_agreement(hull[(step // 4) % len(hull)])
        if args.flatten > 0:
            # A Gaussian on a surface is a disc: its thinnest axis towards
            # nothing, so that its centre is on the surface and not under it.
            loss = loss + args.flatten * torch.exp(params["scales"]).min(dim=-1).values.mean()
        if args.normal_weight > 0 and step % 2 == 0:
            loss = loss + args.normal_weight * normal_agreement(view)
        loss.backward()
        if probe is not None:
            guided.accumulate(probe.grad)
        for opt in [*optimizers.values(), *([] if quiet else extra_optimizers)]:
            opt.step()
            opt.zero_grad(set_to_none=True)
        for opt in extra_optimizers if quiet else []:
            opt.zero_grad(set_to_none=True)
        means_schedule.step()
        for schedule in [] if quiet else extra_schedulers:
            schedule.step()
        if quiet:
            pass
        elif guided:
            guided.step(params, optimizers, step, means_schedule.get_last_lr()[0])
        elif mcmc:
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
    if apply_pose:
        # For whoever keeps working from this dataset: the cameras the splat
        # was fitted to, in the dataset's frame like the splat itself.
        moved = drift()
        with torch.no_grad():
            cameras = [(v["name"], dataset_pose(apply_pose(v["w2c"], v["index"]).cpu().numpy(), moved, centre, world_scale)) for v in train_views]
        path = os.path.join(args.out, "cameras_refined.json")
        with open(path + ".tmp", "w") as f:
            json.dump({"images": [{"name": name, "q": [float(x) for x in q], "t": [float(x) for x in t]} for name, (q, t) in cameras]}, f)
        os.replace(path + ".tmp", path)
    total = int(params["means"].shape[0])
    if written < total:
        say(t="log", line=f"{total - written:,} transparent Gaussians left out of the splat ({written:,} written)")
    say(t="done", iter=steps, seconds=time.time() - started)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=7000)
    p.add_argument("--finish", type=int, default=0, help="the last this many of the steps are quiet: no Gaussian born, moved or shaken, none of MCMC's pull towards small and faint ones, the cameras as they are by then (3000 is a start; 0 is off)")
    p.add_argument("--sh-degree", type=int, default=1)
    p.add_argument("--max-splats", type=int, default=2_000_000)
    p.add_argument("--max-resolution", type=int, default=1920)
    p.add_argument("--ssim-weight", type=float, default=0.2)
    p.add_argument("--export-every", type=int, default=0)
    p.add_argument("--eval-split-every", type=int, default=0)
    # 1.6e-4, or a tenth of it with --start.
    p.add_argument("--lr-mean", type=float, default=None)
    # A splat file in the dataset's frame to go on from, in place of the sparse points.
    p.add_argument("--start", default="")
    # A cameras_refined.json: its cameras for the images it lists, which are
    # then the only ones used (with --start: the cameras that splat was
    # fitted to, when sparse/0 still has the ones it was posed with).
    p.add_argument("--cameras", default="")
    p.add_argument("--growth-stop-iter", type=int, default=None)
    p.add_argument("--masked", action="store_true")
    p.add_argument("--sharpen", type=float, default=0.0, help="sharpen the training frames by this many percent (an unsharp mask of one pixel) before training; 0 is off, 100 was tested (test 35)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--strategy", choices=["mcmc", "default"], default="mcmc")
    # MCMC always fills its budget, so it is capped apart from --max-splats
    # (the app's upper bound for strategies that grow by need). Default: 1M,
    # or 400k for cutouts, where a larger budget measured no better and left
    # two thirds of the Gaussians transparent (docs/host.md).
    p.add_argument("--mcmc-cap", type=int, default=None)
    p.add_argument("--opacity-reg", type=float, default=0.01)
    p.add_argument("--scale-reg", type=float, default=0.01)
    # Against needles: Gaussians stretched along one axis fit the frames they
    # were trained on and show as streaks from anywhere else (above and below
    # a one-height orbit). Weight of the effective-rank penalty of Hyung et
    # al. 2024 (arXiv 2406.11672), from a quarter of the run on; 0 = off.
    p.add_argument("--erank-reg", type=float, default=0.0)
    p.add_argument("--flatten", type=float, default=0.0, help="for a mesh: pull every Gaussian's thinnest axis towards nothing, by this weight (100 is a start); the splat becomes discs on the surface, and a little less like the frames")
    p.add_argument("--normal-weight", type=float, default=0.0, help="for a mesh: make the discs' normals agree with the slope of the depth they render, by this weight (0.05 is a start); every other step, at half size")
    # Opacity at or below which a Gaussian is left out of the .ply; gsplat's
    # strategies treat those as dead.
    p.add_argument("--hull", default="", help="a mesh of the subject (host/mesh.py's mesh.ply, in the dataset's frame): from places above and below the orbit, where no frame looks, the splat's opacity is held to the mesh's outline and its depth to the mesh's")
    p.add_argument("--hull-weight", type=float, default=1.0)
    p.add_argument("--hull-margin", type=float, default=0.0, help="with --hull: only opacity farther from the mesh's outline than this share of the picture's width counts (0.015 is a start); 0 holds the opacity to the outline itself and the depth to the mesh's")
    p.add_argument("--hull-views", type=int, default=64)
    p.add_argument("--hull-plain", type=float, default=0.0, help="with --hull: from those places the colours are also held to each Gaussian's one colour, by this weight (0 is off)")
    p.add_argument("--min-opacity", type=float, default=0.005)
    # Classic strategy only.
    p.add_argument("--absgrad", action="store_true")
    p.add_argument("--revised-opacity", action="store_true")
    # Learned per training view, to absorb pose and colour errors of the dataset.
    p.add_argument("--pose-opt", action="store_true")
    # Of the rates measured (1e-5 to 1e-3; docs/host.md), 3e-4 was at or
    # near the best at every size of pose error.
    p.add_argument("--pose-opt-lr", type=float, default=3e-4)
    # With --pose-opt: steps that fit each held-out camera to the splat before it is scored.
    p.add_argument("--eval-fit-steps", type=int, default=50)
    p.add_argument("--eval-fit", action="store_true", help="fit the held-out cameras before scoring even without --pose-opt")
    p.add_argument("--eval-save", default="", help="folder for pictures at every evaluation: each held-out frame beside the splat, and off_orbit.jpg, the splat from above and below the orbit")
    p.add_argument("--exposure-opt", action="store_true")
    p.add_argument("--warp-opt", type=int, default=0, help="each training frame may give way by a small smooth warp, learned with the splat: this many control points a side (8 is a start; 0 is off). For videos whose frames do not agree to the pixel (generated ones)")
    p.add_argument("--warp-reach", type=float, default=8.0, help="with --warp-opt: the most a frame may give way, in pixels")
    p.add_argument("--warp-reg", type=float, default=0.003, help="with --warp-opt: what giving way costs (times the mean square of the shift over the reach)")
    p.add_argument("--eval-fit-warp", type=int, default=0, help="also score each held-out frame after a fitted warp of this many control points a side (psnr_warped), without --warp-opt; with it, its own number is used")
    # Cutouts: weight of |rendered opacity − matte| (0 = off).
    p.add_argument("--alpha-weight", type=float, default=0.1)
    # MCMC: where new Gaussians go, by the render error inside their parents'
    # footprint (measured better everywhere it was tried, for about a sixth
    # more time) or by the parents' opacity (gsplat's own rule).
    p.add_argument("--mcmc-parents", choices=["opacity", "error"], default="error")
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
    # eval_sh must give the colours gsplat's rasterizer computes from the
    # same coefficients, or error-guided MCMC would train a different splat.
    with torch.no_grad():
        coeffs = torch.randn(n, 16, 3, device=device) * 0.2
        common = dict(means=means, quats=quats, scales=torch.full((n, 3), 0.05, device=device), opacities=torch.full((n,), 0.5, device=device), viewmats=view[None], Ks=K[None], width=64, height=64, packed=False)
        eye = -view[:3, :3].T @ view[:3, 3]
        dirs = torch.nn.functional.normalize(means - eye, dim=-1)
        worst = max(float((rasterization(colors=coeffs[:, : (d + 1) ** 2], sh_degree=d, **common)[0] - rasterization(colors=eval_sh(d, dirs, coeffs), **common)[0]).abs().max()) for d in range(4))
    if worst > 2e-3:
        print(f"eval_sh disagrees with gsplat's spherical harmonics by {worst:.4f}")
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
