"""Apple's SHARP, a splat from one photo, beside splats trained from the video.

    python sharp_view.py predict <frame> <focal px> <out.ply>
    python sharp_view.py sheet <frame> <sharp.ply> <out folder> <label>=<training's --out folder> ... --data <dataset>

`predict` runs SHARP (github.com/apple/ml-sharp, in its own Python
environment; its model is licensed for research only) on one frame of the
video, with the focal length the poses found instead of SHARP's guess from
the photo's metadata.

`sheet` renders that splat and each trained one (its last `splat_*.ply` and
`cameras_refined.json`, so the training needs --pose-opt) from the frame's
own camera and from 15° and 30° below and above it, and writes

- `tilts.jpg`: one row per splat, the frame first;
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

TILTS = (-30, -15, 0, 15, 30)
C0 = 0.28209479177387814


def predict(frame, focal, out):
    from pathlib import Path

    import torch
    from PIL import Image
    from sharp.cli.predict import DEFAULT_MODEL_URL, predict_image
    from sharp.models import PredictorParams, create_predictor
    from sharp.utils.gaussians import save_ply

    image = np.asarray(Image.open(frame).convert("RGB"))
    state = torch.hub.load_state_dict_from_url(DEFAULT_MODEL_URL, progress=False)
    for device in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]:
        try:
            predictor = create_predictor(PredictorParams())
            predictor.load_state_dict(state)
            predictor.eval().to(device)
            gaussians = predict_image(predictor, image, focal, torch.device(device))
            break
        except RuntimeError as e:
            print(f"sharp on {device}: {str(e).splitlines()[0][:200]}", flush=True)
    else:
        raise SystemExit("SHARP ran on neither the GPU nor the CPU")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    save_ply(gaussians, focal, image.shape[:2], Path(out))
    print(f"sharp: {gaussians.mean_vectors.shape[1]:,} Gaussians from {image.shape[1]}×{image.shape[0]} on {device}, focal {focal:.0f} px", flush=True)


def read_ply(path):
    """The vertex element's float columns by name; other elements (SHARP adds
    its camera and colour space) are left unread."""
    with open(path, "rb") as f:
        data = f.read()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    names, count, inside = [], 0, False
    for line in data[:end].decode().split("\n"):
        word = line.split()
        if word[:1] == ["element"]:
            inside = word[1] == "vertex"
            count = int(word[2]) if inside else count
        elif word[:1] == ["property"] and inside:
            assert word[1] in ("float", "float32"), line
            names.append(word[2])
    rows = np.frombuffer(data, "<f4", count * len(names), end).reshape(count, len(names))
    return {name: rows[:, i] for i, name in enumerate(names)}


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


def w2c_of(q, t):
    w, x, y, z = np.asarray(q, np.float64) / np.linalg.norm(q)
    m = np.eye(4)
    m[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    m[:3, 3] = t
    return m


def looked_at(cameras):
    """The point nearest to every camera's viewing ray."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for m in cameras:
        R, centre = m[:3, :3], -m[:3, :3].T @ m[:3, 3]
        across = np.eye(3) - np.outer(R[2], R[2])
        A += across
        b += across @ centre
    return np.linalg.solve(A + 1e-8 * np.eye(3), b)


def swung(w2c, pivot, degrees):
    """The camera raised by `degrees` on a circle around `pivot`, still
    looking at it (host/train_gsplat.py's off_orbit)."""
    R, t = w2c[:3, :3], w2c[:3, 3]
    centre = -R.T @ t
    x, y, z = R[0]
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    turn = lambda deg: np.eye(3) + math.sin(math.radians(deg)) * K + (1 - math.cos(math.radians(deg))) * (K @ K)
    rises = float((turn(1.0) @ (centre - pivot) + pivot - centre) @ -R[1]) > 0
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


def sheet(frame, sharp_ply, out, runs, data, rasterize=None, device="cuda", tile=640, crop=720):
    import torch
    from PIL import Image, ImageDraw, ImageFont

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "host"))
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
        rows.append((f"SHARP, from this one frame ({m.shape[0]:,} Gaussians)", {deg: shoot(sharp, swung(np.eye(4), pivot, deg), K_sharp, width, height, rasterize) for deg in TILTS}))
        del sharp
        for label, folder in runs:
            ply = sorted(n for n in os.listdir(folder) if n.startswith("splat_") and n.endswith(".ply"))[-1]
            cameras = {os.path.splitext(c["name"])[0]: w2c_of(c["q"], c["t"]) for c in json.load(open(os.path.join(folder, "cameras_refined.json")))["images"]}
            if stem not in cameras:
                raise SystemExit(f"{stem} is not a training frame of {folder}: it has {len(cameras)} others")
            splat = load_splat(os.path.join(folder, ply), device, linear=False)
            pivot = looked_at(cameras.values())
            rows.append((f"{label} ({splat['means'].shape[0]:,} Gaussians)", {deg: shoot(splat, swung(cameras[stem], pivot, deg), K, width, height, rasterize) for deg in TILTS}))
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


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:1] == ["predict"] and len(argv) == 4:
        predict(argv[1], float(argv[2]), argv[3])
    elif argv[:1] == ["sheet"] and "--data" in argv:
        data = argv[argv.index("--data") + 1]
        rest = [a for i, a in enumerate(argv[1:]) if a != "--data" and argv[i] != "--data"]
        sheet(rest[0], rest[1], rest[2], [a.split("=", 1) for a in rest[3:]], data)
    else:
        raise SystemExit(__doc__)
