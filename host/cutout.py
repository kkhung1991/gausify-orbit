"""The app's cutout, on the training host (docs/host.md).

    python host/cutout.py <images> <masks> [--model model.onnx] [--cpu]
    python host/cutout.py --alpha <images> <masks> <out> [--rename <sparse/0> <out sparse/0>]
    python host/cutout.py --self-test

A port of web/src/pipeline (segment.ts, erode.ts, decontam.ts, buildAlpha in
masks.ts), so that a host gives what the page would have:

- the first form writes one matte per image, `<masks>/<stem>.png` (8-bit
  grey, 255 = subject): RMBG-1.4 at 1024², stretched and resized to the
  frame. The model (non-commercial licence, as in the app) is downloaded
  once, into ~/.cache/gausify-orbit, and checked against its SHA-256.
- `--alpha` writes the training images of a cutout, `<out>/<stem>.png`: the
  matte eroded by one pixel as alpha, and the colours of half-transparent
  edge pixels unmixed from the background. `--rename` also writes the
  model with those `.png` names, which Brush looks the images up by.

Progress goes to stdout as one JSON object per line, like the trainer's.
"""

import hashlib
import json
import os
import struct
import sys

import numpy as np

RMBG = "https://huggingface.co/briaai/RMBG-1.4/resolve/2ceba5a5efaec153162aedea169f76caf9b46cf8/onnx/model.onnx"
RMBG_SHA256 = "8cafcf770b06757c4eaced21b1a88e57fd2b66de01b8045f35f01535ba742e0f"
IMAGE = (".jpg", ".jpeg", ".png", ".webp")
ALPHA_ERODE = 1
BLOCK, BLUR_RADIUS, BLUR_PASSES = 4, 3, 2
BACKGROUND_MAX, SOLID, UNMIX_MIN = 5, 255, 0.25


def matte(session, rgb):
    """RMBG's matte for an RGB uint8 image, at the image's size (255 = subject)."""
    from PIL import Image

    h, w = rgb.shape[:2]
    small = np.asarray(Image.fromarray(rgb).resize((1024, 1024), Image.BILINEAR), np.float32) / 255.0 - 0.5
    out = session.run(None, {session.get_inputs()[0].name: small.transpose(2, 0, 1)[None]})[-1].reshape(1024, 1024)
    lo, hi = float(out.min()), float(out.max())
    lo, scale = (lo, 1.0 / (hi - lo)) if hi - lo > 0.5 else (0.0, 1.0)
    m = np.round(np.clip((out - lo) * scale, 0, 1) * 255).astype(np.uint8)
    return np.asarray(Image.fromarray(m).resize((w, h), Image.BILINEAR))


def erode(mask, r=ALPHA_ERODE):
    """Minimum over a (2r+1)² window, the image border replicated."""
    if r <= 0:
        return mask.copy()
    out = mask
    for axis in (1, 0):
        padded = np.pad(out, [(r, r) if a == axis else (0, 0) for a in (0, 1)], mode="edge")
        n = out.shape[axis]
        out = np.minimum.reduce([np.take(padded, np.arange(k, k + n), axis=axis) for k in range(2 * r + 1)])
    return out


def _box(a, axis):
    """Box blur of radius BLUR_RADIUS along an axis, edges clamped."""
    padded = np.pad(a, [(BLUR_RADIUS, BLUR_RADIUS) if i == axis else (0, 0) for i in range(a.ndim)], mode="edge")
    n = a.shape[axis]
    return sum(np.take(padded, np.arange(k, k + n), axis=axis) for k in range(2 * BLUR_RADIUS + 1))


def _field(rgb, pick):
    """The average colour of the picked pixels on a blurred grid of BLOCK px
    cells; NaN where none is near."""
    h, w = pick.shape
    gh, gw = -(-h // BLOCK), -(-w // BLOCK)
    cells = (np.arange(h)[:, None] // BLOCK) * gw + np.arange(w)[None] // BLOCK
    total = np.zeros((gh * gw, 4), np.float32)
    values = np.concatenate([rgb.astype(np.float32), np.ones((h, w, 1), np.float32)], -1)
    np.add.at(total, cells[pick], values[pick])
    total = total.reshape(gh, gw, 4)
    for _ in range(BLUR_PASSES):
        total = _box(_box(total, 1), 0)
    weight = total[..., 3:4]
    with np.errstate(invalid="ignore", divide="ignore"):
        colour = np.where(weight > 1e-3, total[..., :3] / weight, np.nan)
    return colour[np.minimum(np.arange(h) // BLOCK, gh - 1)][:, np.minimum(np.arange(w) // BLOCK, gw - 1)]


def decontaminate(rgb, mask, alpha):
    """The image with its half-transparent pixels (0 < alpha < 255) unmixed
    from the background: F = (I - (1 - a)·B) / a, B from the clear background
    nearby; below UNMIX_MIN, the solid subject colour nearby."""
    background, solid = _field(rgb, mask <= BACKGROUND_MAX), _field(rgb, mask == SOLID)
    m = alpha.astype(np.float32) / 255.0
    has_bg, has_solid = ~np.isnan(background[..., 0]), ~np.isnan(solid[..., 0])
    partial = (alpha > 0) & (alpha < 255)
    use_solid = partial & has_solid & (m < UNMIX_MIN)
    unmix = partial & has_bg & ~use_solid
    mm = np.maximum(m, UNMIX_MIN)[..., None]
    out = rgb.astype(np.float32)
    unmixed = (out - (1 - mm) * np.nan_to_num(background)) / mm
    out = np.where(unmix[..., None], unmixed, out)
    out = np.where(use_solid[..., None], np.nan_to_num(solid), out)
    # Math.round into a Uint8ClampedArray.
    return np.clip(np.floor(out + 0.5), 0, 255).astype(np.uint8)


def cutout(rgb, mask):
    """RGBA with the eroded matte as (straight) alpha and clean edge colours."""
    alpha = erode(mask)
    return np.dstack([decontaminate(rgb, mask, alpha), alpha])


def self_test():
    rng = np.random.default_rng(0)
    m = np.zeros((9, 11), np.uint8)
    m[2:7, 3:9] = 255
    e = erode(m)
    assert e.sum() == 255 * 3 * 4 and e[3:6, 4:8].all(), "erosion takes one pixel off each side"
    assert (erode(m, 0) == m).all()
    # A grey subject on a blue background, the matte one pixel too wide: the
    # edge pixels, half background, come back grey.
    h, w = 64, 64
    subject, blue = np.array([180, 180, 180], np.float32), np.array([20, 40, 220], np.float32)
    coverage = np.zeros((h, w), np.float32)
    coverage[16:48, 16:48] = 1
    coverage[16:48, 15] = coverage[16:48, 48] = 0.5
    rgb = np.round(coverage[..., None] * subject + (1 - coverage[..., None]) * blue).astype(np.uint8)
    mask = np.zeros((h, w), np.uint8)
    mask[16:48, 16:48] = 255
    mask[16:48, 15] = mask[16:48, 48] = 128
    mask[15, 16:48] = mask[48, 16:48] = 128
    alpha = erode(mask)
    alpha[20:40, 16] = 128  # a half-transparent edge that holds half background
    rgb[20:40, 16] = np.round(0.5 * subject + 0.5 * blue)
    out = decontaminate(rgb, mask, alpha)
    assert np.abs(out[20:40, 16].astype(np.float32) - subject).max() <= 2, out[30, 16]
    untouched = (alpha == 0) | (alpha == 255)
    assert (out[untouched] == rgb[untouched]).all(), "only half-transparent pixels change"
    noise = rng.integers(0, 256, (40, 52, 3), dtype=np.uint8)
    assert cutout(noise, rng.integers(0, 256, (40, 52), dtype=np.uint8)).shape == (40, 52, 4)
    import tempfile

    record = struct.pack("<I4d3dI", 7, 1, 0, 0, 0, 0.5, 0, 2, 1) + b"00003.jpg\0" + struct.pack("<Q", 1) + struct.pack("<2dq", 1.5, 2.5, -1)
    with tempfile.TemporaryDirectory() as tmp:
        open(os.path.join(tmp, "a.bin"), "wb").write(struct.pack("<Q", 2) + record + record.replace(b"00003.jpg", b"00004.jpeg"))
        rename_images(os.path.join(tmp, "a.bin"), os.path.join(tmp, "b.bin"))
        renamed = open(os.path.join(tmp, "b.bin"), "rb").read()
    assert renamed == struct.pack("<Q", 2) + record.replace(b".jpg", b".png") + record.replace(b"00003.jpg", b"00004.png"), "image names end in .png, the rest is kept"
    print("cutout: self-test passed")


def say(**event):
    print(json.dumps(event), flush=True)


def model_file(path=None):
    """The RMBG-1.4 file the app uses, downloaded once."""
    import urllib.request

    if not path:
        path = os.path.join(os.path.expanduser("~"), ".cache", "gausify-orbit", "rmbg14.onnx")
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            say(t="log", line="downloading the cutout model (RMBG-1.4, 176 MB), once")
            urllib.request.urlretrieve(RMBG, path + ".part")
            os.replace(path + ".part", path)
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if digest != RMBG_SHA256:
        raise SystemExit(f"{path} is not the RMBG-1.4 model the app uses (sha256 {digest}); delete it to download it again")
    return path


def open_session(model=None, cpu=False):
    import onnxruntime

    try:
        # The CUDA and cuDNN libraries PyTorch brought serve onnxruntime too.
        import torch  # noqa: F401

        onnxruntime.preload_dlls()
    except Exception:
        pass
    wanted = ["CPUExecutionProvider"] if cpu else ["CUDAExecutionProvider", "CPUExecutionProvider"]
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    session = onnxruntime.InferenceSession(model_file(model), options, providers=[p for p in wanted if p in onnxruntime.get_available_providers()])
    return session, "CUDA" if session.get_providers()[0].startswith("CUDA") else "CPU"


def images_in(folder):
    return sorted(n for n in os.listdir(folder) if n.lower().endswith(IMAGE))


def make_masks(images, masks, model=None, cpu=False):
    from PIL import Image

    names = images_in(images)
    if not names:
        raise SystemExit(f"no images in {images}")
    session, device = open_session(model, cpu)
    say(t="log", line=f"cutout: RMBG-1.4 on {device}")
    os.makedirs(masks, exist_ok=True)
    coverage = 0.0
    for i, name in enumerate(names):
        with Image.open(os.path.join(images, name)) as im:
            rgb = np.asarray(im.convert("RGB"))
        m = matte(session, rgb)
        coverage += float((m > 127).mean())
        Image.fromarray(m).save(os.path.join(masks, os.path.splitext(name)[0] + ".png"))
        say(t="progress", i=i + 1, n=len(names))
    say(t="result", count=len(names), meanCoverage=coverage / len(names), backend=f"RMBG-1.4 · {device} · host")


def rename_images(src, dst):
    """images.bin with every image name ending in .png."""
    data = open(src, "rb").read()
    (count,) = struct.unpack_from("<Q", data, 0)
    o, out = 8, [data[:8]]
    for _ in range(count):
        end = data.index(b"\0", o + 64)  # id, quaternion, translation, camera id, then the name
        (n,) = struct.unpack_from("<Q", data, end + 1)
        name = os.path.splitext(data[o + 64 : end].decode())[0] + ".png"
        out += [data[o : o + 64], name.encode(), b"\0", data[end + 1 : end + 9 + 24 * n]]
        o = end + 9 + 24 * n
    open(dst, "wb").write(b"".join(out))


def make_alpha(images, masks, out, rename=None):
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image

    names = images_in(images)
    os.makedirs(out, exist_ok=True)
    for name in names:
        if not os.path.exists(os.path.join(masks, os.path.splitext(name)[0] + ".png")):
            raise SystemExit(f"{name} has no mask in {masks}")

    def one(name):
        stem = os.path.splitext(name)[0]
        with Image.open(os.path.join(images, name)) as im:
            rgb = np.asarray(im.convert("RGB"))
        with Image.open(os.path.join(masks, stem + ".png")) as im:
            # The page's masks are grey; ones it retouched may come as RGBA.
            mask = np.asarray(im.convert("RGB"))[..., 0]
            if mask.shape != rgb.shape[:2]:
                mask = np.asarray(Image.fromarray(mask).resize(rgb.shape[1::-1], Image.BILINEAR))
        Image.fromarray(cutout(rgb, mask)).save(os.path.join(out, stem + ".png"), compress_level=1)

    # Decoding, the filters and the PNG writer all release the GIL.
    done = 0
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        for _ in pool.map(one, names):
            done += 1
            say(t="progress", i=done, n=len(names))
    if rename:
        src, dst = rename
        os.makedirs(dst, exist_ok=True)
        for f in ("cameras.bin", "points3D.bin"):
            open(os.path.join(dst, f), "wb").write(open(os.path.join(src, f), "rb").read())
        rename_images(os.path.join(src, "images.bin"), os.path.join(dst, "images.bin"))
    say(t="result", count=done)


if __name__ == "__main__":
    argv = sys.argv[1:]
    paths = []
    i = 0
    flags = {}
    while i < len(argv):
        if argv[i] == "--model":
            flags["model"] = argv[i + 1]
            i += 2
        elif argv[i] == "--rename":
            flags["rename"] = (argv[i + 1], argv[i + 2])
            i += 3
        elif argv[i].startswith("--"):
            flags[argv[i][2:]] = True
            i += 1
        else:
            paths.append(argv[i])
            i += 1
    if "self-test" in flags:
        self_test()
    elif "alpha" in flags and len(paths) == 3:
        make_alpha(*paths, rename=flags.get("rename"))
    elif len(paths) == 2:
        make_masks(*paths, model=flags.get("model"), cpu="cpu" in flags)
    else:
        raise SystemExit(__doc__)
