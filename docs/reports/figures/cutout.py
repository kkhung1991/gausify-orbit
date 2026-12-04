"""The app's cutout, in Python, for datasets built outside the browser.

A port of web/src/pipeline (segment.ts, erode.ts, decontam.ts, buildAlpha in
masks.ts): RMBG-1.4 at 1024², the matte resized to the frame, eroded by one
pixel into the training alpha, and the colours of half-transparent edge pixels
unmixed from the background. `python cutout.py --self-test` checks the
erosion and the unmixing on made-up images; `matte` needs onnxruntime and the
model file (https://huggingface.co/briaai/RMBG-1.4, onnx/model.onnx).
"""

import sys

import numpy as np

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
    print("cutout: self-test passed")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
