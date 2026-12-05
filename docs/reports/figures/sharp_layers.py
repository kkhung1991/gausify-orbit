"""What the two layers of a fused splat are by themselves, from a frame's
camera: SHARP's layer (how much of the view it covers, and its colour) and
what is left of the trained splat under it. A diagnosis, for a GPU.

    python docs/reports/figures/sharp_layers.py <fused.ply> <SHARP's Gaussians: how many> <frame.png> <out folder> \
        --trained <training's --out, or its .ply> --data <dataset> [--box x0,y0,x1,y1]

`fused.ply` is the fusion's (host/sharp_fuse.py): the trained splat's
Gaussians first, SHARP's last, as many as the fusion's result says. The
frame names the camera (its file name) and is the picture to compare with.
Written to the out folder: layers.jpg, the same crop of
    the frame · the trained splat · the fused splat · SHARP's layer alone,
    blended as the fused file is (in sRGB values) · the same blended as
    SHARP blends (in linear light) · how much SHARP's layer covers (white:
    all) · the trained splat's remainder alone
and printed: the means of those over where SHARP's layer covers more than
half (and inside --box, as shares of the picture's width and height).
"""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "host"))
import sharp_fuse as sf  # noqa: E402


def main(argv=None, rasterize=None, device="cuda"):
    import torch
    from PIL import Image, ImageDraw

    if rasterize is None:
        from gsplat.rendering import rasterization as rasterize

    import train_gsplat as tg

    parser = argparse.ArgumentParser()
    parser.add_argument("fused")
    parser.add_argument("sharp", type=int)
    parser.add_argument("frame")
    parser.add_argument("out")
    parser.add_argument("--trained", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--box", default="0,0,1,1")
    args = parser.parse_args(argv)
    stem = os.path.splitext(os.path.basename(args.frame))[0]
    frame = np.asarray(Image.open(args.frame).convert("RGB"), np.float32) / 255
    height, width = frame.shape[:2]
    camera = next(iter(tg.read_cameras(os.path.join(args.data, "sparse", "0", "cameras.bin")).values()))
    f = camera["fx"] * width / camera["width"]
    K = np.array([[f, 0, camera["cx"] * width / camera["width"]], [0, f, camera["cy"] * height / camera["height"]], [0, 0, 1]])
    trained_path, cameras = sf.trained_of(args.trained, args.data)
    w2c = cameras[stem]

    # The fused file in its two parts, as files of their own.
    own = sf.read_ply(args.fused)
    names = list(own)
    rows = np.stack([own[n] for n in names], 1)
    os.makedirs(args.out, exist_ok=True)
    parts = {}
    for name, part in (("rest", rows[: len(rows) - args.sharp]), ("sharp", rows[len(rows) - args.sharp :])):
        parts[name] = os.path.join(args.out, name + ".ply")
        sf.write_ply(parts[name], names, part)
    print(f"{args.fused}: {len(rows) - args.sharp:,} of the trained splat's Gaussians and {args.sharp:,} of SHARP's; camera of frame {stem}, {width}×{height}")

    shoot = lambda splat, grey: sf.shoot(splat, w2c, K, width, height, rasterize, grey=grey).cpu().numpy()
    alpha_of = lambda splat: sf.depth_map(splat, w2c, K, width, height, rasterize)[1].cpu().numpy()
    with torch.no_grad():
        trained = sf.load_splat(trained_path, device, False)
        fused = sf.load_splat(args.fused, device, False)
        rest = sf.load_splat(parts["rest"], device, False)
        layer = sf.load_splat(parts["sharp"], device, False)       # as the fused file has it: sRGB values, blended as they are
        light = sf.load_splat(parts["sharp"], device, True)        # the same Gaussians blended in linear light, as SHARP's own are
        pictures = dict(frame=frame, trained=shoot(trained, 0.5), fused=shoot(fused, 0.5))
        alpha = alpha_of(layer)
        alpha_rest = alpha_of(rest)
        alpha_fused = alpha_of(fused)
        # A layer's own colour: what it shows over black, over what it covers.
        to_srgb = lambda linear: np.where(linear <= 0.0031308, linear * 12.92, 1.055 * np.clip(linear, 1e-8, None) ** (1 / 2.4) - 0.055)
        own_colour = lambda splat, cover: np.clip(shoot(splat, 0.0) / np.clip(cover[..., None], 1e-3, None), 0, 1)
        own_light = lambda splat, cover: np.clip(to_srgb(sf.to_linear(shoot(splat, 0.0)) / np.clip(cover[..., None], 1e-3, None)), 0, 1)
        pictures["SHARP's layer alone, blended as in the fused file"] = shoot(layer, 0.5)
        pictures["the same, blended in linear light (SHARP's way)"] = shoot(light, 0.5)
        colour_layer, colour_light, colour_rest = own_colour(layer, alpha), own_light(light, alpha), own_colour(rest, alpha_rest)
        pictures["how much SHARP's layer covers"] = np.repeat(alpha[..., None], 3, -1)
        pictures["the trained splat's remainder alone"] = shoot(rest, 0.5)

    x0, y0, x1, y1 = (float(v) for v in args.box.split(","))
    box = np.zeros((height, width), bool)
    box[round(y0 * height) : round(y1 * height), round(x0 * width) : round(x1 * width)] = True
    for where, region in (("where SHARP's layer covers more than half", alpha > 0.5), ("the same, inside the box", (alpha > 0.5) & box), ("inside the box, where SHARP's layer covers less than a tenth", (alpha < 0.1) & box & (alpha_fused > 0.9))):
        if region.sum() < 100:
            print(f"{where}: {int(region.sum())} pixels, too few")
            continue
        mean = lambda picture: " ".join(f"{v:.3f}" for v in picture[region].mean(0))
        grey = lambda picture: float(picture[region].mean())
        print(f"--- {where}: {int(region.sum()):,} pixels")
        print(f"  SHARP's layer covers {alpha[region].mean():.3f} of the view (10th, 50th, 90th percentile: {' '.join(f'{v:.2f}' for v in np.percentile(alpha[region], [10, 50, 90]))})")
        print(f"  the trained splat's remainder covers {alpha_rest[region].mean():.3f} (10th, 50th, 90th: {' '.join(f'{v:.2f}' for v in np.percentile(alpha_rest[region], [10, 50, 90]))}); the fused splat covers {alpha_fused[region].mean():.3f}")
        print(f"  mean colour (red green blue, sRGB)   frame {mean(frame)}   trained {mean(pictures['trained'])}   fused {mean(pictures['fused'])}")
        print(f"  SHARP's layer's own colour: blended as in the fused file {mean(colour_layer)}, in linear light {mean(colour_light)}; the remainder's own colour {mean(colour_rest)}")
        print(f"  brightness: frame {grey(frame):.3f}, trained {grey(pictures['trained']):.3f}, fused {grey(pictures['fused']):.3f}, SHARP's layer {grey(colour_layer):.3f} (sRGB blend) / {grey(colour_light):.3f} (linear light), remainder {grey(colour_rest):.3f}")

    # The crop round what SHARP's layer covers, the pictures side by side.
    ys, xs = np.nonzero((alpha > 0.5) & box)
    if len(ys):
        pad = 40
        top, bottom, left, right = max(0, ys.min() - pad), min(height, ys.max() + pad), max(0, xs.min() - pad), min(width, xs.max() + pad)
    else:
        top, bottom, left, right = 0, height, 0, width
    tiles = []
    for label, picture in pictures.items():
        tile = Image.fromarray((np.clip(picture[top:bottom, left:right], 0, 1) * 255).astype(np.uint8))
        ImageDraw.Draw(tile).text((6, 4), label, fill=(255, 255, 255))
        tiles.append(tile)
    sheet = Image.new("RGB", (sum(t.width for t in tiles), tiles[0].height))
    x = 0
    for tile in tiles:
        sheet.paste(tile, (x, 0))
        x += tile.width
    if sheet.width > 6400:
        sheet = sheet.resize((6400, round(sheet.height * 6400 / sheet.width)), Image.LANCZOS)
    sheet.save(os.path.join(args.out, "layers.jpg"), quality=88)
    for path in parts.values():
        os.remove(path)
    print(f"layers.jpg: {sheet.width}×{sheet.height}, the crop {left},{top} to {right},{bottom}: " + " · ".join(pictures))


if __name__ == "__main__":
    main()
