"""Several trainings of one dataset, side by side, from their pictures.

    python compare_runs.py <out folder> <label>=<views folder> ... [--view 00128]

Each views folder is what `host/train_gsplat.py --eval-save` wrote: a
picture per held-out frame (the frame beside the splat), `off_orbit.jpg`
and `scores.json`. Two sheets come out, one row per training:

- `tilted.jpg`: the splat from 30° below and 30° above the orbit, at two
  places around it (the hard columns of each `off_orbit.jpg`).
- `held_out.jpg`: one held-out frame beside the splat, by default the frame
  that scores worst in the first training.

And one line per training on stdout: its held-out PSNR, the PSNR of its
worst third of frames, how the training frames score, and the shapes.
"""

import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

COLUMNS = 6  # of off_orbit.jpg: the frame, then five tilts
WIDTH = 640


def label(draw, x, y, text, font):
    draw.text((x + 1, y + 1), text, fill=(0, 0, 0), font=font)
    draw.text((x, y), text, fill=(255, 255, 255), font=font)


def main():
    argv = sys.argv[1:]
    view = argv[argv.index("--view") + 1] if "--view" in argv else None
    out = argv[0]
    runs = [a.split("=", 1) for a in argv[1:] if "=" in a]
    os.makedirs(out, exist_ok=True)
    try:
        font = ImageFont.load_default(size=24)
    except TypeError:
        font = ImageFont.load_default()
    scores = {name: json.load(open(os.path.join(folder, "scores.json"))) for name, folder in runs}
    first = scores[runs[0][0]]["views"]
    view = view or min(first, key=lambda k: first[k]["psnr"])

    tilted, held = [], []
    for name, folder in runs:
        s = scores[name]
        psnrs = sorted(v["psnr"] for v in s["views"].values())
        worst = psnrs[: max(1, len(psnrs) // 3)]
        train = sorted(s.get("train", {}).values())
        shapes = s.get("shapes", {})
        print(
            f"{name}: held-out {sum(psnrs) / len(psnrs):.2f} dB, worst third {sum(worst) / len(worst):.2f} dB"
            + (f", training frames {sum(train) / len(train):.2f} dB (lowest {train[0]:.2f})" if train else "")
            + (f", effective rank {shapes['mean_rank']:.2f}, {100 * shapes['needles']:.0f}% needles" if shapes else "")
        )
        pair = Image.open(os.path.join(folder, view + ".jpg")).convert("RGB")
        sheet = Image.open(os.path.join(folder, "off_orbit.jpg")).convert("RGB")
        w = sheet.width // COLUMNS
        # The sheet's tiles have the frames' own shape, which the pair shows.
        rows = max(1, round(sheet.height / (w * pair.height / (pair.width / 2))))
        h = sheet.height // rows
        # Two places around the orbit: the first row and the one opposite.
        picks = [(r, c) for r in sorted({0, rows // 2}) for c in (1, 5)]
        tilted.append((name, [sheet.crop((c * w, r * h, (c + 1) * w, (r + 1) * h)) for r, c in picks]))
        held.append((f"{name}: {s['views'][view]['psnr']:.1f} dB", pair.resize((2 * WIDTH, round(2 * WIDTH * pair.height / pair.width)), Image.LANCZOS)))

    tw, th = tilted[0][1][0].size
    n = len(tilted[0][1])
    sheet = Image.new("RGB", (tw * n, th * len(tilted)), (128, 128, 128))
    draw = ImageDraw.Draw(sheet)
    for r, (name, tiles) in enumerate(tilted):
        for c, tile in enumerate(tiles):
            sheet.paste(tile, (c * tw, r * th))
        label(draw, 10, r * th + th - 36, name, font)
    sheet.save(os.path.join(out, "tilted.jpg"), quality=90)

    hw, hh = held[0][1].size
    sheet = Image.new("RGB", (hw, hh * len(held)), (128, 128, 128))
    draw = ImageDraw.Draw(sheet)
    for r, (text, pair) in enumerate(held):
        sheet.paste(pair, (0, r * hh))
        label(draw, 10, r * hh + 8, f"frame {view} | {text}", font)
    sheet.save(os.path.join(out, "held_out.jpg"), quality=90)


if __name__ == "__main__":
    main()
