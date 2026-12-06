"""The frames of a video at twice the size, to train a splat on more pixels
(test 35: does that raise the detail of the trained splat?).

    python docs/reports/figures/upscale_frames.py <images> <out> --how lanczos|esrgan [--weights RealESRGAN_x2plus.pth] [--only 00001,00002]

lanczos: plain resampling, which adds pixels and no detail (the control).
esrgan: Real-ESRGAN x2plus (github.com/xinntao/Real-ESRGAN, BSD 3-Clause),
loaded with spandrel (pip install spandrel); it draws detail of its own into
every frame, each frame by itself. The masks need no upscaling:
host/cutout.py --alpha resizes a mask to its image.
"""

import os
import sys
import time


def main(argv):
    images, out = argv[0], argv[1]
    how = argv[argv.index("--how") + 1]
    only = set(argv[argv.index("--only") + 1].split(",")) if "--only" in argv else None
    from PIL import Image

    names = sorted(n for n in os.listdir(images) if n.lower().endswith((".png", ".jpg", ".jpeg")))
    if only:
        names = [n for n in names if os.path.splitext(n)[0] in only]
    os.makedirs(out, exist_ok=True)
    started = time.time()
    if how == "lanczos":
        for n in names:
            with Image.open(os.path.join(images, n)) as im:
                im = im.convert("RGB")
                im.resize((im.width * 2, im.height * 2), Image.LANCZOS).save(os.path.join(out, os.path.splitext(n)[0] + ".png"), compress_level=1)
    elif how == "esrgan":
        import numpy as np
        import torch
        from spandrel import ModelLoader

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = ModelLoader().load_from_file(argv[argv.index("--weights") + 1])
        assert model.scale == 2, f"a model that makes pictures {model.scale} times the size: 2 was expected"
        model.to(device).eval()
        for n in names:
            with Image.open(os.path.join(images, n)) as im:
                pixels = np.array(im.convert("RGB"))
            x = torch.from_numpy(pixels).to(device).permute(2, 0, 1)[None].float() / 255
            # x2plus folds the picture in two first: even sides only.
            h, w = x.shape[2:]
            x = torch.nn.functional.pad(x, (0, w % 2, 0, h % 2), mode="replicate")
            with torch.no_grad():
                y = model(x)[0, :, : 2 * h, : 2 * w].clamp(0, 1)
            Image.fromarray((y.permute(1, 2, 0) * 255).round().byte().cpu().numpy()).save(os.path.join(out, os.path.splitext(n)[0] + ".png"), compress_level=1)
    else:
        raise SystemExit(f"--how {how}: lanczos or esrgan")
    with Image.open(os.path.join(out, os.path.splitext(names[0])[0] + ".png")) as im:
        print(f"{len(names)} frames at twice the size ({how}): {im.width}×{im.height}, {time.time() - started:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
