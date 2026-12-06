"""The frames of a video at twice the size, sharpened, or both, to train a
splat on (test 35: does that raise the detail of the trained splat?).

    python docs/reports/figures/upscale_frames.py <images> <out> --how lanczos2|esrgan2|sharpen[+...] [--weights RealESRGAN_x2plus.pth] [--only 00001,00002]

--how is one step or several with + between, done left to right
(sharpen+esrgan2: sharpened, then made larger; esrgan2+sharpen: the reverse).
lanczos2: twice the size by plain resampling, which adds pixels and no detail
(the control). esrgan2: twice the size with Real-ESRGAN x2plus
(github.com/xinntao/Real-ESRGAN, BSD 3-Clause), loaded with spandrel (pip
install spandrel); it draws detail of its own into every frame, each frame by
itself. sharpen: an unsharp mask, the same for every frame (radius 1 pixel of
the video's frame, so 2 after a doubling; strength 100%): it adds no detail,
it raises the contrast of what is there, noise included. The masks need no
upscaling: host/cutout.py --alpha resizes a mask to its image.
"""

import os
import sys
import time


def main(argv):
    images, out = argv[0], argv[1]
    steps = argv[argv.index("--how") + 1].split("+")
    only = set(argv[argv.index("--only") + 1].split(",")) if "--only" in argv else None
    from PIL import Image, ImageFilter

    for step in steps:
        if step not in ("lanczos2", "esrgan2", "sharpen"):
            raise SystemExit(f"--how {step}: lanczos2, esrgan2 or sharpen")
    names = sorted(n for n in os.listdir(images) if n.lower().endswith((".png", ".jpg", ".jpeg")))
    if only:
        names = [n for n in names if os.path.splitext(n)[0] in only]
    os.makedirs(out, exist_ok=True)
    started = time.time()
    model = None
    if "esrgan2" in steps:
        import numpy as np
        import torch
        from spandrel import ModelLoader

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = ModelLoader().load_from_file(argv[argv.index("--weights") + 1])
        assert model.scale == 2, f"a model that makes pictures {model.scale} times the size: 2 was expected"
        model.to(device).eval()

    def esrgan(im):
        x = torch.from_numpy(np.array(im)).to(device).permute(2, 0, 1)[None].float() / 255
        # x2plus folds the picture in two first: even sides only.
        h, w = x.shape[2:]
        x = torch.nn.functional.pad(x, (0, w % 2, 0, h % 2), mode="replicate")
        with torch.no_grad():
            y = model(x)[0, :, : 2 * h, : 2 * w].clamp(0, 1)
        return Image.fromarray((y.permute(1, 2, 0) * 255).round().byte().cpu().numpy())

    for n in names:
        with Image.open(os.path.join(images, n)) as im:
            im = im.convert("RGB")
        size = im.width
        for step in steps:
            if step == "lanczos2":
                im = im.resize((im.width * 2, im.height * 2), Image.LANCZOS)
            elif step == "esrgan2":
                im = esrgan(im)
            else:
                im = im.filter(ImageFilter.UnsharpMask(radius=im.width / size, percent=100, threshold=0))
        im.save(os.path.join(out, os.path.splitext(n)[0] + ".png"), compress_level=1)
    print(f"{len(names)} frames, {' then '.join(steps)}: {im.width}×{im.height}, {time.time() - started:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
