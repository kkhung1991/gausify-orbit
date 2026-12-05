"""A COLMAP model with the cameras a training refined in place of its own.

    python docs/reports/figures/refined_model.py <sparse/0> <cameras_refined.json> <out sparse/0>

What the app keeps in a project after a training with --pose-opt, made from
the files a test has: `images.bin` with each image's rotation and
translation from `cameras_refined.json` (by name; an image the training
didn't have keeps its own), `cameras.bin` and `points3D.bin` copied.
"""

import json
import os
import shutil
import struct
import sys


def refined(model, cameras, out):
    moved = {os.path.splitext(c["name"])[0]: (c["q"], c["t"]) for c in json.load(open(cameras))["images"]}
    b = open(os.path.join(model, "images.bin"), "rb").read()
    (count,) = struct.unpack_from("<Q", b, 0)
    at, records, changed = 8, [struct.pack("<Q", count)], 0
    for _ in range(count):
        image, *pose = struct.unpack_from("<I7d", b, at)
        (camera,) = struct.unpack_from("<I", b, at + 60)
        end = b.index(b"\0", at + 64)
        stem = os.path.splitext(b[at + 64 : end].decode())[0]
        (points,) = struct.unpack_from("<Q", b, end + 1)
        after = end + 9 + 24 * points
        if stem in moved:
            pose, changed = [*moved[stem][0], *moved[stem][1]], changed + 1
        records.append(struct.pack("<I7dI", image, *pose, camera) + b[at + 64 : after])
        at = after
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "images.bin"), "wb") as f:
        f.write(b"".join(records))
    for name in ("cameras.bin", "points3D.bin"):
        if os.path.exists(os.path.join(model, name)):
            shutil.copy(os.path.join(model, name), os.path.join(out, name))
    print(f"{changed} of {count} images take their refined camera")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    refined(*sys.argv[1:])
