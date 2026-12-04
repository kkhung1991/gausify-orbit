"""A training dataset from a video and the poses the app computed for it.

    python video_dataset.py <folder> <out> [--model model.onnx] [--no-cutout]
    python video_dataset.py --slim <dataset/sparse/0> <frames.json> <folder>

<folder> holds what docs/reports/data keeps of a video: `video.mp4`,
`frames.json` ([{name, frame}], the video frame behind each image) and
`sparse/0` (the app's cameras and points). The frames are far smaller as a
video than as images, so the images are made again where they are needed:
the frames are taken out with ffmpeg and cut out as the app does (cutout.py,
RMBG-1.4, downloaded when --model isn't given), giving <out>/images and
<out>/sparse/0 for host/train_gsplat.py --masked.

--slim writes that folder's `sparse/0` and `frames.json` from a project the
app made (scripts/web-bench/headless.mjs --out): the model without its 2D
observations and tracks, which training doesn't read, and each image's video
frame instead of its timestamp.
"""

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import urllib.request

import numpy as np

RMBG = "https://huggingface.co/briaai/RMBG-1.4/resolve/2ceba5a5efaec153162aedea169f76caf9b46cf8/onnx/model.onnx"
RMBG_SHA256 = "8cafcf770b06757c4eaced21b1a88e57fd2b66de01b8045f35f01535ba742e0f"


def slim_images(src, dst):
    """images.bin without the 2D points."""
    data = open(src, "rb").read()
    (count,) = struct.unpack_from("<Q", data, 0)
    o, out = 8, [struct.pack("<Q", count)]
    for _ in range(count):
        end = data.index(b"\0", o + 64) + 1  # id, quaternion, translation, camera id, then the name
        (n,) = struct.unpack_from("<Q", data, end)
        out += [data[o:end], struct.pack("<Q", 0)]
        o = end + 8 + 24 * n
    open(dst, "wb").write(b"".join(out))
    return count


def slim_points(src, dst):
    """points3D.bin without the tracks."""
    data = open(src, "rb").read()
    (count,) = struct.unpack_from("<Q", data, 0)
    o, out = 8, [struct.pack("<Q", count)]
    for _ in range(count):
        (n,) = struct.unpack_from("<Q", data, o + 43)  # id, xyz, rgb, error, then the track
        out += [data[o : o + 43], struct.pack("<Q", 0)]
        o += 51 + 8 * n
    open(dst, "wb").write(b"".join(out))
    return count


def slim(model, frames, folder):
    os.makedirs(os.path.join(folder, "sparse", "0"), exist_ok=True)
    shutil.copy(os.path.join(model, "cameras.bin"), os.path.join(folder, "sparse", "0", "cameras.bin"))
    images = slim_images(os.path.join(model, "images.bin"), os.path.join(folder, "sparse", "0", "images.bin"))
    points = slim_points(os.path.join(model, "points3D.bin"), os.path.join(folder, "sparse", "0", "points3D.bin"))
    fps = float(sys.argv[sys.argv.index("--fps") + 1]) if "--fps" in sys.argv else 24.0
    listed = [{"name": f["name"], "frame": round(f["time"] * fps)} for f in json.load(open(frames))]
    json.dump(listed, open(os.path.join(folder, "frames.json"), "w"), indent=0)
    print(f"{images} cameras, {points} points, {len(listed)} frames")


def model_file(path):
    if path:
        return path
    path = os.path.join(tempfile.gettempdir(), "rmbg14.onnx")
    if not os.path.exists(path):
        urllib.request.urlretrieve(RMBG, path)
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if digest != RMBG_SHA256:
        raise SystemExit(f"{path}: not the RMBG-1.4 model the app uses (sha256 {digest})")
    return path


def build(folder, out, model, with_cutout):
    from PIL import Image

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import cutout

    frames = json.load(open(os.path.join(folder, "frames.json")))
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    shutil.copytree(os.path.join(folder, "sparse"), os.path.join(out, "sparse"), dirs_exist_ok=True)
    session = None
    if with_cutout:
        import onnxruntime

        session = onnxruntime.InferenceSession(model_file(model), providers=[p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in onnxruntime.get_available_providers()])
        print("cutout: RMBG-1.4 on", session.get_providers()[0], flush=True)
    coverage = []
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(folder, "video.mp4"), "-fps_mode", "passthrough", "-start_number", "0", os.path.join(tmp, "%05d.png")], check=True)
        for i, f in enumerate(frames):
            rgb = np.asarray(Image.open(os.path.join(tmp, f"{f['frame']:05d}.png")).convert("RGB"))
            # Under the model's own image name, whatever that ends in: the
            # trainer reads the format from the file.
            path = os.path.join(out, "images", f["name"])
            if session is None:
                Image.fromarray(rgb).save(path, format="PNG", compress_level=1)
                continue
            rgba = cutout.cutout(rgb, cutout.matte(session, rgb))
            coverage.append(float((rgba[..., 3] > 127).mean()))
            Image.fromarray(rgba).save(path, format="PNG", compress_level=1)
            if (i + 1) % 55 == 0:
                print(f"cutout: {i + 1}/{len(frames)}", flush=True)
    if coverage:
        print(f"cutout: {len(frames)} frames, the subject covers {100 * sum(coverage) / len(coverage):.0f}%")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--slim" in sys.argv:
        slim(*args[:3])
    else:
        model = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else None
        build(args[0], args[1], model, "--no-cutout" not in sys.argv)
