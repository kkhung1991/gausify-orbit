"""A training dataset from a video and the poses the app computed for it.

    python video_dataset.py <folder> <out> [--model model.onnx] [--no-cutout]
    python video_dataset.py <folder> <out> --frames N
    python video_dataset.py --slim <dataset/sparse/0> <frames.json> <folder>

<folder> holds what docs/reports/data keeps of a video: `video.mp4`,
`frames.json` ([{name, frame}], the video frame behind each image) and
`sparse/0` (the app's cameras and points). The frames are far smaller as a
video than as images, so the images are made again where they are needed:
the frames are taken out with ffmpeg and cut out as the app does
(host/cutout.py, RMBG-1.4, downloaded when --model isn't given), giving <out>/images and
<out>/sparse/0 for host/train_gsplat.py --masked.

--frames N instead takes N frames spread evenly over the video, as
`<out>/images/00000.png`…, with no cutout and no poses: what a page would
upload to a host that does those itself (host/cutout.py, host/poses.py).

--slim writes that folder's `sparse/0` and `frames.json` from a project the
app made (scripts/web-bench/headless.mjs --out): the model without its 2D
observations and tracks, which training doesn't read, and each image's video
frame instead of its timestamp.
"""

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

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


def build(folder, out, model, with_cutout, evenly=0):
    from PIL import Image

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "host"))
    import cutout

    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    if evenly:
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", os.path.join(folder, "video.mp4")], check=True, capture_output=True, text=True)
        total = int(probe.stdout.strip().split(",")[0])
        n = min(evenly, total)
        frames = [{"name": f"{i:05d}.png", "frame": round(i * (total - 1) / max(n - 1, 1))} for i in range(n)]
        with_cutout = False
    else:
        frames = json.load(open(os.path.join(folder, "frames.json")))
        shutil.copytree(os.path.join(folder, "sparse"), os.path.join(out, "sparse"), dirs_exist_ok=True)
    session = None
    if with_cutout:
        session, device = cutout.open_session(model)
        print("cutout: RMBG-1.4 on", device, flush=True)
    coverage = []
    with tempfile.TemporaryDirectory() as tmp:
        # Every frame once, whatever its timestamp: -fps_mode from ffmpeg 5.1, -vsync before.
        for sync in (["-fps_mode", "passthrough"], ["-vsync", "0"]):
            done = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(folder, "video.mp4"), *sync, "-start_number", "0", os.path.join(tmp, "%05d.png")], capture_output=True, text=True)
            if done.returncode == 0:
                break
        else:
            raise SystemExit(f"ffmpeg: {done.stderr.strip()}")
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
        evenly = int(sys.argv[sys.argv.index("--frames") + 1]) if "--frames" in sys.argv else 0
        build(args[0], args[1], model, "--no-cutout" not in sys.argv, evenly)
