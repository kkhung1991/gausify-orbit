"""Builds the gallery's index: every filed test with its pictures and notes,
and every model file of MODELS.md with the tests it belongs to. The host
serves it (host/server.mjs, /api/gallery) and the app's gallery page shows it
(web/gallery.html).

    python docs/reports/tests/gallery.py [--files <root>] [--thumbs]

Writes gallery.json beside this script (file_test.py does so each time a test
is filed). --thumbs also writes thumbs/<test>/<picture>, 640 pixels wide, for
the gallery's grids. --files names the folder that holds the model files as
MODELS.md names them (the bucket, mounted): each model then gets its size and,
from the cameras of its run (sparse/0), the view the 3D viewer opens it in.
"""

import json
import os
import re
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BUCKET = "hf://buckets/kkshi91/gausify-orbit-runs/"

# A subject's folder in the bucket: its name, and the cameras its splats were trained with.
SUBJECTS = {
    "run27-grey": "Grey dragon head",
    "run28-brown": "Brown dragon bust",
    "run29-blue": "Blue character",
    "run30-fish": "Fish character",
    "run31-green": "Green creature",
}
FIRST = "Fox bust"
FIRST_CAMERAS = "run4-fast-sparse/0"

# What a subject's folder holds (MODELS.md, J): name, file, what it is, made with SHARP.
IN_A_FOLDER = [
    ("trained", "train/splat_15000.ply", "The trained splat alone (no SHARP).", False),
    ("one-frame", "shell-one-frame.ply", "One SHARP frame on the trained splat, preset `shell`.", True),
    ("eight-frames", "shine.ply", "Eight SHARP frames on the trained splat, preset `gradient` (shine).", True),
    ("mesh", "mesh.ply", "The mesh of the trained splat (`host/mesh.py`).", False),
]
# The groups of MODELS.md without SHARP in them.
PLAIN = {"A", "D", "M", "O", "P", "Q", "S", "T", "U", "V"}


def cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def numbers(text):
    """The tests a piece of text names: `_T11`, "(test 19)", "(tests 27 to 31)"."""
    found = [int(n) for n in re.findall(r"_T(\d+)", text)]
    for a, b in re.findall(r"tests (\d+) to (\d+)", text):
        found += range(int(a), int(b) + 1)
    found += [int(n) for n in re.findall(r"test (\d+)", text)]
    return sorted(set(found))


def models():
    groups, found, picks = [], [], []
    group, picking, lead = None, False, []
    for line in open(os.path.join(HERE, "MODELS.md"), encoding="utf-8"):
        line = line.rstrip("\n")
        heading = re.match(r"## (.+)", line)
        if heading:
            title = heading.group(1)
            lettered = re.match(r"([A-Z]) · (.+)", title)
            picking = title == "Which one"
            group = None
            if lettered:
                group = dict(id=lettered.group(1), title=lettered.group(2), note="", tests=numbers(lettered.group(2)))
                groups.append(group)
                lead = []
            continue
        if not line.startswith("|"):
            if group is not None and not any(m["group"] == group["id"] for m in found):
                lead.append(line.strip())
                group["note"] = " ".join(x for x in lead if x).strip()
            continue
        row = cells(line)
        if set(row[0]) <= set("-: ") and set(row[1]) <= set("-: "):
            continue
        if picking and len(row) == 3 and row[0] != "For":
            picks.append({"for": row[0], "models": re.findall(r"\*\*([A-Z]\d*)\*\*", row[1]), "which": row[1], "why": row[2]})
            continue
        if group is None or len(row) != 4 or not re.fullmatch(r"[A-Z]\d+", row[0]):
            continue
        path = row[1].strip("`")
        run = path.split("/")[0]
        subject = SUBJECTS.get(run, FIRST)
        if path.endswith("/"):
            # A subject's folder: the files every one of them holds.
            tests = numbers(row[2]) or group["tests"]
            for name, file, what, sharp in IN_A_FOLDER:
                found.append(dict(id=f"{row[0]}-{name}", group=group["id"], path=path + file, subject=subject, size="", note=f"{what} Of this subject's files, the one to look at: {row[3]}", tests=tests, research=sharp))
            continue
        tests = numbers(path) or numbers(row[3]) or group["tests"]
        end = os.path.splitext(path)[1].lstrip(".")
        taken = {m["id"] for m in found}
        found.append(dict(id=row[0] if row[0] not in taken else f"{row[0]}-{end}", group=group["id"], path=path if run.startswith("run") else "models/" + path, subject=subject, size=row[2], note=row[3], tests=tests, research=group["id"] not in PLAIN))
    for m in found:
        end = os.path.splitext(m["path"])[1].lstrip(".")
        mesh = m["group"] == "D" or m["id"].endswith("-mesh") or end in ("obj", "glb")
        m.update(kind="mesh" if mesh else "splat", format=end, name=os.path.basename(m["path"]))
    return groups, found, picks


# ---------- the view a model opens in: the cameras of its run ----------


def rotation(q):
    w, x, y, z = q
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def median(values):
    s = sorted(values)
    return s[len(s) // 2] if len(s) % 2 else (s[len(s) // 2 - 1] + s[len(s) // 2]) / 2


def view_of(sparse):
    """As the app frames a scene (web/src/scene.ts, src/lib/share.ts): the
    middle of COLMAP's points, the cameras' mean "up", the first frame's camera."""
    try:
        images = open(os.path.join(sparse, "images.bin"), "rb").read()
        points = open(os.path.join(sparse, "points3D.bin"), "rb").read()
        cameras = open(os.path.join(sparse, "cameras.bin"), "rb").read()
    except OSError:
        return None
    o = 8
    cams, up = [], [0.0, 0.0, 0.0]
    for _ in range(struct.unpack_from("<Q", images, 0)[0]):
        q = struct.unpack_from("<4d", images, o + 4)
        t = struct.unpack_from("<3d", images, o + 36)
        o += 64
        end = images.index(b"\0", o)
        name = images[o:end].decode()
        o = end + 1
        o += 8 + struct.unpack_from("<Q", images, o)[0] * 24
        m = rotation(q)
        cams.append((name, [-(m[0][k] * t[0] + m[1][k] * t[1] + m[2][k] * t[2]) for k in range(3)]))
        for k in range(3):
            up[k] -= m[1][k]
    if not cams:
        return None
    cams.sort()
    xs, ys, zs = [], [], []
    o = 8
    for _ in range(struct.unpack_from("<Q", points, 0)[0]):
        x, y, z = struct.unpack_from("<3d", points, o + 8)
        xs.append(x), ys.append(y), zs.append(z)
        o += 8 + 24 + 3 + 8
        o += 8 + struct.unpack_from("<Q", points, o)[0] * 8
    centre = [median(xs), median(ys), median(zs)] if xs else [sum(c[k] for _, c in cams) / len(cams) for k in range(3)]
    length = max(sum(u * u for u in up) ** 0.5, 1e-9)
    r = lambda v: round(v, 5)
    view = dict(center=[r(v) for v in centre], up=[r(u / length) for u in up], camera=[r(v) for v in cams[0][1]], radius=r(median([sum((c[k] - centre[k]) ** 2 for k in range(3)) ** 0.5 for _, c in cams])))
    if struct.unpack_from("<Q", cameras, 0)[0]:
        model = struct.unpack_from("<I", cameras, 12)[0]
        w, h = struct.unpack_from("<2Q", cameras, 16)
        f0, f1 = struct.unpack_from("<2d", cameras, 32)
        import math

        fy = f0 if model in (0, 2, 3, 8, 9) else f1  # one focal length: SIMPLE_PINHOLE, the RADIAL ones, the simple fisheyes
        if w and h and fy > 0:
            view.update(fovY=r(2 * math.atan(h / 2 / fy)), aspect=r(w / h))
    return view


# ---------- the index ----------


def tests(thumbs):
    found = []
    for folder in sorted(os.listdir(HERE)):
        entry = os.path.join(HERE, folder, "test.json")
        if not os.path.isfile(entry):
            continue
        test = json.load(open(entry, encoding="utf-8"))
        pictures = []
        for file, what, shows in test.get("pictures", []):
            picture = dict(file=file, name=what, note=shows)
            try:
                from PIL import Image

                with Image.open(os.path.join(HERE, folder, file)) as image:
                    picture.update(width=image.width, height=image.height)
                    to = os.path.join(HERE, "thumbs", folder, file)
                    if thumbs and not os.path.exists(to):
                        os.makedirs(os.path.dirname(to), exist_ok=True)
                        small = image.convert("RGB")
                        small.thumbnail((640, 2400))
                        small.save(to, quality=78, optimize=True)
            except ImportError:
                pass
            pictures.append(picture)
        found.append(dict({k: v for k, v in test.items() if k != "pictures"}, id=f"T{test['number']:02d}", folder=folder, pictures=pictures))
    return found


def build(files=None, thumbs=False):
    groups, found, picks = models()
    filed = tests(thumbs)
    have = {t["number"] for t in filed}
    views = {}
    for m in found:
        m["tests"] = [n for n in m["tests"] if n in have]
        if not files:
            continue
        path = os.path.join(files, m["path"])
        if os.path.isfile(path):
            m["bytes"] = os.path.getsize(path)
        run = m["path"].split("/")[0]
        sparse = os.path.join(files, run, "sparse", "0") if run in SUBJECTS else os.path.join(files, FIRST_CAMERAS)
        if sparse not in views:
            views[sparse] = view_of(sparse)
        if m["kind"] == "splat" and views[sparse]:
            m["view"] = views[sparse]
    for t in filed:
        t["models"] = [m["id"] for m in found if t["number"] in m["tests"]]
    index = dict(
        made=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        bucket=BUCKET,
        research="Everything with SHARP in it is for research use only: the licence of SHARP's model allows nothing else.",
        groups=[g for g in groups if any(m["group"] == g["id"] for m in found)],
        models=found,
        picks=picks,
        tests=filed,
    )
    with open(os.path.join(HERE, "gallery.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=1, ensure_ascii=False)
        f.write("\n")
    return index


if __name__ == "__main__":
    args = sys.argv[1:]
    index = build(args[args.index("--files") + 1] if "--files" in args else None, "--thumbs" in args)
    there = sum("bytes" in m for m in index["models"])
    print(f"gallery.json: {len(index['tests'])} tests, {sum(len(t['pictures']) for t in index['tests'])} pictures, {len(index['models'])} models" + (f" ({there} of them here)" if "--files" in args else ""))
