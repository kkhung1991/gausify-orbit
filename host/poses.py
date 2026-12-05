"""Camera poses on the training host, with COLMAP (docs/host.md).

    python host/poses.py <dataset> [--masks <folder>] [--window 8] [--open]
                         [--max-side 1600] [--max-features 8192] [--cpu]
                         [--threads N] [--mapper incremental|global]
                         [--gpu-ba] [--mapper-opt name=value ...]
                         [--focal-factor 4]
    python host/poses.py --self-test

Reads <dataset>/images and writes <dataset>/sparse/0/{cameras,images,
points3D}.bin the way the page writes its own: one SIMPLE_PINHOLE camera for
every image, the registered images only, nothing rescaled or recentred.

- Features and matching are COLMAP's SIFT, on the GPU when pycolmap was
  built with CUDA (`pip install pycolmap-cuda12`); mapping is COLMAP's
  incremental mapper, on the CPU.
- --mapper global is COLMAP's global mapper (GLOMAP): every camera at once
  instead of one after another, faster and usually a little less exact.
  --gpu-ba asks the incremental mapper to solve its bundle adjustment on the
  GPU, which a COLMAP built without that keeps on the CPU (pycolmap-cuda12
  4.2.1 is one: no faster with it).
  --mapper-opt sets any other option of COLMAP's incremental mapper
  (pycolmap.IncrementalPipelineOptions); the script itself lowers how often
  and how long the global bundle adjustment runs.
- The focal length is COLMAP's to find, starting from an ordinary lens (1.2
  × the picture's longer side). When that places fewer than half of the
  images, the mapper runs again on the same matches with a long lens (4 ×)
  that is held and not refined, and may start again from another pair
  when a model stalls: a turntable filmed or generated from far away,
  where the pictures hardly tie the focal length down and the start is a
  matter of luck. --focal-factor F holds F × and tries nothing else.
- Pairs are the page's (orbitPairs in web/src/sfm/index.ts): each image
  with its next --window neighbours and a few farther ones, wrapping around
  unless --open.
- --masks: `<stem>.png` per image; features where the mask is 0 are left
  out, as in the page.

Progress goes to stdout as one JSON object per line, like the trainer's.
"""

import json
import os
import shutil
import sqlite3
import sys
import tempfile
import threading
import time

IMAGE = (".jpg", ".jpeg", ".png", ".webp")


def say(**event):
    print(json.dumps(event), flush=True)


def orbit_pairs(n, window, closed):
    """The page's pairs: i with i+1…i+window and i+16, i+32, i+64."""
    offsets = list(range(1, window + 1)) + [o for o in (16, 32, 64) if o > window]
    limit = n // 2 if closed else n - 1
    seen, out = set(), []
    for i in range(n):
        for o in offsets:
            j = i + o
            if o > limit or (j >= n and not closed):
                continue
            a, b = min(i, j % n), max(i, j % n)
            if a != b and (a, b) not in seen:
                seen.add((a, b))
                out.append((a, b))
    return out


def count_rows(database, table):
    try:
        with sqlite3.connect(f"file:{database}?mode=ro", uri=True, timeout=1) as db:
            return db.execute(f"select count(*) from {table}").fetchone()[0]
    except sqlite3.Error:
        return None


def watched(phase, database, table, total, work):
    """Runs `work` while reporting how many rows COLMAP has written."""
    stop = threading.Event()

    def watch():
        last = -1
        while not stop.wait(1.0):
            n = count_rows(database, table)
            if n is not None and n != last:
                last = n
                say(t="progress", phase=phase, i=min(n, total), n=total)

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    try:
        work()
    finally:
        stop.set()
        thread.join()
    say(t="progress", phase=phase, i=total, n=total)


# The focal length a second try starts from, in longer sides of the picture:
# about 14° across, a head filling the frame from far away.
LONG_LENS = 4.0


def run(dataset, masks=None, window=8, closed=True, max_side=1600, max_features=8192, cpu=False, threads=-1, mapper_kind="incremental", gpu_ba=False, mapper_opts=(), focal_factor=0.0):
    import pycolmap

    pycolmap.logging.minloglevel = 2  # COLMAP's own progress lines stay out of the log
    images = os.path.join(dataset, "images")
    names = sorted(n for n in os.listdir(images) if n.lower().endswith(IMAGE))
    if len(names) < 3:
        raise SystemExit(f"{len(names)} images in {images}: poses need at least 3")
    gpu = bool(getattr(pycolmap, "has_cuda", False)) and not cpu
    device = pycolmap.Device.cuda if gpu else pycolmap.Device.cpu
    say(t="log", line=f"poses: COLMAP {pycolmap.__version__}, SIFT on the {'GPU' if gpu else 'CPU'}; {len(names)} images")
    started = time.time()

    def match(tmp):
        """Features and matches of every image, once: (COLMAP's database,
        the number of pairs, seconds for the features, for the matching)."""
        nonlocal gpu, device
        began = time.time()
        database = os.path.join(tmp, "database.db")
        reader = pycolmap.ImageReaderOptions()
        reader.camera_model = "SIMPLE_PINHOLE"
        if masks:
            # COLMAP looks for <image name>.png.
            linked = os.path.join(tmp, "masks")
            os.makedirs(linked)
            for name in names:
                mask = os.path.join(os.path.abspath(masks), os.path.splitext(name)[0] + ".png")
                if os.path.exists(mask):
                    os.symlink(mask, os.path.join(linked, name + ".png"))
            reader.mask_path = linked
        extraction = pycolmap.FeatureExtractionOptions()
        extraction.max_image_size = max_side
        extraction.num_threads = threads
        extraction.sift.max_num_features = max_features

        def extract():
            extraction.use_gpu = gpu
            pycolmap.extract_features(database, images, image_names=names, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader, extraction_options=extraction, device=device)

        try:
            watched("features", database, "keypoints", len(names), extract)
        except Exception as e:
            if not gpu:
                raise
            # A CUDA build that can't reach its GPU (driver, libraries): the
            # CPU does the same, slower.
            say(t="log", line=f"poses: SIFT on the GPU failed ({str(e).splitlines()[0][:200]}); using the CPU")
            gpu, device = False, pycolmap.Device.cpu
            if os.path.exists(database):
                os.remove(database)
            watched("features", database, "keypoints", len(names), extract)
        t_features = time.time() - began

        pairs = orbit_pairs(len(names), window, closed)
        pair_list = os.path.join(tmp, "pairs.txt")
        with open(pair_list, "w") as f:
            f.writelines(f"{names[a]} {names[b]}\n" for a, b in pairs)
        matching = pycolmap.FeatureMatchingOptions()
        matching.num_threads = threads
        matching.use_gpu = gpu
        pairing = pycolmap.ImportedPairingOptions()
        pairing.match_list_path = pair_list
        t0 = time.time()
        watched("matching", database, "two_view_geometries", len(pairs), lambda: pycolmap.match_image_pairs(database, matching, pairing, device=device))
        return database, len(pairs), t_features, time.time() - t0

    def mapped(database, tmp, factor):
        """One run of COLMAP's mapper on those matches: its largest model, or
        None. `factor`: the focal length, in longer sides of the picture,
        held there (0: COLMAP's own start of 1.2, an ordinary lens, and free
        to move)."""
        if factor > 0:
            store = pycolmap.Database.open(database)
            for camera in store.read_all_cameras():
                camera.params = [factor * max(camera.width, camera.height), *list(camera.params)[1:]]
                store.update_camera(camera)
            store.close()
        if mapper_kind == "global":
            mapper = pycolmap.GlobalPipelineOptions()
            mapper.multiple_models = False
            mapper.num_threads = threads
            say(t="progress", phase="mapping", i=0, n=len(names))
            models = pycolmap.global_mapping(database, images, os.path.join(tmp, "sparse"), mapper)
        else:
            mapper = pycolmap.IncrementalPipelineOptions()
            mapper.multiple_models = False
            mapper.num_threads = threads
            mapper.ba_use_gpu = bool(gpu and gpu_ba)
            # Bundle adjustment is nearly all of the mapping, and COLMAP's
            # defaults redo the global one each time the model has grown by
            # a tenth. Half as often, with fewer rounds of refinement: 240 s
            # to 135 s on 220 frames, the cameras 0.2° away, less than two
            # runs of the defaults differ by (docs/host.md).
            mapper.ba_global_frames_ratio = 1.5
            mapper.ba_global_points_ratio = 1.5
            mapper.ba_global_max_refinements = 2
            mapper.ba_local_max_refinements = 1
            if factor > 0:
                # A long lens is close to no perspective at all, and there the
                # focal length is hardly tied down by the pictures: left free
                # it runs away (55,984 px on a 1604 px picture) and the images
                # stop fitting. And the start is a matter of luck there: the
                # same matches gave a model of all the images one time and
                # one that stalled at three or four the next. So the focal
                # length is held, and COLMAP may start again from another
                # pair when a model stalls; the largest model is the one kept.
                mapper.ba_refine_focal_length = False
                mapper.multiple_models = True
                mapper.max_num_models = 8
            for item in mapper_opts:
                name, _, text = item.partition("=")
                setattr(mapper, name, type(getattr(mapper, name))(float(text) if "." in text else int(text)))
            if mapper_opts:
                say(t="log", line=f"poses: mapper options {', '.join(mapper_opts)}")
            registered = [0]

            def next_image():
                registered[0] += 1
                say(t="progress", phase="mapping", i=min(registered[0] + 2, len(names)), n=len(names))

            models = pycolmap.incremental_mapping(database, images, os.path.join(tmp, "sparse"), mapper, next_image_callback=next_image)
        if not models:
            return None
        if len(models) > 1:
            say(t="log", line=f"poses: COLMAP started {len(models)} times (models of {', '.join(str(m.num_reg_images()) for m in models.values())} images); the largest is kept")
        return max(models.values(), key=lambda m: m.num_reg_images())

    with tempfile.TemporaryDirectory(prefix="gausify-poses-") as tmp:
        database, n_pairs, t_features, t_matching = match(tmp)
        # A turntable video shot (or generated) from far away has a lens
        # several times longer than COLMAP assumes to start with, and from
        # there it can lose its way: three images placed and a focal length
        # ten times too long (a smooth grey head, 2026-12). So when fewer than
        # half of the images are placed, the mapper runs again on the same
        # matches with a long lens, held: 3 of 220 images became all of them.
        tries = [focal_factor] if focal_factor > 0 else [0.0, LONG_LENS]
        best, placed = None, -1
        t0 = time.time()
        for i, factor in enumerate(tries):
            folder = os.path.join(tmp, str(i))
            os.makedirs(folder)
            got = mapped(database, folder, factor)
            count = got.num_reg_images() if got else 0
            if count > placed:
                best, placed = got, count
            if count >= 0.5 * len(names) or i + 1 == len(tries):
                break
            say(t="log", line=f"poses: {count} of {len(names)} images placed from an ordinary lens; again with a long one, held (focal length {tries[i + 1]:g} × the picture's longer side)")
        t_mapping = time.time() - t0
        if best is None:
            raise SystemExit("COLMAP found no pair of images to start from: too little overlap or texture between neighbouring frames")
        model = best
        out = os.path.join(dataset, "sparse", "0")
        shutil.rmtree(os.path.join(dataset, "sparse"), ignore_errors=True)
        os.makedirs(out)
        model.write_binary(out)
        for extra in os.listdir(out):
            if extra not in ("cameras.bin", "images.bin", "points3D.bin"):
                os.remove(os.path.join(out, extra))  # rigs and frames: COLMAP 4's own, nobody here reads them
        camera = next(iter(model.cameras.values()))
        say(t="log", line=f"poses: features {t_features:.0f} s, {n_pairs} pairs matched in {t_matching:.0f} s, mapping {t_mapping:.0f} s")
        say(
            t="result",
            registered=model.num_reg_images(),
            total=len(names),
            points=model.num_points3D(),
            meanError=model.compute_mean_reprojection_error(),
            focal=float(camera.params[0]),
            mapper=f"COLMAP {pycolmap.__version__}{' global' if mapper_kind == 'global' else ''} · {'CUDA' if gpu else 'CPU'} · host",
            seconds=time.time() - started,
        )


def self_test():
    assert orbit_pairs(5, 2, True) == [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (2, 4), (3, 4), (0, 3), (0, 4), (1, 4)], orbit_pairs(5, 2, True)
    assert orbit_pairs(5, 2, False) == [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (2, 4), (3, 4)]
    assert len(orbit_pairs(40, 8, True)) == 40 * 9 and (3, 19) in orbit_pairs(40, 8, True), "of the far offsets, only 16 fits half an orbit of 40"
    assert len(orbit_pairs(220, 20, True)) == 220 * 22
    print("poses: self-test passed")


if __name__ == "__main__":
    argv = sys.argv[1:]
    value = lambda name, default: type(default)(argv[argv.index(name) + 1]) if name in argv else default
    if "--self-test" in argv:
        self_test()
    elif argv and not argv[0].startswith("--"):
        run(
            argv[0],
            masks=value("--masks", "") or None,
            window=value("--window", 8),
            closed="--open" not in argv,
            max_side=value("--max-side", 1600),
            max_features=value("--max-features", 8192),
            cpu="--cpu" in argv,
            threads=value("--threads", -1),
            mapper_kind=value("--mapper", "incremental"),
            gpu_ba="--gpu-ba" in argv,
            mapper_opts=[argv[i + 1] for i, a in enumerate(argv) if a == "--mapper-opt"],
            focal_factor=value("--focal-factor", 0.0),
        )
    else:
        raise SystemExit(__doc__)
