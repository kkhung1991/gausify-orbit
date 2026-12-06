"""Splats from where the video never was: above and below the orbit.

    python docs/reports/figures/off_orbit.py <project files> <out folder> <mesh.ply> name=splat.ply [name=splat.ply:sh0 ...]

`:sh0` or `:sh1` after a file: drawn with its colours' directional bands
only up to that degree (0: each Gaussian one colour from every side), to
tell what the bands do where no frame taught them.

The project's files as host/mesh.py takes them (sparse/0, optionally
cameras_refined.json). A generated turnaround is one orbit at one height, so
nothing says what the subject looks like from above; what can be said is
where it is. The mesh (host/mesh.py: a closed solid made from the same
video) says that from any side, and each splat is held against it from
four places round the orbit, at the orbit's height and swung 30°, 45° and
60° up and down around the point the cameras look at. Per splat and height,
a line of numbers:

  stray  opacity outside the mesh's outline (a few pixels off it), as a
         share of the outline's area: haze, streaks, floaters;
  holes  opacity missing inside the outline (a few pixels in), as a share:
         what is seen through;
  fine   the picture's fine contrast, for the subject's size in it, over
         that of the same splat from the orbit's height: above 1, grain or
         streaks its orbit view hasn't; below 1, smear.

At the orbit's height they say how far the measure itself is off (the mesh
is not the splat's outline to the pixel). And `above-<n>.jpg`, one sheet
for two of the places: a row a splat, a column a height.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "host"))
import mesh as host_mesh
import sharp_fuse as sf
import train_gsplat as tg

TILTS = (-60, -45, -30, 0, 30, 45, 60)
TILE = 480  # a picture's width on the sheet, and the size the measures are taken at


def measures(alpha, solid, margin):
    """(stray, holes) of a splat's opacity [H, W] against the mesh's outline
    `solid` [H, W] bool, numpy."""
    import torch
    import torch.nn.functional as F

    s = torch.from_numpy(solid.astype(np.float32))[None, None]
    wide = F.max_pool2d(s, 2 * margin + 1, stride=1, padding=margin)[0, 0].numpy() > 0.5
    core = -F.max_pool2d(-s, 2 * margin + 1, stride=1, padding=margin)[0, 0].numpy() > 0.5
    area = max(1, int(solid.sum()))
    return float(alpha[~wide].sum() / area), float((1 - alpha[core]).sum() / max(1, int(core.sum())))


def main(argv):
    import torch
    from gsplat.rendering import rasterization
    from PIL import Image, ImageDraw, ImageFont

    data, out, mesh_path, runs = argv[0], argv[1], argv[2], [a.partition("=")[::2] for a in argv[3:]]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(out, exist_ok=True)
    views = list(host_mesh.project_views(data, device))
    pivot = sf.looked_at([np.asarray(v[0].cpu() if hasattr(v[0], "cpu") else v[0]) for v in views])
    scene, _, _ = sf.mesh_scene(mesh_path)
    tile = TILE
    places = [views[i * len(views) // 4] for i in range(4)]
    try:
        font = ImageFont.load_default(size=22)
    except TypeError:  # Pillow before 10.1
        font = ImageFont.load_default()
    name_of = lambda deg: "the orbit's height" if deg == 0 else f"{abs(deg)}° {'higher' if deg > 0 else 'lower'}"

    cameras = []  # per place: (K, width, height, {tilt: w2c, the mesh's outline})
    for w2c, K, width, height, _ in places:
        w2c, K = np.asarray(w2c.cpu() if hasattr(w2c, "cpu") else w2c, dtype=np.float64), np.asarray(K.cpu() if hasattr(K, "cpu") else K, dtype=np.float64)
        shrink = tile / width
        k = np.array([[K[0][0] * shrink, 0, K[0][2] * shrink], [0, K[1][1] * shrink, K[1][2] * shrink], [0, 0, 1]])
        h = round(height * shrink)
        at = {}
        for deg in TILTS:
            swung = sf.swung(w2c, pivot, deg)
            at[deg] = (swung, sf.mesh_view(scene, swung, k, tile, h)[0] > 0)
        cameras.append((k, tile, h, at))

    sheets = [Image.new("RGB", (tile * len(TILTS), cameras[p][2] * len(runs)), (128, 128, 128)) for p in (0, 1)]
    margin = max(2, tile // 100)
    for row, (name, path) in enumerate(runs):
        path, _, bands = path.partition(":sh")
        splat = sf.load_splat(path, device, linear=False)
        if bands and splat["sh_degree"] is not None and int(bands) < splat["sh_degree"]:
            splat["sh_degree"] = int(bands)
            splat["colors"] = splat["colors"][:, : (int(bands) + 1) ** 2]
        sums = {deg: [0.0, 0.0, 0.0] for deg in TILTS}
        with torch.no_grad():
            for p, (k, w, h, at) in enumerate(cameras):
                fine = {}
                for deg in TILTS:
                    swung, solid = at[deg]
                    colours, alphas, _ = rasterization(
                        means=splat["means"], quats=splat["quats"], scales=splat["scales"], opacities=splat["opacities"], colors=splat["colors"],
                        viewmats=torch.as_tensor(swung, dtype=torch.float32, device=device)[None], Ks=torch.as_tensor(k, dtype=torch.float32, device=device)[None],
                        width=w, height=h, sh_degree=splat["sh_degree"], backgrounds=torch.full((1, 3), 0.5, device=device), packed=False, eps2d=0.3,
                    )
                    image, alpha = colours[0][..., :3].clamp(0, 1), alphas[0, ..., 0].clamp(0, 1).cpu().numpy()
                    stray, holes = measures(alpha, solid, margin)
                    fine[deg] = tg.fine_steps(image) / max(1, int(solid.sum()))
                    sums[deg][0] += stray / len(cameras)
                    sums[deg][1] += holes / len(cameras)
                    if p < 2:
                        sheets[p].paste(Image.fromarray((image * 255).round().byte().cpu().numpy()), (TILTS.index(deg) * w, row * h))
                for deg in TILTS:
                    sums[deg][2] += fine[deg] / max(fine[0], 1e-9) / len(cameras)
        for p in (0, 1):
            draw = ImageDraw.Draw(sheets[p])
            h = cameras[p][2]
            for c, deg in enumerate(TILTS):
                words = f"{name}: {name_of(deg)}" if c == 0 else name_of(deg)
                draw.text((c * tile + 9, row * h + 9), words, fill=(0, 0, 0), font=font)
                draw.text((c * tile + 8, row * h + 8), words, fill=(255, 255, 255), font=font)
                stray, holes, fine = sums[deg]
                words = f"stray {100 * stray:.1f}%  holes {100 * holes:.1f}%  fine {fine:.2f}"
                draw.text((c * tile + 9, (row + 1) * h - 31), words, fill=(0, 0, 0), font=font)
                draw.text((c * tile + 8, (row + 1) * h - 32), words, fill=(255, 255, 255), font=font)
        print(json.dumps({"name": name, "gaussians": int(splat["means"].shape[0]), **{str(deg): {"stray": round(100 * s, 2), "holes": round(100 * o, 2), "fine": round(f, 3)} for deg, (s, o, f) in sums.items()}}), flush=True)
        del splat
    for p in (0, 1):
        sheets[p].save(os.path.join(out, f"above-{p + 1}.jpg"), quality=90)


if __name__ == "__main__":
    main(sys.argv[1:])
