"""The host's mesh of a trained splat, made several ways, side by side.

    python docs/reports/figures/mesh_compare.py <project files> <out folder> [name=settings ...]

The project's files as host/mesh.py takes them (sparse/0, masks/, splat.ply).
Each `name=settings` is one mesh, the settings as `key:value` with commas
between, for host/mesh.py's `surface` (method:points, cells:320, smooth:10,
depth:9, triangles:200000), and `splat:<file>` for the mesh of another splat
than the project's (a fine-tune of it). The default: the first version, and the fused
one. For each: `<name>.ply` and `<name>.obj` in the out folder, and a line
of numbers: how long it took; whether it is closed; its roughness (the mean
angle between neighbouring triangles); how well its outline matches the
masks from 24 of the cameras (the share of pixels they agree on, of those
either calls the subject: 1 is the same outline; insideMask: how much of
the mesh's outline is inside the mask; maskCovered: how much of the mask
the mesh covers), which no depth of the splat went into; and how far its
surface is from what the splat shows there (shown_depth; the median, in
thousandths of the subject's size; outsideSplat: the same with its sign,
positive when the mesh lies in front of what the splat shows; splatOutline,
insideSplat, splatCovered: the outline again, against what the splat itself
shows solid there and not the masks). And `meshes.jpg`:
every mesh lit from the upper left, from four places round the orbit, from
30° higher, and close.
"""

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "host"))
import mesh as host_mesh
import sharp_fuse as sf


def main(argv):
    import open3d as o3d
    import torch
    from gsplat.rendering import rasterization
    from PIL import Image, ImageDraw, ImageFont

    data, out = argv[0], argv[1]
    variants = argv[2:] or ["the first version=method:points", "fused=method:fused"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(out, exist_ok=True)
    splat = host_mesh.load_splat(os.path.join(data, "splat.ply"), device)
    views = list(host_mesh.project_views(data, device))
    some = views[:: max(1, len(views) // 24)][:24]
    pivot = sf.looked_at([np.asarray(v[0]) for v in views])
    try:
        font = ImageFont.load_default(size=26)
    except TypeError:
        font = ImageFont.load_default()
    # The splat's own depth from the cameras the meshes are judged at.
    own = []
    with torch.no_grad():
        for w2c, K, width, height, mask in some:
            R, t = np.asarray(w2c)[:3, :3], np.asarray(w2c)[:3, 3]
            far_side = splat["means"][splat["opacities"] > 0.5] @ torch.as_tensor(R[2], dtype=torch.float32, device=device) + float(t[2])
            z, alpha = host_mesh.shown_depth(splat, w2c, K, width, height, rasterization, float(far_side.quantile(0.001).clamp_min(1e-3)), float(far_side.quantile(0.999)), 256)
            own.append((z.cpu().numpy(), (alpha > 0.5).cpu().numpy()))
    tile = 640
    w2c0, K0, width0, height0, _ = views[0]
    th = round(tile * height0 / width0)
    shrink = tile / width0
    K_tile = np.array([[K0[0][0] * shrink, 0, K0[0][2] * shrink], [0, K0[1][1] * shrink, K0[1][2] * shrink], [0, 0, 1]])
    K_close = K_tile.copy()
    K_close[0, 0] *= 2.5
    K_close[1, 1] *= 2.5
    looks = [(np.asarray(views[i * len(views) // 4][0]), K_tile, "") for i in range(4)]
    looks.append((sf.swung(np.asarray(views[0][0]), pivot, 30), K_tile, "30° higher"))
    looks.append((np.asarray(views[0][0]), K_close, "close"))
    light = np.array([-0.5, -0.6, -0.62])
    light /= np.linalg.norm(light)
    sheet = Image.new("RGB", (len(looks) * tile, len(variants) * th), (128, 128, 128))
    draw = ImageDraw.Draw(sheet)
    # Where each mesh's outline and the splat's differ, from six of the cameras.
    shown_at = list(range(0, len(some), max(1, len(some) // 6)))[:6]
    small = 480
    sh = round(small * some[0][3] / some[0][2])
    outlines = Image.new("RGB", (len(shown_at) * small, len(variants) * sh), (128, 128, 128))
    outline_draw = ImageDraw.Draw(outlines)
    for row, variant in enumerate(variants):
        name, _, settings = variant.partition("=")
        kw = {}
        for pair in filter(None, settings.split(",")):
            key, value = pair.split(":")
            kw[key] = value if key in ("method", "splat") else float(value) if "." in value else int(value)
        if "shown" in kw:
            kw["shown"] = bool(kw["shown"])
        started = time.time()
        notes = {}
        # "splat:<file>": the mesh of another splat (a fine-tune of this one),
        # judged against what the trained one shows all the same.
        of = host_mesh.load_splat(kw.pop("splat"), device) if "splat" in kw else splat
        mesh, points, frames = host_mesh.surface(of, views, rasterization, notes=notes, **kw)
        del of
        seconds = time.time() - started
        stem = name.replace(" ", "-").replace(",", "")
        host_mesh.write_mesh_ply(os.path.join(out, stem + ".ply"), mesh)
        o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
        o3d.io.write_triangle_mesh(os.path.join(out, stem + ".obj"), mesh)
        scene, size, _ = sf.mesh_scene(os.path.join(out, stem + ".ply"))
        agree, apart, inside_mask, covered, off = [], [], [], [], []
        agree_splat, inside_splat, covered_splat = [], [], []
        for at, ((w2c, K, width, height, mask), (z, solid)) in enumerate(zip(some, own)):
            depth, _ = sf.mesh_view(scene, np.asarray(w2c), np.asarray(K), width, height)
            there = depth > 0
            if at in shown_at:
                shows = solid & (mask.cpu().numpy() if mask is not None else True)
                picture = np.full((height, width, 3), 128, np.uint8)
                picture[shows & there] = (225, 225, 225)
                picture[shows & ~there] = (230, 60, 40)  # the splat shows it, the mesh has nothing there
                picture[there & ~shows] = (40, 110, 235)  # the mesh has something the splat does not show
                outlines.paste(Image.fromarray(picture).resize((small, sh), Image.BILINEAR), (shown_at.index(at) * small, row * sh))
            if mask is not None:
                m = mask.cpu().numpy()
                agree.append(float((there & m).sum() / max(1, (there | m).sum())))
                inside_mask.append(float((there & m).sum() / max(1, there.sum())))
                covered.append(float((there & m).sum() / max(1, m.sum())))
            both = there & solid & (m if mask is not None else True)
            agree_splat.append(float(both.sum() / max(1, (there | (solid & (m if mask is not None else True))).sum())))
            inside_splat.append(float(both.sum() / max(1, there.sum())))
            covered_splat.append(float(both.sum() / max(1, (solid & (m if mask is not None else True)).sum())))
            apart.append(float(np.median(np.abs(depth - z)[both])) / size if both.any() else float("nan"))
            off.append(float(np.median((z - depth)[both])) / size if both.any() else float("nan"))
        open_edges = len(mesh.get_non_manifold_edges(allow_boundary_edges=False))
        numbers = dict(name=name, settings=settings, seconds=round(seconds, 1), points=points, **notes, vertices=len(mesh.vertices), triangles=len(mesh.triangles), openEdges=open_edges, roughness=round(host_mesh.roughness(mesh), 2), outline=round(float(np.mean(agree)), 4) if agree else None, fromSplatDepth=round(1000 * float(np.nanmedian(apart)), 2), outsideSplat=round(1000 * float(np.nanmedian(off)), 2), insideMask=round(float(np.mean(inside_mask)), 4) if inside_mask else None, maskCovered=round(float(np.mean(covered)), 4) if covered else None, splatOutline=round(float(np.mean(agree_splat)), 4), insideSplat=round(float(np.mean(inside_splat)), 4), splatCovered=round(float(np.mean(covered_splat)), 4))
        print(json.dumps(numbers), flush=True)
        for column, (w2c, K, label) in enumerate(looks):
            depth, normal = sf.mesh_view(scene, w2c, K, tile, th)
            shade = np.where(depth > 0, 30 + 215 * np.clip((normal * light).sum(-1), 0, 1), 128).astype(np.uint8)
            sheet.paste(Image.fromarray(shade).convert("RGB"), (column * tile, row * th))
            if label:
                draw.text((column * tile + 10, row * th + th - 40), label, fill=(255, 255, 255), font=font)
        draw.text((10, row * th + 8), f"{name}: roughness {numbers['roughness']}°, outline {numbers['splatOutline']} of the splat's, off it by {numbers['outsideSplat']:+.1f}‰, {numbers['triangles']:,} triangles, {numbers['seconds']} s", fill=(255, 255, 255), font=font)
        outline_draw.text((10, row * sh + 8), f"{name}: covers {numbers['splatCovered']} of what the splat shows (red: missed), {numbers['insideSplat']} of it inside (blue: outside)", fill=(255, 255, 255), font=font)
    sheet.save(os.path.join(out, "meshes.jpg"), quality=92)
    outlines.save(os.path.join(out, "outlines.jpg"), quality=92)


if __name__ == "__main__":
    main(sys.argv[1:])
