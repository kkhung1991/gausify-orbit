"""A closed polygon mesh of the subject, from a training's folder.

    python splat_mesh.py <training's --out folder> <masks folder> <out folder> --data <dataset>

The host's mesh stage (host/mesh.py: the splat's depth from every training
camera inside that frame's mask, closed into one surface by Poisson
reconstruction) on what a training left behind: its last `splat_*.ply` and
`cameras_refined.json`. Written as `mesh.ply` and `mesh.obj` in the trained
splat's frame, with `mesh.jpg`: the mesh from four places around the orbit,
and from 30° higher at each.

`sharp_view.py fuse --mesh` wraps SHARP onto this surface instead of the
splat's own blended depth, and drops Gaussians that lie outside it.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "host"))
import mesh as host_mesh
import sharp_view as sv
import train_gsplat as tg


def build(folder, masks, out, data, rasterize=None, device="cuda", stride=4, depth=8, soft=2.0, triangles=200_000):
    import open3d as o3d
    import torch
    from PIL import Image

    if rasterize is None:
        from gsplat.rendering import rasterization as rasterize
    cameras = {os.path.splitext(c["name"])[0]: sv.w2c_of(c["q"], c["t"]) for c in json.load(open(os.path.join(folder, "cameras_refined.json")))["images"]}
    ply = os.path.join(folder, sorted(n for n in os.listdir(folder) if n.startswith("splat_") and n.endswith(".ply"))[-1])
    camera = next(iter(tg.read_cameras(os.path.join(data, "sparse", "0", "cameras.bin")).values()))

    def views():
        for name, w2c in sorted(cameras.items()):
            path = os.path.join(masks, name + ".png")
            if os.path.exists(path):
                mask = torch.from_numpy(np.asarray(Image.open(path).convert("L")) > 127).to(device)
                height, width = mask.shape
                sx, sy = width / camera["width"], height / camera["height"]
                yield w2c, np.array([[camera["fx"] * sx, 0, camera["cx"] * sx], [0, camera["fy"] * sy, camera["cy"] * sy], [0, 0, 1]]), width, height, mask

    mesh, points, frames = host_mesh.surface(host_mesh.load_splat(ply, device), views(), rasterize, stride=stride, depth=depth, soft=soft, triangles=triangles)
    os.makedirs(out, exist_ok=True)
    host_mesh.write_mesh_ply(os.path.join(out, "mesh.ply"), mesh)
    o3d.io.write_triangle_mesh(os.path.join(out, "mesh.obj"), mesh)
    # A look at it: lit from the camera, four places around the orbit.
    scene, _, _ = sv.mesh_scene(os.path.join(out, "mesh.ply"))
    world = [cameras[n] for n in sorted(cameras)]
    pivot = sv.looked_at(world)
    tile = 480
    th = round(tile * camera["height"] / camera["width"])
    f = camera["fx"] * tile / camera["width"]
    K = np.array([[f, 0, camera["cx"] * tile / camera["width"]], [0, f, camera["cy"] * th / camera["height"]], [0, 0, 1]])
    picture = Image.new("RGB", (4 * tile, 2 * th), (128, 128, 128))
    for column, w2c in enumerate(world[:: max(1, len(world) // 4)][:4]):
        for row, degrees in enumerate((0, 30)):
            view = sv.swung(w2c, pivot, degrees) if degrees else w2c
            z, normal = sv.mesh_view(scene, view, K, tile, th)
            ys, xs = np.mgrid[0:th, 0:tile]
            ray = np.stack([(xs + 0.5 - K[0, 2]) / f, (ys + 0.5 - K[1, 2]) / f, np.ones((th, tile))], -1)
            lit = -(normal * ray).sum(-1) / np.linalg.norm(ray, axis=-1)
            shade = np.where(z > 0, 40 + 200 * np.clip(lit, 0, 1), 128).astype(np.uint8)
            picture.paste(Image.fromarray(shade).convert("RGB"), (column * tile, row * th))
    picture.save(os.path.join(out, "mesh.jpg"), quality=90)
    print(f"mesh: {frames} frames, {points:,} points, {len(mesh.vertices):,} vertices and {len(mesh.triangles):,} triangles, {len(mesh.get_non_manifold_edges(allow_boundary_edges=False))} edges not between two triangles", flush=True)


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--data" in argv and len(argv) == 5:
        data = argv[argv.index("--data") + 1]
        rest = [a for a in argv if a not in ("--data", data)]
        build(rest[0], rest[1], rest[2], data)
    else:
        raise SystemExit(__doc__)
