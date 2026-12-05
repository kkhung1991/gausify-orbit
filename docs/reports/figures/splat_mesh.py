"""A closed polygon mesh of the subject, from a trained splat.

    python splat_mesh.py <training's --out folder> <masks folder> <out folder> --data <dataset>

A simple stand-in on the host for what the app's Export → Mesh does in the
browser (docs/mesh.md): the splat's depth from every training camera,
inside that frame's mask, becomes points with normals; screened Poisson
reconstruction (Open3D) closes them into one watertight surface, the top
of a head that no frame saw included. Written as `mesh.ply` and `mesh.obj`
in the trained splat's frame, with `mesh.jpg`: the mesh from four places
around the orbit, and from 30° higher at each.

`sharp_view.py fuse --mesh` wraps SHARP onto this surface instead of the
splat's own blended depth, and drops Gaussians that lie outside it.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sharp_view as sv


def build(folder, masks, out, data, rasterize=None, device="cuda", stride=4, depth=8, soft=2.0, triangles=200_000):
    import open3d as o3d
    import torch
    from PIL import Image

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "host"))
    import train_gsplat as tg

    if rasterize is None:
        from gsplat.rendering import rasterization as rasterize
    cameras = {os.path.splitext(c["name"])[0]: sv.w2c_of(c["q"], c["t"]) for c in json.load(open(os.path.join(folder, "cameras_refined.json")))["images"]}
    ply = os.path.join(folder, sorted(n for n in os.listdir(folder) if n.startswith("splat_") and n.endswith(".ply"))[-1])
    camera = next(iter(tg.read_cameras(os.path.join(data, "sparse", "0", "cameras.bin")).values()))
    points, normals = [], []
    taps = torch.arange(-int(3 * soft) - 1, int(3 * soft) + 2, device=device, dtype=torch.float32)
    kernel = torch.exp(-(taps**2) / (2 * max(soft, 1e-3) ** 2))
    kernel = kernel / kernel.sum()
    blur = lambda x: torch.nn.functional.conv2d(torch.nn.functional.conv2d(x[None, None], kernel[None, None, None, :], padding=(0, len(taps) // 2)), kernel[None, None, :, None], padding=(len(taps) // 2, 0))[0, 0]
    with torch.no_grad():
        splat = sv.load_splat(ply, device, linear=False)
        for name, w2c in sorted(cameras.items()):
            path = os.path.join(masks, name + ".png")
            if not os.path.exists(path):
                continue
            mask = torch.from_numpy(np.asarray(Image.open(path).convert("L")) > 127).to(device)
            height, width = mask.shape
            f = camera["fx"] * width / camera["width"]
            cx, cy = camera["cx"] * width / camera["width"], camera["cy"] * height / camera["height"]
            K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
            z, alpha = sv.depth_map(splat, w2c, K, width, height, rasterize)
            # A splat's depth is rough from one pixel to the next (it is a
            # blend of Gaussians, some of them needles): a little smoothing
            # where the subject is, or the mesh comes out crumpled.
            if soft > 0:
                shown = (mask & (alpha > 0.5)).float()
                z = torch.where(shown > 0, blur(z * shown) / blur(shown).clamp_min(1e-6), z)
            normal, facing = sv.normals_from_depth(z, f, cx, cy)
            # Not the outline, where the depth is a blend with nothing, nor
            # surfaces seen from the side.
            inner = -torch.nn.functional.max_pool2d(-(mask & (alpha > 0.5)).float()[None, None], 9, stride=1, padding=4)[0, 0] > 0.5
            grid = torch.zeros_like(inner)
            grid[stride // 2 :: stride, stride // 2 :: stride] = True
            take = inner & grid & (facing > 0.3)
            v, u = torch.nonzero(take, as_tuple=True)
            d = z[v, u]
            cam = torch.stack([(u + 0.5 - cx) / f * d, (v + 0.5 - cy) / f * d, d], -1)
            R, t = torch.as_tensor(w2c[:3, :3], dtype=torch.float32, device=device), torch.as_tensor(w2c[:3, 3], dtype=torch.float32, device=device)
            points.append(((cam - t) @ R).cpu().numpy())
            normals.append((normal[v, u] @ R).cpu().numpy())
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.concatenate(points).astype(np.float64))
    cloud.normals = o3d.utility.Vector3dVector(np.concatenate(normals).astype(np.float64))
    extent = float(np.linalg.norm(cloud.get_max_bound() - cloud.get_min_bound()))
    # Many frames see each bit of surface: their average, a voxel at a time.
    cloud = cloud.voxel_down_sample(extent / 300)
    cloud.normalize_normals()
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=depth, scale=1.5, linear_fit=False)
    # The one piece that is the subject, smoothed without shrinking it, and
    # no more triangles than its shape needs.
    piece, sizes, _ = mesh.cluster_connected_triangles()
    mesh.remove_triangles_by_mask(np.asarray(piece) != int(np.argmax(np.asarray(sizes))))
    mesh.remove_unreferenced_vertices()
    mesh = mesh.filter_smooth_taubin(number_of_iterations=10)
    if len(mesh.triangles) > triangles:
        mesh = mesh.simplify_quadric_decimation(triangles)
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    # What the tidying left open is closed again: only a closed mesh has an inside.
    if not mesh.is_edge_manifold(allow_boundary_edges=False):
        mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh).fill_holes(hole_size=extent).to_legacy()
    mesh.compute_vertex_normals()
    os.makedirs(out, exist_ok=True)
    o3d.io.write_triangle_mesh(os.path.join(out, "mesh.ply"), mesh)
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
    print(f"mesh: {len(points)} frames, {len(cloud.points):,} points, {len(mesh.vertices):,} vertices and {len(mesh.triangles):,} triangles, {'closed' if mesh.is_edge_manifold(allow_boundary_edges=False) else f'not closed ({len(mesh.get_non_manifold_edges(allow_boundary_edges=False))} open or shared edges)'}", flush=True)


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--data" in argv and len(argv) == 5:
        data = argv[argv.index("--data") + 1]
        rest = [a for a in argv if a not in ("--data", data)]
        build(rest[0], rest[1], rest[2], data)
    else:
        raise SystemExit(__doc__)
