#!/usr/bin/env python3
"""A polygon mesh of the subject from a trained splat, on this machine's GPU.

    python host/mesh.py <project files> [--splat splat.ply] [--out mesh] [--triangles 200000]

The project's files as the training host keeps them: `sparse/0` (the
cameras), optionally `masks/` (the subject's outline in each frame) and
`cameras_refined.json` (what training with --pose-opt wrote), and the
trained splat in the dataset's frame, as train_gsplat.py and Brush write it.

The splat's depth from every camera, inside that frame's mask, becomes
points with normals and the splat's colour; screened Poisson reconstruction
(Open3D) closes them into one surface, the top of a head that no frame saw
included. It is then smoothed without shrinking and brought down to the
triangle count asked for. Written to `<out>/mesh.ply` (binary: position,
normal and colour per vertex, then triangles) and `<out>/mesh.obj`.

The app's own Export → Mesh (docs/mesh.md) fine-tunes the splat for
geometry first and bakes the photos into a texture, in the browser's
WebGPU; this is the plain version of it for a machine with CUDA: seconds
instead of minutes, colours per vertex, a rougher surface where the splat
is fuzzy.

Prints one JSON object per line: `progress` while it renders, `log`, and a
last `result` with what it made.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_gsplat as tg

C0 = 0.28209479177387814


def read_ply(path):
    """The vertex element's float columns by name; other elements are left
    unread."""
    with open(path, "rb") as f:
        data = f.read()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    names, count, inside = [], 0, False
    for line in data[:end].decode(errors="replace").split("\n"):
        word = line.split()
        if word[:1] == ["element"]:
            inside = word[1] == "vertex"
            count = int(word[2]) if inside else count
        elif word[:1] == ["property"] and inside:
            assert word[1] in ("float", "float32"), line
            names.append(word[2])
    rows = np.frombuffer(data, "<f4", count * len(names), end).reshape(count, len(names))
    return {name: rows[:, i] for i, name in enumerate(names)}


def w2c_of(q, t):
    """World→camera 4×4 from a (w, x, y, z) rotation and a translation."""
    w, x, y, z = np.asarray(q, np.float64) / np.linalg.norm(q)
    m = np.eye(4)
    m[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    m[:3, 3] = t
    return m


def load_splat(path, device):
    """A .ply of Gaussians as gsplat's rasterizer takes them."""
    import torch

    p = read_ply(path)
    column = lambda *names: torch.from_numpy(np.stack([p[n] for n in names], 1).astype(np.float32)).to(device)
    return dict(
        means=column("x", "y", "z"),
        quats=torch.nn.functional.normalize(column("rot_0", "rot_1", "rot_2", "rot_3"), dim=-1),
        scales=torch.exp(column("scale_0", "scale_1", "scale_2")),
        opacities=torch.sigmoid(column("opacity"))[:, 0],
        # The colour seen from straight on: the constant term is enough for a mesh.
        rgb=(column("f_dc_0", "f_dc_1", "f_dc_2") * C0 + 0.5).clamp(0, 1),
    )


def depth_map(splat, w2c, K, width, height, rasterize, extra=None):
    """(depth, opacity), [H, W] each: every pixel's blended distance along
    the camera's axis, the Gaussians' own depths splatted as a colour. With
    `extra` ([N, D] more to splat the same way), also its [H, W, D]."""
    import torch

    device = splat["means"].device
    w2c = torch.as_tensor(w2c, dtype=torch.float32, device=device)
    z = splat["means"] @ w2c[2, :3] + w2c[2, 3]
    image, alpha, _ = rasterize(
        means=splat["means"], quats=splat["quats"], scales=splat["scales"], opacities=splat["opacities"], colors=z[:, None] if extra is None else torch.cat([z[:, None], extra], 1),
        viewmats=w2c[None], Ks=torch.as_tensor(K, dtype=torch.float32, device=device)[None], width=width, height=height, sh_degree=None, packed=False,
    )
    shown = alpha[0, ..., 0].clamp_min(1e-6)
    if extra is None:
        return image[0, ..., 0] / shown, alpha[0, ..., 0]
    return image[0, ..., 0] / shown, alpha[0, ..., 0], image[0, ..., 1:] / shown[..., None]


def normals_from_depth(depth, f, cx, cy):
    """[H, W, 3] unit normals of the surface a depth map shows, in the
    camera's frame and turned towards the camera, and [H, W] the cosine of
    the angle each is seen at (1 face-on, 0 side-on)."""
    import torch

    h, w = depth.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=depth.device, dtype=torch.float32), torch.arange(w, device=depth.device, dtype=torch.float32), indexing="ij")
    points = torch.stack([(xs + 0.5 - cx) / f * depth, (ys + 0.5 - cy) / f * depth, depth], -1)
    du, dv = torch.zeros_like(points), torch.zeros_like(points)
    du[:, 1:-1] = points[:, 2:] - points[:, :-2]
    dv[1:-1] = points[2:] - points[:-2]
    normal = torch.nn.functional.normalize(torch.linalg.cross(du, dv), dim=-1)
    ray = torch.nn.functional.normalize(points, dim=-1)
    facing = -(normal * ray).sum(-1)
    normal = torch.where(facing[..., None] < 0, -normal, normal)
    return normal, facing.abs()


def surface(splat, views, rasterize, stride=4, depth=8, soft=2.0, triangles=200_000, progress=None):
    """An Open3D mesh of what a splat shows.

    `views`: an iterable of (world→camera 4×4, K 3×3, width, height, mask)
    with the mask a [H, W] bool tensor or None; `progress(i, n)` is called
    as they are rendered. Returns (mesh, points used, views used).
    """
    import open3d as o3d
    import torch

    device = splat["means"].device
    views = list(views)
    taps = torch.arange(-int(3 * soft) - 1, int(3 * soft) + 2, device=device, dtype=torch.float32)
    kernel = torch.exp(-(taps**2) / (2 * max(soft, 1e-3) ** 2))
    kernel = kernel / kernel.sum()
    blur = lambda x: torch.nn.functional.conv2d(torch.nn.functional.conv2d(x[None, None], kernel[None, None, None, :], padding=(0, len(taps) // 2)), kernel[None, None, :, None], padding=(len(taps) // 2, 0))[0, 0]
    points, normals, colours = [], [], []
    with torch.no_grad():
        for i, (w2c, K, width, height, mask) in enumerate(views):
            f, cx, cy = float(K[0][0]), float(K[0][2]), float(K[1][2])
            z, alpha, rgb = depth_map(splat, w2c, K, width, height, rasterize, extra=splat["rgb"])
            solid = alpha > 0.5 if mask is None else mask & (alpha > 0.5)
            # A splat's depth is rough from one pixel to the next (it is a
            # blend of Gaussians, some of them needles): a little smoothing
            # where the subject is, or the mesh comes out crumpled.
            if soft > 0:
                shown = solid.float()
                z = torch.where(shown > 0, blur(z * shown) / blur(shown).clamp_min(1e-6), z)
            normal, facing = normals_from_depth(z, f, cx, cy)
            # Not the outline, where the depth is a blend with nothing, nor
            # surfaces seen from the side.
            inner = -torch.nn.functional.max_pool2d(-solid.float()[None, None], 9, stride=1, padding=4)[0, 0] > 0.5
            grid = torch.zeros_like(inner)
            grid[stride // 2 :: stride, stride // 2 :: stride] = True
            v, u = torch.nonzero(inner & grid & (facing > 0.3), as_tuple=True)
            d = z[v, u]
            cam = torch.stack([(u + 0.5 - cx) / f * d, (v + 0.5 - cy) / f * d, d], -1)
            R, t = torch.as_tensor(w2c[:3, :3], dtype=torch.float32, device=device), torch.as_tensor(w2c[:3, 3], dtype=torch.float32, device=device)
            points.append(((cam - t) @ R).cpu().numpy())
            normals.append((normal[v, u] @ R).cpu().numpy())
            colours.append(rgb[v, u].clamp(0, 1).cpu().numpy())
            if progress:
                progress(i + 1, len(views))
    if sum(len(p) for p in points) < 1000:
        raise ValueError("the splat shows too little of a surface to mesh")
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.concatenate(points).astype(np.float64))
    cloud.normals = o3d.utility.Vector3dVector(np.concatenate(normals).astype(np.float64))
    cloud.colors = o3d.utility.Vector3dVector(np.concatenate(colours).astype(np.float64))
    extent = float(np.linalg.norm(cloud.get_max_bound() - cloud.get_min_bound()))
    # Many frames see each bit of surface: their average, a voxel at a time.
    cloud = cloud.voxel_down_sample(extent / 300)
    cloud.normalize_normals()
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=depth, scale=1.5, linear_fit=False)
    # The one piece that is the subject, smoothed without shrinking it, and
    # no more triangles than asked for.
    piece, sizes, _ = mesh.cluster_connected_triangles()
    mesh.remove_triangles_by_mask(np.asarray(piece) != int(np.argmax(np.asarray(sizes))))
    mesh.remove_unreferenced_vertices()
    mesh = mesh.filter_smooth_taubin(number_of_iterations=10)
    if len(mesh.triangles) > triangles:
        mesh = mesh.simplify_quadric_decimation(int(triangles))
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh, len(cloud.points), len(views)


def write_mesh_ply(path, mesh):
    """Binary .ply with a fixed layout, for the app to read: per vertex
    float x y z nx ny nz and uchar red green blue; per triangle a uchar 3
    and three int32."""
    xyz, nrm = np.asarray(mesh.vertices, np.float32), np.asarray(mesh.vertex_normals, np.float32)
    rgb = np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else np.full((len(xyz), 3), 0.7)
    tri = np.asarray(mesh.triangles, np.int32)
    vertex = np.zeros(len(xyz), dtype=[("p", "<f4", 3), ("n", "<f4", 3), ("c", "u1", 3)])
    vertex["p"], vertex["n"], vertex["c"] = xyz, nrm, np.clip(np.round(rgb * 255), 0, 255)
    face = np.zeros(len(tri), dtype=[("k", "u1"), ("i", "<i4", 3)])
    face["k"], face["i"] = 3, tri
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        f"element face {len(tri)}\nproperty list uchar int vertex_indices\nend_header\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(vertex.tobytes())
        f.write(face.tobytes())


def project_views(data, device, max_side=1600):
    """The project's cameras as `surface` takes them: refined ones when
    training wrote them, each with its mask when the project has masks."""
    import torch
    from PIL import Image

    cameras = tg.read_cameras(os.path.join(data, "sparse", "0", "cameras.bin"))
    images = tg.read_images(os.path.join(data, "sparse", "0", "images.bin"))
    refined = os.path.join(data, "cameras_refined.json")
    moved = {}
    if os.path.exists(refined):
        moved = {os.path.splitext(c["name"])[0]: w2c_of(c["q"], c["t"]) for c in json.load(open(refined))["images"]}
    for name, cam_id, w2c in images:
        stem = os.path.splitext(name)[0]
        camera = cameras[cam_id]
        mask = None
        path = os.path.join(data, "masks", stem + ".png")
        if os.path.exists(path):
            picture = Image.open(path).convert("L")
            shrink = min(1.0, max_side / max(picture.size))
            if shrink < 1:
                picture = picture.resize((round(picture.width * shrink), round(picture.height * shrink)), Image.BILINEAR)
            mask = torch.from_numpy(np.asarray(picture) > 127).to(device)
            height, width = mask.shape
        else:
            shrink = min(1.0, max_side / max(camera["width"], camera["height"]))
            width, height = round(camera["width"] * shrink), round(camera["height"] * shrink)
        sx, sy = width / camera["width"], height / camera["height"]
        K = np.array([[camera["fx"] * sx, 0, camera["cx"] * sx], [0, camera["fy"] * sy, camera["cy"] * sy], [0, 0, 1]])
        yield moved.get(stem, w2c), K, width, height, mask


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="A polygon mesh of the subject from a trained splat.")
    parser.add_argument("data", help="the project's files: sparse/0, optionally masks/ and cameras_refined.json")
    parser.add_argument("--splat", default=None, help="the trained splat (default: <data>/splat.ply)")
    parser.add_argument("--out", default=None, help="where mesh.ply and mesh.obj go (default: <data>/mesh)")
    parser.add_argument("--triangles", type=int, default=200_000)
    args = parser.parse_args(argv)
    import open3d as o3d
    import torch
    from gsplat.rendering import rasterization

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = args.out or os.path.join(args.data, "mesh")
    splat = load_splat(args.splat or os.path.join(args.data, "splat.ply"), device)
    tg.say(t="log", line=f"mesh: {len(splat['means']):,} Gaussians on {device}")
    step = [0]

    def progress(i, n):
        if i == n or i - step[0] >= max(1, n // 50):
            step[0] = i
            tg.say(t="progress", phase="depth", i=i, n=n)

    mesh, points, frames = surface(splat, project_views(args.data, device), rasterization, triangles=max(1000, args.triangles), progress=progress)
    tg.say(t="progress", phase="writing", i=1, n=1)
    os.makedirs(out, exist_ok=True)
    write_mesh_ply(os.path.join(out, "mesh.ply"), mesh)
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    o3d.io.write_triangle_mesh(os.path.join(out, "mesh.obj"), mesh)
    tg.say(t="result", vertices=len(mesh.vertices), triangles=len(mesh.triangles), frames=frames, points=points, openEdges=len(mesh.get_non_manifold_edges(allow_boundary_edges=False)), backend=f"Open3D {o3d.__version__} · {device} · host")


if __name__ == "__main__":
    main()
