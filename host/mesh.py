#!/usr/bin/env python3
"""A polygon mesh of the subject from a trained splat, on this machine's GPU.

    python host/mesh.py <project files> [--splat splat.ply] [--out mesh] [--triangles 200000] [--calm 1] [--flatten 3000]

The project's files as the training host keeps them: `sparse/0` (the
cameras), optionally `masks/` (the subject's outline in each frame) and
`cameras_refined.json` (what training with --pose-opt wrote), and the
trained splat in the dataset's frame, as train_gsplat.py and Brush write it.

With the project's frames there too (`images/`), the splat is first
fine-tuned for the mesh, for `--flatten` steps: its Gaussians pressed into
discs that lie along the surface (flattened; `--flatten 0` skips it). The
trained splat itself is not touched.

The depth of what the splat shows from every camera, inside that frame's
mask, goes into a grid of cells round the subject, where the cameras'
readings of one bit of surface average out and the outlines carve away
what lies outside them (fused_points). The grid is calmed (`--calm`, in
cells: 0 keeps every bump of the splat's blobs, 2 is the default, 3 is
smoother and loses the thinnest parts), the surface read off it as points
with normals and the splat's colour, and screened Poisson reconstruction
(Open3D) closes them into one solid, the top of a head that no frame saw
included. It is then smoothed without shrinking and brought down to the
triangle count asked for. `--method points` is the first version: every
camera's points as they are, quicker and much rougher. Written to `<out>/mesh.ply` (binary: position,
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


def shown_depth(splat, w2c, K, width, height, rasterize, near, far, slices=128, extra=None):
    """(depth, opacity[, extra]) as depth_map, the depth being that of what
    the pixel shows: where half of what it shows lies in front (the median
    of the blend), not the blend's mean. The mean is drawn back by whatever
    is seen through the surface (the far side, Gaussians inside, the faked
    depth of a reflection) and differs from one view to the next; the
    median stays on the surface that is seen.

    Read off `slices` planes between `near` and `far` (distances along the
    camera's axis): each Gaussian is splatted with, for every plane, how
    much of it lies in front of that plane, so a pixel gets how much of its
    blend lies in front of each plane, and the depth is where that passes
    half of the pixel's opacity."""
    import torch

    device = splat["means"].device
    w2c = torch.as_tensor(w2c, dtype=torch.float32, device=device)
    z = splat["means"] @ w2c[2, :3] + w2c[2, 3]
    gap = (far - near) / (slices - 1)
    planes = near + gap * torch.arange(slices, device=device, dtype=torch.float32)
    in_front = ((planes[None, :] - z[:, None]) / gap + 0.5).clamp(0, 1)
    colours = in_front if extra is None else torch.cat([in_front, extra], 1)
    image, alpha, _ = rasterize(
        means=splat["means"], quats=splat["quats"], scales=splat["scales"], opacities=splat["opacities"], colors=colours,
        viewmats=w2c[None], Ks=torch.as_tensor(K, dtype=torch.float32, device=device)[None], width=width, height=height, sh_degree=None, packed=False,
    )
    alpha = alpha[0, ..., 0]
    front = image[0, ..., :slices]
    half = 0.5 * alpha[..., None]
    k = (front < half).sum(-1).clamp(1, slices - 1)  # the first plane with half in front of it
    before, after = torch.gather(front, -1, (k - 1)[..., None])[..., 0], torch.gather(front, -1, k[..., None])[..., 0]
    along = ((half[..., 0] - before) / (after - before).clamp_min(1e-8)).clamp(0, 1)
    # A plane has half of a thin surface in front of it when it lies on it.
    depth = near + gap * (k - 1 + along)
    if extra is None:
        return depth, alpha
    return depth, alpha, image[0, ..., slices:] / alpha.clamp_min(1e-6)[..., None]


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


def smoothed_depth(z, solid, blur, soft):
    """A splat's depth is rough from one pixel to the next (it is a blend of
    Gaussians, some of them needles): a little smoothing where the subject
    is, or the mesh comes out crumpled."""
    import torch

    if soft <= 0:
        return z
    shown = solid.float()
    return torch.where(shown > 0, blur(z * shown) / blur(shown).clamp_min(1e-6), z)


def gaussian_blur(soft, device):
    import torch

    taps = torch.arange(-int(3 * soft) - 1, int(3 * soft) + 2, device=device, dtype=torch.float32)
    kernel = torch.exp(-(taps**2) / (2 * max(soft, 1e-3) ** 2))
    kernel = kernel / kernel.sum()
    return lambda x: torch.nn.functional.conv2d(torch.nn.functional.conv2d(x[None, None], kernel[None, None, None, :], padding=(0, len(taps) // 2)), kernel[None, None, :, None], padding=(len(taps) // 2, 0))[0, 0]


def view_points(splat, views, rasterize, stride=4, soft=2.0, progress=None):
    """Every view's depth as points of its own, with normals and colours
    (numpy [N, 3] each): what each camera saw, not yet reconciled."""
    import torch

    device = splat["means"].device
    blur = gaussian_blur(soft, device)
    points, normals, colours = [], [], []
    with torch.no_grad():
        for i, (w2c, K, width, height, mask) in enumerate(views):
            f, cx, cy = float(K[0][0]), float(K[0][2]), float(K[1][2])
            z, alpha, rgb = depth_map(splat, w2c, K, width, height, rasterize, extra=splat["rgb"])
            solid = alpha > 0.5 if mask is None else mask & (alpha > 0.5)
            z = smoothed_depth(z, solid, blur, soft)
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
    return np.concatenate(points), np.concatenate(normals), np.concatenate(colours)


def fused_points(splat, views, rasterize, cells=320, soft=1.0, band=4.0, progress=None, shown=True, slices=128, calm=2.0, rim=None, carve=0.15):
    """Points on the one surface all the views agree on, with normals and
    colours (numpy [N, 3] each).

    Each view's depth is rough, and no two views put a bit of surface in
    quite the same place: as points of their own they make a thick, noisy
    shell. Here every view's depth goes into a grid of cells around the
    subject first (a truncated signed distance, as in KinectFusion): a cell
    keeps the average, over all the cameras that see it, of how far in front
    of or behind their surface it lies, each camera counting for more the
    straighter it looks at that surface. The noise of single views averages
    out and the surface is where that average passes zero. With masks, a
    cell that several cameras see against the backdrop is outside whatever
    the depths say (the subject's outline carves it away), which takes off
    floaters and fattened edges.

    `cells`: the grid's cells along the subject's longest side. `band`: how
    far from a view's surface, in cells, its depth still counts. `shown`:
    each view's depth is that of what it shows (shown_depth, on `slices`
    planes) and not the blend's mean (depth_map). `calm`: the grid's
    distances are blurred by this many 320ths of the subject's longest side
    (cells, with the usual 320) before the surface is read off them. What a splat shows is a surface of blobs, cobbled at the blobs'
    size from every view alike, which no averaging over views takes out;
    this does, with anything else that small. Only the cells within the
    band of the surface are blurred, among themselves: the band is as deep
    inside as outside, where the free space that goes on outside it, with
    nothing known to match it inside, would pull the surface in by a cell
    or two. `rim`: how many pixels in
    from a view's outline its depth starts to count (default: a 400th of
    the picture's longer side, 2 at least). `carve`: the share of the
    cameras that must see a cell against the backdrop to carve it away
    (1: none is). Free space is seen so by most cameras; a cell of the
    subject by the few whose outline is off, and the frames of a generated
    video do not agree to the pixel: with three cameras of 220 enough, a
    band went from one side of every view and the masks' edges were etched
    into the surface as ripples (test 38).
    """
    import torch

    device = splat["means"].device
    n = len(views)
    blur = gaussian_blur(soft, device)
    with torch.no_grad():
        # What the cells are laid around: where a few of the views put the subject.
        seen = []
        for w2c, K, width, height, mask in views[:: max(1, n // 24)]:
            z, alpha = depth_map(splat, w2c, K, width, height, rasterize)
            solid = alpha > 0.5 if mask is None else mask & (alpha > 0.5)
            v, u = torch.nonzero(solid, as_tuple=True)
            pick = torch.randperm(len(v), device=device)[:20000]
            v, u = v[pick], u[pick]
            d = z[v, u]
            cam = torch.stack([(u + 0.5 - float(K[0][2])) / float(K[0][0]) * d, (v + 0.5 - float(K[1][2])) / float(K[1][1]) * d, d], -1)
            R, t = torch.as_tensor(w2c[:3, :3], dtype=torch.float32, device=device), torch.as_tensor(w2c[:3, 3], dtype=torch.float32, device=device)
            seen.append((cam - t) @ R)
        seen = torch.cat(seen)
        if len(seen) < 1000:
            raise ValueError("the splat shows too little of a surface to mesh")
        pick = seen[torch.randperm(len(seen), device=device)[:1_000_000]]
        low, high = torch.quantile(pick, 0.002, dim=0), torch.quantile(pick, 0.998, dim=0)
        size = float((high - low).max())
        cell = size / cells
        low, high = low - 0.06 * size - band * cell, high + 0.06 * size + band * cell
        dims = [int(x) for x in torch.ceil((high - low) / cell).long() + 1]
        total = dims[0] * dims[1] * dims[2]
        reach = band * cell
        distance = torch.zeros(total, device=device)  # the weighted sum of signed distances, in bands
        weight = torch.zeros(total, device=device)
        colour = torch.zeros(total, 3, device=device)
        colour_weight = torch.zeros(total, device=device)
        backdrop = torch.zeros(total, dtype=torch.int16, device=device)  # the cameras that see the cell against the backdrop
        slab = max(1, 3_000_000 // (dims[1] * dims[2]))
        ys, zs = torch.meshgrid(torch.arange(dims[1], device=device, dtype=torch.float32), torch.arange(dims[2], device=device, dtype=torch.float32), indexing="ij")
        corners = torch.stack([torch.stack([(low, high)[i][0], (low, high)[j][1], (low, high)[k][2]]) for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        for i, (w2c, K, width, height, mask) in enumerate(views):
            fx, fy, cx, cy = float(K[0][0]), float(K[1][1]), float(K[0][2]), float(K[1][2])
            R, t = torch.as_tensor(w2c[:3, :3], dtype=torch.float32, device=device), torch.as_tensor(w2c[:3, 3], dtype=torch.float32, device=device)
            if shown:
                reach_of_box = corners @ R[2] + t[2]
                z, alpha, rgb = shown_depth(splat, w2c, K, width, height, rasterize, float(reach_of_box.min().clamp_min(1e-3)), float(reach_of_box.max()), slices, extra=splat["rgb"])
            else:
                z, alpha, rgb = depth_map(splat, w2c, K, width, height, rasterize, extra=splat["rgb"])
            solid = alpha > 0.5 if mask is None else mask & (alpha > 0.5)
            z = smoothed_depth(z, solid, blur, soft)
            _, facing = normals_from_depth(z, fx, cx, cy)
            # Depth counts away from the outline, where it is a blend with
            # nothing; the backdrop counts a little way off the subject, so
            # that a mask a pixel too tight carves nothing.
            edge = int(rim) if rim is not None else max(2, round(max(width, height) / 400))
            inner = -torch.nn.functional.max_pool2d(-solid.float()[None, None], 2 * edge + 1, stride=1, padding=edge)[0, 0] > 0.5
            off = torch.nn.functional.max_pool2d(solid.float()[None, None], 2 * edge + 1, stride=1, padding=edge)[0, 0] < 0.5
            counts = torch.where(inner & (facing > 0.3), facing, torch.zeros_like(facing))
            for x0 in range(0, dims[0], slab):
                x1 = min(dims[0], x0 + slab)
                xs = torch.arange(x0, x1, device=device, dtype=torch.float32)
                world = torch.stack([xs[:, None, None].expand(-1, dims[1], dims[2]), ys[None].expand(x1 - x0, -1, -1), zs[None].expand(x1 - x0, -1, -1)], -1).reshape(-1, 3) * cell + low
                cam = world @ R.T + t
                depth = cam[:, 2]
                u = torch.floor(cam[:, 0] / depth.clamp_min(1e-6) * fx + cx).long()
                v = torch.floor(cam[:, 1] / depth.clamp_min(1e-6) * fy + cy).long()
                inside = (depth > 1e-6) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
                at = (v.clamp(0, height - 1) * width + u.clamp(0, width - 1))
                span = slice(x0 * dims[1] * dims[2], x1 * dims[1] * dims[2])
                backdrop[span] += (inside & off.reshape(-1)[at]).to(torch.int16)
                signed = z.reshape(-1)[at] - depth  # in front of the surface: positive
                w = torch.where(inside & (signed > -reach), counts.reshape(-1)[at], torch.zeros_like(depth))
                distance[span] += w * (signed / reach).clamp(-1, 1)
                weight[span] += w
                near = w * (signed.abs() < reach)
                colour[span] += near[:, None] * rgb.reshape(-1, 3)[at]
                colour_weight[span] += near
            if progress:
                progress(i + 1, n)
        # A cell is known when more than one camera's worth of straight looks
        # went into it: one camera's slanted look is not a surface.
        known = weight >= max(1.0, 0.01 * n)
        field = torch.where(known, distance / weight.clamp_min(1e-6), torch.zeros_like(distance))
        if any(mask is not None for *_, mask in views):
            carved = backdrop >= max(2, round(carve * n))
            field = torch.where(carved, torch.ones_like(field), field)
            known = known | carved
        field, known = field.reshape(dims), known.reshape(dims)
        calm = calm * cells / 320
        if calm >= 0.25:
            # Over the cells in the band only: what no camera saw says
            # nothing, and the free space beyond the band has no match inside.
            near = known & (field < 0.999)
            taps = torch.arange(-int(3 * calm) - 1, int(3 * calm) + 2, device=device, dtype=torch.float32)
            kernel = torch.exp(-(taps**2) / (2 * calm**2))
            kernel = kernel / kernel.sum()

            def blurred(volume):
                volume = volume[None, None]
                for axis in range(3):
                    shape = [1, 1, 1, 1, 1]
                    shape[2 + axis] = len(taps)
                    padding = [0, 0, 0]
                    padding[axis] = len(taps) // 2
                    volume = torch.nn.functional.conv3d(volume, kernel.reshape(shape), padding=padding)
                return volume[0, 0]

            share = blurred(near.float())
            field = torch.where(near, blurred(field * near) / share.clamp_min(1e-6), field)
            del share, near
        colour = (colour / colour_weight.clamp_min(1e-6)[:, None]).reshape(*dims, 3)
        coloured = (colour_weight > 0).reshape(dims)
        # The slope of the field, from the cells that are known: it points
        # out of the surface.
        slope = torch.zeros(*dims, 3, device=device)
        for axis in range(3):
            step = torch.diff(field, dim=axis)
            both = (known.narrow(axis, 0, dims[axis] - 1) & known.narrow(axis, 1, dims[axis] - 1)).float()
            total_step, count = torch.zeros(dims, device=device), torch.zeros(dims, device=device)
            total_step.narrow(axis, 0, dims[axis] - 1).add_(step * both)
            count.narrow(axis, 0, dims[axis] - 1).add_(both)
            total_step.narrow(axis, 1, dims[axis] - 1).add_(step * both)
            count.narrow(axis, 1, dims[axis] - 1).add_(both)
            slope[..., axis] = total_step / count.clamp_min(1)
        # The surface: between two known neighbours of opposite sign.
        points, normals, colours = [], [], []
        for axis in range(3):
            a, b = field.narrow(axis, 0, dims[axis] - 1), field.narrow(axis, 1, dims[axis] - 1)
            cross = known.narrow(axis, 0, dims[axis] - 1) & known.narrow(axis, 1, dims[axis] - 1) & ((a > 0) != (b > 0))
            index = torch.nonzero(cross)
            if not len(index):
                continue
            a, b = a[cross], b[cross]
            along = (a / (a - b)).clamp(0, 1)
            place = index.float()
            place[:, axis] += along
            other = index.clone()
            other[:, axis] += 1
            here, there = tuple(index.T), tuple(other.T)
            normal = torch.nn.functional.normalize(slope[here] * (1 - along[:, None]) + slope[there] * along[:, None], dim=-1)
            mix = torch.where(coloured[there], along, torch.zeros_like(along))
            mix = torch.where(coloured[here], mix, torch.ones_like(along))
            good = (normal.norm(dim=-1) > 0.5) & (coloured[here] | coloured[there])
            points.append((place[good] * cell + low).cpu().numpy())
            normals.append(normal[good].cpu().numpy())
            colours.append((colour[here] * (1 - mix[:, None]) + colour[there] * mix[:, None])[good].clamp(0, 1).cpu().numpy())
    if sum(len(p) for p in points) < 1000:
        raise ValueError("the splat shows too little of a surface to mesh")
    return np.concatenate(points), np.concatenate(normals), np.concatenate(colours)


def surface(splat, views, rasterize, stride=4, depth=None, soft=None, triangles=200_000, progress=None, method="fused", cells=320, smooth=10, shown=True, notes=None, **fusing):
    """An Open3D mesh of what a splat shows.

    `views`: an iterable of (world→camera 4×4, K 3×3, width, height, mask)
    with the mask a [H, W] bool tensor or None; `progress(i, n)` is called
    as they are rendered. `method`: "fused" reconciles the views in a grid
    of `cells` before the surface is closed (fused_points); "points" is the
    first version, every view's points as they are (view_points), which
    host/sharp_fuse.py's presets were tuned on. `smooth`: rounds of
    smoothing that does not shrink. `shown` (fused only): the depth of what
    each view shows, not the mean of its blend; `fusing`: more of
    fused_points' settings (calm, rim, carve, band). `notes`: a dict that
    gets `pieces`, how many separate pieces the closed surface came in, and
    `dropped`, the share of its triangles in the ones not kept. Returns
    (mesh, points used, views used).
    """
    import open3d as o3d

    views = list(views)
    if method == "fused":
        # No finer than the pictures: cells much smaller than a pixel of
        # the depth have nothing of their own in them.
        cells = max(32, min(int(cells), max(max(width, height) for _, _, width, height, _ in views) // 2))
        points, normals, colours = fused_points(splat, views, rasterize, cells=cells, soft=1.0 if soft is None else soft, progress=progress, shown=bool(shown), **fusing)
        depth = depth or (9 if cells >= 256 else 8 if cells >= 128 else 6)
    else:
        points, normals, colours = view_points(splat, views, rasterize, stride=stride, soft=2.0 if soft is None else soft, progress=progress)
        depth = depth or 8
    if len(points) < 1000:
        raise ValueError("the splat shows too little of a surface to mesh")
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    cloud.normals = o3d.utility.Vector3dVector(normals.astype(np.float64))
    cloud.colors = o3d.utility.Vector3dVector(colours.astype(np.float64))
    if method != "fused":
        extent = float(np.linalg.norm(cloud.get_max_bound() - cloud.get_min_bound()))
        # Many frames see each bit of surface: their average, a voxel at a time.
        cloud = cloud.voxel_down_sample(extent / 300)
    cloud.normalize_normals()
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=depth, scale=1.5, linear_fit=False)
    # The one piece that is the subject, smoothed without shrinking it, and
    # no more triangles than asked for.
    piece, sizes, _ = mesh.cluster_connected_triangles()
    if notes is not None:
        notes.update(pieces=len(sizes), dropped=round(1 - float(np.max(sizes)) / max(1, int(np.sum(sizes))), 4))
    mesh.remove_triangles_by_mask(np.asarray(piece) != int(np.argmax(np.asarray(sizes))))
    mesh.remove_unreferenced_vertices()
    if smooth > 0:
        mesh = mesh.filter_smooth_taubin(number_of_iterations=int(smooth))
    if len(mesh.triangles) > triangles:
        mesh = mesh.simplify_quadric_decimation(int(triangles))
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh, len(cloud.points), len(views)


def roughness(mesh):
    """How uneven a mesh is: the mean angle, in degrees, between the normals
    of triangles that share an edge (0 for a plane)."""
    tri = np.asarray(mesh.triangles)
    xyz = np.asarray(mesh.vertices)
    normal = np.cross(xyz[tri[:, 1]] - xyz[tri[:, 0]], xyz[tri[:, 2]] - xyz[tri[:, 0]])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-20)
    edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    owner = np.tile(np.arange(len(tri)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, owner = edges[order], owner[order]
    pair = (edges[1:] == edges[:-1]).all(1)
    cos = (normal[owner[:-1][pair]] * normal[owner[1:][pair]]).sum(1).clip(-1, 1)
    return float(np.degrees(np.arccos(cos)).mean()) if len(cos) else 0.0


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


def flattened(data, splat_path, steps, work, weight=100.0, normals=0.05):
    """The trained splat fine-tuned for a mesh, as a file; None, with a log
    line saying why, when it cannot be made.

    A trained splat is made to look right, not to lie on the surface: big
    round Gaussians sit with their centres under it, and the depth it shows
    is cobbled at their size, which is what the mesh's lumps are. A short
    training on from it (train_gsplat.py --start: no Gaussians added, taken
    or moved far) with `--flatten` presses every Gaussian into a disc and
    `--normal-weight` turns the discs to lie along the surface that their
    own depth shows. The pictures it draws stay within what two trainings
    differ by; the mesh of it is smoother and as tight (test 38). Needs the
    project's frames (`images/`, cut out by `masks/` when there are masks),
    which a mesh of the splat as it is does not."""
    import shutil
    import subprocess

    here = os.path.dirname(os.path.abspath(__file__))
    images = os.path.join(data, "images")
    if not (os.path.isdir(images) and len(os.listdir(images)) >= 3):
        tg.say(t="log", line="mesh: the project's frames are not on the host, so the splat is meshed as it is (a rougher surface)")
        return None
    shutil.rmtree(work, ignore_errors=True)
    dataset = data
    masks = os.path.join(data, "masks")
    masked = os.path.isdir(masks) and len(os.listdir(masks)) > 0
    if masked:
        dataset = os.path.join(work, "alpha")
        made = subprocess.run([sys.executable, "-u", os.path.join(here, "cutout.py"), "--alpha", images, masks, os.path.join(dataset, "images"), "--rename", os.path.join(data, "sparse", "0"), os.path.join(dataset, "sparse", "0")], capture_output=True, text=True)
        if made.returncode != 0:
            said = (made.stderr or made.stdout).strip().splitlines()
            tg.say(t="log", line=f"mesh: the frames could not be cut out ({said[-1][:200] if said else 'no message'}), so the splat is meshed as it is")
            return None
    names, _ = tg.read_splat(splat_path)
    degree = max(0, round((len([n for n in names if n.startswith("f_rest_")]) // 3 + 1) ** 0.5) - 1)
    out = os.path.join(work, "tune")
    command = [sys.executable, "-u", os.path.join(here, "train_gsplat.py"), "--data", dataset, "--out", out, "--start", splat_path, "--steps", str(steps), "--export-every", str(steps), "--eval-split-every", "0",
               "--strategy", "default", "--growth-stop-iter", "1", "--sh-degree", str(degree), "--max-splats", "3000000", "--max-resolution", "1920", "--ssim-weight", "0.2", "--flatten", f"{weight:g}", "--normal-weight", f"{normals:g}"]
    if masked:
        command.append("--masked")
    refined = os.path.join(data, "cameras_refined.json")
    if os.path.exists(refined):
        command += ["--cameras", refined]
    tg.say(t="log", line=f"mesh: {steps} steps on from the splat first, its Gaussians pressed flat along the surface")
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    last = ""
    for line in process.stdout:
        line = line.strip()
        if not line:
            continue
        last = line
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("t") == "step":
            tg.say(t="progress", phase="flattening", i=int(event.get("iter", 0)), n=steps)
    result = os.path.join(out, f"splat_{steps}.ply")
    if process.wait() != 0 or not os.path.exists(result):
        tg.say(t="log", line=f"mesh: the fine-tune did not finish ({last[:200]}), so the splat is meshed as it is")
        return None
    return result


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="A polygon mesh of the subject from a trained splat.")
    parser.add_argument("data", help="the project's files: sparse/0, optionally masks/ and cameras_refined.json")
    parser.add_argument("--splat", default=None, help="the trained splat (default: <data>/splat.ply)")
    parser.add_argument("--out", default=None, help="where mesh.ply and mesh.obj go (default: <data>/mesh)")
    parser.add_argument("--triangles", type=int, default=200_000)
    parser.add_argument("--calm", type=float, default=None, help="how far, in cells of the grid (320 along the subject), the surface is calmed: 0 keeps the splat's bumps, 3 loses the thinnest parts. Default: 1 when the splat was pressed flat first (crisper edges, folds and eyes; tests 42 and 43), 2 when it is meshed as it is, whose blobs want more")
    parser.add_argument("--carve", type=float, default=0.15, help="the share of the cameras that must see a place against the backdrop for it to be cut away (with masks): lower is tighter and loses what the frames disagree on, 1 cuts nothing")
    parser.add_argument("--method", choices=["fused", "points"], default="fused", help="fused: the views reconciled in a grid; points: the first version, every view's points as they are")
    parser.add_argument("--flatten", type=int, default=3000, help="steps of a fine-tune of the splat before it is meshed, its Gaussians pressed flat along the surface (needs the project's frames in <data>/images; without them, or with 0, the splat is meshed as it is)")
    args = parser.parse_args(argv)
    import open3d as o3d
    import torch
    from gsplat.rendering import rasterization

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = args.out or os.path.join(args.data, "mesh")
    splat_path = args.splat or os.path.join(args.data, "splat.ply")
    work = os.path.join(out, "flat")
    flat = flattened(args.data, splat_path, args.flatten, work) if args.flatten > 0 and args.method == "fused" and device == "cuda" else None
    splat = load_splat(flat or splat_path, device)
    if flat:
        import shutil

        shutil.rmtree(work, ignore_errors=True)
    calm = max(0.0, args.calm) if args.calm is not None else 1.0 if flat else 2.0
    tg.say(t="log", line=f"mesh: {len(splat['means']):,} Gaussians on {device}{', pressed flat' if flat else ''}; calm {calm:g}")
    step = [0]

    def progress(i, n):
        if i == n or i - step[0] >= max(1, n // 50):
            step[0] = i
            tg.say(t="progress", phase="depth", i=i, n=n)

    mesh, points, frames = surface(splat, project_views(args.data, device), rasterization, triangles=max(1000, args.triangles), progress=progress, method=args.method, **({"calm": calm, "carve": min(1.0, max(0.0, args.carve))} if args.method == "fused" else {}))
    tg.say(t="progress", phase="writing", i=1, n=1)
    os.makedirs(out, exist_ok=True)
    write_mesh_ply(os.path.join(out, "mesh.ply"), mesh)
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    o3d.io.write_triangle_mesh(os.path.join(out, "mesh.obj"), mesh)
    tg.say(t="result", vertices=len(mesh.vertices), triangles=len(mesh.triangles), frames=frames, points=points, openEdges=len(mesh.get_non_manifold_edges(allow_boundary_edges=False)), backend=f"Open3D {o3d.__version__} · {device} · host")


if __name__ == "__main__":
    main()
