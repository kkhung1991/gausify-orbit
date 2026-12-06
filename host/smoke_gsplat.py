#!/usr/bin/env python3
"""Checks host/train_gsplat.py on a machine without a GPU.

gsplat only rasterizes on CUDA, so this replaces its rasterizer (and the two
CUDA helpers of the MCMC strategy) with small PyTorch stand-ins and runs the
real trainer around them: dataset loading, scene normalization, both
strategies, the losses, evaluation and the .ply export; and, when Open3D is
installed, the mesh stage (host/mesh.py) the same way. It says nothing about
image quality or speed; `python host/train_gsplat.py --self-test` and a real
run cover the CUDA side.

  python host/smoke_gsplat.py <COLMAP dataset> [--masked]

The dataset is images/ + sparse/0, e.g. from scripts/web-bench/synth-orbit.py
at a small size (12 frames of 96×72 run in under a minute).
"""

import json
import math
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_gsplat as tg  # noqa: E402


def fake_rasterization(means, quats, scales, opacities, colors, viewmats, Ks, width, height, sh_degree=None, backgrounds=None, packed=False, **_):
    """A differentiable splatter with gsplat's inputs and the outputs the
    trainer and the strategies read. Isotropic blobs, no sorting. Colours are
    SH coefficients [N, K, 3] (only the constant term is used) or, without
    `sh_degree`, any number of plain channels [N, D]."""
    C, N = viewmats.shape[0], means.shape[0]
    cam = torch.einsum("cij,nj->cni", viewmats[:, :3, :3], means) + viewmats[:, :3, 3][:, None]
    z = cam[..., 2:3].clamp_min(0.05)
    means2d = torch.stack([cam[..., 0] / z[..., 0] * Ks[:, None, 0, 0] + Ks[:, None, 0, 2], cam[..., 1] / z[..., 0] * Ks[:, None, 1, 1] + Ks[:, None, 1, 2]], -1) + 0.0
    ys, xs = torch.meshgrid(torch.arange(height, dtype=torch.float32), torch.arange(width, dtype=torch.float32), indexing="ij")
    pixels = torch.stack([xs, ys], -1).reshape(-1, 2)
    sigma = (scales.mean(-1) * Ks[0, 0, 0] / z[0, :, 0]).clamp(1.0, 30.0)
    weight = torch.exp(-((pixels[:, None, :] - means2d[0][None]) ** 2).sum(-1) / (2 * sigma[None] ** 2)) * opacities[None] * (quats.norm(dim=-1)[None] * 0 + 1)
    values = colors if sh_degree is None else (colors[:, 0, :] * tg.SH_C0 + 0.5).clamp(0, 1) + 0 * colors[:, 1:, :].sum(1)
    total = weight.sum(-1, keepdim=True)
    alpha = 1 - torch.exp(-total)
    image = (weight @ values) / total.clamp_min(1e-6) * alpha
    if backgrounds is not None:
        image = image + (1 - alpha) * backgrounds[0][None]
    if means2d.requires_grad:
        # What gsplat's backward pass leaves for the absolute-gradient option.
        means2d.register_hook(lambda g: setattr(means2d, "absgrad", g.abs()))
    info = {"means2d": means2d, "radii": torch.ones(C, N, 2, dtype=torch.int32), "width": width, "height": height, "n_cameras": C, "gaussian_ids": None}
    return image.reshape(1, height, width, values.shape[-1]), alpha.reshape(1, height, width, 1), info


def compute_relocation(opacities, scales, ratios, binoms, min_opacity=None):
    """gsplat's relocation kernel (equation 9 of the MCMC paper) in PyTorch.
    `min_opacity` came with gsplat 1.6."""
    ratios = ratios.clamp(1, binoms.shape[0]).long()
    new_opacities = 1 - (1 - opacities) ** (1.0 / ratios)
    if min_opacity is not None:
        new_opacities = new_opacities.clamp_min(min_opacity)
    denom = torch.zeros_like(opacities)
    for i in range(1, int(ratios.max()) + 1):
        for k in range(i):
            term = binoms[i - 1, k] * (-1) ** k / math.sqrt(k + 1) * new_opacities ** (k + 1)
            denom = denom + torch.where(ratios >= i, term, torch.zeros_like(term))
    return new_opacities, (opacities / denom)[:, None] * scales


def quat_scale_to_covar_preci(quats, scales, compute_covar=True, compute_preci=True, triu=False):
    w, x, y, z = torch.nn.functional.normalize(quats, dim=-1).unbind(-1)
    R = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)
    M = R * scales[:, None, :]
    return M @ M.transpose(1, 2), None


def R_from_q(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def read_ply(path):
    with open(path, "rb") as f:
        data = f.read()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:end].decode().split("\n")
    count = int(next(line for line in header if line.startswith("element vertex")).split()[-1])
    names = [line.split()[-1] for line in header if line.startswith("property")]
    return names, np.frombuffer(data[end:], "<f4").reshape(count, len(names))


def sparse_copy(data, tmp, points=1500):
    """The dataset with only `points` of its sparse points, so the stand-in
    rasterizer stays fast and the strategies have room to grow."""
    import struct

    out = os.path.join(tmp, "dataset")
    os.makedirs(os.path.join(out, "sparse", "0"))
    os.symlink(os.path.abspath(os.path.join(data, "images")), os.path.join(out, "images"))
    for name in ("cameras.bin", "images.bin"):
        os.symlink(os.path.abspath(os.path.join(data, "sparse", "0", name)), os.path.join(out, "sparse", "0", name))
    xyz, rgb = tg.read_points(os.path.join(data, "sparse", "0", "points3D.bin"))
    keep = np.random.default_rng(0).permutation(len(xyz))[:points]
    with open(os.path.join(out, "sparse", "0", "points3D.bin"), "wb") as f:
        f.write(struct.pack("<Q", len(keep)))
        for i, k in enumerate(keep):
            f.write(struct.pack("<Q3d3BdQ", i + 1, *xyz[k].astype(float), *rgb[k].tolist(), 0.0, 0))
    return out


def check(condition, message):
    if not condition:
        print(f"FAILED: {message}")
        sys.exit(1)
    print(f"  ok  {message}")


def mesh_checks(data):
    """host/mesh.py on a hollow ball of Gaussians seen from the dataset's
    cameras: its surface comes back closed, ball-sized and coloured."""
    try:
        import open3d  # noqa: F401
    except ImportError:
        return print("the mesh stage: skipped, Open3D isn't installed here")
    import mesh as host_mesh

    print("the mesh stage")
    cameras = tg.read_cameras(os.path.join(data, "sparse", "0", "cameras.bin"))
    images = tg.read_images(os.path.join(data, "sparse", "0", "images.bin"))
    eyes = np.stack([-m[:3, :3].T @ m[:3, 3] for _, _, m in images])
    # Where the cameras look: the point nearest to all their lines of sight.
    aims = np.stack([m[2, :3] for _, _, m in images])
    A = sum(np.eye(3) - np.outer(d, d) for d in aims)
    pivot = np.linalg.solve(A, sum((np.eye(3) - np.outer(d, d)) @ e for d, e in zip(aims, eyes)))
    radius = 0.25 * float(np.linalg.norm(eyes[0] - pivot))
    rng = np.random.default_rng(1)
    d = rng.normal(size=(3000, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    splat = dict(
        means=torch.tensor(pivot + radius * d, dtype=torch.float32), quats=torch.tensor([[1.0, 0, 0, 0]]).repeat(3000, 1), scales=torch.full((3000, 3), radius / 25),
        opacities=torch.full((3000,), 0.95), rgb=torch.tensor([[0.8, 0.3, 0.1]]).repeat(3000, 1),
    )

    def near_side(means, quats, scales, opacities, colors, viewmats, **kw):
        # The stand-in doesn't sort by depth: it gets the side the camera sees.
        eye, centre = -viewmats[0, :3, :3].T @ viewmats[0, :3, 3], torch.tensor(pivot, dtype=torch.float32)
        near = ((means - centre) * (eye - centre)).sum(-1) > 0.3 * radius * (eye - centre).norm()
        return fake_rasterization(means[near], quats[near], scales[near], opacities[near], colors[near], viewmats, **kw)

    def views():
        for _, cam_id, w2c in images:
            c = cameras[cam_id]
            s = 96 / c["width"]
            yield w2c, np.array([[c["fx"] * s, 0, c["cx"] * s], [0, c["fy"] * s, c["cy"] * s], [0, 0, 1]]), 96, round(c["height"] * s), None

    seen = []
    mesh, points, frames = host_mesh.surface(splat, views(), near_side, stride=1, depth=6, triangles=4000, progress=lambda i, n: seen.append((i, n)))
    radii = np.linalg.norm(np.asarray(mesh.vertices) - pivot, axis=1)
    check(frames == len(images) and seen[-1] == (len(images), len(images)), f"every one of the {frames} cameras is rendered, and reported")
    check(len(mesh.get_non_manifold_edges(allow_boundary_edges=False)) == 0, "the surface is closed, the caps no camera saw included")
    check(abs(float(np.median(radii)) / radius - 1) < 0.1 and float(radii.min()) > 0.7 * radius and float(radii.max()) < 1.3 * radius, f"and the size of the ball (radius {float(np.median(radii)) / radius:.2f} of it)")
    check(len(mesh.triangles) <= 4000, f"brought down to the triangles asked for ({len(mesh.triangles):,})")
    colour = np.asarray(mesh.vertex_colors).mean(0)
    check(float(np.abs(colour - [0.8, 0.3, 0.1]).max()) < 0.1, "in the splat's colour")
    with tempfile.TemporaryDirectory() as tmp:
        host_mesh.write_mesh_ply(os.path.join(tmp, "mesh.ply"), mesh)
        raw = open(os.path.join(tmp, "mesh.ply"), "rb").read()
        body = raw[raw.index(b"end_header\n") + 11 :]
        check(len(body) == len(mesh.vertices) * 27 + len(mesh.triangles) * 13, "mesh.ply has the layout the app reads: 27 bytes a vertex, 13 a triangle")
        back = np.frombuffer(body, "<f4", 3, 0)
        check(np.allclose(back, np.asarray(mesh.vertices)[0], atol=1e-5), "starting with the first vertex")


def main():
    import gsplat.strategy.ops as ops

    ops.compute_relocation = compute_relocation
    ops.quat_scale_to_covar_preci = quat_scale_to_covar_preci
    masked = "--masked" in sys.argv[2:]
    scratch = tempfile.TemporaryDirectory()
    data = sparse_copy(sys.argv[1], scratch.name)
    model = os.path.join(data, "sparse", "0")

    print("sharpened frames")
    frame = torch.from_numpy(tg.load_dataset(data, 64, False)[0]["image"])
    sharp = tg.sharpened(frame, 100)
    check(tg.fine_steps(sharp.float()) > 1.2 * tg.fine_steps(frame.float()) and abs(float(sharp.float().mean() - frame.float().mean())) < 1.0, "a frame sharpened by 100% has more fine contrast and the same brightness")
    cut = torch.zeros(40, 40, 4, dtype=torch.uint8)
    cut[10:30, 10:30] = torch.tensor([180, 120, 60, 255], dtype=torch.uint8)
    check(bool((tg.sharpened(cut, 150) == cut).all()), "a flat cutout stays as it is: no rim at the edge of its matte")

    print("scene normalization")
    views = tg.load_dataset(data, 64, masked)
    originals = [(v["w2c"].copy(), v["K"]) for v in views]
    xyz, rgb = tg.read_points(os.path.join(model, "points3D.bin"))
    normalized, centre, scale = tg.normalize_scene(views, xyz)
    _, centres = tg.camera_extent(views)
    check(abs(float(np.linalg.norm(centres - centres.mean(0), axis=1).max()) - 1) < 1e-4 and float(np.abs(centres.mean(0)).max()) < 1e-4, "cameras centred, spread 1")

    def project(w2c, K, points):
        cam = points @ w2c[:3, :3].T + w2c[:3, 3]
        return (cam[:, :2] / cam[:, 2:3]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]

    drift = max(float(np.abs(project(w, K, xyz[:500]) - project(v["w2c"], v["K"], normalized[:500])).max()) for (w, K), v in zip(originals, views))
    check(drift < 0.05, f"every point lands on the same pixel in the normalized frame (max {drift:.4f} px)")

    with tempfile.TemporaryDirectory() as tmp:
        params = tg.create_splats(normalized, rgb, 1, "cpu", 0)
        path = os.path.join(tmp, "roundtrip.ply")
        tg.write_ply(path, params, centre, scale)
        names, rows = read_ply(path)
        check(rows.shape[0] == len(xyz) and float(np.abs(rows[:, :3] - xyz).max()) < 1e-3 * (1 / scale), "the .ply is back in the dataset's units")
        spacing = tg.knn_scale(torch.from_numpy(xyz)).clamp_min(1e-7).log().numpy()
        check(float(np.abs(rows[:, names.index("scale_0")] - spacing).max()) < 1e-2, "scales too")

        print("spherical harmonics and the extra render channels")
        from gsplat.cuda._torch_impl import _spherical_harmonics

        dirs = torch.nn.functional.normalize(torch.randn(200, 3), dim=-1)
        for degree in range(4):
            coeffs = torch.randn(200, 16, 3) * 0.3
            reference = torch.clamp_min(_spherical_harmonics(degree, dirs, coeffs[:, : (degree + 1) ** 2]) + 0.5, 0)
            check(float((tg.eval_sh(degree, dirs, coeffs) - reference).abs().max()) < 1e-5, f"colours of degree {degree} match gsplat's own formula")
        # The sums the extra channels return, against a direct computation.
        some = slice(0, 300)
        w2c0, K0 = torch.from_numpy(views[0]["w2c"]), torch.from_numpy(views[0]["K"])
        probe = torch.zeros(300, tg.GuidedMCMC.CHANNELS, requires_grad=True)
        splat = dict(means=params["means"][some].detach(), quats=params["quats"][some].detach(), scales=params["scales"][some].detach().exp(), opacities=params["opacities"][some].detach().sigmoid())
        image, _, _ = fake_rasterization(**splat, colors=torch.cat([torch.rand(300, 3), probe], -1), viewmats=w2c0[None], Ks=K0[None], width=40, height=30)
        residual = torch.rand(30, 40, 3) - 0.5
        (image[0][..., 3:] * tg.GuidedMCMC.fields(residual)).sum().backward()
        one_hot = torch.zeros(300, 1)
        one_hot[7] = 1.0
        footprint = fake_rasterization(**splat, colors=one_hot, viewmats=w2c0[None], Ks=K0[None], width=40, height=30)[0][0, ..., 0]
        direct = torch.stack([*(footprint[..., None] * residual).sum((0, 1)), (footprint * residual.square().sum(-1)).sum(), footprint.sum()])
        check(float((probe.grad[7] - direct).abs().max()) < 1e-4 * max(1.0, float(direct.abs().max())), "a Gaussian's channel gradients are its blending weights times the per-pixel fields")
        guide = tg.GuidedMCMC(1000, 0, 10, 1, "cpu")
        guide.accumulate(probe.grad)
        check(bool((guide.score >= 0).all()) and float(guide.score.max()) > 0, "and give a non-negative score per Gaussian")

        print("moving a splat between frames")
        rng = np.random.default_rng(3)
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        X = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        R_true = np.eye(3) + np.sin(0.4) * X + (1 - np.cos(0.4)) * X @ X
        s_true, t_true = 1.07, np.array([0.3, -0.2, 0.1])
        points = rng.normal(size=(40, 3))
        found = tg.fit_similarity(points, s_true * points @ R_true.T + t_true)
        check(abs(found[0] - s_true) < 1e-9 and np.abs(found[1] - R_true).max() < 1e-9 and np.abs(found[2] - t_true).max() < 1e-9, "a similarity is recovered from the points it moved")
        check(tg.fit_similarity(np.outer(np.arange(10.0), [1, 2, 3]), np.outer(np.arange(10.0), [1, 2, 3])) is None, "and declined for cameras on one line")
        few = slice(0, 200)
        quats = torch.nn.functional.normalize(torch.randn(200, 4), dim=-1)
        shN = torch.randn(200, 3, 3) * 0.3
        sh0 = torch.randn(200, 1, 3) * 0.3
        log_scales = torch.randn(200, 3) * 0.3 - 3
        moved_means, moved_scales, moved_quats, moved_sh = tg.move_splat(params["means"][few].detach(), log_scales, quats, shN, (s_true, R_true, t_true))
        R_t, t_t = torch.from_numpy(R_true).float(), torch.from_numpy(t_true).float()
        check(float((moved_means - (s_true * params["means"][few].detach() @ R_t.T + t_t)).abs().max()) < 1e-5, "positions follow")
        before, _ = quat_scale_to_covar_preci(quats, log_scales.exp())
        after, _ = quat_scale_to_covar_preci(moved_quats, moved_scales.exp())
        check(float((after - s_true ** 2 * R_t @ before @ R_t.T).abs().max()) < 1e-6, "shapes turn and scale with them")
        d = torch.nn.functional.normalize(torch.randn(200, 3), dim=-1)
        check(float((tg.eval_sh(1, d @ R_t.T, torch.cat([sh0, moved_sh], 1)) - tg.eval_sh(1, d, torch.cat([sh0, shN], 1))).abs().max()) < 1e-5, "colours look the same from the turned direction")
        # The held-out camera as the trainer's evaluation moves it must see the
        # unmoved splat exactly as the dataset's camera sees the moved one.
        w2c1, K1 = torch.from_numpy(views[1]["w2c"]), torch.from_numpy(views[1]["K"])
        other = w2c1.clone()
        other[:3, 3] = (w2c1[:3, :3] @ t_t + w2c1[:3, 3]) / s_true
        other[:3, :3] = w2c1[:3, :3] @ R_t
        opac = torch.rand(200) * 0.8 + 0.1
        shot = lambda m, sc, cam: fake_rasterization(m, quats, sc.exp(), opac, torch.cat([sh0, shN], 1), cam[None], K1[None], 48, 36, sh_degree=1)[0]
        base_means = (params["means"][few].detach() - t_t) @ R_t / s_true
        check(float((shot(params["means"][few].detach(), log_scales + math.log(s_true), w2c1) - shot(base_means, log_scales, other)).abs().max()) < 1e-4, "and a camera moved the opposite way sees the same picture")

        # A camera written back must be the dataset's own when nothing moved,
        # and still be it when camera and splat were moved together.
        for (original, _), view in zip(originals[:3], views[:3]):
            q, t = tg.dataset_pose(view["w2c"], None, centre, scale)
            check(abs(float(np.linalg.norm(q)) - 1) < 1e-5, "a camera written back has a unit rotation")
            W = np.eye(4)
            W[:3, :3] = R_from_q(q)
            W[:3, 3] = t
            check(float(np.abs(W - original).max()) < 1e-4, "an unmoved camera goes back as the dataset has it")
            drifted = view["w2c"].astype(np.float64).copy()
            drifted[:3, 3] = (view["w2c"][:3, :3] @ t_true + view["w2c"][:3, 3]) / s_true
            drifted[:3, :3] = view["w2c"][:3, :3] @ R_true
            q2, t2 = tg.dataset_pose(drifted, (s_true, R_true, t_true), centre, scale)
            W[:3, :3], W[:3, 3] = R_from_q(q2), t2
            check(float(np.abs(W - original).max()) < 1e-4, "and so does one that drifted along with the splat")

        print("camera refinement and exposure compensation")
        apply_pose, apply_exposure, optimizers, _ = tg.make_refiners(len(views), 100, "cpu", True, True)
        w2c = torch.from_numpy(views[1]["w2c"])
        check(float((apply_pose(w2c, 1) - w2c).detach().abs().max()) < 1e-6, "a camera starts where the dataset puts it")
        picture = torch.rand(5, 7, 3)
        check(float((apply_exposure(picture, 1) - picture).detach().abs().max()) < 1e-6, "a render starts unchanged")
        K = torch.from_numpy(views[1]["K"])
        image, _, _ = fake_rasterization(params["means"], params["quats"], params["scales"].exp(), params["opacities"].sigmoid(), torch.cat([params["sh0"], params["shN"]], 1), apply_pose(w2c, 1)[None], K[None], 48, 36, sh_degree=1)
        apply_exposure(image[0], 1).sum().backward()
        learned = [p for o in optimizers for g in o.param_groups for p in g["params"]]
        check(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) and float(p.grad[1].abs().sum()) > 0 and float(p.grad[0].abs().sum()) == 0 for p in learned), "the loss reaches that view's camera and colours, and no other view's")
        image, _, _ = fake_rasterization(params["means"], params["quats"], params["scales"].exp(), params["opacities"].sigmoid(), torch.cat([params["sh0"], params["shN"]], 1), apply_pose(torch.from_numpy(views[0]["w2c"]), 0)[None], K[None], 48, 36, sh_degree=1)
        for p in learned:
            p.grad = None
        apply_exposure(image[0], 0).sum().backward()
        check(float(learned[0].grad[0].abs().sum()) > 0 and float(learned[1].grad.abs().sum()) == 0, "the first view's camera is refined like the others; its colours are the anchor and never move")

        print("a small warp of each frame")
        frame = torch.rand(36, 48, 4)
        check(float((tg.warped(frame, torch.zeros(2, 4, 4), 8.0) - frame).abs().max()) < 1e-5, "no warp leaves the frame as it is")
        shift = torch.zeros(2, 4, 4)
        shift[0] = 9.0  # as far to one side as the reach lets it: 3 pixels
        ramp = torch.arange(48.0)[None, :, None].expand(36, 48, 1) / 47
        moved = tg.warped(ramp, shift, 3.0)
        check(abs(float((moved - ramp)[:, 8:40].mean()) * 47 - 3.0) < 0.05, "a warp of three pixels moves the frame three pixels")
        apply_warp, warp_optimizer, _, sizes, cost = tg.make_warps(len(views), 100, "cpu", 4)
        check(float((apply_warp(frame, 1) - frame).detach().abs().max()) < 1e-5 and sizes() == (0.0, 0.0), "every frame starts unwarped")
        (apply_warp(ramp, 1) * ramp).sum().backward()
        fields = warp_optimizer.param_groups[0]["params"][0]
        check(float(fields.grad[1].abs().sum()) > 0 and float(fields.grad[0].abs().sum()) < 0.5 * float(fields.grad[1].abs().sum()), "the loss reaches that frame's warp, and the others' only by what they share")
        with torch.no_grad():
            fields += 0.7  # every frame the same way: nothing they disagree on
        check(float((apply_warp(frame, 1) - frame).detach().abs().max()) < 1e-5 and sizes()[1] < 1e-5 and float(cost(1)) < 1e-9, "what every frame gives way by together is no warp at all")
        blob = torch.exp(-((torch.arange(48.0)[None, :] - 20) ** 2 + (torch.arange(36.0)[:, None] - 16) ** 2) / 30)[..., None].expand(36, 48, 3)
        aside = torch.exp(-((torch.arange(48.0)[None, :] - 22) ** 2 + (torch.arange(36.0)[:, None] - 17) ** 2) / 30)[..., None].expand(36, 48, 3)
        fitted = tg.fit_warp(blob, aside, 4, 8.0, 80)
        gap = lambda a: float(torch.abs(blob - a).mean())
        check(gap(fitted) < 0.5 * gap(aside), f"a frame two pixels off is fitted most of the way back ({gap(aside):.4f} → {gap(fitted):.4f})")

        print("fitting a held-out camera to the splat")
        frozen = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
        shot = lambda cam: fake_rasterization(frozen["means"], frozen["quats"], frozen["scales"].exp(), frozen["opacities"].sigmoid(), torch.cat([frozen["sh0"], frozen["shN"]], 1), cam[None], K[None], 48, 36, sh_degree=1)[0][0]
        target = shot(w2c).detach()
        nudge = torch.eye(4)
        nudge[:3, 3] = torch.tensor([0.03, -0.02, 0.0]) * float(torch.linalg.norm(w2c[:3, 3]))
        off = nudge @ w2c
        fitted = tg.fit_camera(shot, off, target, 60, "cpu")
        error = lambda cam: float(torch.abs(shot(cam) - target).mean())
        check(error(fitted) < 0.5 * error(off), f"a camera moved off its view comes most of the way back ({error(off):.4f} → {error(fitted):.4f})")
        check(all(v.grad is None for v in frozen.values()), "and the splat gets no gradient from it")

        lines = torch.tensor([[0.0, -9.0, -9.0], [0.0, 0.0, -9.0], [0.0, 0.0, 0.0]])
        rank = tg.effective_rank(lines)
        check(abs(float(rank[0]) - 1) < 1e-3 and abs(float(rank[1]) - 2) < 1e-3 and abs(float(rank[2]) - 3) < 1e-3, "effective rank: 1 for a line, 2 for a disc, 3 for a ball")
        hull_runs = []
        try:
            import open3d as o3d

            print("a mesh as a guide from above and below the orbit")
            eyes = np.stack([-v["w2c"][:3, :3].T @ v["w2c"][:3, 3] for v in views])
            ball = o3d.geometry.TriangleMesh.create_sphere(radius=0.3 * float(np.linalg.norm(eyes - eyes.mean(0), axis=1).mean()), resolution=12)
            ball.translate(eyes.mean(0))
            o3d.io.write_triangle_mesh(os.path.join(tmp, "ball.ply"), ball)
            torch_views = [{"w2c": torch.from_numpy(v["w2c"]).float(), "K": torch.from_numpy(v["K"]).float(), "image": torch.zeros(36, 48, 3)} for v in views]
            places = tg.hull_views(os.path.join(tmp, "ball.ply"), torch_views, np.zeros(3), 1.0, 6, "cpu", shrink=1)
            areas = [float(h["solid"].float().mean()) for h in places]
            check(len(places) == 6 and min(areas) > 0.05 and max(areas) < 0.95, f"a ball among the cameras is seen from every place above and below ({min(areas):.2f} to {max(areas):.2f} of the picture)")
            check(all(float(h["depth"][h["solid"]].min()) > 0 and float(h["depth"][~h["solid"]].abs().max()) == 0 for h in places), "with a depth where it is, and none beside it")
            hull_runs = [("mcmc", ["--hull", os.path.join(tmp, "ball.ply"), "--hull-views", "4", "--hull-plain", "1"]), ("mcmc", ["--hull", os.path.join(tmp, "ball.ply"), "--hull-views", "4", "--hull-margin", "0.05"])]
        except ImportError:
            print("  (Open3D is not installed: the mesh as a guide is not checked)")
        runs = hull_runs + [("mcmc", []), ("default", []), ("default", ["--absgrad", "--revised-opacity"]), ("mcmc", ["--pose-opt", "--exposure-opt"]), ("mcmc", ["--mcmc-parents", "opacity", "--alpha-weight", "0"]), ("mcmc", ["--erank-reg", "0.1"]), ("mcmc", ["--warp-opt", "4"]), ("mcmc", ["--finish", "8", "--pose-opt"]), ("default", ["--finish", "8"])]
        for strategy, options in runs:
            print(f"training, strategy {strategy}{' ' + ' '.join(options) if options else ''}{', masked' if masked else ''}")
            out = os.path.join(tmp, strategy + "".join(o for o in options if os.sep not in o))
            argv = ["--data", data, "--out", out, "--steps", "60", "--export-every", "30", "--eval-split-every", "6", "--sh-degree", "1", "--max-resolution", "48", "--max-splats", "4000", "--mcmc-cap", "1800", "--growth-stop-iter", "50", "--strategy", strategy, "--eval-save", os.path.join(out, "views"), *options]
            events = []
            say = tg.say
            tg.say = lambda **e: events.append(e)
            try:
                tg.train(tg.parse_args(argv + (["--masked"] if masked else [])), rasterize=fake_rasterization, device="cpu")
            finally:
                tg.say = say
            kinds = [e["t"] for e in events]
            steps = [e for e in events if e["t"] == "step"]
            check(kinds[0] == "dataset" and kinds[-1] == "done" and kinds.count("snapshot") == 2 and kinds.count("eval") == 2, "dataset, two evaluations, two exports, done")
            check(steps[-1]["iter"] == 60 and steps[-1]["splats"] > steps[0]["splats"], f"Gaussians grew from {steps[0]['splats']} to {steps[-1]['splats']}")
            check(max(e["splats"] for e in steps) <= 4000, "never above --max-splats")
            evals = [e for e in events if e["t"] == "eval"]
            saved = json.load(open(os.path.join(out, "views", "scores.json")))
            check(saved["iter"] == 60 and len(saved["views"]) > 0 and all(os.path.exists(os.path.join(out, "views", name + ".jpg")) for name in saved["views"]), "a picture of each held-out view, frame beside splat, with its scores")
            check(os.path.exists(os.path.join(out, "views", "off_orbit.jpg")), "and a sheet of the splat from above and below the orbit")
            check(len(saved["train"]) == len(views) - len(views[::6]) and all(np.isfinite(x) for x in saved["train"].values()), "each training frame's score from its own camera")
            check(1 <= saved["shapes"]["mean_rank"] <= 3 and 0 <= saved["shapes"]["needles"] <= 1, f"the Gaussians' shapes: effective rank {saved['shapes']['mean_rank']:.2f}, {100 * saved['shapes']['needles']:.0f}% needles")
            if "--pose-opt" in options:
                check(all(e["psnr"] >= e["psnr_as_posed"] for e in evals), "held-out cameras are fitted before scoring, which never scores below the dataset's poses")
            else:
                check(all("psnr_as_posed" not in e for e in evals), "without camera refinement the held-out views are scored as posed")
            if strategy == "mcmc":
                check(steps[-1]["splats"] == 1800 and max(e["splats"] for e in steps) == 1800, "MCMC filled its budget of 1800 and stopped there")
            names, rows = read_ply(os.path.join(out, "splat_60.ply"))
            check(np.isfinite(rows).all() and len(names) == 3 + 3 + 9 + 1 + 3 + 4, f"final .ply: {rows.shape[0]} Gaussians, SH degree 1, all finite")
            opacity = 1 / (1 + np.exp(-rows[:, names.index("opacity")]))
            check(float(opacity.min()) > 0.005, "no transparent Gaussians in it")
            middle = float(np.linalg.norm(np.median(rows[:, :3], axis=0) - np.median(xyz, axis=0)) * scale)
            check(middle < 0.5, f"it sits where the dataset's points are ({middle:.3f} of the cameras' spread apart)")
            refined_path = os.path.join(out, "cameras_refined.json")
            if "--pose-opt" in options:
                with open(refined_path) as f:
                    refined = json.load(f)["images"]
                turned = []
                for entry in refined:
                    original = next(o for (o, _), v in zip(originals, views) if v["name"] == entry["name"])
                    turned.append(np.degrees(np.arccos(np.clip((np.trace(R_from_q(entry["q"]) @ original[:3, :3].T) - 1) / 2, -1, 1))))
                check(len(refined) == len(views) - len(views[::6]) and all(abs(np.linalg.norm(e["q"]) - 1) < 1e-6 for e in refined), f"refined cameras written for the {len(refined)} training views")
                check(0 < max(turned) < 5, f"each a small step from the dataset's (up to {max(turned):.2f}°)")
                again = tg.with_cameras(views, refined_path)
                listed = next(e for e in refined if e["name"] == again[0]["name"])
                check(len(again) == len(refined) and np.allclose(again[0]["w2c"][:3, :3], R_from_q(listed["q"]), atol=1e-5) and np.allclose(again[0]["w2c"][:3, 3], listed["t"], atol=1e-5), f"--cameras takes them back: the {len(again)} views listed, each with its camera")
            else:
                check(not os.path.exists(refined_path), "no cameras written when they weren't refined")
            print("  " + next(json.dumps(e) for e in events if e["t"] == "log" and "strategy" in e["line"]))
            if strategy == "mcmc" and not options:
                first = (os.path.join(out, "splat_60.ply"), evals[-1], rows.shape[0])

        print("training, going on from a splat file (--start)")
        out = os.path.join(tmp, "start")
        argv = ["--data", data, "--out", out, "--steps", "40", "--export-every", "20", "--eval-split-every", "6", "--sh-degree", "1", "--max-resolution", "48", "--max-splats", "4000", "--mcmc-cap", "1800", "--strategy", "mcmc", "--start", first[0]]
        events = []
        say = tg.say
        tg.say = lambda **e: events.append(e)
        try:
            tg.train(tg.parse_args(argv + (["--masked"] if masked else [])), rasterize=fake_rasterization, device="cpu")
        finally:
            tg.say = say
        evals = [e for e in events if e["t"] == "eval"]
        steps = [e for e in events if e["t"] == "step"]
        check([e["iter"] for e in evals] == [0, 20, 40], "the start is scored before a step is taken, then as usual")
        check(abs(evals[0]["psnr"] - first[1]["psnr"]) < 0.3, f"read back, the splat scores what it did when it was written ({first[1]['psnr']:.2f} dB then, {evals[0]['psnr']:.2f} now)")
        check(steps[0]["splats"] >= first[2] and steps[-1]["splats"] == 1800, f"its {first[2]} Gaussians are all there from the first step")
        check(all(0 < e["fine"] < 3 for e in evals), f"fine contrast against the frames' own: {evals[0]['fine']:.2f} at the start, {evals[-1]['fine']:.2f} after")

        print("training, flat Gaussians for a mesh (--flatten, --normal-weight)")
        out = os.path.join(tmp, "flat")
        argv = ["--data", data, "--out", out, "--steps", "40", "--export-every", "40", "--sh-degree", "1", "--max-resolution", "48", "--max-splats", "4000", "--strategy", "default", "--growth-stop-iter", "1", "--start", first[0], "--flatten", "100", "--normal-weight", "0.05"]
        say = tg.say
        tg.say = lambda **e: None
        try:
            tg.train(tg.parse_args(argv + (["--masked"] if masked else [])), rasterize=fake_rasterization, device="cpu")
        finally:
            tg.say = say

        def thinnest(path):
            names, rows = read_ply(path)
            return float(np.exp(rows[:, [names.index(f"scale_{i}") for i in range(3)]]).min(1).mean())

        before, after = thinnest(first[0]), thinnest(os.path.join(out, "splat_40.ply"))
        check(after < 0.95 * before, f"the Gaussians' thinnest axis shrinks ({before:.4f} to {after:.4f})")
        check(any(e["t"] == "log" and "going on from" in e["line"] and "1.6e-05" in e["line"] for e in events), "positions move at a tenth of the usual rate")
        names, rows = tg.read_splat(os.path.join(out, "splat_40.ply"))
        check(np.isfinite(rows).all() and len(names) == 3 + 3 + 9 + 1 + 3 + 4, f"and the splat written after: {rows.shape[0]} Gaussians, all finite")
        wide = tg.start_splats(first[0], 2, centre, scale, "cpu")
        narrow = tg.start_splats(first[0], 0, centre, scale, "cpu")
        check(wide["shN"].shape[1] == 8 and float(wide["shN"][:, 3:].abs().sum()) == 0 and float(wide["shN"][:, :3].abs().sum()) > 0 and narrow["shN"].shape[1] == 0, "a file of fewer colour bands than asked starts the others at zero; of more, drops them")
    mesh_checks(data)
    print("all checks passed")


if __name__ == "__main__":
    main()
