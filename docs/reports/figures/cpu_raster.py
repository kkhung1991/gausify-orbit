"""A small 3D Gaussian Splatting rasterizer in plain PyTorch, for a CPU.

It takes gsplat's `rasterization` arguments and returns what the trainer and
the strategies read, so host/train_gsplat.py can train with it on a machine
without a GPU, at thumbnail sizes. It is the standard method: anisotropic
Gaussians projected with the perspective Jacobian (plus gsplat's 0.3 px
dilation), sorted by depth, alpha-composited front to back in 16 px tiles.
Its one shortcut: a tile blends at most 768 Gaussians, the nearest ones.
"""

import torch

import train_gsplat as tg

TILE = 16
GROUPS = [0, 24, 48, 96, 192, 384, 768]  # a tile blends its nearest Gaussians, at most the last of these


def rotation(quats):
    w, x, y, z = torch.nn.functional.normalize(quats, dim=-1).unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], -1).reshape(-1, 3, 3)


def rasterization(means, quats, scales, opacities, colors, viewmats, Ks, width, height, sh_degree=None, backgrounds=None, packed=False, **_):
    assert viewmats.shape[0] == 1, "one camera at a time"
    w2c, K = viewmats[0], Ks[0]
    N = means.shape[0]
    R, t = w2c[:3, :3], w2c[:3, 3]
    cam = means @ R.T + t
    x, y, z = cam.unbind(-1)
    front = z > 0.01
    zc = z.clamp_min(0.01)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    means2d = torch.stack([fx * x / zc + cx, fy * y / zc + cy], -1)[None] + 0.0  # [1, N, 2], a graph node the strategy reads gradients from

    # Covariance in the image: J W Σ Wᵀ Jᵀ + 0.3 I.
    M = rotation(quats) * scales[:, None, :]
    M = R[None] @ M
    zero = torch.zeros_like(zc)
    # gsplat clamps x/z, y/z to a little beyond the frustum for the Jacobian.
    lim_x, lim_y = 1.3 * (width / 2) / fx, 1.3 * (height / 2) / fy
    tx, ty = (x / zc).clamp(-lim_x, lim_x) * zc, (y / zc).clamp(-lim_y, lim_y) * zc
    J = torch.stack([fx / zc, zero, -fx * tx / zc**2, zero, fy / zc, -fy * ty / zc**2], -1).reshape(N, 2, 3)
    T = J @ M
    cov = T @ T.transpose(1, 2)
    a, b, c = cov[:, 0, 0] + 0.3, cov[:, 0, 1], cov[:, 1, 1] + 0.3
    det = (a * c - b * b).clamp_min(1e-10)
    conic_a, conic_b, conic_c = c / det, -b / det, a / det
    with torch.no_grad():
        mid = 0.5 * (a + c)
        radius = torch.ceil(3 * torch.sqrt(mid + torch.sqrt((mid * mid - det).clamp_min(0.01))))
        mx, my = means2d[0].unbind(-1)
        visible = front & (det > 1e-9) & (mx + radius > 0) & (mx - radius < width) & (my + radius > 0) & (my - radius < height)
        radius = torch.where(visible, radius, torch.zeros_like(radius))

        # Which Gaussians touch which tile, in depth order.
        tw, th = -(-width // TILE), -(-height // TILE)
        tile_x = (torch.arange(tw, device=means.device) * TILE).repeat(th)
        tile_y = (torch.arange(th, device=means.device) * TILE).repeat_interleave(tw)
        order = torch.argsort(torch.where(visible, z, torch.full_like(z, float("inf"))))
        n_vis = int(visible.sum())
        order = order[:n_vis]
        ox, oy, orad = mx[order], my[order], radius[order]
        overlap = (ox[None] + orad[None] > tile_x[:, None]) & (ox[None] - orad[None] < tile_x[:, None] + TILE) & (oy[None] + orad[None] > tile_y[:, None]) & (oy[None] - orad[None] < tile_y[:, None] + TILE)
        counts = overlap.sum(1)
        rank = torch.arange(n_vis, 0, -1, device=means.device, dtype=torch.float32)
        py, px = torch.meshgrid(torch.arange(TILE, device=means.device), torch.arange(TILE, device=means.device), indexing="ij")
        pix = torch.stack([tile_x[:, None] + px.reshape(1, -1) + 0.5, tile_y[:, None] + py.reshape(1, -1) + 0.5], -1)  # [T, P, 2]
        # Tiles grouped by how many Gaussians they hold, so that the many
        # nearly empty ones don't pay for the few crowded ones.
        group = torch.bucketize(counts, torch.tensor(GROUPS[:-1], device=means.device))

    if sh_degree is None:
        values = colors
    else:
        eye = -R.T @ t
        dirs = torch.nn.functional.normalize(means - eye, dim=-1)
        values = tg.eval_sh(sh_degree, dirs, colors[:, : (sh_degree + 1) ** 2])
    D = values.shape[-1]
    background = backgrounds[0] if backgrounds is not None else None

    tiles_of, images, accs, deepest = [], [], [], 1
    for gi in range(len(GROUPS)):
        tiles = torch.nonzero(group == gi)[:, 0]
        if tiles.numel() == 0:
            continue
        k = int(min(GROUPS[gi], int(counts[tiles].max()), n_vis))
        tiles_of.append(tiles)
        if k == 0:
            empty = torch.zeros(tiles.numel(), TILE * TILE, D, dtype=means.dtype, device=means.device)
            images.append(empty + background[None, None] if background is not None else empty)
            accs.append(torch.zeros(tiles.numel(), TILE * TILE, 1, dtype=means.dtype, device=means.device))
            continue
        deepest = max(deepest, k)
        with torch.no_grad():
            score, pick = torch.topk(overlap[tiles].float() * rank[None], k, dim=1)
            valid = score > 0
            ids = order[pick]  # [t, k], front to back
        d = pix[tiles][:, :, None, :] - means2d[0][ids][:, None, :, :]  # [t, P, k, 2]
        dx, dy = d.unbind(-1)
        power = -0.5 * (conic_a[ids][:, None] * dx * dx + conic_c[ids][:, None] * dy * dy) - conic_b[ids][:, None] * dx * dy
        alpha = (opacities[ids][:, None] * torch.exp(power.clamp_max(0.0))).clamp_max(0.999)
        alpha = alpha * (valid[:, None] & (power <= 0) & (alpha.detach() >= 1 / 255)).float()
        through = torch.cumprod(1 - alpha, dim=-1)
        through = torch.cat([torch.ones_like(through[..., :1]), through[..., :-1]], -1)
        weight = alpha * through  # [t, P, k]
        image = torch.einsum("tpk,tkd->tpd", weight, values[ids])
        acc = weight.sum(-1, keepdim=True)
        if background is not None:
            image = image + (1 - acc) * background[None, None]
        images.append(image)
        accs.append(acc)
    back = torch.argsort(torch.cat(tiles_of))
    image, acc = torch.cat(images)[back], torch.cat(accs)[back]
    k = deepest

    def assemble(tiles):
        D = tiles.shape[-1]
        return tiles.reshape(th, tw, TILE, TILE, D).permute(0, 2, 1, 3, 4).reshape(th * TILE, tw * TILE, D)[:height, :width][None]

    if means2d.requires_grad:
        means2d.register_hook(lambda g: setattr(means2d, "absgrad", g.abs()))
    radii = torch.stack([radius, radius], -1).to(torch.int32)[None]
    info = {"means2d": means2d, "radii": radii, "width": width, "height": height, "n_cameras": 1, "gaussian_ids": None, "tile_k": k}
    return assemble(image), assemble(acc), info
