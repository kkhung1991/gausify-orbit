"""How much a bit of surface changes with the view: the same points of the
subject in two frames of the video, and in the splats seen from those two
cameras. A diagnosis, for a GPU.

    python docs/reports/figures/view_light.py <training's --out, or its .ply> --data <dataset> --images <the frames> \
        --pairs 00095:00119,00070:00086 [--box x0,y0,x1,y1] [--facing 0.9] ["label=fused.ply" ...]

A pair is `from:to`. The points are what the first frame shows inside the
box (shares of the picture's width and height) of a surface it looks at
from the front (the cosine `--facing` at least): the piece a fusion with
that front-facing rule takes from the frame. They are found again in the
second frame through the trained splat's depth, and left out where the
second camera doesn't see them. Printed for each pair: how bright those
points are in the first frame and in the second (the video itself: what
the real surface does), in the trained splat from both cameras, and in
each fused splat given. A surface that shines more from the side is
brighter in the second column; a splat whose colours can't change with
the view shows it as bright in both.
"""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "host"))
import sharp_fuse as sf  # noqa: E402


def main(argv=None, rasterize=None, device="cuda"):
    import torch
    from PIL import Image

    if rasterize is None:
        from gsplat.rendering import rasterization as rasterize

    import train_gsplat as tg

    parser = argparse.ArgumentParser()
    parser.add_argument("trained")
    parser.add_argument("more", nargs="*")
    parser.add_argument("--data", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--box", default="0.38,0.34,0.62,0.56")
    parser.add_argument("--facing", type=float, default=0.9)
    args = parser.parse_args(argv)
    trained_path, cameras = sf.trained_of(args.trained, args.data)
    picture = lambda stem: torch.from_numpy(np.asarray(Image.open(os.path.join(args.images, stem + ".png")).convert("RGB"), np.float32) / 255).to(device)
    pairs = [pair.split(":") for pair in args.pairs.split(",")]
    height, width = picture(pairs[0][0]).shape[:2]
    camera = next(iter(tg.read_cameras(os.path.join(args.data, "sparse", "0", "cameras.bin")).values()))
    f = camera["fx"] * width / camera["width"]
    K = np.array([[f, 0, camera["cx"] * width / camera["width"]], [0, f, camera["cy"] * height / camera["height"]], [0, 0, 1]])
    x0, y0, x1, y1 = (float(v) for v in args.box.split(","))

    with torch.no_grad():
        splats = {"the trained splat": sf.load_splat(trained_path, device, False)}
        for entry in args.more:
            label, path = entry.split("=", 1)
            splats[label] = sf.load_splat(path, device, False)
        trained = splats["the trained splat"]
        grey = lambda image: image.mean(-1)
        for first, second in pairs:
            A, B = cameras[first], cameras[second]
            depth, alpha = sf.depth_map(trained, A, K, width, height, rasterize)
            _, straight = sf.normals_from_depth(depth, f, K[0, 2], K[1, 2])
            vs, us = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
            chosen = (alpha > 0.9) & (straight >= args.facing) & (us >= x0 * width) & (us < x1 * width) & (vs >= y0 * height) & (vs < y1 * height)
            u, v, z = us[chosen].float(), vs[chosen].float(), depth[chosen]
            in_first = torch.stack([(u - K[0, 2]) / f * z, (v - K[1, 2]) / f * z, z], -1)
            RA, tA = torch.as_tensor(A[:3, :3], dtype=torch.float32, device=device), torch.as_tensor(A[:3, 3], dtype=torch.float32, device=device)
            RB, tB = torch.as_tensor(B[:3, :3], dtype=torch.float32, device=device), torch.as_tensor(B[:3, 3], dtype=torch.float32, device=device)
            world = (in_first - tA) @ RA
            in_second = world @ RB.T + tB
            u2 = (in_second[:, 0] / in_second[:, 2].clamp_min(1e-6) * f + K[0, 2]).round().long()
            v2 = (in_second[:, 1] / in_second[:, 2].clamp_min(1e-6) * f + K[1, 2]).round().long()
            inside = (in_second[:, 2] > 0) & (u2 >= 0) & (u2 < width) & (v2 >= 0) & (v2 < height)
            depth2, _ = sf.depth_map(trained, B, K, width, height, rasterize)
            seen = inside.clone()
            seen[inside] = (depth2[v2[inside], u2[inside]] / in_second[inside, 2] - 1).abs() < 0.02
            # The angle between the two cameras, seen from the subject.
            to_first, to_second = -(RA.T @ tA) - world.mean(0), -(RB.T @ tB) - world.mean(0)
            angle = float(torch.rad2deg(torch.acos(torch.nn.functional.cosine_similarity(to_first, to_second, dim=0).clamp(-1, 1))))
            print(f"=== what frame {first} looks at from the front, seen from frame {second} ({angle:.0f}° round): {int(seen.sum()):,} of {int(chosen.sum()):,} points")
            if int(seen.sum()) < 100:
                print("  too few")
                continue
            a_v, a_u, b_v, b_u = vs[chosen][seen], us[chosen][seen], v2[seen], u2[seen]
            here, there = float(grey(picture(first))[a_v, a_u].mean()), float(grey(picture(second))[b_v, b_u].mean())
            print(f"  the video's frames: {here:.3f} from {first}, {there:.3f} from {second}: × {there / here:.2f}")
            for label, splat in splats.items():
                here = float(grey(sf.shoot(splat, A, K, width, height, rasterize))[a_v, a_u].mean())
                there = float(grey(sf.shoot(splat, B, K, width, height, rasterize))[b_v, b_u].mean())
                print(f"  {label}: {here:.3f} from {first}, {there:.3f} from {second}: × {there / here:.2f}")


if __name__ == "__main__":
    main()
