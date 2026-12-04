"""Trains host/train_gsplat.py on a CPU with cpu_raster.py and saves what the
held-out views look like: how the report's before/after pictures were made.
Needs PyTorch and gsplat (its strategies; nothing is rendered with it).

  figs_run.py split <data> <work> [--masks DIR] [--perturb DEG] [--holdout N]
  figs_run.py train <work> <name> [trainer options…]

  python3 scripts/web-bench/synth-orbit.py scene 72 320 240
  python figs_run.py split scene pose --perturb 1.0
  python figs_run.py train pose off --steps 1500 --strategy mcmc --mcmc-cap 10000 --max-splats 10000
  python figs_run.py train pose on  --steps 1500 --strategy mcmc --mcmc-cap 10000 --max-splats 10000 --pose-opt
"""
import json, os, sys, time
HOST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "host")
sys.path.insert(0, HOST); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from PIL import Image
import bench, cpu_raster, smoke_gsplat, train_gsplat as tg
import gsplat.strategy.ops as ops
ops.compute_relocation = smoke_gsplat.compute_relocation
ops.quat_scale_to_covar_preci = smoke_gsplat.quat_scale_to_covar_preci
torch.set_num_threads(int(os.environ.get("THREADS", "2")))

def opt(argv, name, default=None):
    if name in argv:
        i = argv.index(name); v = argv[i + 1]; del argv[i:i + 2]; return v
    return default

cmd, argv = sys.argv[1], sys.argv[2:]
if cmd == "split":
    masks = opt(argv, "--masks"); perturb = float(opt(argv, "--perturb", 0)); holdout = int(opt(argv, "--holdout", 8))
    data, work = argv
    os.makedirs(work, exist_ok=True)
    train_dir, eval_dir, n_train, n_eval = bench.split_dataset(data, work, holdout, masks, perturb, 0.0, 0.0)
    json.dump(dict(train=train_dir, eval=eval_dir, masked=bool(masks), perturb=perturb, n_train=n_train, n_eval=n_eval), open(os.path.join(work, "split.json"), "w"))
    print(n_train, "training views,", n_eval, "held out")
else:
    work, name, *options = argv
    split = json.load(open(os.path.join(work, "split.json")))
    masked = split["masked"]
    out = os.path.join(work, name)
    steps = opt(options, "--steps", "1500"); res = opt(options, "--max-resolution", "320")
    args = ["--data", split["train"], "--out", out, "--steps", steps, "--export-every", steps, "--sh-degree", "1", "--max-resolution", res, *options] + (["--masked"] if masked else [])
    log = open(os.path.join(work, name + ".log"), "w")
    def say(**e):
        log.write(json.dumps(e) + "\n"); log.flush()
        if e.get("t") in ("log", "eval", "done") or (e.get("t") == "step" and e["iter"] % 100 == 0):
            print(name, e, flush=True)
    tg.say = say
    t0 = time.time()
    tg.train(tg.parse_args(args), rasterize=cpu_raster.rasterization, device="cpu")
    seconds = time.time() - t0
    ply = os.path.join(out, f"splat_{steps}.ply")
    views = tg.load_dataset(split["eval"], int(res), masked)
    g = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in bench.read_ply(ply).items()}
    colors = torch.cat([g["sh0"][:, None, :], g["shN"]], dim=1)
    black = torch.zeros(3)
    align = 100 if split["perturb"] > 0 or "--pose-opt" in options else 0
    rows = []
    os.makedirs(os.path.join(work, "renders", name), exist_ok=True)
    for i, v in enumerate(views):
        image, K, w2c0 = torch.from_numpy(v["image"]), torch.from_numpy(v["K"]), torch.from_numpy(v["w2c"])
        h, w = image.shape[:2]
        render = lambda w2c: cpu_raster.rasterization(means=g["means"], quats=g["quats"], scales=torch.exp(g["scales"]), opacities=torch.sigmoid(g["opacities"]), colors=colors, viewmats=w2c[None], Ks=K[None], width=w, height=h, sh_degree=1, backgrounds=black[None] if masked else None)[0][0]
        target = tg.target_over(image, black)
        w2c = bench.fit_camera(render, w2c0, target, align, "cpu") if align else w2c0
        with torch.no_grad():
            psnr = lambda im: float(-10 * torch.log10(torch.mean((im.clamp(0, 1) - target) ** 2).clamp_min(1e-10)))
            posed, fitted = render(w2c0), render(w2c)
            rows.append(dict(view=v.get("name", i), psnr=psnr(fitted), psnr_as_posed=psnr(posed), ssim=float(tg.ssim(fitted.clamp(0, 1).permute(2, 0, 1)[None], target.permute(2, 0, 1)[None]))))
            for tag, im in (("fitted", fitted), ("posed", posed), ("gt", target)):
                Image.fromarray((im.clamp(0, 1).numpy() * 255).round().astype("uint8")).save(os.path.join(work, "renders", name, f"{i:02d}_{tag}.png"))
    mean = lambda k: sum(r[k] for r in rows) / len(rows)
    result = dict(name=name, options=options, steps=int(steps), seconds=seconds, gaussians=int(g["means"].shape[0]), psnr=mean("psnr"), psnr_as_posed=mean("psnr_as_posed"), ssim=mean("ssim"), fitted=bool(align), views=rows)
    json.dump(result, open(os.path.join(work, name + ".json"), "w"), indent=1)
    print("RESULT", name, {k: v for k, v in result.items() if k != "views"}, flush=True)
