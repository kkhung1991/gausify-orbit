// The two trainers the host runs: native Brush (the pinned commit with the
// app's patches, on Vulkan) and gsplat (CUDA, host/train_gsplat.py). Command
// lines and the events read back from their output.

import { readdirSync } from "node:fs";
import { join } from "node:path";

/** Brush options the app may not set: where files are written, the viewer. */
const BRUSH_RESERVED = /^(export-|eval-save-to-disk$|rerun|with-viewer$|start-iter$)/;

/**
 * `brush-cli` arguments for a config in Brush's own keys (kebab-case, what
 * `trainConfig` in web/src/pipeline/train-config.ts produces): `null` keeps
 * Brush's default, a list becomes that many values.
 * @param {Record<string, unknown>} config
 */
export function brushArgs(dataset, outDir, config, exportEvery) {
  const args = [dataset];
  for (const [key, value] of Object.entries(config)) {
    if (!/^[a-z][a-z0-9-]*$/.test(key)) throw new Error(`invalid Brush option "${key}"`);
    if (BRUSH_RESERVED.test(key)) throw new Error(`Brush option "${key}" is set by the host`);
    if (value == null) continue;
    const scalar = (v) => {
      if (typeof v === "number" && Number.isFinite(v)) return String(v);
      if (typeof v === "boolean") return String(v);
      throw new Error(`invalid value for Brush option "${key}"`);
    };
    // A list is that many values after the option (clap's num_args), not
    // one comma-joined value: Brush refuses "--background-color 0.5,0.5,0.5".
    args.push(`--${key}`, ...(Array.isArray(value) ? value.map(scalar) : [scalar(value)]));
  }
  args.push("--export-every", String(Math.max(1, Math.round(exportEvery))), "--export-path", outDir, "--export-name", "splat_{iter}.ply");
  return args;
}

/** Brush only prints progress bars on a TTY; these modules log the lines
 *  parsed below. */
export const BRUSH_ENV = { RUST_LOG: "brush_process=info,brush_cli=info,brush_train=info", NO_COLOR: "1" };

/** Drops env_logger's "[2026-10-04T19:51:15Z INFO  module] " prefix. */
function stripLogger(line) {
  if (line.startsWith("[")) {
    const i = line.indexOf("] ");
    if (i >= 0) return line.slice(i + 2);
  }
  return line;
}

/**
 * One line of Brush output → event, or null for noise.
 * @returns {{ t: "step", iter: number, splats?: number } | { t: "eval", iter: number, psnr: number, ssim: number }
 *   | { t: "dataset", train: number, eval: number } | { t: "log", line: string } | null}
 */
export function parseBrushLine(raw) {
  const line = stripLogger(raw.trimEnd());
  if (!line.trim()) return null;
  let m = /Refine iter (\d+), (\d+) splats/.exec(line);
  if (m) return { t: "step", iter: Number(m[1]), splats: Number(m[2]) };
  // From host/brush/progress.patch: refine lines stop once growth does.
  m = /^Step iter (\d+)(?:, (\d+) splats)?/.exec(line);
  if (m) return m[2] ? { t: "step", iter: Number(m[1]), splats: Number(m[2]) } : { t: "step", iter: Number(m[1]) };
  m = /Eval iter (\d+): PSNR ([\d.eE+-]+), ssim ([\d.eE+-]+)/.exec(line);
  if (m) return { t: "eval", iter: Number(m[1]), psnr: Number(m[2]), ssim: Number(m[3]) };
  m = /Loaded dataset with (\d+) training, (\d+) eval views/.exec(line);
  if (m) return { t: "dataset", train: Number(m[1]), eval: Number(m[2]) };
  if (line.includes("load_scene_img") || line.includes("Loaded COLMAP image")) return null;
  return { t: "log", line };
}

/** `splat_<iter>.ply` in a folder, by ascending iteration. Brush zero-pads
 *  the iteration to the total's digits, so the folder is scanned. */
export function listSnapshots(dir) {
  let names = [];
  try {
    names = readdirSync(dir);
  } catch {
    return [];
  }
  return names
    .map((n) => ({ m: /^splat_(\d+)\.ply$/.exec(n), n }))
    .filter((x) => x.m)
    .map((x) => ({ iter: Number(x.m[1]), path: join(dir, x.n) }))
    .sort((a, b) => a.iter - b.iter);
}

/** What train_gsplat.py takes from the app's TrainOptions; the rest is
 *  Brush-only and listed in `gsplatIgnored`. */
const num = (v, def) => (typeof v === "number" && Number.isFinite(v) ? v : def);

/**
 * @param {Record<string, unknown>} o the app's TrainOptions
 * @param {"mcmc" | "classic"} [strategy] how Gaussians are added: a fixed
 *   budget that MCMC fills and rearranges (default), or 3DGS's densification
 * @param {boolean} [refineCameras] let each training camera move a little
 * @param {number} [sharpen] sharpen the training frames first, in percent
 */
export function gsplatArgs(script, dataset, outDir, o, masked, strategy = "mcmc", refineCameras = false, sharpen = 0) {
  const steps = Math.max(1, Math.round(num(o.totalSteps, 7000)));
  const args = [
    script,
    "--data", dataset,
    "--out", outDir,
    "--steps", String(steps),
    "--sh-degree", String(Math.min(3, Math.max(0, Math.round(num(o.shDegree, 1))))),
    "--max-splats", String(Math.max(1000, Math.round(num(o.maxSplats, 2_000_000)))),
    "--max-resolution", String(Math.max(64, Math.round(num(o.maxResolution, 1920)))),
    "--ssim-weight", String(Math.max(0, num(o.ssimWeight, 0.2))),
    "--export-every", String(Math.round(num(o.exportEvery, 0)) || steps),
    "--eval-split-every", String(Math.max(0, Math.round(num(o.evalSplitEvery, 0)))),
  ];
  if (o.lrMean != null) args.push("--lr-mean", String(num(o.lrMean, 1.6e-4)));
  if (o.growthStopIter != null) args.push("--growth-stop-iter", String(Math.round(num(o.growthStopIter, steps / 2))));
  args.push("--strategy", strategy === "classic" ? "default" : "mcmc");
  if (refineCameras === true) args.push("--pose-opt");
  if (masked) args.push("--masked");
  // The training frames sharpened first, in percent (host/train_gsplat.py --sharpen).
  if (num(sharpen, 0) > 0) args.push("--sharpen", String(Math.min(300, Math.round(num(sharpen, 0)))));
  return args;
}

/** host/cutout.py over the project's files: a matte per frame, in masks/. */
export function cutoutArgs(script, data) {
  return [script, join(data, "images"), join(data, "masks")];
}

/** host/cutout.py --alpha: a cutout's training images and its model with
 *  their `.png` names, in `out`, from the project's frames and masks. */
export function alphaArgs(script, data, out) {
  return [script, "--alpha", join(data, "images"), join(data, "masks"), join(out, "images"), "--rename", join(data, "sparse", "0"), join(out, "sparse", "0")];
}

/**
 * host/poses.py over the project's files, writing sparse/0.
 * @param {Record<string, unknown>} o the page's pose settings: `window`
 *   (matched neighbours), `closedLoop`, `masks` (use masks/ to leave the
 *   background out), `maxSide`
 */
export function posesArgs(script, data, o) {
  const args = [script, data, "--window", String(Math.min(64, Math.max(1, Math.round(num(o.window, 8))))), "--max-side", String(Math.min(4096, Math.max(320, Math.round(num(o.maxSide, 1600)))))];
  if (o.closedLoop === false) args.push("--open");
  if (o.masks === true) args.push("--masks", join(data, "masks"));
  return args;
}

/**
 * host/mesh.py over the project's files (sparse/0, splat.ply, optionally
 * masks/), writing mesh/mesh.ply and mesh/mesh.obj.
 * @param {Record<string, unknown>} o `triangles`: how many the mesh is
 *   brought down to
 */
export const SHARP_PRESETS = ["shell", "gradient", "claim"];
/** The fusion's numeric settings: the app's name → [flag, least, most, whole number]. */
const SHARP_SETTINGS = {
  lift: ["--lift", 0, 0.05],
  sideOn: ["--side-on", 0, 0.95],
  beyond: ["--beyond", 0.005, 0.5],
  outside: ["--outside", 0, 1],
  edge: ["--edge", 0, 64, true],
  hidden: ["--hidden", 0, 1],
  spill: ["--spill", 0, 1],
  even: ["--even", 0, 72, true],
  blend: ["--blend", 0, 1],
  facing: ["--facing", 0, 0.99],
  smooth: ["--smooth", 0.001, 0.5],
  layers: ["--layers", 1, 64, true],
  reach: ["--reach", 0, 64, true],
  front: ["--front", 0, 1],
};

/**
 * host/sharp_fuse.py's `stage` over the project's files (images/, masks/,
 * sparse/0, splat.ply), writing sharp/fused.ply: SHARP's detail on the
 * trained splat. Research use only: SHARP's model's licence.
 * @param {Record<string, unknown>} o `preset` (shell, gradient or claim),
 *   `frames` (how many SHARP is run on), `frontFrame` (the frame showing the
 *   subject's front, by name or number), `triangles` (of the mesh SHARP is
 *   wrapped onto) and `settings`: the fusion's own, each one beside a
 *   preset winning over it
 * @param {string} [sharpPython] the Python of SHARP's environment
 */
export function sharpArgs(script, data, o, sharpPython) {
  const args = [script, "stage", data, "--frames", String(Math.min(32, Math.max(1, Math.round(num(o.frames, 8))))), "--triangles", String(Math.min(2_000_000, Math.max(1000, Math.round(num(o.triangles, 200_000)))))];
  const front = typeof o.frontFrame === "number" ? String(Math.round(o.frontFrame)) : o.frontFrame;
  if (typeof front === "string" && /^[\w.-]{1,64}$/.test(front) && !front.startsWith("-")) args.push("--front-frame", front);
  if (SHARP_PRESETS.includes(o.preset)) args.push("--preset", o.preset);
  const s = o.settings && typeof o.settings === "object" ? o.settings : {};
  for (const [key, [flag, least, most, whole]] of Object.entries(SHARP_SETTINGS)) {
    if (typeof s[key] !== "number" || !Number.isFinite(s[key])) continue;
    const v = Math.min(most, Math.max(least, s[key]));
    args.push(flag, String(whole ? Math.round(v) : v));
  }
  if (typeof s.claim === "boolean") args.push(s.claim ? "--claim" : "--no-claim");
  if (typeof s.shine === "boolean") args.push(s.shine ? "--shine" : "--no-shine");
  if (sharpPython) args.push("--sharp-python", sharpPython);
  return args;
}

export function meshArgs(script, data, o) {
  const args = [script, data, "--triangles", String(Math.min(2_000_000, Math.max(1000, Math.round(num(o.triangles, 200_000)))))];
  // How far the surface is calmed, in cells of the mesh's grid (host/mesh.py; its own default without it).
  if (Number.isFinite(Number(o.calm)) && o.calm !== null && o.calm !== "") args.push("--calm", String(Math.min(6, Math.max(0, Number(o.calm)))));
  // false: the splat as it is, not pressed flat first (host/mesh.py does that by itself when the frames are there).
  if (o.flatten === false) args.push("--flatten", "0");
  return args;
}

/** Pose settings of the page that COLMAP on the host doesn't have: reported
 *  in the log instead of silently dropped. */
export function posesIgnored(o) {
  return [o.flatOrbit === true && "Force flat orbit", o.fillMissing === true && "Use every frame (frames COLMAP can't place are left out)"].filter(Boolean);
}

/** Options set in the app that gsplat training doesn't have (they're Brush
 *  patches): reported in the log instead of silently dropped. */
export function gsplatIgnored(o) {
  const on = (v) => typeof v === "number" && v > 0;
  return [
    on(o.depthDistortionWeight) && "Reduce haze (depth distortion)",
    on(o.contribPruneMinViews) && "contribution pruning",
    on(o.opacSolidWeight) && "opacity (solid) regularization",
    on(o.opacBinaryWeight) && "opacity (binary) regularization",
    on(o.volumeRegWeight) && "volume regularization",
  ].filter(Boolean);
}

/** train_gsplat.py prints one JSON object per line; anything else is a log
 *  line (Python warnings, tracebacks). */
export function parseGsplatLine(raw) {
  const line = raw.trimEnd();
  if (!line.trim()) return null;
  if (line.startsWith("{")) {
    try {
      const e = JSON.parse(line);
      if (e && typeof e.t === "string") return e;
    } catch {
      /* a log line that happens to start with a brace */
    }
  }
  return { t: "log", line };
}
