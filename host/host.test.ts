// Training host: GPU discovery and scheduling, trainer command lines and
// output parsing, and the HTTP API driven end to end with the stand-in
// trainer (no GPU needed), through the same client the app uses.

import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, before, test } from "node:test";
import type { TrainHost, TrainOptions } from "../src/lib/api.ts";
import { defaultTrainHost, parseRefinedPoses, parseTrainHost, TrainHostClient, TrainHostError, type HostEvent } from "../src/lib/trainhost.ts";
import type { TrainEvents } from "../web/src/brush.ts";
import { cutoutRemote, hostStages, meshRemote, posesRemote, sharpRemote } from "../web/src/host/remote-stages.ts";
import { SHARP_CATEGORIES, SHARP_CHOICES, SHARP_OFF, SHARP_OFF_OVERALL, SHARP_PRESETS, sharpChanged, sharpOverall, sharpRating, sharpSettings, sharpTag } from "../src/lib/sharp.ts";
import { joined, syncFiles, trainRemote, type DatasetFiles, type HostSession } from "../web/src/host/remote-train.ts";
import { writeMeshGlb } from "../web/src/mesh/glb.ts";
import { readMeshPly } from "../web/src/mesh/ply.ts";
import { trainConfig } from "../web/src/pipeline/train-config.ts";
import { replacePoses, rewriteImages } from "../web/src/sfm/colmap.ts";
import { GpuPool, parseNvidiaSmi, pciTag, pinEnv } from "./gpus.mjs";
import { createHost } from "./server.mjs";
import { alphaArgs, brushArgs, cutoutArgs, gsplatArgs, gsplatIgnored, meshArgs, parseBrushLine, parseGsplatLine, posesArgs, posesIgnored, sharpArgs } from "./trainers.mjs";

const SMI = `0, NVIDIA GeForce RTX 4090, GPU-11111111-2222-3333-4444-555555555555, 00000000:01:00.0, 24564, 512
1, NVIDIA GeForce RTX 4090, GPU-66666666-7777-8888-9999-aaaaaaaaaaaa, 00000000:41:00.0, 24564, 3
`;

const OPTIONS: TrainOptions = { totalSteps: 200, shDegree: 1, maxSplats: 500_000, maxResolution: 960, exportEvery: 100, evalSplitEvery: 0, ssimWeight: 0 };

test("nvidia-smi output becomes GPUs in PCI order", () => {
  const gpus = parseNvidiaSmi(SMI);
  assert.equal(gpus.length, 2);
  assert.deepEqual(
    gpus.map((g) => [g.index, g.ordinal, g.name, g.memoryMb]),
    [
      [0, 0, "NVIDIA GeForce RTX 4090", 24564],
      [1, 1, "NVIDIA GeForce RTX 4090", 24564],
    ],
  );
  assert.equal(parseNvidiaSmi("NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.\n").length, 0);
});

test("each kind of trainer is pinned to its own GPU", () => {
  const [g0, g1] = parseNvidiaSmi(SMI);
  assert.equal(pciTag("00000000:41:00.0"), "pci-0000_41_00_0");
  assert.equal(pciTag("garbage"), null);
  // Two identical cards differ by UUID and PCI address, never by name.
  assert.deepEqual(pinEnv("cuda", g1), { CUDA_DEVICE_ORDER: "PCI_BUS_ID", CUDA_VISIBLE_DEVICES: "GPU-66666666-7777-8888-9999-aaaaaaaaaaaa" });
  assert.deepEqual(pinEnv("wgpu", g1), { CUBECL_WGPU_DEFAULT_DEVICE: "DiscreteGpu(1)" });
  assert.deepEqual(pinEnv("vulkan", g0), { DRI_PRIME: "pci-0000_01_00_0", MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE: "1" });
  assert.notDeepEqual(pinEnv("vulkan", g0), pinEnv("vulkan", g1));
  assert.deepEqual(pinEnv("cuda", { ...g0, pseudo: true }), {});
});

test("two GPUs run two jobs at once and queue the third", async () => {
  const pool = new GpuPool(parseNvidiaSmi(SMI));
  const a = await pool.acquire("a", "auto");
  const b = await pool.acquire("b", "auto");
  assert.deepEqual([a.index, b.index], [0, 1]);
  let c: number | null = null;
  void pool.acquire("c", "auto").then((g) => (c = g.index));
  await Promise.resolve();
  assert.equal(c, null);
  assert.equal(pool.position("c"), 0);
  pool.release("b");
  await new Promise((r) => setImmediate(r));
  assert.equal(c, 1);
  assert.throws(() => pool.normalize(7), /no GPU 7/);
});

test("a job waiting for a busy GPU doesn't hold back one that fits a free GPU", async () => {
  const pool = new GpuPool(parseNvidiaSmi(SMI));
  await pool.acquire("a", 0);
  await pool.acquire("b", 1);
  const got: string[] = [];
  const wantsZero = pool.acquire("c", 0).then(() => got.push("c"));
  const wantsAny = pool.acquire("d", "auto").then(() => got.push("d"));
  pool.release("b");
  await wantsAny;
  assert.deepEqual(got, ["d"]);
  // A cancelled wait rejects and leaves the queue.
  const gone = pool.acquire("e", 0);
  pool.release("e");
  await assert.rejects(gone, /cancelled/);
  pool.release("a");
  await wantsZero;
  assert.deepEqual(got, ["d", "c"]);
});

test("the app's training options become a Brush command line", () => {
  const masked = brushArgs("/data", "/out", trainConfig({ ...OPTIONS, depthDistortionWeight: 10 }, true), 100).join(" ");
  assert.ok(masked.startsWith("/data --total-train-iters 200 --sh-degree 1 --max-splats 500000 --max-resolution 960 --ssim-weight 0"));
  assert.ok(masked.includes("--background-color 0.5 0.5 0.5 --background-noise-strength 0.5"));
  assert.ok(masked.includes("--depth-distortion-weight 10") && masked.includes("--geom-reg-crop true"));
  assert.ok(masked.endsWith("--export-every 100 --export-path /out --export-name splat_{iter}.ply"));
  // Evaluation off: Brush crashes on eval-every 0, so neither option is sent.
  assert.ok(!masked.includes("eval"));
  const evaluated = brushArgs("/data", "/out", trainConfig({ ...OPTIONS, evalSplitEvery: 16 }, false), 100).join(" ");
  assert.ok(evaluated.includes("--eval-split-every 16 --eval-every 100") && !evaluated.includes("background"));
  // Where files go is the host's business, whatever the page sends.
  assert.throws(() => brushArgs("/d", "/o", { "export-path": "/etc" }, 1), /set by the host/);
  assert.throws(() => brushArgs("/d", "/o", { "--bad key": 1 }, 1), /invalid Brush option/);
  assert.throws(() => brushArgs("/d", "/o", { "sh-degree": "3; rm -rf /" }, 1), /invalid value/);
});

test("Brush's log lines become events", () => {
  assert.deepEqual(parseBrushLine("[2026-10-04T19:51:20Z INFO  brush_cli] Refine iter 801, 13799 splats."), { t: "step", iter: 801, splats: 13799 });
  assert.deepEqual(parseBrushLine("[2026-10-04T19:51:20Z INFO  brush_cli] Step iter 825, 20412 splats"), { t: "step", iter: 825, splats: 20412 });
  assert.deepEqual(parseBrushLine("Eval iter 1200: PSNR 32.510826, ssim 0.9530626"), { t: "eval", iter: 1200, psnr: 32.510826, ssim: 0.9530626 });
  assert.deepEqual(parseBrushLine("[x INFO  brush_cli] Loaded dataset with 118 training, 8 eval views"), { t: "dataset", train: 118, eval: 8 });
  assert.deepEqual(parseBrushLine("[x WARN  brush_cli] something odd"), { t: "log", line: "something odd" });
  assert.equal(parseBrushLine("   "), null);
});

test("gsplat gets the options it has, and says which it lacks", () => {
  const args = gsplatArgs("train.py", "/data", "/out", { ...OPTIONS, lrMean: 2e-5 }, true).join(" ");
  assert.equal(args, "train.py --data /data --out /out --steps 200 --sh-degree 1 --max-splats 500000 --max-resolution 960 --ssim-weight 0 --export-every 100 --eval-split-every 0 --lr-mean 0.00002 --strategy mcmc --masked");
  // The classic strategy is gsplat's "default"; anything else is MCMC.
  assert.ok(gsplatArgs("train.py", "/data", "/out", OPTIONS, false, "classic").join(" ").endsWith("--strategy default"));
  assert.ok(gsplatArgs("train.py", "/data", "/out", OPTIONS, false, "--oops" as never).join(" ").endsWith("--strategy mcmc"));
  assert.ok(gsplatArgs("train.py", "/data", "/out", OPTIONS, true, "mcmc", true).join(" ").endsWith("--strategy mcmc --pose-opt --masked"));
  assert.ok(!gsplatArgs("train.py", "/data", "/out", OPTIONS, false, "mcmc", "yes" as never).join(" ").includes("--pose-opt"));
  assert.ok(gsplatArgs("train.py", "/data", "/out", OPTIONS, true, "mcmc", false, 100).join(" ").endsWith("--masked --sharpen 100"));
  assert.ok(!gsplatArgs("train.py", "/data", "/out", OPTIONS, true, "mcmc", false, 0).join(" ").includes("--sharpen"));
  assert.ok(!gsplatArgs("train.py", "/data", "/out", OPTIONS, true, "mcmc", false, "100" as never).join(" ").includes("--sharpen"));
  assert.deepEqual(gsplatIgnored({ ...OPTIONS, depthDistortionWeight: 10, opacBinaryWeight: 0.01 }), ["Reduce haze (depth distortion)", "opacity (binary) regularization"]);
  assert.deepEqual(gsplatIgnored(OPTIONS), []);
  assert.deepEqual(parseGsplatLine('{"t": "step", "iter": 10, "splats": 5}'), { t: "step", iter: 10, splats: 5 });
  assert.deepEqual(parseGsplatLine("Traceback (most recent call last):"), { t: "log", line: "Traceback (most recent call last):" });
});

test("the cutout and the poses become command lines over the project's files", () => {
  assert.deepEqual(cutoutArgs("cutout.py", "/w/files"), ["cutout.py", "/w/files/images", "/w/files/masks"]);
  assert.deepEqual(posesArgs("poses.py", "/w/files", { window: 20, closedLoop: true, masks: true }), ["poses.py", "/w/files", "--window", "20", "--max-side", "1600", "--masks", "/w/files/masks"]);
  assert.deepEqual(posesArgs("poses.py", "/w/files", { window: 500, closedLoop: false }), ["poses.py", "/w/files", "--window", "64", "--max-side", "1600", "--open"]);
  assert.deepEqual(posesArgs("poses.py", "/w/files", {}).slice(2, 4), ["--window", "8"]);
  assert.deepEqual(alphaArgs("cutout.py", "/w/files", "/w/job/alpha"), ["cutout.py", "--alpha", "/w/files/images", "/w/files/masks", "/w/job/alpha/images", "--rename", "/w/files/sparse/0", "/w/job/alpha/sparse/0"]);
  assert.deepEqual(posesIgnored({ flatOrbit: true, fillMissing: false }), ["Force flat orbit"]);
  assert.deepEqual(posesIgnored({}), []);
  assert.deepEqual(meshArgs("mesh.py", "/w/files", { triangles: 50_000 }), ["mesh.py", "/w/files", "--triangles", "50000"]);
  assert.deepEqual(meshArgs("mesh.py", "/w/files", {}).slice(2), ["--triangles", "200000"]);
  assert.deepEqual(meshArgs("mesh.py", "/w/files", { triangles: 5 }).slice(2), ["--triangles", "1000"]);
  assert.deepEqual(meshArgs("mesh.py", "/w/files", { calm: 3 }).slice(2), ["--triangles", "200000", "--calm", "3"]);
  assert.deepEqual(meshArgs("mesh.py", "/w/files", { calm: 40 }).slice(4), ["--calm", "6"]);
  assert.deepEqual(meshArgs("mesh.py", "/w/files", { calm: "" }).slice(2), ["--triangles", "200000"]);
  // SHARP's detail: the stage's own choices, then the fusion's settings, each within its range.
  assert.deepEqual(sharpArgs("sharp_fuse.py", "/w/files", {}), ["sharp_fuse.py", "stage", "/w/files", "--frames", "8", "--triangles", "200000"]);
  assert.deepEqual(
    sharpArgs("sharp_fuse.py", "/w/files", { preset: "claim", frames: 16, frontFrame: "00031", settings: { facing: 0.9, lift: 9, edge: 2.6, even: 35.6, claim: false, nonsense: 1, blend: "wide" } }, "/sharp/python").slice(3),
    ["--frames", "16", "--triangles", "200000", "--front-frame", "00031", "--preset", "claim", "--lift", "0.05", "--edge", "3", "--even", "36", "--facing", "0.9", "--no-claim", "--sharp-python", "/sharp/python"],
  );
  assert.deepEqual(sharpArgs("s", "/w", { preset: "rm -rf", frames: 999, frontFrame: "--out", settings: { claim: true } }).slice(3), ["--frames", "32", "--triangles", "200000", "--claim"]);
  assert.deepEqual(sharpArgs("s", "/w", { preset: "gradient", frames: 8, settings: { shine: false, tone: 0.1 } }).slice(3), ["--frames", "8", "--triangles", "200000", "--preset", "gradient", "--no-shine"]);
  assert.deepEqual(sharpArgs("s", "/w", { frames: 0, frontFrame: 12 }).slice(3), ["--frames", "1", "--triangles", "200000", "--front-frame", "12"]);
});

test("the stored setting survives bad data", () => {
  assert.equal(parseTrainHost({ gsplatSharpen: 100 }).gsplatSharpen, 100);
  assert.equal(parseTrainHost({ gsplatSharpen: 0 }).gsplatSharpen, 0, "off stays off");
  assert.equal(parseTrainHost({ gsplatSharpen: 150 }).gsplatSharpen, 150);
  assert.equal(parseTrainHost({ gsplatSharpen: 70 }).gsplatSharpen, 100, "a strength that is not offered: the default");
  assert.equal(parseTrainHost({ gsplatSharpen: "100" }).gsplatSharpen, 100);
  assert.equal(parseTrainHost({}).gsplatSharpen, 100, "a setting saved before there was sharpening: the default, Normal");
  assert.deepEqual(parseTrainHost(null), { backend: "browser", url: "http://localhost:1441", token: "", gpu: "auto", gsplatStrategy: "mcmc", gsplatRefineCameras: true, gsplatSharpen: 100, hostStages: false });
  assert.equal(parseTrainHost({ gsplatRefineCameras: false }).gsplatRefineCameras, false);
  assert.deepEqual(parseTrainHost({ backend: "gsplat", url: "gpu-box:1441", gpu: 1, token: "s3", gsplatStrategy: "classic", gsplatRefineCameras: true }), { backend: "gsplat", url: "gpu-box:1441", token: "s3", gpu: 1, gsplatStrategy: "classic", gsplatRefineCameras: true, gsplatSharpen: 100, hostStages: false });
  assert.equal(parseTrainHost({ gsplatStrategy: "fastest" }).gsplatStrategy, "mcmc");
  assert.equal(parseTrainHost({ backend: "metal", gpu: -1 }).backend, "browser");
  assert.equal(parseTrainHost({ gpu: 1.5 }).gpu, "auto");
  assert.equal(parseTrainHost({ hostStages: true }).hostStages, true);
  assert.equal(parseTrainHost({ hostStages: "yes" }).hostStages, false);
});

// ---------- the HTTP API, with the stand-in trainer ----------

const work = mkdtempSync(join(tmpdir(), "gausify-host-test-"));
let host: Awaited<ReturnType<typeof createHost>>;
let url = "";
const TOKEN = "s3cret";

before(async () => {
  process.env.FAKE_STEP_MS = "5";
  host = await createHost({ gpus: parseNvidiaSmi(SMI), work, fake: true, token: TOKEN, brush: join(work, "no-brush"), python: join(work, "no-python") });
  await new Promise<void>((r) => host.server.listen(0, "127.0.0.1", r));
  url = `http://127.0.0.1:${(host.server.address() as AddressInfo).port}`;
});

after(async () => {
  await host.close();
  rmSync(work, { recursive: true, force: true });
});

const bytes = (s: string) => new Blob([s]);
const dataset = (images = 3): DatasetFiles => {
  const files = new Map<string, Blob>([
    ["sparse/0/cameras.bin", bytes("c")],
    ["sparse/0/images.bin", bytes("i")],
    ["sparse/0/points3D.bin", bytes("p")],
    ...Array.from({ length: images }, (_, i) => [`images/${String(i).padStart(5, "0")}.jpg`, bytes("jpg")] as [string, Blob]),
  ]);
  return { list: async () => [...files.keys()], read: async (p) => files.get(p)! };
};

function recorder() {
  const seen = { status: [] as string[], steps: [] as number[], snapshots: [] as number[], log: [] as string[], dataset: null as number | null };
  const ev: TrainEvents = {
    status: (m) => seen.status.push(m.key),
    dataset: (n) => (seen.dataset = n),
    step: (iter) => seen.steps.push(iter),
    eval: () => {},
    snapshot: (iter, ply) => {
      assert.equal(new TextDecoder().decode(ply.subarray(0, 4)), "ply\n");
      seen.snapshots.push(iter);
    },
    log: (l) => seen.log.push(l),
  };
  return { seen, ev };
}

const fake = (gpu: TrainHost["gpu"] = "auto") => ({ backend: "fake", url, token: TOKEN, gpu }) as unknown as TrainHost;

test("the host reports its GPUs and which trainers are installed", async () => {
  const info = await new TrainHostClient({ url, token: TOKEN }).info();
  assert.deepEqual(info.gpus.map((g) => [g.index, g.name, g.jobs]), [[0, "NVIDIA GeForce RTX 4090", 0], [1, "NVIDIA GeForce RTX 4090", 0]]);
  assert.equal(info.backends.fake.ok, true);
  assert.equal(info.backends.brush.ok, false);
  assert.match(info.backends.brush.detail, /pnpm host:brush/);
  assert.equal(info.backends.gsplat.ok, false);
  assert.equal(info.abandonAfterS, 600);
  // No Python here: the stand-ins answer for the stages.
  assert.deepEqual(Object.keys(info.stages ?? {}).sort(), ["alpha", "cutout", "mesh", "poses", "sharp"]);
  assert.ok(info.stages?.cutout?.ok && info.stages.poses?.ok && info.stages.mesh?.ok && info.stages.sharp?.ok);
  assert.deepEqual(await hostStages(fake(), new AbortController().signal), info.stages);
  assert.equal(await hostStages({ ...fake(), url: "http://127.0.0.1:1" }, new AbortController().signal), null);
});

test("a wrong token, a wrong address and a non-host are told apart", async () => {
  const reason = (p: Promise<unknown>) => p.then(() => "ok", (e) => (e instanceof TrainHostError ? e.reason : String(e)));
  assert.equal(await reason(new TrainHostClient({ url, token: "nope" }).info()), "auth");
  assert.equal(await reason(new TrainHostClient({ url, token: "" }).info()), "auth");
  assert.equal(await reason(new TrainHostClient({ url: "http://127.0.0.1:1", token: "" }).info()), "network");
  assert.equal(await reason(new TrainHostClient({ url: `${url}/nothing-here`, token: TOKEN }).info()), "http");
});

test("training on the host: upload, progress, previews and the final splat", async () => {
  const { seen, ev } = recorder();
  const { ply, poses } = await trainRemote(dataset(), OPTIONS, false, fake(), ev, new AbortController().signal);
  assert.equal(new TextDecoder().decode(ply.subarray(0, 4)), "ply\n");
  assert.ok(ply.length > 3000);
  // This trainer refined no cameras.
  assert.deepEqual(poses, []);
  assert.deepEqual(seen.status.slice(0, 2), ["train.hostConnecting", "train.hostUploading"]);
  assert.equal(seen.status.at(-1), "train.hostDownloading");
  assert.equal(seen.dataset, 3);
  assert.equal(seen.steps.at(-1), 200);
  assert.ok(seen.steps.length >= 2 && seen.steps.every((s, i) => i === 0 || s >= seen.steps[i - 1]));
  assert.ok(seen.log.some((l) => /on GPU 0 \(NVIDIA GeForce RTX 4090\)/.test(l)));
  // The job and its files are gone from the host once the splat is fetched.
  await new Promise((r) => setTimeout(r, 100));
  assert.equal(host.jobs.size, 0);
  assert.equal(host.pool.jobsOn(0).length + host.pool.jobsOn(1).length, 0);
});

test("cameras the trainer refined come back with the splat", async () => {
  process.env.FAKE_POSES = "1";
  try {
    const { ply, poses } = await trainRemote(dataset(4), OPTIONS, false, fake(), recorder().ev, new AbortController().signal);
    assert.ok(ply.length > 3000);
    assert.deepEqual(poses.map((p) => p.name), ["00000.jpg", "00001.jpg", "00002.jpg", "00003.jpg"]);
    assert.deepEqual(poses[2], { name: "00002.jpg", q: [1, 0, 0, 0], t: [2, 2, 3] });
  } finally {
    delete process.env.FAKE_POSES;
  }
});

test("only well-formed cameras from the host are accepted", () => {
  const good = { name: "a.png", q: [2, 0, 0, 0.001], t: [1, 2, 3] };
  const parsed = parseRefinedPoses({ images: [good, { name: "b.png", q: [0, 0, 0, 0], t: [0, 0, 0] }, { name: "c.png", q: [1, 0, 0], t: [0, 0, 0] }, { name: 5, q: [1, 0, 0, 0], t: [0, 0, 0] }, { name: "d.png", q: [1, 0, 0, 0], t: [0, NaN, 0] }, null] });
  assert.equal(parsed.length, 0, "a quaternion that isn't one is refused, however close the rest");
  const one = parseRefinedPoses({ images: [{ name: "a.png", q: [0.9999, 0.01, 0, 0], t: [1, 2, 3] }, "junk"] });
  assert.equal(one.length, 1);
  assert.ok(Math.abs(Math.hypot(...one[0].q) - 1) < 1e-12);
  assert.deepEqual(parseRefinedPoses(null), []);
  assert.deepEqual(parseRefinedPoses({ images: "x" }), []);
});

/** images.bin with the given names, each camera at the identity pose with
 *  its index as x translation, and `points` 2D observations. */
function imagesBin(names: string[], points = 2): ArrayBuffer {
  const parts: Uint8Array[] = [];
  const count = new Uint8Array(8);
  new DataView(count.buffer).setBigUint64(0, BigInt(names.length), true);
  parts.push(count);
  names.forEach((name, i) => {
    const head = new Uint8Array(64);
    const v = new DataView(head.buffer);
    v.setUint32(0, i + 1, true);
    [1, 0, 0, 0, i, 0, 0].forEach((x, k) => v.setFloat64(4 + 8 * k, x, true));
    v.setUint32(60, 1, true);
    const tail = new Uint8Array(8 + 24 * points);
    new DataView(tail.buffer).setBigUint64(0, BigInt(points), true);
    tail.fill(7, 8);
    parts.push(head, new TextEncoder().encode(name), new Uint8Array(1), tail);
  });
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let o = 0;
  for (const p of parts) (out.set(p, o), (o += p.length));
  return out.buffer;
}

test("refined cameras replace the project's, by image name whatever its extension", async () => {
  const before = imagesBin(["00000.jpg", "00001.jpg", "00002.jpg"]);
  const half = Math.SQRT1_2;
  const { blob, moved, meanDegrees } = replacePoses(before, [
    { name: "00001.png", q: [half, 0, half, 0], t: [9, 8, 7] }, // from the masked dataset: .png
    { name: "99999.png", q: [1, 0, 0, 0], t: [0, 0, 0] }, // not in this project
  ]);
  assert.equal(moved, 1);
  assert.ok(Math.abs(meanDegrees - 90) < 1e-9);
  const after = await blob.arrayBuffer();
  assert.equal(after.byteLength, before.byteLength);
  const seen: [string, number[], number[]][] = [];
  rewriteImages(after, (r) => (seen.push([r.name, r.q, r.t]), r));
  assert.deepEqual(seen, [
    ["00000.jpg", [1, 0, 0, 0], [0, 0, 0]],
    ["00001.jpg", [half, 0, half, 0], [9, 8, 7]],
    ["00002.jpg", [1, 0, 0, 0], [2, 0, 0]],
  ]);
  // Everything but that camera's pose is byte for byte what it was.
  const a = new Uint8Array(before), b = new Uint8Array(after);
  const differing = [...a.keys()].filter((i) => a[i] !== b[i]);
  const second = 8 + (64 + 10 + 8 + 48) + 4;
  assert.ok(differing.length > 0 && differing.every((i) => i >= second && i < second + 56));
});

test("two jobs train at the same time, one on each GPU", async () => {
  const runs = [recorder(), recorder()];
  const longer = { ...OPTIONS, totalSteps: 600, exportEvery: 600 };
  const both = Promise.all(runs.map((r) => trainRemote(dataset(), longer, false, fake(), r.ev, new AbortController().signal)));
  // Sampled while they run: both GPUs busy at once.
  let together = false;
  const watch = setInterval(() => (together ||= host.pool.jobsOn(0).length === 1 && host.pool.jobsOn(1).length === 1), 5);
  await both;
  clearInterval(watch);
  assert.ok(together, "both GPUs had a job at the same moment");
  const used = runs.map((r) => /on GPU (\d)/.exec(r.seen.log.find((l) => l.includes("on GPU"))!)![1]).sort();
  assert.deepEqual(used, ["0", "1"]);
});

test("a third job waits in the queue for a GPU", async () => {
  const runs = [recorder(), recorder(), recorder()];
  const longer = { ...OPTIONS, totalSteps: 400, exportEvery: 400 };
  await Promise.all(runs.map((r) => trainRemote(dataset(), longer, false, fake(), r.ev, new AbortController().signal)));
  assert.equal(runs.filter((r) => r.seen.status.includes("train.hostQueued")).length, 1);
  assert.ok(runs.every((r) => r.seen.steps.at(-1) === 400));
});

test("cancelling stops the trainer and frees the GPU", async () => {
  const ctl = new AbortController();
  const { ev, seen } = recorder();
  const run = trainRemote(dataset(), { ...OPTIONS, totalSteps: 100_000 }, false, fake(1), { ...ev, step: (i, s) => (ev.step(i, s), ctl.abort()) }, ctl.signal);
  await assert.rejects(run, { name: "AbortError" });
  assert.ok(seen.steps.length >= 1);
  await new Promise((r) => setTimeout(r, 300));
  assert.equal(host.jobs.size, 0);
  assert.equal(host.pool.jobsOn(1).length, 0);
});

/** A client whose connection is down for some event requests after the first. */
class Flaky extends TrainHostClient {
  asked = 0;
  down: number;
  constructor(down: number) {
    super({ url, token: TOKEN });
    this.down = down;
  }
  override async events(id: string, from: number, signal?: AbortSignal): Promise<{ events: HostEvent[]; next: number }> {
    if (++this.asked > 1 && this.down-- > 0) throw new TrainHostError("network", "offline");
    return super.events(id, from, signal);
  }
}

test("a connection that drops and comes back picks the training up", async () => {
  const { seen, ev } = recorder();
  const { ply } = await trainRemote(dataset(), OPTIONS, false, fake(), ev, new AbortController().signal, new Flaky(2));
  assert.equal(new TextDecoder().decode(ply.subarray(0, 4)), "ply\n");
  assert.equal(seen.steps.at(-1), OPTIONS.totalSteps);
  assert.ok(seen.log.some((l) => /lost the connection to the host; the training goes on there, retrying for 10 minutes/.test(l)), seen.log.join("\n"));
  assert.ok(seen.log.some((l) => /connected to the host again after \d+ s/.test(l)));
});

test("a connection that stays down ends the run and frees the GPU", async () => {
  const { seen, ev } = recorder();
  const run = trainRemote(dataset(), { ...OPTIONS, totalSteps: 100_000 }, false, fake(1), ev, new AbortController().signal, new Flaky(Infinity), 500);
  await assert.rejects(run, /connection to the training host was lost for 1 s/);
  assert.equal(seen.log.filter((l) => /lost the connection/.test(l)).length, 1);
  for (let i = 0; i < 100 && host.pool.jobsOn(1).length; i++) await new Promise((r) => setTimeout(r, 20));
  assert.equal(host.pool.jobsOn(1).length, 0);
});

// ---------- cutout and poses on the host ----------

const frames = (n = 3, tag = ""): DatasetFiles => {
  const files = new Map(Array.from({ length: n }, (_, i) => [`${String(i).padStart(5, "0")}.jpg`, bytes(`frame ${i}${tag}`)] as [string, Blob]));
  return { list: async () => [...files.keys()], read: async (p) => files.get(p)! };
};
const blobs = (list: { name: string; data: Blob }[]): DatasetFiles => ({ list: async () => list.map((f) => f.name), read: async (p) => list.find((f) => f.name === p)!.data });
const stageReport = () => {
  const seen = { log: [] as string[], keys: [] as string[] };
  return { seen, rep: { log: (l: string) => void seen.log.push(l), progress: (_: number, m: { key: string }) => void seen.keys.push(m.key) } };
};
/** A client that counts what it uploads. */
class Counting extends TrainHostClient {
  sent: string[] = [];
  constructor() {
    super({ url, token: TOKEN });
  }
  override async upload(id: string, path: string, data: Blob, signal?: AbortSignal): Promise<void> {
    this.sent.push(path);
    return super.upload(id, path, data, signal);
  }
}
const none = () => new AbortController().signal;

test("cutout, poses and training on the host, with the frames uploaded once", async () => {
  const session: HostSession = {};
  const client = new Counting();
  const cut = stageReport();
  const { stats, masks } = await cutoutRemote(frames(4), fake(), session, cut.rep, none(), client);
  assert.deepEqual(client.sent.sort(), ["images/00000.jpg", "images/00001.jpg", "images/00002.jpg", "images/00003.jpg"]);
  assert.deepEqual(masks.map((m) => m.name), ["00000.png", "00001.png", "00002.png", "00003.png"]);
  assert.equal(await masks[2].data.text(), "mask of 00002.jpg");
  assert.deepEqual(stats, { count: 4, noSubject: 0, meanCoverage: 0.25, backend: "stand-in · host", keyColor: null });
  assert.ok(cut.seen.keys.includes("host.uploading") && cut.seen.keys.includes("masks.cutting") && cut.seen.keys.includes("host.downloading"), cut.seen.keys.join());
  const cutJob = session.job!;

  // The poses run on the same files: nothing goes up again, masks included.
  client.sent = [];
  const pose = stageReport();
  const posed = await posesRemote(frames(4), blobs(masks), { window: 20, closedLoop: true, flatOrbit: true }, fake(), session, pose.rep, none(), client);
  assert.deepEqual(client.sent, []);
  assert.ok(pose.seen.log.some((l) => /4 files were on the host already|8 files were on the host already/.test(l)), pose.seen.log.join("\n"));
  assert.deepEqual(Object.keys(posed.files).sort(), ["cameras.bin", "images.bin", "points3D.bin"]);
  assert.equal(await posed.files["images.bin"].text(), "images.bin for 4 images");
  assert.deepEqual(posed.stats, { registered: 4, total: 4, points: 1000, reprojectionError: 0.5, mapper: "stand-in · host", inferred: 0, refined: 0 });
  assert.ok(pose.seen.log.some((l) => /not available with COLMAP on the host, ignored: Force flat orbit/.test(l)));
  assert.ok(pose.seen.keys.includes("poses.webFeaturesN") && pose.seen.keys.includes("poses.webRegistered"));
  // The job before handed its files over and is gone.
  assert.notEqual(session.job, cutJob);
  for (let i = 0; i < 100 && host.jobs.has(cutJob); i++) await new Promise((r) => setTimeout(r, 10));
  assert.ok(!host.jobs.has(cutJob));
  assert.equal(host.spaces.size, 1);

  // Training: the model as the project has it now (the pose check may have
  // changed it) and the masks; the frames are there.
  client.sent = [];
  const model = blobs([
    { name: "sparse/0/cameras.bin", data: posed.files["cameras.bin"] },
    { name: "sparse/0/images.bin", data: bytes("images.bin after the pose check") },
    { name: "sparse/0/points3D.bin", data: posed.files["points3D.bin"] },
  ]);
  const all = joined([
    { prefix: "", files: joined([{ prefix: "images/", files: frames(4) }, { prefix: "", files: model }]) },
    { prefix: "masks/", files: blobs(masks) },
  ]);
  const { seen, ev } = recorder();
  const { ply } = await trainRemote(all, OPTIONS, true, fake(), ev, none(), client, undefined, { session, alphaFromMasks: true });
  assert.equal(new TextDecoder().decode(ply.subarray(0, 4)), "ply\n");
  assert.deepEqual(client.sent, ["sparse/0/images.bin"]);
  assert.ok(seen.log.some((l) => /10 files were on the host already, 1 uploaded/.test(l)), seen.log.join("\n"));
  // The training job stays, holding the files for a next run.
  assert.ok(host.jobs.has(session.job!));
  assert.equal(host.spaces.size, 1);
  const files = host.spaces.get(session.workspace!)!.dir;
  await client.remove(session.job!);
  assert.equal(host.spaces.size, 0);
  assert.ok(!existsSync(files));
});

test("a mesh of the trained splat on the host: splat, cameras and masks up, the mesh back", async () => {
  const session: HostSession = {};
  const client = new Counting();
  const model = blobs(["cameras.bin", "images.bin", "points3D.bin"].map((name) => ({ name, data: bytes(name) })));
  const masks = blobs([0, 1].map((i) => ({ name: `0000${i}.png`, data: bytes(`mask ${i}`) })));
  const made = stageReport();
  const { ply, stats } = await meshRemote(bytes("ply\nthe trained splat"), model, masks, 50_000, fake(), session, made.rep, none(), client);
  assert.deepEqual(client.sent.sort(), ["masks/00000.png", "masks/00001.png", "sparse/0/cameras.bin", "sparse/0/images.bin", "sparse/0/points3D.bin", "splat.ply"]);
  assert.ok(made.seen.log.some((l) => /21 bytes of splat, 2 masks/.test(l)), made.seen.log.join("\n"));
  assert.ok(made.seen.keys.includes("mesh.depth") && made.seen.keys.includes("mesh.extracting") && made.seen.keys.includes("mesh.writing") && made.seen.keys.includes("host.downloading"), made.seen.keys.join());
  assert.deepEqual({ ...stats, seconds: 0 }, { vertices: 4, triangles: 4, frames: 2, openEdges: 0, backend: "stand-in · host", seconds: 0 });
  // What came back is a mesh the app reads, and writes as a .glb.
  const mesh = readMeshPly(new Uint8Array(await ply.arrayBuffer()));
  assert.deepEqual([...mesh.positions.subarray(0, 6)], [1, 1, 1, 1, -1, -1]);
  assert.deepEqual([...mesh.indices], [0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2]);
  assert.ok(Math.abs(mesh.normals[0] - 1 / Math.sqrt(3)) < 1e-6);
  assert.deepEqual([...mesh.colors.subarray(3, 6)].map((c) => Math.round(c * 255)), [255, 128, 64]);
  const glb = writeMeshGlb(mesh, [0, 0, 1]);
  assert.equal(new TextDecoder().decode(glb.subarray(0, 4)), "glTF");

  // Again without masks, fewer triangles: only what changed moves, and the
  // masks of before leave the host.
  client.sent = [];
  const again = stageReport();
  await meshRemote(bytes("ply\nthe trained splat"), model, null, 20_000, fake(), session, again.rep, none(), client);
  assert.deepEqual(client.sent, []);
  assert.ok(again.seen.log.some((l) => /21 bytes of splat, 0 masks/.test(l)), again.seen.log.join("\n"));

  // With the project's frames, which the host presses the splat flat by
  // first: they go up once, and the step is reported.
  client.sent = [];
  const flat = stageReport();
  await meshRemote(bytes("ply\nthe trained splat"), model, null, 20_000, fake(), session, flat.rep, none(), client, undefined, blobs([0, 1].map((i) => ({ name: `0000${i}.jpg`, data: bytes(`frame ${i}`) }))));
  assert.deepEqual(client.sent.sort(), ["images/00000.jpg", "images/00001.jpg"]);
  assert.ok(flat.seen.log.some((l) => /2 frames to press it flat by/.test(l)), flat.seen.log.join("\n"));
  assert.ok(flat.seen.keys.includes("mesh.fineTune") && flat.seen.keys.includes("mesh.depth"), flat.seen.keys.join());
  await client.remove(session.job!);
});

test("a mesh job needs the cameras and the trained splat, and a host that builds meshes", async () => {
  const client = new TrainHostClient({ url, token: TOKEN });
  const { id } = await client.openJob({ kind: "mesh", backend: "fake", gpu: "auto", masked: false, options: { triangles: 1000 }, brushConfig: {} });
  await client.upload(id, "sparse/0/images.bin", bytes("i"));
  await assert.rejects(client.start(id), /no splat\.ply/);
  await client.remove(id);
  const older = new (class extends TrainHostClient {
    override async info(signal?: AbortSignal) {
      const info = await super.info(signal);
      return { ...info, stages: { cutout: info.stages!.cutout } };
    }
  })({ url, token: TOKEN });
  await assert.rejects(meshRemote(bytes("ply"), blobs([]), null, 1000, fake(), {}, stageReport().rep, none(), older), /from before it could build meshes/);
  process.env.FAKE_FAIL = "1";
  try {
    const model = blobs(["cameras.bin", "images.bin"].map((name) => ({ name, data: bytes(name) })));
    const session: HostSession = {};
    await assert.rejects(meshRemote(bytes("ply"), model, null, 1000, fake(), session, stageReport().rep, none()), /mesh on the host failed: .*exited with code 1[\s\S]*CUDA out of memory/);
    await client.remove(session.job!);
  } finally {
    delete process.env.FAKE_FAIL;
  }
});

test("SHARP's detail on the host: frames, masks, cameras and splat up, the fused splat back", async () => {
  const session: HostSession = {};
  const client = new Counting();
  const frames = blobs([0, 1, 2, 3, 4, 5].map((i) => ({ name: `0000${i}.jpg`, data: bytes(`frame ${i}`) })));
  const masks = blobs([0, 1, 2, 3, 4, 5].map((i) => ({ name: `0000${i}.png`, data: bytes(`mask ${i}`) })));
  const model = blobs(["cameras.bin", "images.bin", "points3D.bin"].map((name) => ({ name, data: bytes(name) })));
  const made = stageReport();
  // The third frame shows the front; one setting is the preset's own and isn't sent, one is changed.
  const detail = { preset: "gradient" as const, frames: 3, frontFrame: 3, settings: { facing: 0.5, lift: 0.004 } };
  const { ply, stats } = await sharpRemote(bytes("ply\nthe trained splat"), frames, model, masks, detail, fake(), session, made.rep, none(), client);
  assert.equal(client.sent.length, 1 + 6 + 3 + 6);
  assert.equal(await ply.text(), "ply\nthe trained splat\n+ SHARP: gradient, 00002 00004 00000");
  assert.deepEqual({ ...stats, seconds: 0 }, { preset: "gradient", frames: ["00002", "00004", "00000"], sharp: 3000, trained: 5000, gaussians: 8000, backend: "stand-in · host", seconds: 0 });
  for (const key of ["sharp.predicting", "sharp.mesh", "sharp.fusing", "sharp.writing", "host.downloading"]) assert.ok(made.seen.keys.includes(key), `${key} in ${made.seen.keys.join()}`);
  const files = [...host.spaces.values()][0].dir;
  const job = [...host.jobs.values()].find((j) => j.kind === "sharp")!;
  assert.deepEqual(job.options, { preset: "gradient", frames: 3, frontFrame: "00002", settings: { facing: 0.5 } });
  assert.ok(existsSync(join(files, "sharp", "fused.ply")));

  // Another preset on the same project: nothing is uploaded again, and what the host kept in sharp/ stays.
  client.sent = [];
  const again = await sharpRemote(bytes("ply\nthe trained splat"), frames, model, masks, { preset: "shell", frames: 1, frontFrame: 99, settings: {} }, fake(), session, stageReport().rep, none(), client);
  assert.deepEqual(client.sent, []);
  assert.deepEqual(again.stats.frames, ["00005"]);
  await client.remove(session.job!);
});

test("a sharp job needs the splat, the masks and the frames, and a host with SHARP", async () => {
  const client = new TrainHostClient({ url, token: TOKEN });
  const { id } = await client.openJob({ kind: "sharp", backend: "fake", gpu: "auto", masked: false, options: { preset: "gradient", frames: 8 }, brushConfig: {} });
  await client.upload(id, "sparse/0/images.bin", bytes("i"));
  await assert.rejects(client.start(id), /no splat\.ply/);
  await client.upload(id, "splat.ply", bytes("ply"));
  await assert.rejects(client.start(id), /no masks/);
  await client.upload(id, "masks/00000.png", bytes("m"));
  await assert.rejects(client.start(id), /no images/);
  await client.remove(id);
  const older = new (class extends TrainHostClient {
    override async info(signal?: AbortSignal) {
      const info = await super.info(signal);
      return { ...info, stages: { cutout: info.stages!.cutout, mesh: info.stages!.mesh } };
    }
  })({ url, token: TOKEN });
  const none6 = blobs([]);
  await assert.rejects(sharpRemote(bytes("ply"), none6, none6, none6, { preset: "shell", frames: 1, frontFrame: 1, settings: {} }, fake(), {}, stageReport().rep, none(), older), /from before it could add SHARP's detail/);
  const without = new (class extends TrainHostClient {
    override async info(signal?: AbortSignal) {
      const info = await super.info(signal);
      return { ...info, stages: { ...info.stages, sharp: { ok: false, detail: 'SHARP isn\'t installed here: run "pnpm host:setup --sharp"' } } };
    }
  })({ url, token: TOKEN });
  await assert.rejects(sharpRemote(bytes("ply"), none6, none6, none6, { preset: "shell", frames: 1, frontFrame: 1, settings: {} }, fake(), {}, stageReport().rep, none(), without), /can't add SHARP's detail yet: SHARP isn't installed here/);
  process.env.FAKE_FAIL = "1";
  try {
    const frames = blobs([0, 1].map((i) => ({ name: `0000${i}.jpg`, data: bytes(`frame ${i}`) })));
    const masks = blobs([0, 1].map((i) => ({ name: `0000${i}.png`, data: bytes(`mask ${i}`) })));
    const session: HostSession = {};
    await assert.rejects(sharpRemote(bytes("ply"), frames, blobs([{ name: "images.bin", data: bytes("i") }]), masks, { preset: "gradient", frames: 2, frontFrame: 1, settings: {} }, fake(), session, stageReport().rep, none()), /sharp on the host failed: .*exited with code 1[\s\S]*CUDA out of memory/);
    await client.remove(session.job!);
  } finally {
    delete process.env.FAKE_FAIL;
  }
});

test("SHARP's presets: what is sent is only what differs from the preset", () => {
  assert.deepEqual(sharpChanged({ preset: "gradient", settings: { facing: 0.9, blend: 0.2, claim: false } }), { blend: 0.2 });
  assert.equal(sharpSettings({ preset: "claim", settings: { facing: 0.5 } }).facing, 0.5);
  assert.deepEqual(sharpChanged({ preset: "claim", settings: { facing: 0.7 } }), { facing: 0.7 });
  assert.equal(sharpSettings({ preset: "claim", settings: {} }).claim, true);
  assert.equal(sharpSettings({ preset: "gradient", settings: {} }).shine, true);
  assert.equal(sharpSettings({ preset: "shell", settings: {} }).shine, false);
  assert.deepEqual(sharpChanged({ preset: "gradient", settings: { shine: false } }), { shine: false });
  assert.equal(SHARP_PRESETS.shell.blend, 0);
  assert.equal(sharpTag({ preset: "gradient", frames: 8, frontFrame: 1, settings: {} }), "sharp-gradient-8f");
  assert.equal(sharpTag({ preset: "gradient", frames: 16, frontFrame: 1, settings: { facing: 0.7 } }), "sharp-gradient-16f-custom");
  // The presets are host/sharp_fuse.py's own: its PRESETS, read from the script.
  const script = readFileSync(new URL("./sharp_fuse.py", import.meta.url), "utf8");
  const names: Record<string, string> = { side_on: "sideOn" };
  for (const [preset, values] of Object.entries(SHARP_PRESETS)) {
    const said = new RegExp(`"${preset}": \\(\\s*"[^"]*",\\s*dict\\(([^)]*)\\)`).exec(script)?.[1];
    assert.ok(said, `${preset} in sharp_fuse.py`);
    const theirs = Object.fromEntries(said.split(",").map((pair) => pair.trim().split("=")).map(([k, v]) => [names[k] ?? k, v === "True" ? true : Number(v)]));
    assert.deepEqual(sharpChanged({ preset: "shell", settings: values }), sharpChanged({ preset: "shell", settings: { ...SHARP_PRESETS.shell, ...theirs } }), preset);
  }
});

test("a mesh .ply that isn't what the host writes is refused", () => {
  const ply = (head: string, body: number[]) => new Uint8Array([...new TextEncoder().encode(head), ...body]);
  const head = "ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n";
  const corners = [...new Uint8Array(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]).buffer)];
  const face = (a: number, b: number, c: number) => [3, ...new Uint8Array(new Int32Array([a, b, c]).buffer)];
  // Without normals or colours: normals from the triangle, a plain grey.
  const plain = readMeshPly(ply(head, [...corners, ...face(0, 1, 2)]));
  assert.deepEqual([...plain.normals], [0, 0, 1, 0, 0, 1, 0, 0, 1]);
  assert.ok(Math.abs(plain.colors[0] - 0.7) < 1e-6);
  assert.throws(() => readMeshPly(ply(head, [...corners, ...face(0, 1, 3)])), /past its last vertex/);
  assert.throws(() => readMeshPly(ply(head, corners)), /cut short/);
  assert.throws(() => readMeshPly(ply(head.replace("binary_little_endian", "ascii"), [])), /not binary/);
  assert.throws(() => readMeshPly(new TextEncoder().encode("<html>")), /not a \.ply/);
});

test("frames of an earlier extraction leave the host, and changed ones go up again", async () => {
  const session: HostSession = {};
  const client = new Counting();
  await cutoutRemote(frames(4), fake(), session, stageReport().rep, none(), client);
  client.sent = [];
  // Extracted again: three frames, one of them different but of the same size.
  const again: DatasetFiles = { list: async () => ["00000.jpg", "00001.jpg", "00002.jpg"], read: async (p) => (p === "00001.jpg" ? bytes("FRAME 1") : frames(3).read(p)) };
  const { masks } = await cutoutRemote(again, fake(), session, stageReport().rep, none(), client);
  assert.deepEqual(client.sent, ["images/00001.jpg"]);
  assert.deepEqual(masks.map((m) => m.name), ["00000.png", "00001.png", "00002.png"]);
  assert.deepEqual((await client.files(session.job!)).map((f) => f.path).filter((p) => p.startsWith("images/")), ["images/00000.jpg", "images/00001.jpg", "images/00002.jpg"]);
  await client.remove(session.job!);
});

test("files the host forgot are uploaded again", async () => {
  const session: HostSession = { workspace: "00000000-0000-4000-8000-000000000000", job: "00000000-0000-4000-8000-000000000001" };
  const client = new Counting();
  const { masks } = await cutoutRemote(frames(2), fake(), session, stageReport().rep, none(), client);
  assert.equal(client.sent.length, 2);
  assert.equal(masks.length, 2);
  assert.notEqual(session.workspace, "00000000-0000-4000-8000-000000000000");
  await client.remove(session.job!);
});

test("a stage that dies on the host reports why, and its files stay for another try", async () => {
  const session: HostSession = {};
  const client = new Counting();
  process.env.FAKE_FAIL = "1";
  try {
    await assert.rejects(cutoutRemote(frames(3), fake(), session, stageReport().rep, none(), client), /cutout on the host failed: .*exited with code 1[\s\S]*CUDA out of memory/);
  } finally {
    delete process.env.FAKE_FAIL;
  }
  client.sent = [];
  const { masks } = await cutoutRemote(frames(3), fake(), session, stageReport().rep, none(), client);
  assert.deepEqual(client.sent, []);
  assert.equal(masks.length, 3);
  await client.remove(session.job!);
});

test("cancelling a stage stops it on the host and frees the GPU", async () => {
  const session: HostSession = {};
  const ctl = new AbortController();
  const rep = { log: () => {}, progress: (_: number, m: { key: string }) => void (m.key === "masks.cutting" && ctl.abort()) };
  process.env.FAKE_STEP_MS = "200";
  try {
    await assert.rejects(cutoutRemote(frames(30), fake(1), session, rep, ctl.signal, new Counting()), /cancelled/);
  } finally {
    process.env.FAKE_STEP_MS = "5";
  }
  for (let i = 0; i < 100 && host.pool.jobsOn(1).length; i++) await new Promise((r) => setTimeout(r, 20));
  assert.equal(host.pool.jobsOn(1).length, 0);
  assert.equal(host.jobs.get(session.job!)?.state, "cancelled");
  await new TrainHostClient({ url, token: TOKEN }).remove(session.job!);
});

test("syncing keeps what it wasn't asked to prune", async () => {
  const client = new Counting();
  const { id } = await client.openJob({ kind: "poses", backend: "fake", gpu: "auto", masked: false, options: {}, brushConfig: {} });
  await client.upload(id, "masks/00000.png", bytes("m"));
  await client.upload(id, "images/old.jpg", bytes("old"));
  const one: DatasetFiles = { list: async () => ["images/00000.jpg"], read: async () => bytes("f") };
  assert.deepEqual(await syncFiles(client, id, one, none(), () => {}, ["images/"]), { sent: 1, kept: 0 });
  assert.deepEqual((await client.files(id)).map((f) => f.path), ["images/00000.jpg", "masks/00000.png"]);
  assert.deepEqual(await syncFiles(client, id, one, none(), () => {}, ["images/"]), { sent: 0, kept: 1 });
  await client.remove(id);
});

test("a trainer that dies reports why", async () => {
  process.env.FAKE_FAIL = "1";
  try {
    await assert.rejects(trainRemote(dataset(), OPTIONS, false, fake(), recorder().ev, new AbortController().signal), /training on the host failed: .*exited with code 1[\s\S]*CUDA out of memory/);
  } finally {
    delete process.env.FAKE_FAIL;
  }
});

test("a trainer that isn't installed is refused before any upload", async () => {
  const brush = { backend: "brush", url, token: TOKEN, gpu: "auto" } as TrainHost;
  let uploads = 0;
  const files = dataset();
  await assert.rejects(trainRemote({ list: files.list, read: (p) => (uploads++, files.read(p)) }, OPTIONS, false, brush, recorder().ev, new AbortController().signal), /pnpm host:brush/);
  assert.equal(uploads, 0);
  assert.equal(host.jobs.size, 0);
});

test("uploads can't leave the job's folder, and unknown GPUs are refused", async () => {
  const client = new TrainHostClient({ url, token: TOKEN });
  const job = { backend: "fake" as const, masked: false, options: OPTIONS, brushConfig: {} };
  await assert.rejects(client.createJob({ ...job, gpu: 5 }), /no GPU 5/);
  const id = await client.createJob({ ...job, gpu: "auto" });
  // Encoded separators survive URL normalization and reach the host as "..".
  const put = (raw: string) => fetch(`${url}/api/jobs/${id}/files/${raw}`, { method: "PUT", body: "x", headers: { Authorization: `Bearer ${TOKEN}` } });
  for (const raw of ["..%2Fescape.txt", "images%2F..%2F..%2Fescape.txt", "%2E%2E%2F%2E%2E%2Fescape.txt", "images%5C..%5C..%5Cescape.txt"]) assert.equal((await put(raw)).status, 400, raw);
  assert.ok(!existsSync(join(work, "escape.txt")) && !existsSync(join(work, id, "escape.txt")));
  // An absolute path is taken as relative to the dataset.
  assert.equal((await put("%2Fetc%2Fpasswd")).status, 200);
  assert.ok(existsSync(join(host.jobs.get(id).data, "etc", "passwd")));
  // Without the model there is nothing to train.
  await client.upload(id, "images/a.jpg", bytes("x"));
  await assert.rejects(client.start(id), /images\.bin/);
  await client.remove(id);
  const events: HostEvent[] = [];
  await assert.rejects(client.events(id, events.length), /no such job/);
});

test("the app a host serves starts out training on that host", async () => {
  const web = join(work, "web");
  mkdirSync(web, { recursive: true });
  writeFileSync(join(web, "index.html"), "<html><head><title>x</title></head><body></body></html>");
  writeFileSync(join(web, "app.js"), "1");
  const ready = join(work, "brush-ready");
  writeFileSync(ready, "");
  const serving = await createHost({ gpus: parseNvidiaSmi(SMI), work: join(work, "serving"), serve: web, brush: ready, python: join(work, "no-python") });
  await new Promise<void>((r) => serving.server.listen(0, "127.0.0.1", r));
  const origin = `http://127.0.0.1:${(serving.server.address() as AddressInfo).port}`;
  try {
    const page = await (await fetch(`${origin}/`)).text();
    assert.ok(page.includes('<script>window.__GAUSIFY_HOST__={"backend":"brush","gallery":false}</script></head>'));
    assert.equal(await (await fetch(`${origin}/app.js`)).text(), "1");
    // What that line does in the page, and what an ordinary page gets.
    assert.deepEqual(defaultTrainHost(), { backend: "browser", url: "http://localhost:1441", token: "", gpu: "auto", gsplatStrategy: "mcmc", gsplatRefineCameras: true, gsplatSharpen: 100, hostStages: false });
    const g = globalThis as { __GAUSIFY_HOST__?: unknown; location?: unknown };
    g.__GAUSIFY_HOST__ = { backend: "brush" };
    g.location = { origin };
    try {
      assert.deepEqual(defaultTrainHost(), { backend: "brush", url: origin, token: "", gpu: "auto", gsplatStrategy: "mcmc", gsplatRefineCameras: true, gsplatSharpen: 100, hostStages: false });
      // A gsplat host's page also hands it the cutout and the poses: the recipe of the tests behind the default preset.
      g.__GAUSIFY_HOST__ = { backend: "gsplat" };
      assert.deepEqual([defaultTrainHost().backend, defaultTrainHost().hostStages], ["gsplat", true]);
      g.__GAUSIFY_HOST__ = { backend: "quantum" };
      assert.equal(defaultTrainHost().backend, "browser");
    } finally {
      delete g.__GAUSIFY_HOST__;
      delete g.location;
    }
  } finally {
    await serving.close();
  }
});

test("a job nobody follows is cancelled", async () => {
  const quick = await createHost({ gpus: parseNvidiaSmi(SMI), work: join(work, "abandoned"), fake: true, abandonedMs: 300 });
  await new Promise<void>((r) => quick.server.listen(0, "127.0.0.1", r));
  const client = new TrainHostClient({ url: `http://127.0.0.1:${(quick.server.address() as AddressInfo).port}`, token: "" });
  try {
    const id = await client.createJob({ backend: "fake", gpu: 0, masked: false, options: { ...OPTIONS, totalSteps: 1_000_000 }, brushConfig: {} });
    const files = dataset();
    for (const p of await files.list()) await client.upload(id, p, await files.read(p));
    await client.start(id);
    assert.equal(quick.pool.jobsOn(0).length, 1);
    // The page went away: no more requests.
    await new Promise((r) => setTimeout(r, 900));
    assert.equal(quick.pool.jobsOn(0).length, 0);
    assert.equal(quick.jobs.get(id)?.state, "cancelled");
  } finally {
    await quick.close();
  }
});

test("SHARP's predicted rating follows the preset, the frames and the advanced settings", () => {
  const rate = (choice: keyof typeof SHARP_CHOICES, more: Partial<Parameters<typeof sharpRating>[0]> = {}) => sharpRating({ ...SHARP_CHOICES[choice], frontFrame: 1, settings: {}, ...more });
  // The three choices as the tests found them.
  assert.deepEqual(rate("front"), { scores: { detail: 5, coverage: 2, clean: 3, turned: 3, tone: 3, speed: 5 }, overall: 3.6, risks: ["oneSide", "eye", "subject"], tested: true });
  assert.deepEqual(rate("round"), { scores: { detail: 3, coverage: 2, clean: 2, turned: 4, tone: 4, speed: 3 }, overall: 3.1, risks: ["belt", "ragged", "subject"], tested: true });
  assert.deepEqual(rate("frontFirst"), { scores: { detail: 3, coverage: 2, clean: 2, turned: 3, tone: 4, speed: 3 }, overall: 2.9, risks: ["belt", "ragged", "turns", "subject"], tested: true });
  // Sixteen frames were run too: slower, and said so.
  assert.deepEqual([rate("round", { frames: 16 }).tested, rate("round", { frames: 16 }).scores.speed, rate("round", { frames: 16 }).risks.includes("slow")], [true, 2, true]);
  assert.equal(rate("round", { frames: 12 }).tested, false);
  // A looser front-facing rule: more of the subject, less clean. Without shine: the dark band.
  const loose = rate("round", { settings: { facing: 0.7, shine: false } });
  assert.deepEqual([loose.scores.coverage, loose.scores.clean, loose.scores.tone, loose.tested], [3, 2, 2, false]);
  assert.deepEqual(loose.risks, ["scraps", "ragged", "darkBand", "subject"]);
  // Everything that hurts at once stays within 1 to 5, and a setting equal to the preset's changes nothing.
  const worst = rate("round", { frames: 32, settings: { facing: 0, blend: 0, lift: 0, sideOn: 0, hidden: 0 } });
  assert.deepEqual(worst.scores, { detail: 3, coverage: 4, clean: 1, turned: 3, tone: 4, speed: 1 });
  for (const key of ["seams", "noShell", "smears", "leftovers", "slow"] as const) assert.ok(worst.risks.includes(key), key);
  assert.deepEqual(rate("round", { settings: { facing: 0.9 } }), rate("round"));
  // The trained splat by itself is what every choice is up against.
  assert.deepEqual(Object.keys(SHARP_OFF), [...SHARP_CATEGORIES]);
  // One number a choice: the trained splat by itself is what the default preset makes, and the bar.
  assert.deepEqual([SHARP_OFF_OVERALL, sharpOverall({ detail: 5, coverage: 1, clean: 5, turned: 5, tone: 5, speed: 1 })], [4.1, 5]);
});

test("the gallery sends the tests' pictures and the model files its index names, and nothing else", async () => {
  // A bucket as the Space mounts it: the model files where MODELS.md says, the tests under gallery/.
  const bucket = join(work, "bucket");
  const folder = "T07_2026-12-05_0256_first-fusion";
  mkdirSync(join(bucket, "gallery", folder), { recursive: true });
  mkdirSync(join(bucket, "gallery", "thumbs", folder), { recursive: true });
  mkdirSync(join(bucket, "models"), { recursive: true });
  writeFileSync(join(bucket, "gallery", folder, "T07-1_tilts.jpg"), "picture");
  writeFileSync(join(bucket, "gallery", folder, "T07-2_turns.jpg"), "another");
  writeFileSync(join(bucket, "gallery", "thumbs", folder, "T07-1_tilts.jpg"), "small");
  writeFileSync(join(bucket, "gallery", folder, "notes.md"), "not in the index");
  writeFileSync(join(bucket, "models", "A1.ply"), "ply!");
  writeFileSync(join(bucket, "secret.txt"), "not in the index");
  const view = { center: [0, 0, 0], up: [0, 1, 0], camera: [0, 0, 2], radius: 2 };
  const index = {
    tests: [{ id: "T07", number: 7, folder, title: "first fusion", pictures: [{ file: "T07-1_tilts.jpg", name: "tilts", note: "Rows." }, { file: "T07-2_turns.jpg", name: "turns", note: "Turned." }], models: ["A1"] }],
    models: [
      { id: "A1", group: "A", path: "models/A1.ply", name: "A1.ply", format: "ply", kind: "splat", note: "The base.", tests: [7], view },
      { id: "A2", group: "A", path: "models/A2.ply", name: "A2.ply", format: "ply", kind: "splat", note: "Not copied.", tests: [] },
      { id: "X1", group: "A", path: "../secret.txt", name: "secret.txt", format: "txt", kind: "splat", note: "A path out of the folder.", tests: [] },
    ],
    groups: [{ id: "A", title: "The 360° splat alone" }],
    picks: [],
  };
  writeFileSync(join(bucket, "gallery", "gallery.json"), JSON.stringify(index));
  const shows = await createHost({ gpus: [], work: join(work, "gallery-work"), token: TOKEN, gallery: bucket, brush: join(work, "no-brush"), python: join(work, "no-python") });
  await new Promise<void>((r) => shows.server.listen(0, "127.0.0.1", r));
  const at = `http://127.0.0.1:${(shows.server.address() as AddressInfo).port}`;
  const get = (path: string, token = TOKEN) => fetch(at + path, { headers: { Authorization: `Bearer ${token}` } });
  try {
    assert.equal((await shows.info()).gallery, true);
    assert.equal((await get("/api/gallery", "wrong")).status, 401);
    const got = (await (await get("/api/gallery")).json()) as { models: { id: string; here: boolean; bytes?: number }[] };
    assert.deepEqual(got.models.map((m) => [m.id, m.here, m.bytes]), [["A1", true, 4], ["A2", false, undefined], ["X1", false, undefined]]);
    // A picture, its small one, and the full one where no small one was made.
    assert.equal(await (await get(`/api/gallery/picture/${folder}/T07-1_tilts.jpg`)).text(), "picture");
    assert.equal(await (await get(`/api/gallery/thumb/${folder}/T07-1_tilts.jpg`)).text(), "small");
    assert.equal(await (await get(`/api/gallery/thumb/${folder}/T07-2_turns.jpg`)).text(), "another");
    for (const path of [`/api/gallery/picture/${folder}/notes.md`, `/api/gallery/picture/${folder}/..%2F..%2Fsecret.txt`, "/api/gallery/picture/..%2F/secret.txt", `/api/gallery/picture/${folder}/%E0%A4%A`]) {
      assert.ok([400, 404].includes((await get(path)).status), path);
    }
    // A model as the shared-link viewer asks for it; one that isn't here, and one out of the folder, are not sent.
    assert.deepEqual(await (await get("/api/gallery/model/A1")).json(), { name: "A1.ply", format: "ply", size: 4, expiresAt: null, view });
    const file = await get("/api/gallery/model/A1/file?download");
    assert.deepEqual([await file.text(), file.headers.get("content-disposition")], ["ply!", 'attachment; filename="A1.ply"']);
    assert.equal((await get("/api/gallery/model/A2/file")).status, 404);
    assert.equal((await get("/api/gallery/model/X1/file")).status, 404);
  } finally {
    await shows.close();
  }
  // A host with neither folder says so.
  assert.equal((await host.info()).gallery, false);
  assert.equal((await fetch(`${url}/api/gallery`, { headers: { Authorization: `Bearer ${TOKEN}` } })).status, 404);
});
