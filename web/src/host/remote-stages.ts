// The cutout and the camera poses on a training host (host/cutout.py and
// host/poses.py, docs/host.md) instead of this browser: the frames go up
// once, each stage runs there as a job on the same files, and what it made
// comes back to be stored in the project as if it had been made here. A
// polygon mesh of the trained splat (host/mesh.py) is made the same way.

import type { MaskStats, ModelStats, Msg, TrainHost } from "../../../src/lib/api";
import { TrainHostClient, type HostInfo } from "../../../src/lib/trainhost.ts";
import { cancelled, explain, follow, openJob, syncFiles, type DatasetFiles, type HostSession } from "./remote-train.ts";

type HostBackend = Exclude<TrainHost["backend"], "browser">;

export interface StageReport {
  log(line: string): void;
  progress(fraction: number, message: Msg): void;
}

/** What `host` can do besides training; null when it can't be asked, or is
 *  a host from before it could do any of it. */
export async function hostStages(host: TrainHost, signal: AbortSignal, client = new TrainHostClient(host)): Promise<HostInfo["stages"] | null> {
  if (host.backend === "browser") return null;
  try {
    return (await client.info(signal)).stages ?? null;
  } catch (e) {
    if (signal.aborted) throw cancelled();
    return null;
  }
}

/** A cutout, poses or mesh job from creation to its `done` event; the job
 *  stays on the host afterwards, holding the files for the next one. */
async function runStage<K extends "cutout" | "poses" | "mesh">(
  kind: K,
  options: object,
  files: DatasetFiles,
  prune: string[],
  host: TrainHost,
  session: HostSession,
  rep: StageReport,
  signal: AbortSignal,
  client: TrainHostClient,
  onProgress: (phase: string | undefined, i: number, n: number) => void,
  retryForMs?: number,
) {
  let id: string | null = null;
  let finished = false;
  const leave = (e: Event): void => {
    if (!(e as PageTransitionEvent).persisted && id) void client.remove(id, true).catch(() => {});
  };
  try {
    if (signal.aborted) throw cancelled();
    rep.progress(0, { key: "train.hostConnecting" });
    const info = await client.info(signal);
    const jobId = (id = await openJob(client, { kind, backend: host.backend as HostBackend, gpu: host.gpu, masked: false, options, brushConfig: {} }, session, signal));
    const { sent, kept } = await syncFiles(client, jobId, files, signal, (i, n) => rep.progress(0, { key: "host.uploading", args: { i, n } }), prune);
    if (kept) rep.log(`${kept} files were on the host already, ${sent} uploaded`);
    await client.start(jobId, signal);
    globalThis.addEventListener?.("pagehide", leave);
    for await (const e of follow(client, jobId, info, kind, rep.log, signal, retryForMs)) {
      switch (e.t) {
        case "queued":
          rep.progress(0, { key: "train.hostQueued", args: { ahead: e.ahead } });
          break;
        case "started":
          rep.log(`${kind} on the host, GPU ${e.gpu} (${e.gpuName})`);
          break;
        case "progress":
          onProgress(e.phase, e.i, e.n);
          break;
        case "log":
          rep.log(e.line);
          break;
        case "done":
          if (e.kind !== kind) throw new Error(`the host answered a ${kind} job with something else`);
          finished = true;
          return { jobId, done: e as Extract<typeof e, { kind: K }> };
        case "failed":
          throw new Error(`${kind} on the host failed: ${e.error}`);
        case "cancelled":
          throw new Error(`the training host cancelled the ${kind}`);
      }
    }
    throw new Error("the training host stopped reporting");
  } catch (e) {
    if (signal.aborted) throw cancelled();
    throw explain(e, host);
  } finally {
    globalThis.removeEventListener?.("pagehide", leave);
    // Stops it on the host; its files stay for the next job.
    if (id && !finished) void client.cancel(id).catch(() => {});
  }
}

async function downloadAll(client: TrainHostClient, jobId: string, prefix: string, rep: StageReport, signal: AbortSignal): Promise<{ name: string; data: Blob }[]> {
  const paths = (await client.files(jobId, signal)).map((f) => f.path).filter((p) => p.startsWith(prefix)).sort();
  rep.progress(1, { key: "host.downloading" });
  const out: { name: string; data: Blob }[] = [];
  const queue = [...paths];
  await Promise.all(
    Array.from({ length: Math.min(4, queue.length) }, async () => {
      for (let path = queue.shift(); path != null; path = queue.shift()) out.push({ name: path.slice(prefix.length), data: await client.download(jobId, path, signal) });
    }),
  );
  return out.sort((a, b) => (a.name < b.name ? -1 : 1));
}

/**
 * The cutout (RMBG-1.4) of `frames` on the host: one mask per frame,
 * `<stem>.png`, as the browser's own.
 * @param frames the project's frames, by file name ("00001.jpg")
 */
export async function cutoutRemote(
  frames: DatasetFiles,
  host: TrainHost,
  session: HostSession,
  rep: StageReport,
  signal: AbortSignal,
  client = new TrainHostClient(host),
  retryForMs?: number,
): Promise<{ stats: MaskStats; masks: { name: string; data: Blob }[] }> {
  const files: DatasetFiles = { list: async () => (await frames.list()).map((n) => `images/${n}`), read: (p) => frames.read(p.slice("images/".length)) };
  // Masks of an earlier cutout go too: the script writes one per frame it finds.
  const { jobId, done } = await runStage("cutout", {}, files, ["images/", "masks/"], host, session, rep, signal, client, (_, i, n) => rep.progress(i / Math.max(n, 1), { key: "masks.cutting", args: { i, n } }), retryForMs);
  const masks = await downloadAll(client, jobId, "masks/", rep, signal);
  if (masks.length !== done.count) throw new Error(`the host made ${done.count} masks and sent ${masks.length}`);
  return { stats: { count: done.count, noSubject: 0, meanCoverage: done.meanCoverage, backend: done.backend, keyColor: null }, masks };
}

export interface RemotePoseOptions {
  /** Neighbours each frame is matched with. */
  window: number;
  closedLoop: boolean;
  /** Settings the host's COLMAP doesn't have; it says so in the log. */
  flatOrbit?: boolean;
  fillMissing?: boolean;
}

/**
 * The camera poses of `frames` on the host, with COLMAP: the model's three
 * files, in the format the browser's estimators write.
 * @param masks the project's masks ("00001.png"), to keep the background's
 *   features out; null to use the whole frames
 */
export async function posesRemote(
  frames: DatasetFiles,
  masks: DatasetFiles | null,
  opts: RemotePoseOptions,
  host: TrainHost,
  session: HostSession,
  rep: StageReport,
  signal: AbortSignal,
  client = new TrainHostClient(host),
  retryForMs?: number,
): Promise<{ stats: ModelStats; files: Record<string, Blob> }> {
  const files: DatasetFiles = {
    list: async () => [...(await frames.list()).map((n) => `images/${n}`), ...(masks ? (await masks.list()).map((n) => `masks/${n}`) : [])],
    read: (p) => (p.startsWith("images/") ? frames.read(p.slice("images/".length)) : masks!.read(p.slice("masks/".length))),
  };
  const keys: Record<string, [string, number, number]> = { features: ["poses.webFeaturesN", 0, 0.3], matching: ["poses.webMatching", 0.3, 0.3], mapping: ["poses.webRegistered", 0.6, 0.4] };
  const { jobId, done } = await runStage("poses", { ...opts, masks: !!masks }, files, masks ? ["images/", "masks/"] : ["images/"], host, session, rep, signal, client, (phase, i, n) => {
    const [key, from, span] = keys[phase ?? ""] ?? keys.mapping;
    rep.progress(from + (span * i) / Math.max(n, 1), { key, args: { i, n } });
  }, retryForMs);
  const model = await downloadAll(client, jobId, "sparse/0/", rep, signal);
  const out: Record<string, Blob> = {};
  for (const f of model) out[f.name] = f.data;
  for (const name of ["cameras.bin", "images.bin", "points3D.bin"]) if (!out[name]) throw new Error(`the host's model has no ${name}`);
  return {
    stats: { registered: done.registered, total: done.total, points: done.points, reprojectionError: done.meanError, mapper: done.mapper, inferred: 0, refined: 0 },
    files: { "cameras.bin": out["cameras.bin"], "images.bin": out["images.bin"], "points3D.bin": out["points3D.bin"] },
  };
}

/**
 * A polygon mesh of the trained splat on the host's GPU (host/mesh.py): the
 * splat's depth from every camera, closed into one surface, coloured per
 * vertex. Seconds instead of the browser export's minutes; no fine-tune of
 * the splat and no photo texture.
 * @param splat the trained splat, in the frame of `model`
 * @param model the project's COLMAP model ("cameras.bin", "images.bin", …)
 * @param masks the project's masks ("00001.png"), to keep to the subject;
 *   null to mesh everything the cameras see
 * @returns the mesh as host/mesh.py writes it (web/src/mesh/ply.ts reads it)
 */
export async function meshRemote(
  splat: Blob,
  model: DatasetFiles,
  masks: DatasetFiles | null,
  triangles: number,
  host: TrainHost,
  session: HostSession,
  rep: StageReport,
  signal: AbortSignal,
  client = new TrainHostClient(host),
  retryForMs?: number,
): Promise<{ ply: Blob; stats: { vertices: number; triangles: number; frames: number; openEdges: number; backend: string; seconds: number } }> {
  const stages = (await client.info(signal).catch((e) => Promise.reject(signal.aborted ? cancelled() : explain(e, host)))).stages;
  if (!stages?.mesh) throw new Error("this training host is from before it could build meshes: update it (git pull, pnpm host:setup)");
  if (!stages.mesh.ok) throw new Error(`the training host can't build meshes yet: ${stages.mesh.detail}`);
  const files: DatasetFiles = {
    list: async () => ["splat.ply", ...(await model.list()).map((n) => `sparse/0/${n}`), ...(masks ? (await masks.list()).map((n) => `masks/${n}`) : [])],
    read: async (p) => (p === "splat.ply" ? splat : p.startsWith("sparse/0/") ? model.read(p.slice("sparse/0/".length)) : masks!.read(p.slice("masks/".length))),
  };
  // Cameras a training refined are in the project's model already; the
  // host's own copy of them, and an earlier mesh, would only be stale.
  const prune = ["sparse/", "masks/", "mesh/", "cameras_refined.json"];
  const { jobId, done } = await runStage("mesh", { triangles }, files, prune, host, session, rep, signal, client, (phase, i, n) => {
    if (phase === "writing") rep.progress(0.95, { key: "mesh.writing" });
    else if (i >= n) rep.progress(0.6, { key: "mesh.extracting" });
    else rep.progress((0.6 * i) / Math.max(n, 1), { key: "mesh.depth", args: { i, n } });
  }, retryForMs);
  rep.progress(1, { key: "host.downloading" });
  const ply = await client.download(jobId, "mesh/mesh.ply", signal);
  return { ply, stats: { vertices: done.vertices, triangles: done.triangles, frames: done.frames, openEdges: done.openEdges, backend: done.backend, seconds: done.seconds } };
}
