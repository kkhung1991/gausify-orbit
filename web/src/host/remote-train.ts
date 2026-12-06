// Training on a host (host/server.mjs, docs/host.md) instead of this
// browser: uploads the dataset, follows the run and brings back the previews
// and the final .ply. Same events as the in-browser training (brush.ts).

import type { TrainHost, TrainOptions } from "../../../src/lib/api";
import { TrainHostClient, TrainHostError, type HostEvent, type HostInfo, type NewHostJob, type RefinedPose } from "../../../src/lib/trainhost.ts";
import type { TrainEvents } from "../brush";
import { trainConfig } from "../pipeline/train-config.ts";

/** What the client needs from storage: the dataset's files, by path inside
 *  it ("images/00001.jpg", "sparse/0/images.bin"). */
export interface DatasetFiles {
  list(): Promise<string[]>;
  read(path: string): Promise<Blob>;
}

/** A dataset folder in OPFS: images/ and sparse/0/, nothing else that might
 *  sit beside them. */
export function opfsDataset(dir: FileSystemDirectoryHandle): DatasetFiles {
  const at = async (path: string) => {
    const parts = path.split("/");
    let d = dir;
    for (const p of parts.slice(0, -1)) d = await d.getDirectoryHandle(p);
    return d.getFileHandle(parts[parts.length - 1]);
  };
  return {
    async list() {
      const out: string[] = [];
      for (const sub of ["images", "sparse/0"]) {
        let d = dir;
        for (const p of sub.split("/")) d = await d.getDirectoryHandle(p);
        for await (const [name, h] of d.entries()) if (h.kind === "file") out.push(`${sub}/${name}`);
      }
      return out.sort();
    },
    read: async (path) => (await at(path)).getFile(),
  };
}

/** Several sources as one: each under its own prefix ("masks/" + the paths
 *  of a folder of masks, say). */
export function joined(parts: { prefix: string; files: DatasetFiles }[]): DatasetFiles {
  return {
    async list() {
      return (await Promise.all(parts.map(async (p) => (await p.files.list()).map((f) => p.prefix + f)))).flat().sort();
    },
    async read(path) {
      // The longest prefix: "" takes what no other source does.
      const part = [...parts].sort((a, b) => b.prefix.length - a.prefix.length).find((p) => path.startsWith(p.prefix));
      if (!part) throw new Error(`no source for ${path}`);
      return part.files.read(path.slice(part.prefix.length));
    },
  };
}

/** The files of one OPFS folder (not its subfolders) whose names match. */
export function opfsFolder(dir: FileSystemDirectoryHandle, match: RegExp): DatasetFiles {
  return {
    async list() {
      const out: string[] = [];
      for await (const [name, h] of dir.entries()) if (h.kind === "file" && match.test(name)) out.push(name);
      return out.sort();
    },
    read: async (path) => (await dir.getFileHandle(path)).getFile(),
  };
}

/** A project's files on a host, between its jobs there: the cutout, the
 *  poses and the training each run as a job, and each next one takes over the
 *  files of the one before, so that the frames are uploaded once. The host
 *  forgets them some time after the last job ended; then they are uploaded
 *  again. */
export interface HostSession {
  workspace?: string;
  /** The last job, which holds the files on the host. */
  job?: string;
}

const UPLOADS_AT_ONCE = 4;
/** The host keeps a job nobody asks about for a while (its --abandon-after,
 *  10 minutes); the page keeps asking for a little less, so a connection
 *  that comes back within that picks the training up where it is. Hosts
 *  from before they said how long kept a job for 90 s. */
const RETRY_MS = [1000, 2000, 4000, 8000, 15000];
const OLD_HOST_RETRY_MS = 60_000;

export const cancelled = () => new DOMException("cancelled", "AbortError");
const sleep = (ms: number, signal: AbortSignal) =>
  new Promise<void>((resolve, reject) => {
    const t = setTimeout(resolve, ms);
    signal.addEventListener("abort", () => (clearTimeout(t), reject(cancelled())), { once: true });
  });

/** Why the host couldn't be used, in the log's plain English (the stage's
 *  error banner shows it as is). */
export function explain(e: unknown, host: TrainHost): Error {
  if (!(e instanceof TrainHostError)) return e instanceof Error ? e : new Error(String(e));
  switch (e.reason) {
    case "network":
      return new Error(`the training host at ${host.url} didn't answer: is host/server.mjs running, and the address (or SSH tunnel) right?`);
    case "auth":
      return new Error("the training host refused the access token");
    case "notHost":
      return new Error(`${host.url} is not a Gausify Orbit training host`);
    case "http":
      return new Error(`training host: ${e.detail}`);
  }
}

async function sha1(blob: Blob): Promise<string> {
  return [...new Uint8Array(await crypto.subtle.digest("SHA-1", await blob.arrayBuffer()))].map((b) => b.toString(16).padStart(2, "0")).join("");
}

/** A new job on the host: in the session's files when the host still has
 *  them, which the job before then hands over; otherwise in new ones. */
export async function openJob(client: TrainHostClient, job: NewHostJob, session: HostSession | undefined, signal: AbortSignal): Promise<string> {
  let made: { id: string; workspace: string } | null = null;
  if (session?.workspace) {
    try {
      made = await client.openJob({ ...job, workspace: session.workspace }, signal);
    } catch (e) {
      // The host forgot them (restarted, or left alone too long).
      if (!(e instanceof TrainHostError) || e.reason !== "http" || !/no such workspace/.test(e.detail)) throw e;
    }
  }
  made ??= await client.openJob(job, signal);
  if (session) {
    const before = session.job;
    session.workspace = made.workspace;
    session.job = made.id;
    if (before) void client.remove(before).catch(() => {});
  }
  return made.id;
}

/**
 * Makes the job's files on the host those of `files`: uploads what the host
 * doesn't have yet (by content), and removes what it has under `prune` that
 * isn't in `files` (frames of an earlier extraction, say).
 */
export async function syncFiles(
  client: TrainHostClient,
  id: string,
  files: DatasetFiles,
  signal: AbortSignal,
  progress: (i: number, n: number) => void,
  prune: string[] = [],
): Promise<{ sent: number; kept: number }> {
  const paths = await files.list();
  const there = new Map((await client.files(id, signal)).map((f) => [f.path, f]));
  const wanted = new Set(paths);
  for (const f of there.values()) if (!wanted.has(f.path) && prune.some((p) => f.path.startsWith(p))) await client.unlink(id, f.path, signal);
  let done = 0;
  let sent = 0;
  progress(0, paths.length);
  const queue = [...paths];
  await Promise.all(
    Array.from({ length: Math.min(UPLOADS_AT_ONCE, queue.length) }, async () => {
      for (let path = queue.shift(); path != null; path = queue.shift()) {
        const blob = await files.read(path);
        const has = there.get(path);
        if (!(has && has.size === blob.size && has.sha1 === (await sha1(blob)))) {
          await client.upload(id, path, blob, signal);
          sent++;
        }
        progress(++done, paths.length);
      }
    }),
  );
  return { sent, kept: paths.length - sent };
}

/**
 * The job's events as the host reports them, until the caller stops asking.
 * A lost connection is waited out for as long as the host keeps a job nobody
 * asks about; `what` names the job in the log ("training", "cutout").
 */
export async function* follow(
  client: TrainHostClient,
  id: string,
  info: HostInfo,
  what: string,
  log: (line: string) => void,
  signal: AbortSignal,
  retryForMs?: number,
): AsyncGenerator<HostEvent> {
  const patience = retryForMs ?? (info.abandonAfterS ? info.abandonAfterS * 950 : OLD_HOST_RETRY_MS);
  const patienceText = patience >= 90_000 ? `${Math.round(patience / 60_000)} minutes` : `${Math.round(patience / 1000)} s`;
  let next = 0;
  let failures = 0;
  let lostAt = 0;
  for (;;) {
    if (signal.aborted) throw cancelled();
    let batch: { events: HostEvent[]; next: number };
    try {
      batch = await client.events(id, next, signal);
      if (failures > 0) log(`connected to the host again after ${Math.round((Date.now() - lostAt) / 1000)} s; the ${what} went on meanwhile`);
      failures = 0;
    } catch (e) {
      if (signal.aborted) throw cancelled();
      // The job is still there after a gap; anything else is final.
      if (!(e instanceof TrainHostError) || e.reason !== "network") throw e;
      if (failures === 0) {
        lostAt = Date.now();
        log(`lost the connection to the host; the ${what} goes on there, retrying for ${patienceText}`);
      }
      if (Date.now() - lostAt > patience) throw new Error(`the connection to the training host was lost for ${patienceText}, and the host stops a job nobody follows; run it again once it is back`);
      await sleep(RETRY_MS[Math.min(failures++, RETRY_MS.length - 1)], signal);
      continue;
    }
    next = batch.next;
    yield* batch.events;
  }
}

/** What a run on the host brings back. */
export interface RemoteResult {
  ply: Uint8Array;
  /** The training cameras as the trainer refined them, when it did. */
  poses: RefinedPose[];
}

/**
 * Trains `files` on the host and returns the final .ply, with the cameras
 * the trainer refined. `masked`: the images carry the mask alpha. Cancelling
 * (or any failure here) also stops the job on the host, freeing its GPU.
 */
export async function trainRemote(
  files: DatasetFiles,
  opts: TrainOptions,
  masked: boolean,
  host: TrainHost,
  ev: TrainEvents,
  signal: AbortSignal,
  client = new TrainHostClient(host),
  retryForMs?: number,
  /** `session`: the project's files on the host, kept from job to job, so
   *  that only what changed is uploaded. `alphaFromMasks`: `files` are the
   *  frames, the model and masks/, and the host cuts the images out. */
  { session, alphaFromMasks = false }: { session?: HostSession; alphaFromMasks?: boolean } = {},
): Promise<RemoteResult> {
  if (host.backend === "browser") throw new Error("trainRemote needs a host trainer");
  let id: string | null = null;
  let finished = false;
  let leaving: ((e: Event) => void) | null = null;
  // Previews download beside the event loop; training doesn't wait for them.
  const previews = new AbortController();
  signal.addEventListener("abort", () => previews.abort(), { once: true });
  try {
    if (signal.aborted) throw cancelled();
    ev.status({ key: "train.hostConnecting" });
    const info = await client.info(signal);
    const trainer = info.backends[host.backend];
    if (!trainer?.ok) throw new TrainHostError("http", trainer?.detail ?? `it has no "${host.backend}" trainer`);

    const job: NewHostJob = { backend: host.backend, gpu: host.gpu, masked, alphaFromMasks, options: opts, brushConfig: trainConfig(opts, masked), gsplatStrategy: host.gsplatStrategy, gsplatRefineCameras: host.gsplatRefineCameras, gsplatSharpen: host.gsplatSharpen };
    const jobId = (id = await openJob(client, job, session, signal));

    const uploading = (i: number, n: number) => ev.status({ key: "train.hostUploading", args: { i, n } });
    if (session) {
      const { sent, kept } = await syncFiles(client, jobId, files, signal, uploading, ["images/", "masks/", "sparse/"]);
      if (kept) ev.log(`${kept} files were on the host already, ${sent} uploaded`);
    } else {
      const paths = await files.list();
      let sent = 0;
      uploading(0, paths.length);
      const queue = [...paths];
      await Promise.all(
        Array.from({ length: Math.min(UPLOADS_AT_ONCE, queue.length) }, async () => {
          for (let path = queue.shift(); path != null; path = queue.shift()) {
            await client.upload(jobId, path, await files.read(path), signal);
            uploading(++sent, paths.length);
          }
        }),
      );
    }
    await client.start(jobId, signal);

    // Closing the page frees the GPU at once; a lost connection doesn't.
    const leave = (e: Event): void => {
      if (!(e as PageTransitionEvent).persisted && id) void client.remove(id, true).catch(() => {});
    };
    globalThis.addEventListener?.("pagehide", leave);
    leaving = leave;

    let previewing = false;
    const total = Math.max(opts.totalSteps, 1);
    {
      for await (const e of follow(client, jobId, info, "training", ev.log, signal, retryForMs)) {
        switch (e.t) {
          case "queued":
            ev.status({ key: "train.hostQueued", args: { ahead: e.ahead } });
            break;
          case "started":
            ev.log(`training on the host: ${e.backend === "gsplat" ? "gsplat (CUDA)" : e.backend === "brush" ? "Brush (native)" : e.backend} on GPU ${e.gpu} (${e.gpuName})`);
            ev.status({ key: "train.loading" });
            break;
          case "progress":
            if (e.phase === "alpha") ev.status({ key: "masks.alphaFrames", args: { i: e.i, n: e.n } });
            break;
          case "dataset":
            ev.dataset(e.train, e.eval);
            break;
          case "step":
            ev.step(Math.min(e.iter, total), e.splats ?? 0);
            break;
          case "eval":
            ev.eval(e.iter, e.psnr, e.ssim);
            // With refined cameras the held-out views are fitted to the splat first.
            if (e.psnr_as_posed != null) ev.log(`held-out views with their cameras as given: PSNR ${e.psnr_as_posed.toFixed(2)} dB`);
            break;
          case "log":
            ev.log(e.line);
            break;
          case "snapshot":
            // The last step's file is the result, fetched below.
            if (e.iter >= total || previewing) break;
            previewing = true;
            client
              .snapshot(jobId, e.iter, previews.signal)
              .then((ply) => !previews.signal.aborted && ev.snapshot(e.iter, ply))
              // A preview replaced by a newer one on the host, or cut short.
              .catch(() => {})
              .finally(() => (previewing = false));
            break;
          case "done": {
            previews.abort();
            ev.status({ key: "train.hostDownloading" });
            const ply = await client.result(jobId, signal);
            // The splat stands without them: losing the cameras isn't losing the run.
            const poses = e.kind === undefined && e.poses ? await client.poses(jobId, signal).catch(() => []) : [];
            finished = true;
            return { ply, poses };
          }
          case "failed":
            throw new Error(`training on the host failed: ${e.error}`);
          case "cancelled":
            throw new Error("the training host cancelled the job");
        }
      }
    }
    throw new Error("the training host stopped reporting");
  } catch (e) {
    if (signal.aborted) throw cancelled();
    throw explain(e, host);
  } finally {
    previews.abort();
    if (leaving) globalThis.removeEventListener?.("pagehide", leaving);
    // Also how a cancelled job stops on the host. With a session the job
    // stays, holding the project's files for the next one.
    if (id && !session) void client.remove(id).catch(() => {});
    else if (id && !finished) void client.cancel(id).catch(() => {});
  }
}
