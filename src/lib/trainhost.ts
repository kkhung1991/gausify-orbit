// Training host (host/server.mjs, docs/host.md): the setting that chooses
// where training runs, stored in this browser only, and the HTTP client the
// app talks to the host with.

import { GSPLAT_SHARPEN, GSPLAT_STRATEGIES, TRAIN_BACKENDS, type GsplatStrategy, type TrainHost } from "./api.ts";

const STORE_KEY = "splatforge.trainHost.v1";

export const DEFAULT_TRAIN_HOST: TrainHost = { backend: "browser", url: "http://localhost:1441", token: "", gpu: "auto", gsplatStrategy: "mcmc", gsplatRefineCameras: true, gsplatSharpen: 100, hostStages: false };

export function parseTrainHost(raw: unknown): TrainHost {
  const r = (raw && typeof raw === "object" ? raw : {}) as Partial<TrainHost>;
  return {
    backend: TRAIN_BACKENDS.includes(r.backend!) ? r.backend! : DEFAULT_TRAIN_HOST.backend,
    url: typeof r.url === "string" ? r.url : DEFAULT_TRAIN_HOST.url,
    token: typeof r.token === "string" ? r.token : "",
    gpu: typeof r.gpu === "number" && Number.isInteger(r.gpu) && r.gpu >= 0 ? r.gpu : "auto",
    gsplatStrategy: GSPLAT_STRATEGIES.includes(r.gsplatStrategy!) ? r.gsplatStrategy! : "mcmc",
    gsplatRefineCameras: r.gsplatRefineCameras !== false,
    gsplatSharpen: GSPLAT_SHARPEN.includes(r.gsplatSharpen!) ? r.gsplatSharpen! : DEFAULT_TRAIN_HOST.gsplatSharpen,
    hostStages: r.hostStages === true,
  };
}

/** The setting before anyone chose: training in this browser, or, on a page
 *  that a training host serves (it says so in the page: host/server.mjs),
 *  on that host, at the page's own address. */
export function defaultTrainHost(): TrainHost {
  const served = (globalThis as { __GAUSIFY_HOST__?: { backend?: unknown } }).__GAUSIFY_HOST__;
  const origin = (globalThis as { location?: { origin?: string } }).location?.origin;
  if (!served || !origin || !TRAIN_BACKENDS.includes(served.backend as TrainHost["backend"])) return DEFAULT_TRAIN_HOST;
  // On a gsplat host's own page the cutout and the poses run there too, as in
  // the tests the default preset comes from (src/lib/presets.ts); the app
  // falls back to the browser for a stage the host says it cannot run.
  return { ...DEFAULT_TRAIN_HOST, backend: served.backend as TrainHost["backend"], url: origin, hostStages: served.backend === "gsplat" };
}

export function loadTrainHost(): TrainHost {
  try {
    const stored = localStorage.getItem(STORE_KEY);
    return stored == null ? defaultTrainHost() : parseTrainHost(JSON.parse(stored));
  } catch {
    return defaultTrainHost();
  }
}

export function saveTrainHost(s: TrainHost) {
  try {
    localStorage.setItem(STORE_KEY, JSON.stringify(s));
  } catch {
    /* storage unavailable */
  }
}

/** Accepts "localhost:1441", "http://host:1441/", etc. */
export function normalizeHostUrl(raw: string): string {
  let url = raw.trim();
  if (!url) return "";
  if (!/^https?:\/\//i.test(url)) url = `http://${url}`;
  return url.replace(/\/+$/, "");
}

export interface HostGpu {
  index: number;
  name: string;
  memoryMb: number | null;
  usedMb: number | null;
  /** Training jobs on it right now. */
  jobs: number;
}

export interface HostInfo {
  name: string;
  version: string;
  gpus: HostGpu[];
  jobsPerGpu: number;
  /** Seconds the host keeps a job nobody asks about (absent on older hosts). */
  abandonAfterS?: number;
  /** What the host can do besides training (absent on older hosts): the
   *  cutout, the poses, building a cutout's training images itself, a
   *  polygon mesh of a trained splat, and SHARP's detail on it. */
  stages?: Partial<Record<"cutout" | "poses" | "alpha" | "mesh" | "sharp", { ok: boolean; detail: string }>>;
  /** The host has a gallery of tests to show at /gallery.html (absent on older hosts). */
  gallery?: boolean;
  /** Trainers installed on the host; `detail` says what is missing. */
  backends: Record<string, { ok: boolean; detail: string }>;
  queued: number;
}

/** What the host reports while a job runs (host/server.mjs). */
export type HostEvent =
  | { t: "queued"; ahead: number }
  | { t: "started"; gpu: number; gpuName: string; backend: string; kind?: HostJobKind }
  | { t: "progress"; phase?: string; i: number; n: number }
  | { t: "dataset"; train: number; eval: number }
  | { t: "step"; iter: number; splats: number }
  | { t: "eval"; iter: number; psnr: number; ssim: number; fine?: number; psnr_as_posed?: number }
  | { t: "snapshot"; iter: number }
  | { t: "log"; line: string }
  | { t: "done"; kind?: undefined; iter: number; seconds: number; bytes: number; poses?: boolean }
  | { t: "done"; kind: "cutout"; count: number; meanCoverage: number; backend: string; seconds: number }
  | { t: "done"; kind: "poses"; registered: number; total: number; points: number; meanError: number; focal: number; mapper: string; seconds: number }
  | { t: "done"; kind: "mesh"; vertices: number; triangles: number; frames: number; points: number; openEdges: number; backend: string; seconds: number }
  | { t: "done"; kind: "sharp"; preset: string; frames: string[]; sharp: number; trained: number; gaussians: number; bytes: number; backend: string; seconds: number }
  | { t: "failed"; error: string }
  | { t: "cancelled" };

/** A camera as the trainer left it, in the dataset's frame: COLMAP's world
 *  to camera rotation (w, x, y, z) and translation, by image name. */
export interface RefinedPose {
  name: string;
  q: [number, number, number, number];
  t: [number, number, number];
}

/** The well-formed entries of what the host sent: it is another machine's
 *  output, about to be written into the project. */
export function parseRefinedPoses(raw: unknown): RefinedPose[] {
  const list = (raw as { images?: unknown } | null)?.images;
  if (!Array.isArray(list)) return [];
  const numbers = (v: unknown, n: number): v is number[] => Array.isArray(v) && v.length === n && v.every((x) => typeof x === "number" && Number.isFinite(x));
  const out: RefinedPose[] = [];
  for (const e of list as { name?: unknown; q?: unknown; t?: unknown }[]) {
    if (!e || typeof e.name !== "string" || !numbers(e.q, 4) || !numbers(e.t, 3)) continue;
    const norm = Math.hypot(...e.q);
    // Not a rotation: skip it, whatever went wrong.
    if (Math.abs(norm - 1) > 1e-3) continue;
    out.push({ name: e.name, q: e.q.map((x) => x / norm) as RefinedPose["q"], t: e.t as RefinedPose["t"] });
  }
  return out;
}

/** "network": the host didn't answer (not running, wrong address, tunnel
 *  down, or the browser blocked the request). "auth": missing or wrong token.
 *  "notHost": something else answers at that address. "http": the host
 *  refused, with its reason in `detail`. */
export type TrainHostErrorReason = "network" | "auth" | "notHost" | "http";

export class TrainHostError extends Error {
  readonly reason: TrainHostErrorReason;
  readonly detail: string;
  constructor(reason: TrainHostErrorReason, detail = "") {
    super(detail || reason);
    this.reason = reason;
    this.detail = detail;
  }
}

/** What a job on the host does; missing = "train". */
export type HostJobKind = "train" | "cutout" | "poses" | "mesh" | "sharp";

/** A file among a job's project files on the host. */
export interface HostFile {
  path: string;
  size: number;
  sha1: string;
}

export interface NewHostJob {
  kind?: HostJobKind;
  /** Use the project files of an earlier job (what `openJob` returned)
   *  instead of new, empty ones. */
  workspace?: string;
  /** Training a cutout: the images are the frames, and the host cuts them
   *  out with the masks in masks/ (needs the host's `alpha` stage). */
  alphaFromMasks?: boolean;
  backend: "brush" | "gsplat" | "fake";
  gpu: number | "auto";
  /** The images carry the mask in their alpha. */
  masked: boolean;
  /** The app's TrainOptions; for a poses job, its pose settings (`window`,
   *  `closedLoop`, `masks`, `flatOrbit`, `fillMissing`); for a cutout, {}. */
  options: object;
  /** The same options in Brush's own keys (trainConfig). */
  brushConfig: Record<string, unknown>;
  /** gsplat only; missing = "mcmc". */
  gsplatStrategy?: GsplatStrategy;
  /** gsplat only. */
  gsplatRefineCameras?: boolean;
  /** gsplat only: the training frames sharpened first, in percent; missing or 0 = off. */
  gsplatSharpen?: number;
}

export class TrainHostClient {
  readonly base: string;
  private readonly token: string;
  constructor(host: Pick<TrainHost, "url" | "token">) {
    this.base = normalizeHostUrl(host.url);
    this.token = host.token.trim();
  }

  private async req(path: string, init: RequestInit = {}): Promise<Response> {
    if (!this.base) throw new TrainHostError("network", "no address");
    let res: Response;
    try {
      res = await fetch(`${this.base}${path}`, {
        ...init,
        headers: { ...(init.headers as Record<string, string>), ...(this.token ? { Authorization: `Bearer ${this.token}` } : {}) },
      });
    } catch (e) {
      if ((e as Error).name === "AbortError" || (e as Error).name === "TimeoutError") throw e;
      throw new TrainHostError("network", String((e as Error).message ?? e));
    }
    if (res.status === 401) throw new TrainHostError("auth");
    if (!res.ok) {
      const text = await res.text().catch(() => "");
      let detail = text;
      try {
        detail = (JSON.parse(text) as { error?: string }).error ?? text;
      } catch {
        /* not JSON: another server */
      }
      // A whole web page is not the host's answer: something in front of it (a private Space's sign-in, a proxy).
      if (/^\s*<(!doctype|html)/i.test(detail)) detail = `HTTP ${res.status}, and the answer is a web page, not the host's own. Reload the page; a private Hugging Face Space has to be opened from huggingface.co, which signs you in`;
      throw new TrainHostError("http", detail || `HTTP ${res.status}`);
    }
    return res;
  }

  async info(signal?: AbortSignal): Promise<HostInfo> {
    const res = await this.req("/api/info", { signal });
    const info = (await res.json().catch(() => null)) as HostInfo | null;
    if (info?.name !== "gausify-host" || !Array.isArray(info.gpus)) throw new TrainHostError("notHost");
    return info;
  }

  async createJob(job: NewHostJob, signal?: AbortSignal): Promise<string> {
    return (await this.openJob(job, signal)).id;
  }

  /** A new job and the id of its project files, which a later job can use
   *  (`workspace`) while this one is still on the host. */
  async openJob(job: NewHostJob, signal?: AbortSignal): Promise<{ id: string; workspace: string }> {
    const res = await this.req("/api/jobs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(job), signal });
    return (await res.json()) as { id: string; workspace: string };
  }

  /** The job's project files. */
  async files(id: string, signal?: AbortSignal): Promise<HostFile[]> {
    return ((await (await this.req(`/api/jobs/${id}/files`, { signal })).json()) as { files: HostFile[] }).files;
  }

  async download(id: string, path: string, signal?: AbortSignal): Promise<Blob> {
    return (await this.req(`/api/jobs/${id}/files/${path.split("/").map(encodeURIComponent).join("/")}`, { signal })).blob();
  }

  /** Removes one of the job's project files (before the job starts). */
  async unlink(id: string, path: string, signal?: AbortSignal): Promise<void> {
    await this.req(`/api/jobs/${id}/files/${path.split("/").map(encodeURIComponent).join("/")}`, { method: "DELETE", signal });
  }

  /** Stops the job and frees its GPU; its files stay for the next job. */
  async cancel(id: string, leaving = false): Promise<void> {
    await this.req(`/api/jobs/${id}/cancel`, { method: "POST", keepalive: leaving });
  }

  /** `path` inside the dataset, e.g. "images/00001.jpg". */
  async upload(id: string, path: string, data: Blob, signal?: AbortSignal): Promise<void> {
    await this.req(`/api/jobs/${id}/files/${path.split("/").map(encodeURIComponent).join("/")}`, { method: "PUT", body: data, signal });
  }

  async start(id: string, signal?: AbortSignal): Promise<void> {
    await this.req(`/api/jobs/${id}/start`, { method: "POST", signal });
  }

  /** Events from index `after` on; waits on the host while there are none. */
  async events(id: string, after: number, signal?: AbortSignal): Promise<{ events: HostEvent[]; next: number }> {
    return (await this.req(`/api/jobs/${id}/events?after=${after}`, { signal })).json();
  }

  async snapshot(id: string, iter: number, signal?: AbortSignal): Promise<Uint8Array> {
    return new Uint8Array(await (await this.req(`/api/jobs/${id}/snapshot/${iter}`, { signal })).arrayBuffer());
  }

  async result(id: string, signal?: AbortSignal): Promise<Uint8Array> {
    return new Uint8Array(await (await this.req(`/api/jobs/${id}/result`, { signal })).arrayBuffer());
  }

  /** The cameras the trainer refined (empty when it refined none). */
  async poses(id: string, signal?: AbortSignal): Promise<RefinedPose[]> {
    return parseRefinedPoses(await (await this.req(`/api/jobs/${id}/poses`, { signal })).json().catch(() => null));
  }

  /** Stops the job and frees its GPU and files. */
  /** `leaving`: the page is going away; the request outlives it. */
  async remove(id: string, leaving = false): Promise<void> {
    await this.req(`/api/jobs/${id}`, { method: "DELETE", keepalive: leaving });
  }
}
