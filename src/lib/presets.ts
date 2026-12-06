import type { Settings, TrainHost } from "./api";

export type PresetId = "turnaround" | "quick" | "fast" | "light" | "max" | "filmed";

/** The preset a new visitor starts with: the app is used mostly for
 *  generated turnaround videos of characters. */
export const DEFAULT_PRESET: PresetId = "turnaround";

/** What a preset sets of the gsplat training host's options (the rest of
 *  the host's setting, its address and trainer, is not a preset's). */
export type PresetHost = Required<Pick<TrainHost, "gsplatStrategy" | "gsplatRefineCameras" | "gsplatSharpen">>;

/** What a preset scored where it was measured (PRESET_MEASURED_ON). */
export interface PresetMeasure {
  /** Likeness to the video's frames kept out of the training, dB. */
  psnr: number;
  /** Fine contrast kept: 1 is as crisp as the video's frames. */
  fine: number;
  /** Minutes of training on that GPU. */
  minutes: number;
}

/** Each preset's name, hint and speciality live in the catalog (`t.presets`). */
export interface Preset {
  id: PresetId;
  settings: Settings;
  host: PresetHost;
  /** Missing: not measured on the GPU host. */
  measured?: PresetMeasure;
}

/** Presets of older versions, and what they are now ("balanced" has no
 *  successor: its settings stay, as custom ones). */
export const LEGACY_PRESETS: Record<string, PresetId> = { tested: "turnaround", preview: "quick", quality: "max" };

// Calibrated on Apple Silicon with 16 GB of unified memory (Brush on WebGPU;
// the first numbers below come from the former native build).
//
// SSIM was left out of Preview and Balanced when, with Brush 0.3 (2026-10-04,
// a real AI-generated video, 107 frames 960×1280, M4), it made a step ~3×
// dearer and lost to more steps without it in the same time:
//   no SSIM    5k → 29.7 dB (~3 min) · 15k → 32.6 dB (8.6 min)
//   with SSIM  7k → 31.8 dB (9.3 min) · 20k → 33.2 dB (~28 min)
// With the pinned Brush (2026-10-18, synthetic orbit of 480 views at
// 1280×960) it costs far less (+12% in the browser) and still gains detail:
//   3k steps   no SSIM 78 s → 40.0 dB · with SSIM 83 s → 41.8 dB
//   10k steps  no SSIM 279 s → 43.1 dB · with SSIM 308 s → 43.9 dB
//
// opacBinaryWeight is left out: on the same video, with
// masks, 0.01 took semi-transparent Gaussians from 71% to 14% and removed
// the haze under the chin, but hardened the edges; the baseline looked better.
//
// "Reduce haze" (off in every preset) turns on depth distortion at
// REDUCE_HAZE_WEIGHT, every 2 steps from 25% of training, masked videos only:
// less haze around the subject in AI videos for ~25% more training time. On a clean synthetic orbit it cost 0.3–0.76 dB,
// so it stays opt-in. Weight 100
// hardened the edges; without masks any weight collapses training. See
// docs/web.md, "Reduce haze".
export const REDUCE_HAZE_WEIGHT = 10;

// Measured in tests 37 and 39 on an L40S (gsplat, cutout, cameras refined) on
// one subject, so that the presets compare: the fish character, a generated
// turnaround video of 220 frames, scored on the 14 frames the training never
// saw. The blue character, measured for three of them, agrees (docs/host.md).
const MEASURED_TURNAROUND: PresetMeasure = { psnr: 27.07, fine: 0.939, minutes: 4.1 };
const MEASURED_QUICK: PresetMeasure = { psnr: 26.02, fine: 0.908, minutes: 0.9 };
const MEASURED_FAST: PresetMeasure = { psnr: 26.67, fine: 0.896, minutes: 1.7 };
const MEASURED_LIGHT: PresetMeasure = { psnr: 26.93, fine: 0.897, minutes: 3.0 };
const MEASURED_MAX: PresetMeasure = { psnr: 27.15, fine: 0.967, minutes: 8.5 };

const TESTED: PresetHost = { gsplatStrategy: "mcmc", gsplatRefineCameras: true, gsplatSharpen: 100 };

/** Where `measured` comes from. */
export const PRESET_MEASURED_ON = "L40S";

export const PRESETS: Preset[] = [
  // The recipe of the research tests (docs/reports/tests, tests 4 to 39), run
  // the same on six generated turntable videos: 220 frames spread evenly (no
  // sharpest-of-a-stretch: `video_dataset.py --frames 220`), poses with a
  // window of 20, and `--steps 15000 --sh-degree 2 --max-splats 3000000
  // --max-resolution 1920 --ssim-weight 0.2 --export-every 5000
  // --eval-split-every 16`, trained with gsplat on a GPU host (MCMC, cameras
  // refined, cutout and poses on the host: the defaults of a page that such
  // a host serves, src/lib/trainhost.ts), the frames sharpened by 100% first
  // (tests 35 and 37: more of the frames' fine contrast, the same time).
  // More steps, more Gaussians and frames at twice the size were each tried
  // and gave nothing worth their time (tests 35 and 39). In the browser the
  // same settings train with Brush, slower, and without the sharpening.
  {
    id: "turnaround",
    settings: {
      frames: { targetFrames: 220, maxSide: 1920, oversample: 1 },
      poses: { matchWindow: 20, closedLoop: true },
      train: {
        totalSteps: 15000,
        shDegree: 2,
        maxSplats: 3_000_000,
        maxResolution: 1920,
        exportEvery: 5000,
        evalSplitEvery: 16,
        ssimWeight: 0.2,
      },
    },
    host: TESTED,
    measured: MEASURED_TURNAROUND,
  },
  // To see whether a video reconstructs at all, and roughly how.
  {
    id: "quick",
    settings: {
      frames: { targetFrames: 220, maxSide: 1920, oversample: 1 },
      poses: { matchWindow: 20, closedLoop: true },
      train: {
        totalSteps: 5000,
        shDegree: 1,
        maxSplats: 3_000_000,
        maxResolution: 1280,
        exportEvery: 5000,
        evalSplitEvery: 16,
        ssimWeight: 0.2,
      },
    },
    host: TESTED,
    measured: MEASURED_QUICK,
  },
  // The default at 7,000 steps: where the likeness has nearly arrived and
  // the last of the fine contrast has not.
  {
    id: "fast",
    settings: {
      frames: { targetFrames: 220, maxSide: 1920, oversample: 1 },
      poses: { matchWindow: 20, closedLoop: true },
      train: {
        totalSteps: 7000,
        shDegree: 2,
        maxSplats: 3_000_000,
        maxResolution: 1920,
        exportEvery: 5000,
        evalSplitEvery: 16,
        ssimWeight: 0.2,
      },
    },
    host: TESTED,
    measured: MEASURED_FAST,
  },
  // The default with half the Gaussians (MCMC fills its budget, 400,000 on a
  // cutout, and this caps it at 200,000): half the file, for a headset, a
  // phone or a page.
  {
    id: "light",
    settings: {
      frames: { targetFrames: 220, maxSide: 1920, oversample: 1 },
      poses: { matchWindow: 20, closedLoop: true },
      train: {
        totalSteps: 15000,
        shDegree: 2,
        maxSplats: 200_000,
        maxResolution: 1920,
        exportEvery: 5000,
        evalSplitEvery: 16,
        ssimWeight: 0.2,
      },
    },
    host: TESTED,
    measured: MEASURED_LIGHT,
  },
  // Twice the steps of the default.
  {
    id: "max",
    settings: {
      frames: { targetFrames: 220, maxSide: 1920, oversample: 1 },
      poses: { matchWindow: 20, closedLoop: true },
      train: {
        totalSteps: 30000,
        shDegree: 2,
        maxSplats: 3_000_000,
        maxResolution: 1920,
        exportEvery: 5000,
        evalSplitEvery: 16,
        ssimWeight: 0.2,
      },
    },
    host: TESTED,
    measured: MEASURED_MAX,
  },
  // A video from a camera: the sharpest frame of each stretch (hand-held
  // footage has blurred ones), and no sharpening, which would raise the
  // camera's noise with the detail. Not measured on the GPU host: every test
  // so far was on generated videos.
  {
    id: "filmed",
    settings: {
      frames: { targetFrames: 220, maxSide: 1920, oversample: 4 },
      poses: { matchWindow: 20, closedLoop: true },
      train: {
        totalSteps: 15000,
        shDegree: 2,
        maxSplats: 3_000_000,
        maxResolution: 1920,
        exportEvery: 5000,
        evalSplitEvery: 16,
        ssimWeight: 0.2,
      },
    },
    host: { ...TESTED, gsplatSharpen: 0 },
  },
];

export const presetById = (id: PresetId) => PRESETS.find((p) => p.id === id)!;

const BEST_PSNR = Math.max(...PRESETS.map((p) => p.measured?.psnr ?? 0));

/** Quality out of 5, from what was measured: the share of the frames' fine
 *  contrast the splat keeps (all of it is 5), less a point for every dB it
 *  is farther from the frames than the best of the presets. */
export function presetQuality(m: PresetMeasure): number {
  return Math.max(0, Math.min(5, 5 * Math.min(1, m.fine) - Math.max(0, BEST_PSNR - m.psnr)));
}

/** Quality for the time: stars of quality per minute of training. */
export function presetValue(m: PresetMeasure): number {
  return presetQuality(m) / m.minutes;
}

/** A host's gsplat options are the preset's. */
export function presetHostMatches(preset: Preset, host: TrainHost): boolean {
  return (host.gsplatStrategy ?? "mcmc") === preset.host.gsplatStrategy && (host.gsplatRefineCameras !== false) === preset.host.gsplatRefineCameras && (host.gsplatSharpen ?? 0) === preset.host.gsplatSharpen;
}

/** The preset these settings are, or "custom". The host's options count
 *  only where they are used: with the gsplat trainer. */
export function matchPreset(settings: Settings, host?: TrainHost): PresetId | "custom" {
  const json = JSON.stringify(settings);
  return PRESETS.find((p) => JSON.stringify(p.settings) === json && (!host || host.backend !== "gsplat" || presetHostMatches(p, host)))?.id ?? "custom";
}
