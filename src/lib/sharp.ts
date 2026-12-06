// "Detail from SHARP": Apple's SHARP makes a detailed splat from one photo,
// and the training host lays it on the splat trained from the video
// (host/sharp_fuse.py, docs/host.md). The presets and settings here are that
// script's (its PRESETS and SETTINGS), under the app's names. SHARP's model
// is licensed for research use only, and what is made with it falls under it.

/** The fusion's own settings; in a `SharpDetail`, one given wins over the preset's. */
export interface SharpSettings {
  /** How far off the surface SHARP's shell lies, as a share of the subject's size. */
  lift: number;
  /** Least cosine between a surface and a frame's line of sight for SHARP to be kept there. */
  sideOn: number;
  /** What lies farther than this share of the mesh's size from the mesh goes. */
  beyond: number;
  /** Share of the frames in which a Gaussian may fall outside the outline and stay. */
  outside: number;
  /** Pixels: how far inside a frame's own outline SHARP is trusted. */
  edge: number;
  /** SHARP's second layer: what lies this share of the distance behind its own front goes. */
  hidden: number;
  /** How near the backdrop's colour a Gaussian must be to go. */
  spill: number;
  /** Cameras all round from which SHARP takes the trained splat's tone; 0: from its own frame only. */
  even: number;
  /** Width of the gradient between frames and at SHARP's edge; 0: hard edges. */
  blend: number;
  /** A frame has only what it looks at from the front: the least cosine; 0: no limit. */
  facing: number;
  /** The frames take turns from the front one instead of sharing. */
  claim: boolean;
  /** SHARP's Gaussians change with the view as the trained splat does (they take its spherical harmonics). */
  shine: boolean;
  /** Share of the picture's width over which SHARP's depth is fitted to the surface. */
  smooth: number;
  /** Layers of depth that fit is split into. */
  layers: number;
  /** Pixels by which the other frames' masks are widened before they carve. */
  reach: number;
  /** Without a shell: how far behind SHARP's surface the trained splat makes way. */
  front: number;
}

export type SharpPreset = "shell" | "gradient" | "claim";

/** What the export asks the host for. */
export interface SharpDetail {
  preset: SharpPreset;
  /** Frames SHARP is run on, spread round the subject from the front one. */
  frames: number;
  /** The frame that shows the subject's front, counted from 1. */
  frontFrame: number;
  settings: Partial<SharpSettings>;
}

/** The script's defaults, before a preset. */
const BASE: SharpSettings = { lift: 0, sideOn: 0.25, beyond: 0.04, outside: 0.1, edge: 4, hidden: 0.01, spill: 0.1, even: 0, blend: 0, facing: 0, claim: false, shine: false, smooth: 0.03, layers: 12, reach: 6, front: 0.03 };

/** Every setting's value under each preset (host/sharp_fuse.py's PRESETS). */
export const SHARP_PRESETS: Record<SharpPreset, SharpSettings> = {
  shell: { ...BASE, sideOn: 0.4, lift: 0.004 },
  gradient: { ...BASE, sideOn: 0.4, lift: 0.004, blend: 0.1, facing: 0.9, shine: true },
  claim: { ...BASE, sideOn: 0.4, lift: 0.004, blend: 0.1, facing: 0.9, shine: true, claim: true },
};

/** The choices the panel offers: what each stands for. "front" is the one
 *  frame that gave the cleanest face in the tests; the other two go all
 *  round, sharing between frames or taking turns from the front one. */
export const SHARP_CHOICES = {
  front: { preset: "shell", frames: 1 },
  round: { preset: "gradient", frames: 8 },
  frontFirst: { preset: "claim", frames: 8 },
} as const satisfies Record<string, { preset: SharpPreset; frames: number }>;
export type SharpChoice = keyof typeof SHARP_CHOICES;
export const SHARP_FRAMES = [4, 8, 12, 16];

/** The advanced settings by what they are about, with the range each takes. */
export const SHARP_GROUPS: { id: "surface" | "cleanup" | "frames" | "lining"; fields: { key: Exclude<keyof SharpSettings, "claim" | "shine">; min: number; max: number; step: number }[] }[] = [
  { id: "surface", fields: [{ key: "lift", min: 0, max: 0.05, step: 0.001 }, { key: "sideOn", min: 0, max: 0.95, step: 0.05 }, { key: "beyond", min: 0.005, max: 0.5, step: 0.005 }] },
  { id: "cleanup", fields: [{ key: "outside", min: 0, max: 1, step: 0.05 }, { key: "edge", min: 0, max: 64, step: 1 }, { key: "hidden", min: 0, max: 1, step: 0.005 }, { key: "spill", min: 0, max: 1, step: 0.01 }, { key: "even", min: 0, max: 72, step: 12 }] },
  { id: "frames", fields: [{ key: "blend", min: 0, max: 1, step: 0.05 }, { key: "facing", min: 0, max: 0.99, step: 0.05 }] },
  { id: "lining", fields: [{ key: "smooth", min: 0.001, max: 0.5, step: 0.005 }, { key: "layers", min: 1, max: 64, step: 1 }, { key: "reach", min: 0, max: 64, step: 1 }, { key: "front", min: 0, max: 1, step: 0.01 }] },
];

/** The settings a detail runs with: its preset's, then its own. */
export function sharpSettings(d: Pick<SharpDetail, "preset" | "settings">): SharpSettings {
  return { ...SHARP_PRESETS[d.preset], ...d.settings };
}

/** Only the settings that differ from the preset's: what is sent, and what a file's name says. */
export function sharpChanged(d: Pick<SharpDetail, "preset" | "settings">): Partial<SharpSettings> {
  const base = SHARP_PRESETS[d.preset];
  return Object.fromEntries(Object.entries(d.settings).filter(([k, v]) => v !== undefined && v !== base[k as keyof SharpSettings])) as Partial<SharpSettings>;
}

/** Part of a file name: "sharp-gradient-8f", with "-custom" when a setting was changed. */
export function sharpTag(d: SharpDetail): string {
  return `sharp-${d.preset}-${d.frames}f${Object.keys(sharpChanged(d)).length ? "-custom" : ""}`;
}

/** Set-ups the tests ran as they stand (docs/reports/tests): a preset, its
 *  frames, the settings changed, and the tests that ran it. The Advanced
 *  section offers them with their rating; the research PDF prints the same
 *  list. */
const SETUPS = [
  { id: "front", preset: "shell", frames: 1, settings: {}, tests: "11, 27–31" },
  { id: "frontThin", preset: "shell", frames: 1, settings: { lift: 0.002 }, tests: "9" },
  { id: "frontThick", preset: "shell", frames: 1, settings: { lift: 0.01 }, tests: "9, 11" },
  { id: "roundEven", preset: "gradient", frames: 8, settings: { even: 36 }, tests: "26–31" },
  { id: "frontSideOn", preset: "shell", frames: 1, settings: { sideOn: 0.25 }, tests: "9" },
  { id: "round", preset: "gradient", frames: 8, settings: {}, tests: "25, 27–31" },
  { id: "roundWide", preset: "gradient", frames: 8, settings: { facing: 0.7 }, tests: "25" },
  { id: "round16", preset: "gradient", frames: 16, settings: {}, tests: "20" },
  { id: "roundWidest", preset: "gradient", frames: 8, settings: { facing: 0.5 }, tests: "25, 33" },
  { id: "frontFirst", preset: "claim", frames: 8, settings: {}, tests: "16, 17, 20" },
  { id: "roundNoShine", preset: "gradient", frames: 8, settings: { shine: false }, tests: "20–24" },
  { id: "frontNoShell", preset: "shell", frames: 1, settings: { lift: 0 }, tests: "7, 8" },
  { id: "roundNoRule", preset: "gradient", frames: 8, settings: { facing: 0, shine: false }, tests: "16" },
  { id: "roundHard", preset: "gradient", frames: 8, settings: { blend: 0, facing: 0, shine: false }, tests: "14, 16" },
] as const satisfies readonly { id: string; preset: SharpPreset; frames: number; settings: Partial<SharpSettings>; tests: string }[];
export type SharpSetup = (typeof SETUPS)[number]["id"];
/** The ones the Advanced section shows before all are asked for: the best of each kind. */
export const SHARP_SETUPS_FIRST: readonly SharpSetup[] = ["front", "roundEven", "round", "frontFirst"];

/** Whether a detail is that set-up: its preset, its frames and nothing else changed. */
export function isSharpSetup(d: Pick<SharpDetail, "preset" | "frames" | "settings">, setup: { preset: SharpPreset; frames: number; settings: Partial<SharpSettings> }): boolean {
  const changed = sharpChanged(d);
  return d.preset === setup.preset && d.frames === setup.frames && Object.keys(changed).length === Object.keys(setup.settings).length && Object.entries(setup.settings).every(([k, v]) => changed[k as keyof SharpSettings] === v);
}

// ---- A predicted rating ----------------------------------------------------
// What the tests (docs/reports/tests) lead one to expect of a choice before
// it is run: a score from 1 to 5 in each of six categories, and what can go
// wrong. Worked out from the settings alone, so it knows nothing of the video
// at hand; the two subjects tested (a fox figure, a dragon bust) are all it
// stands on. The research PDF prints the same table (research_pdf.py asks
// this module).

export const SHARP_CATEGORIES = ["detail", "coverage", "clean", "turned", "tone", "speed"] as const;
export type SharpCategory = (typeof SHARP_CATEGORIES)[number];
export type SharpRisk = "oneSide" | "eye" | "belt" | "ragged" | "mottled" | "scraps" | "seams" | "darkBand" | "noShell" | "smears" | "leftovers" | "turns" | "slow" | "subject";
export interface SharpRating {
  /** 1 (poor) to 5 (as good as it gets here) in each category. */
  scores: Record<SharpCategory, number>;
  /** `sharpOverall` of the scores. */
  overall: number;
  risks: SharpRisk[];
  /** These very settings were run in a test; otherwise the scores are worked out from the nearest ones. */
  tested: boolean;
}

/** The trained splat by itself on the same scale: what a choice is up against. Coverage 0: no SHARP anywhere. */
export const SHARP_OFF: Record<SharpCategory, number> = { detail: 2, coverage: 0, clean: 5, turned: 5, tone: 5, speed: 5 };

/** One number for a row of scores, 1 to 5 with a decimal: what the result
 *  looks like (fine detail, clean edges, turned and tilted views twice each,
 *  tone once). Coverage and speed describe the choice, not the picture, and
 *  stay out. */
export function sharpOverall(scores: Record<SharpCategory, number>): number {
  return Math.round(((2 * scores.detail + 2 * scores.clean + 2 * scores.turned + scores.tone) / 7) * 10) / 10;
}

/** The trained splat by itself: what the default preset makes with SHARP off. */
export const SHARP_OFF_OVERALL = sharpOverall(SHARP_OFF);

export function sharpRating(d: SharpDetail): SharpRating {
  const s = sharpSettings(d);
  const many = d.frames > 1;
  const risks: SharpRisk[] = [];
  let scores: Record<SharpCategory, number>;
  if (!many) {
    // One frame as a shell: the sharpest from its own camera and no joins
    // (test 11). On six subjects: held to 40° round on two (tests 27, 29),
    // pale patches at 40° on the fox, smears at 20° on knitted cloth (test
    // 30), and the brown dragon's eye tore (test 28).
    scores = { detail: 5, coverage: 2, clean: 3, turned: 3, tone: 3, speed: 5 };
    risks.push("oneSide", "eye");
  } else {
    // Front-facing 0.9 leaves SHARP on 16% of the fox's surface with eight
    // frames and 20% with sixteen, and on 1 to 9% of five other subjects,
    // in patches with ragged edges that looked worse than the trained splat
    // alone (tests 27 to 31); 0.7 on 34% of the fox and no rule on 58%, with
    // pale patches and flecks (tests 18, 20).
    const strict = s.facing >= 0.85;
    const loose = s.facing < 0.6;
    scores = {
      detail: 3,
      coverage: (strict ? 2 : loose ? 4 : 3) - (d.frames <= 4 ? 1 : 0),
      clean: loose ? 1 : 2,
      turned: 4,
      // Shine: the dark band on glossy parts from behind is all but gone (tests 21 to 25).
      tone: s.shine ? 4 : 2,
      speed: d.frames <= 4 ? 4 : d.frames <= 8 ? 3 : d.frames <= 16 ? 2 : 1,
    };
    risks.push(strict ? "belt" : "scraps");
    if (s.blend > 0) risks.push("ragged");
    else {
      // Hard edges between the frames' pieces (tests 12 to 15).
      scores.clean -= 1;
      risks.push("seams");
    }
    if (!s.shine) risks.push("darkBand");
    if (s.even > 0) {
      // The tone from cameras all round: the band's tone and its edge are gone, with pale mottling where SHARP thins out (test 26, and on five more subjects).
      scores.tone = 5;
      risks.push("mottled");
    }
    if (s.claim) {
      // The front frame's piece is whole; the others fill what is left (tests 16, 17).
      scores.turned -= 1;
      risks.push("turns");
    }
    if (d.frames >= 12) {
      // Sixteen frames took twice the time and were no better: the back the same, the face worse, more frames sharing the eyes (test 20).
      scores.clean -= 1;
      risks.push("slow", "eye");
    }
  }
  if (s.lift <= 0) {
    // SHARP inside the trained splat instead of a shell over it (tests 7 to 9).
    scores.clean -= 2;
    scores.turned -= 1;
    risks.push("noShell");
  }
  if (s.sideOn < 0.3) {
    scores.clean -= 1;
    risks.push("smears");
  }
  if (s.hidden <= 0 || s.spill <= 0) {
    // SHARP's second layer and the backdrop-coloured rims (test 11).
    scores.clean -= 1;
    risks.push("leftovers");
  }
  for (const key of SHARP_CATEGORIES) scores[key] = Math.min(5, Math.max(1, scores[key]));
  const tested = SETUPS.some((setup) => isSharpSetup(d, setup));
  risks.push("subject");
  return { scores, overall: sharpOverall(scores), risks, tested };
}

/** The tested set-ups with their overall score, best first. None of them
 *  scores as high as the trained splat by itself. */
export const SHARP_SETUPS = SETUPS.map((setup) => ({ ...setup, overall: sharpRating({ ...setup, frontFrame: 1 }).overall })).sort((a, b) => b.overall - a.overall);
