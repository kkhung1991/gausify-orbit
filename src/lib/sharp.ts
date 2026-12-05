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
  /** What is kept takes the trained splat's tone again, over this share of the picture's width; 0: not at all. */
  tone: number;
  /** Width of the gradient between frames and at SHARP's edge; 0: hard edges. */
  blend: number;
  /** A frame has only what it looks at from the front: the least cosine; 0: no limit. */
  facing: number;
  /** The frames take turns from the front one instead of sharing. */
  claim: boolean;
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
const BASE: SharpSettings = { lift: 0, sideOn: 0.25, beyond: 0.04, outside: 0.1, edge: 4, hidden: 0.01, spill: 0.1, tone: 0, blend: 0, facing: 0, claim: false, smooth: 0.03, layers: 12, reach: 6, front: 0.03 };

/** Every setting's value under each preset (host/sharp_fuse.py's PRESETS). */
export const SHARP_PRESETS: Record<SharpPreset, SharpSettings> = {
  shell: { ...BASE, sideOn: 0.4, lift: 0.004 },
  gradient: { ...BASE, sideOn: 0.4, lift: 0.004, blend: 0.1, facing: 0.9 },
  claim: { ...BASE, sideOn: 0.4, lift: 0.004, blend: 0.1, facing: 0.9, claim: true },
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
export const SHARP_GROUPS: { id: "surface" | "cleanup" | "frames" | "lining"; fields: { key: Exclude<keyof SharpSettings, "claim">; min: number; max: number; step: number }[] }[] = [
  { id: "surface", fields: [{ key: "lift", min: 0, max: 0.05, step: 0.001 }, { key: "sideOn", min: 0, max: 0.95, step: 0.05 }, { key: "beyond", min: 0.005, max: 0.5, step: 0.005 }] },
  { id: "cleanup", fields: [{ key: "outside", min: 0, max: 1, step: 0.05 }, { key: "edge", min: 0, max: 64, step: 1 }, { key: "hidden", min: 0, max: 1, step: 0.005 }, { key: "spill", min: 0, max: 1, step: 0.01 }, { key: "tone", min: 0, max: 0.2, step: 0.002 }] },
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
