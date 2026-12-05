#!/usr/bin/env node
// SHARP's detail on a trained splat, asked of a training host from the
// command line: what the app's Export → "Detail from SHARP" does, with the
// same code (web/src/host/remote-stages.ts), for a project kept in a folder
// instead of the browser. Research use only: SHARP's model's licence.
//
//   node host/sharp-client.mjs <host url> <project folder> <out.ply>
//        [--preset shell|gradient|claim] [--frames 8] [--front 1]
//        [--set facing=0.9 --set claim=false ...] [--token <secret>] [--gpu auto|0|1]
//        [--session <file>]
//
// The project folder holds what the host is sent: images/ (the frames),
// masks/ (<frame>.png), sparse/0/ (the COLMAP model, with the cameras the
// training refined) and splat.ply (the trained splat). --front counts the
// frames from 1. --set takes the app's names for the fusion's settings
// (src/lib/sharp.ts). --session keeps which files the host already has, in
// a small file, so that a second run uploads nothing again.

import { existsSync, openAsBlob, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { SHARP_PRESETS } from "../src/lib/sharp.ts";
import { sharpRemote } from "../web/src/host/remote-stages.ts";

const args = process.argv.slice(2);
const taken = new Set();
const opt = (name, otherwise = null) => {
  const i = args.indexOf(`--${name}`);
  if (i < 0) return otherwise;
  taken.add(i).add(i + 1);
  return args[i + 1];
};
const settings = {};
for (const [i, a] of args.entries()) {
  if (a !== "--set") continue;
  taken.add(i).add(i + 1);
  const [key, value] = String(args[i + 1]).split("=");
  if (!(key in SHARP_PRESETS.shell)) throw new Error(`--set ${key}: the settings are ${Object.keys(SHARP_PRESETS.shell).join(", ")}`);
  settings[key] = value === "true" ? true : value === "false" ? false : Number(value);
}
const preset = opt("preset", "gradient");
const detail = { preset, frames: Number(opt("frames", preset === "shell" ? 1 : 8)), frontFrame: Number(opt("front", 1)), settings };
const host = { backend: process.env.SHARP_CLIENT_BACKEND ?? "gsplat", url: null, token: opt("token", process.env.GAUSIFY_HOST_TOKEN ?? ""), gpu: opt("gpu", "auto") };
const sessionFile = opt("session");
const [url, project, out] = args.filter((_, i) => !taken.has(i));
if (!url || !project || !out || !(preset in SHARP_PRESETS)) {
  console.error(readFileSync(new URL(import.meta.url), "utf8").split("\n").slice(1, 19).map((l) => l.replace(/^\/\/ ?/, "")).join("\n"));
  process.exit(2);
}
host.url = url.replace(/\/$/, "");
if (host.gpu !== "auto") host.gpu = Number(host.gpu);

const folder = (name, match) => ({
  list: async () => (existsSync(join(project, name)) ? readdirSync(join(project, name)).filter((n) => match.test(n)).sort() : []),
  read: (n) => openAsBlob(join(project, name, n)),
});
const session = sessionFile && existsSync(sessionFile) ? JSON.parse(readFileSync(sessionFile, "utf8")) : {};
let said = "";
const rep = {
  log: (line) => console.log(`  ${line}`),
  progress: (fraction, message) => {
    const line = `${Math.round(fraction * 100)}% ${message.key}${message.args ? ` ${Object.values(message.args).join("/")}` : ""}`;
    if (line !== said) console.log((said = line));
  },
};
const began = Date.now();
const { ply, stats } = await sharpRemote(await openAsBlob(join(project, "splat.ply")), folder("images", /\.(jpe?g|png|webp)$/i), folder("sparse/0", /\.bin$/), folder("masks", /\.png$/i), detail, host, session, rep, new AbortController().signal);
writeFileSync(out, Buffer.from(await ply.arrayBuffer()));
if (sessionFile) writeFileSync(sessionFile, JSON.stringify(session));
console.log(`${out}: ${stats.gaussians.toLocaleString("en")} Gaussians, ${stats.sharp.toLocaleString("en")} of them SHARP's from ${stats.frames.length} frames (${stats.frames.join(", ")}), preset ${stats.preset}; ${stats.seconds.toFixed(1)} s on the host (${stats.backend}), ${((Date.now() - began) / 1000).toFixed(1)} s in all`);
