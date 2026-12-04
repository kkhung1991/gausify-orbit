#!/usr/bin/env node
// Stand-in for host/cutout.py and host/poses.py, for developing and testing
// the host without a GPU or the Python packages (`node host/server.mjs
// --fake`): speaks their output protocol and writes files of the right
// names, with made-up contents.
//
//   node host/fake-stage.mjs cutout|poses <project files>
//
// FAKE_STEP_MS: delay per image (default 20). FAKE_FAIL=1: dies midway.

import { mkdirSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { join, parse } from "node:path";

const [kind, data] = process.argv.slice(2);
const stepMs = Number(process.env.FAKE_STEP_MS ?? 20);
const say = (e) => console.log(JSON.stringify(e));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const images = readdirSync(join(data, "images")).sort();

if (kind === "cutout") {
  mkdirSync(join(data, "masks"), { recursive: true });
  say({ t: "log", line: "cutout: a stand-in, no model" });
  for (const [i, name] of images.entries()) {
    await sleep(stepMs);
    if (process.env.FAKE_FAIL && i === 1) {
      console.error("onnxruntime: CUDA out of memory");
      process.exit(1);
    }
    writeFileSync(join(data, "masks", `${parse(name).name}.png`), `mask of ${name}`);
    say({ t: "progress", i: i + 1, n: images.length });
  }
  say({ t: "result", count: images.length, meanCoverage: 0.25, backend: "stand-in · host" });
} else if (kind === "poses") {
  rmSync(join(data, "sparse"), { recursive: true, force: true });
  mkdirSync(join(data, "sparse", "0"), { recursive: true });
  for (const phase of ["features", "matching", "mapping"]) {
    await sleep(stepMs);
    say({ t: "progress", phase, i: images.length, n: images.length });
  }
  const masked = process.argv.includes("--masks");
  for (const f of ["cameras.bin", "images.bin", "points3D.bin"]) writeFileSync(join(data, "sparse", "0", f), `${f} for ${images.length} images${masked ? ", masked" : ""}`);
  say({ t: "result", registered: images.length, total: images.length, points: 1000, meanError: 0.5, focal: 1200, mapper: "stand-in · host" });
} else {
  console.error(`unknown stage "${kind}"`);
  process.exit(2);
}
