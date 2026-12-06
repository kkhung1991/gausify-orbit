#!/usr/bin/env node
// Stand-in for host/cutout.py, host/poses.py, host/mesh.py and host/sharp_fuse.py's stage, for developing and testing
// the host without a GPU or the Python packages (`node host/server.mjs
// --fake`): speaks their output protocol and writes files of the right
// names, with made-up contents.
//
//   node host/fake-stage.mjs cutout|poses|mesh <project files> [--triangles N]
//   node host/fake-stage.mjs sharp <project files> [--frames N] [--front-frame F] [--preset P] [settings]
//
// FAKE_STEP_MS: delay per image (default 20). FAKE_FAIL=1: dies midway.

import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { join, parse } from "node:path";

const [kind, data] = process.argv.slice(2);
const stepMs = Number(process.env.FAKE_STEP_MS ?? 20);
const say = (e) => console.log(JSON.stringify(e));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const images = kind === "mesh" ? [] : readdirSync(join(data, "images")).sort();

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
} else if (kind === "mesh") {
  // A tetrahedron, in mesh.py's layout: position, normal and colour per
  // vertex (27 bytes), then triangles (a count byte and three int32).
  const corners = [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]];
  const faces = [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]];
  const masks = existsSync(join(data, "masks")) ? readdirSync(join(data, "masks")).length : 0;
  // With the frames there the real one presses the splat flat first.
  const frames = existsSync(join(data, "images")) ? readdirSync(join(data, "images")).length : 0;
  say({ t: "log", line: `mesh: a stand-in, no splat rendered (${statSync(join(data, "splat.ply")).size} bytes of splat, ${masks} masks${frames ? `, ${frames} frames to press it flat by` : ""})` });
  if (frames) say({ t: "progress", phase: "flattening", i: 1, n: 2 });
  for (const i of [1, 2]) {
    await sleep(stepMs);
    if (process.env.FAKE_FAIL && i === 2) {
      console.error("torch.OutOfMemoryError: CUDA out of memory");
      process.exit(1);
    }
    say({ t: "progress", phase: "depth", i, n: 2 });
  }
  const head = `ply\nformat binary_little_endian 1.0\nelement vertex 4\n${["x", "y", "z", "nx", "ny", "nz"].map((n) => `property float ${n}\n`).join("")}${["red", "green", "blue"].map((n) => `property uchar ${n}\n`).join("")}element face 4\nproperty list uchar int vertex_indices\nend_header\n`;
  const body = Buffer.alloc(4 * 27 + 4 * 13);
  for (const [i, c] of corners.entries()) {
    for (let k = 0; k < 3; k++) {
      body.writeFloatLE(c[k], 27 * i + 4 * k);
      body.writeFloatLE(c[k] / Math.sqrt(3), 27 * i + 12 + 4 * k);
    }
    body.set([255, 128, 64 * i], 27 * i + 24);
  }
  for (const [i, f] of faces.entries()) {
    body.writeUInt8(3, 108 + 13 * i);
    for (let k = 0; k < 3; k++) body.writeInt32LE(f[k], 108 + 13 * i + 1 + 4 * k);
  }
  mkdirSync(join(data, "mesh"), { recursive: true });
  writeFileSync(join(data, "mesh", "mesh.ply"), Buffer.concat([Buffer.from(head), body]));
  writeFileSync(join(data, "mesh", "mesh.obj"), "# a stand-in\n");
  await sleep(stepMs);
  say({ t: "progress", phase: "writing", i: 1, n: 1 });
  const asked = process.argv.indexOf("--triangles");
  say({ t: "result", vertices: 4, triangles: 4, frames: masks, points: 1000, openEdges: 0, asked: asked > 0 ? Number(process.argv[asked + 1]) : null, backend: "stand-in · host" });
} else if (kind === "sharp") {
  // The trained splat with a line added: which frames SHARP "saw", and how.
  const given = process.argv.slice(4);
  const value = (flag, otherwise) => (given.includes(flag) ? given[given.indexOf(flag) + 1] : otherwise);
  const stems = images.map((n) => parse(n).name).filter((s) => existsSync(join(data, "masks", `${s}.png`)));
  const count = Math.min(stems.length, Number(value("--frames", 8)));
  const preset = value("--preset", count > 1 ? "gradient" : "shell");
  const front = value("--front-frame", stems[0]);
  const first = Math.max(0, stems.findIndex((s) => s === front || String(Number(s)) === String(Number(front))));
  // Spread round the orbit from the front one, as the stage's are.
  const frames = Array.from({ length: count }, (_, i) => stems[(first + Math.round((i * stems.length) / count)) % stems.length]);
  say({ t: "log", line: `sharp: a stand-in, no model; preset ${preset}, ${count} of ${stems.length} frames: ${frames.join(", ")}` });
  for (const [i] of frames.entries()) {
    await sleep(stepMs);
    if (process.env.FAKE_FAIL && i === 1) {
      console.error("torch.OutOfMemoryError: CUDA out of memory");
      process.exit(1);
    }
    say({ t: "progress", phase: "sharp", i: i + 1, n: count });
  }
  say({ t: "progress", phase: "mesh", i: 1, n: 1 });
  await sleep(stepMs);
  say({ t: "progress", phase: "fuse", i: count, n: count });
  mkdirSync(join(data, "sharp"), { recursive: true });
  const fused = Buffer.concat([readFileSync(join(data, "splat.ply")), Buffer.from(`\n+ SHARP: ${preset}, ${frames.join(" ")}`)]);
  writeFileSync(join(data, "sharp", "fused.ply"), fused);
  say({ t: "progress", phase: "writing", i: 1, n: 1 });
  say({ t: "result", preset, frames, settings: {}, asked: given, sharp: 1000 * count, trained: 5000, gaussians: 5000 + 1000 * count, bytes: fused.length, backend: "stand-in · host" });
} else {
  console.error(`unknown stage "${kind}"`);
  process.exit(2);
}
