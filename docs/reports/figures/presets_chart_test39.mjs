// presets_chart_test39.mjs out.png : test 39, what each preset scores for its training time, two subjects.
import { createRequire } from "node:module";
const { chromium } = createRequire(import.meta.url)("playwright");
const BLUE = "#257de0", ORANGE = "#e8662a";
// 14 held-out frames at the video's own size, never sharpened, cameras fitted:
// [name, what it sets, PSNR dB, SSIM, fine contrast, Gaussians, minutes of training, on the line of steps, {column: [dx, dy, anchor] of the label}]
const subjects = [
  { name: "fish character", colour: ORANGE, rows: [
    ["Quick look", "5,000 steps at 1280 px, colours of degree 1", 26.02, 0.9276, 0.908, 371863, 0.92, true, { 4: [2, -11, "end"], 2: [10, 4, "start"] }],
    ["Fast", "7,000 steps", 26.67, 0.9336, 0.896, 365254, 1.73, true, { 4: [0, 20, "middle"], 2: [10, 14, "start"] }],
    ["Light", "15,000 steps, 200,000 Gaussians at most", 26.93, 0.9346, 0.897, 189320, 2.99, false, { 4: [0, 20, "middle"], 2: [0, 20, "middle"] }],
    ["AI turnaround", "15,000 steps (the default)", 27.07, 0.9371, 0.939, 366368, 4.1, true, { 4: [-6, -12, "end"], 2: [8, 18, "start"] }],
    ["not sharpened", "15,000 steps, the frames as they are", 27.35, 0.9402, 0.78, 362831, 4.2, false, { 4: [0, -11, "middle"], 2: [0, 21, "middle"] }],
    ["Maximum", "30,000 steps", 27.15, 0.9382, 0.967, 373580, 8.53, true, { 4: [0, -11, "end"], 2: [0, -11, "end"] }],
  ] },
  { name: "blue character", colour: BLUE, rows: [
    ["Quick look", "5,000 steps at 1280 px, colours of degree 1", 26.25, 0.917, 0.959, 368180, 0.89, true],
    ["Fast", "7,000 steps", 27.36, 0.9308, 0.894, 360056, 2.1, true],
    ["AI turnaround", "15,000 steps (the default)", 27.46, 0.9311, 0.946, 346389, 4.67, true],
  ] },
];
const stars = (r, top) => Math.max(0, Math.min(5, 5 * Math.min(1, r[4]) - Math.max(0, top - r[2])));
const XMAX = Math.ceil(Math.max(...subjects.flatMap((s) => s.rows.map((r) => r[6]))));
function plot(k, lo, hi, step, fmt, digits, line) {
  const W = 540, H = 320, L = 46, R = 60, T = 14, B = 40, PAD = 14;
  const x = (v) => L + PAD + ((W - L - R - PAD) * v) / XMAX, y = (v) => T + ((H - T - B) * (hi - v)) / (hi - lo);
  let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">`;
  for (let t = lo; t <= hi + 1e-9; t += step) s += `<line x1="${L}" x2="${W - R}" y1="${y(t)}" y2="${y(t)}" stroke="#e6e6e6"/><text x="${L - 8}" y="${y(t) + 4}" text-anchor="end" class="tick">${fmt(t)}</text>`;
  if (line != null) s += `<line x1="${L}" x2="${W - R}" y1="${y(line)}" y2="${y(line)}" stroke="#191919" stroke-dasharray="3 3"/><text x="${W - R + 6}" y="${y(line) + 4}" class="tick" fill="#191919">the video</text>`;
  for (let v = 0; v <= XMAX; v += 1) s += `<text x="${x(v)}" y="${H - B + 18}" text-anchor="middle" class="tick">${v}</text>`;
  s += `<text x="${(L + W - R) / 2}" y="${H - 4}" text-anchor="middle" class="tick">minutes of training (L40S)</text>`;
  subjects.forEach((sub, n) => {
    const steps = sub.rows.filter((r) => r[7]);
    s += `<polyline fill="none" stroke="${sub.colour}" stroke-width="2" points="${steps.map((r) => `${x(r[6])},${y(r[k])}`).join(" ")}"/>`;
    for (const r of sub.rows) {
      s += `<circle cx="${x(r[6])}" cy="${y(r[k])}" r="5" fill="${r[7] ? sub.colour : "#fff"}" stroke="${r[7] ? "#fff" : sub.colour}" stroke-width="2"/>`;
      if (n === 0) {
        const [dx, dy, anchor] = (r[8] ?? {})[k] ?? [0, -11, "middle"];
        s += `<text x="${x(r[6]) + dx}" y="${y(r[k]) + dy}" text-anchor="${anchor}" class="tick" fill="#191919" paint-order="stroke" stroke="#fff" stroke-width="4" stroke-linejoin="round">${r[0]}</text>`;
      }
    }
  });
  return s + "</svg>";
}
const html = `<!doctype html><meta charset="utf-8"><style>
body{margin:0;background:#fff;color:#191919;font:14px/1.4 -apple-system,"Segoe UI",Inter,Helvetica,Arial,sans-serif}
main{width:1120px;padding:26px 30px}
h1{font-size:21px;margin:0 0 4px} h3{font-size:13px;font-weight:600;margin:14px 0 0} p{margin:2px 0;color:#555}
.pair{display:flex;gap:24px} .tick{font-size:12px;fill:#666}
.key span{display:inline-block;width:11px;height:11px;border-radius:3px;margin:0 6px 0 16px;vertical-align:-1px} .key{margin:10px 0 0;color:#191919}
table{border-collapse:collapse;margin-top:16px;width:100%} th,td{padding:5px 10px;border-bottom:1px solid #e6e6e6;text-align:right;font-variant-numeric:tabular-nums} th{font-weight:600;color:#555;font-size:12px} td:first-child,th:first-child,td:nth-child(2),th:nth-child(2),td:nth-child(3),th:nth-child(3){text-align:left}
</style><main>
<h1>Test 39 · What each preset gives for its time (fish character, blue character)</h1>
<p>Trainings from scratch on the same 206 frames and cameras, the frames sharpened by 100% (but in "not sharpened"). Every splat is scored against the video's own frames, not sharpened: 14 frames kept out of the training. Filled points joined by the line: more steps (Quick look also trains at 1280 pixels). Hollow points: another setting at 15,000 steps.</p>
<p class="key">${subjects.map((s, i) => `<span style="background:${s.colour}${i ? "" : ";margin-left:0"}"></span>${s.name}${i ? " (same order along its line)" : ""}`).join("")}</p>
<div class="pair">
<div><h3>Fine contrast (1 = as much as the video's frame)</h3>${plot(4, 0.7, 1.0, 0.1, (v) => v.toFixed(1), 2, 1)}</div>
<div><h3>Likeness to the video's frames (PSNR, dB; higher is better)</h3>${plot(2, 25.5, 28, 0.5, (v) => v.toFixed(1), 1, null)}</div>
</div>
<table><tr><th>subject</th><th>training</th><th>what it sets</th><th>PSNR, dB</th><th>SSIM</th><th>fine contrast</th><th>Gaussians</th><th>minutes</th><th>quality, of 5</th><th>quality per minute</th></tr>
${subjects.flatMap((s) => { const top = Math.max(...s.rows.filter((r) => r[0] !== "not sharpened").map((r) => r[2])); return s.rows.map((r, i) => `<tr><td>${i ? "" : s.name}</td><td>${r[0]}</td><td>${r[1]}</td><td>${r[2].toFixed(2)}</td><td>${r[3].toFixed(3)}</td><td>${r[4].toFixed(3)}</td><td>${r[5].toLocaleString("en")}</td><td>${r[6].toFixed(1)}</td><td>${stars(r, top).toFixed(1)}</td><td>${(stars(r, top) / r[6]).toFixed(1)}</td></tr>`); }).join("")}</table>
<p style="margin-top:10px">Quality: 5 × the fine contrast kept, less one point for every dB behind the subject's best preset here (the blue character has no Maximum, so its numbers are against its own AI turnaround). The scales do not start at zero. The PSNR of 14 frames wobbles by about 0.2 dB from one training to the next.</p>
</main>`;
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1180, height: 700 }, deviceScaleFactor: 2 });
await page.setContent(html);
await (await page.$("main")).screenshot({ path: process.argv[2] });
await browser.close();
