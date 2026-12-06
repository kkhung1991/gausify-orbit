// chart34.mjs out.png : test 34, what training on the video does to a splat that starts with SHARP's Gaussians.
import { createRequire } from "node:module";
const { chromium } = createRequire(import.meta.url)("playwright");
const BLUE = "#257de0", ORANGE = "#e8662a", TEAL = "#0f9d8a";
const S = [
  { name: "trained splat alone (no SHARP)", color: BLUE },
  { name: "eight SHARP frames laid on", color: ORANGE },
  { name: "one SHARP frame laid on", color: TEAL },
];
// held-out frames (14), cameras fitted: [step, PSNR dB, fine contrast]
const usual = [
  [[0, 24.95, 0.767], [1000, 24.59, 0.782], [2000, 24.77, 0.78], [3000, 24.99, 0.792], [4000, 24.78, 0.776]],
  [[0, 22.14, 0.798], [1000, 24.09, 0.771], [2000, 24.32, 0.773], [3000, 24.69, 0.788], [4000, 24.65, 0.773]],
  [[0, 21.52, 0.864], [1000, 24.02, 0.765], [2000, 24.25, 0.769], [3000, 24.63, 0.786], [4000, 24.63, 0.77]],
];
const gentle = [
  [[0, 24.95, 0.767], [500, 24.75, 0.781], [1000, 24.81, 0.777], [2000, 25.0, 0.779], [3000, 25.1, 0.789], [4000, 24.9, 0.782]],
  [[0, 22.13, 0.798], [500, 24.07, 0.772], [1000, 24.3, 0.773], [2000, 24.56, 0.778], [3000, 24.69, 0.788], [4000, 24.54, 0.783]],
  [[0, 21.52, 0.864], [500, 23.91, 0.772], [1000, 24.17, 0.769], [2000, 24.42, 0.775], [3000, 24.57, 0.784], [4000, 24.41, 0.78]],
];
function lines(sets, k, lo, hi, step, fmt) {
  const W = 540, H = 250, L = 46, R = 14, T = 12, B = 30;
  const x = (v) => L + ((W - L - R) * v) / 4000, y = (v) => T + (H - T - B) * (1 - (v - lo) / (hi - lo));
  let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">`;
  for (let t = lo; t <= hi + 1e-9; t += step) s += `<line x1="${L}" x2="${W - R}" y1="${y(t)}" y2="${y(t)}" stroke="#e6e6e6"/><text x="${L - 6}" y="${y(t) + 4}" text-anchor="end" class="tick">${fmt(t)}</text>`;
  for (const t of [0, 1000, 2000, 3000, 4000]) s += `<text x="${x(t)}" y="${H - 10}" text-anchor="${t === 4000 ? "end" : "middle"}" class="tick">${t === 0 ? "start" : t.toLocaleString("en") + " steps"}</text>`;
  sets.forEach((pts, i) => {
    s += `<polyline fill="none" stroke="${S[i].color}" stroke-width="2" stroke-linejoin="round" points="${pts.map((p) => x(p[0]) + "," + y(p[k])).join(" ")}"/>`;
    for (const p of pts) s += `<circle cx="${x(p[0])}" cy="${y(p[k])}" r="4" fill="${S[i].color}" stroke="#fff" stroke-width="2"/>`;
  });
  // the starts, labelled (the ends lie on one another: the table has them)
  sets.forEach((pts, i) => (s += `<text x="${x(0) + (k === 1 && i > 0 ? 12 : 9)}" y="${y(pts[0][k]) + (k === 1 ? (i === 0 ? -8 : 15) : i === 0 ? 14 : 4)}" class="tick" fill="#191919" paint-order="stroke" stroke="#fff" stroke-width="4" stroke-linejoin="round">${fmt(pts[0][k])}</text>`));
  return s + "</svg>";
}
// where SHARP's layer shows, at SHARP's own frame (one frame; 2 cameras): [label, error, fine contrast, has SHARP]
const own = [
  ["trained splat|(no SHARP)", 0.0123, 0.63, 0], ["one SHARP frame|laid on", 0.0135, 0.84, 1], ["…then trained|4,000 steps", 0.011, 0.64, 1], ["…trained the|gentle way", 0.0111, 0.66, 1], ["trained longer|(no SHARP)", 0.0109, 0.65, 0],
];
function bars(k, max, step, fmt, ref) {
  const W = 540, H = 250, L = 46, R = 14, T = 20, B = 44, w = (W - L - R) / own.length, bw = 44;
  const y = (v) => T + (H - T - B) * (1 - v / max);
  let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">`;
  for (let t = 0; t <= max + 1e-9; t += step) s += `<line x1="${L}" x2="${W - R}" y1="${y(t)}" y2="${y(t)}" stroke="#e6e6e6"/><text x="${L - 6}" y="${y(t) + 4}" text-anchor="end" class="tick">${fmt(t)}</text>`;
  if (ref) s += `<line x1="${L}" x2="${W - R}" y1="${y(ref.at)}" y2="${y(ref.at)}" stroke="#666" stroke-dasharray="4 3"/><text x="${W - R - 4}" y="${y(ref.at) - 5}" text-anchor="end" class="tick">${ref.label}</text>`;
  own.forEach((row, i) => {
    const xc = L + i * w + w / 2, x0 = xc - bw / 2, top = y(row[k]), r = 4;
    s += `<path d="M${x0},${y(0)} V${top + r} Q${x0},${top} ${x0 + r},${top} H${x0 + bw - r} Q${x0 + bw},${top} ${x0 + bw},${top + r} V${y(0)} Z" fill="${row[3] ? TEAL : BLUE}"/>`;
    s += `<text x="${xc}" y="${top - 5}" text-anchor="middle" class="tick" fill="#191919">${k === 1 ? row[k].toFixed(4) : row[k].toFixed(2)}</text>`;
    row[0].split("|").forEach((word, n) => (s += `<text x="${xc}" y="${H - B + 16 + n * 13}" text-anchor="middle" class="tick">${word}</text>`));
  });
  return s + `<line x1="${L}" x2="${W - R}" y1="${y(0)}" y2="${y(0)}" stroke="#999"/></svg>`;
}
const table = (sets) => `<table><tr><th>start</th>${sets[0].map((p) => `<th>${p[0] === 0 ? "start" : p[0].toLocaleString("en")}</th>`).join("")}</tr>${sets.map((pts, i) => `<tr><td><span class="sw" style="background:${S[i].color}"></span>${S[i].name}</td>${pts.map((p) => `<td>${p[1].toFixed(2)} dB · ${p[2].toFixed(2)}</td>`).join("")}</tr>`).join("")}</table>`;
const row = (title, note, sets) => `<h2>${title}</h2><p>${note}</p><div class="pair">
<div><h3>Likeness to held-out frames (PSNR, dB; higher is better)</h3>${lines(sets, 1, 21, 25.5, 1.5, (v) => v.toFixed(1))}</div>
<div><h3>Fine contrast on held-out frames (1 = as much as the video's frame)</h3>${lines(sets, 2, 0.74, 0.88, 0.02, (v) => v.toFixed(2))}</div></div>${table(sets)}`;
const html = `<!doctype html><meta charset="utf-8"><style>
body{margin:0;background:#fff;color:#191919;font:14px/1.4 -apple-system,"Segoe UI",Inter,Helvetica,Arial,sans-serif}
main{width:1120px;padding:26px 30px}
h1{font-size:21px;margin:0 0 4px} h2{font-size:16px;margin:26px 0 2px} h3{font-size:13px;font-weight:600;margin:10px 0 0}
p{margin:2px 0;color:#666;max-width:1050px} .tick{font-size:11px;fill:#666}
.legend{display:flex;gap:18px;margin:10px 0 0} .sw{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.pair{display:flex;gap:20px} table{border-collapse:collapse;margin:6px 0 0;font-size:12.5px} td,th{padding:3px 10px;border-bottom:1px solid #e6e6e6;text-align:right} th:first-child,td:first-child{text-align:left} th{color:#666;font-weight:600}
</style><main>
<h1>Test 34 · SHARP as a start, the video as the judge (grey dragon)</h1>
<p>Three splats trained 4,000 more steps on the video's 206 frames; scored on 14 frames kept out of the training. A start with SHARP begins with more fine contrast and 3 dB less likeness; within 1,000 steps both are where the trained splat alone is, and stay there.</p>
<div class="legend">${S.map((s) => `<span><span class="sw" style="background:${s.color}"></span>${s.name}</span>`).join("")}</div>
${row("The usual training (MCMC: noise, relocation, opacity and scale kept low)", "Each cell of the table: likeness · fine contrast.", usual)}
${row("The gentle training (no noise, no relocation, no regularisers)", "The same, with nothing in the training that moves or thins Gaussians by itself. SHARP's fine contrast is gone by the first reading (500 steps) all the same.", gentle)}
<h2>From SHARP's own frame, where SHARP's layer shows (one frame; 2 cameras)</h2><p>The one place the fused splat was right (test 33). Training on the video takes its extra fine contrast away there too, and leaves what training longer without SHARP gives.</p>
<div class="legend"><span><span class="sw" style="background:${BLUE}"></span>no SHARP in it</span><span><span class="sw" style="background:${TEAL}"></span>started with one SHARP frame</span></div>
<div class="pair"><div><h3>Fine contrast (1 = as much as the video's frame)</h3>${bars(2, 1.0, 0.25, (v) => v.toFixed(2), { at: 1, label: "the video's frame" })}</div>
<div><h3>Error against the video's frame (0 = identical; lower is better)</h3>${bars(1, 0.016, 0.004, (v) => v.toFixed(3))}</div></div>
</main>`;
const b = await chromium.launch();
const p = await b.newPage({ viewport: { width: 1180, height: 800 }, deviceScaleFactor: 2 });
await p.setContent(html);
await (await p.$("main")).screenshot({ path: process.argv[2] });
await b.close();
