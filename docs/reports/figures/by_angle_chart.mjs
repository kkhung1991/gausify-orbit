// chart33.mjs data.json out.png : two small charts a fusion (error to the video; fine contrast) by angle from SHARP's nearest frame.
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
const { chromium } = createRequire(import.meta.url)("playwright");
const data = JSON.parse(readFileSync(process.argv[2], "utf8"));
const BLUE = "#257de0", ORANGE = "#f47230";

function bars(rows, keys, max, step, fmt, ref) {
  const W = 520, H = 250, L = 46, R = 10, T = 14, B = 52, w = (W - L - R) / rows.length;
  const y = (v) => T + (H - T - B) * (1 - v / max);
  const ticks = Array.from({ length: Math.round(max / step) + 1 }, (_, i) => i * step);
  let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">`;
  for (const t of ticks) s += `<line x1="${L}" x2="${W - R}" y1="${y(t)}" y2="${y(t)}" stroke="#e6e6e6"/><text x="${L - 6}" y="${y(t) + 4}" text-anchor="end" class="tick">${fmt(t)}</text>`;
  if (ref != null) s += `<line x1="${L}" x2="${W - R}" y1="${y(ref.at)}" y2="${y(ref.at)}" stroke="#666" stroke-dasharray="4 3"/><text x="${L + 4}" y="${y(ref.at) - 5}" class="tick">${ref.label}</text>`;
  rows.forEach((row, i) => {
    const x0 = L + i * w, bw = Math.min(34, (w - 16) / 2);
    keys.forEach((k, j) => {
      const v = row[k.key], x = x0 + w / 2 + (j - 1) * (bw + 2) + 1, top = y(v), h = y(0) - top, r = Math.min(4, h);
      s += `<path d="M${x},${y(0)} V${top + r} Q${x},${top} ${x + r},${top} H${x + bw - r} Q${x + bw},${top} ${x + bw},${top + r} V${y(0)} Z" fill="${k.color}"/>`;
    });
    const words = row.label.split("|");
    words.forEach((word, n) => (s += `<text x="${x0 + w / 2}" y="${H - B + 16 + n * 13}" text-anchor="middle" class="tick">${word}</text>`));
  });
  return s + `<line x1="${L}" x2="${W - R}" y1="${y(0)}" y2="${y(0)}" stroke="#999"/></svg>`;
}

const html = `<!doctype html><meta charset="utf-8"><style>
body{margin:0;background:#fff;color:#191919;font:14px/1.4 -apple-system,"Segoe UI",Inter,Helvetica,Arial,sans-serif}
main{width:1120px;padding:26px 30px}
h1{font-size:21px;margin:0 0 4px} h2{font-size:16px;margin:26px 0 2px} h3{font-size:13px;font-weight:600;margin:10px 0 0;color:#191919}
p{margin:2px 0;color:#666} .tick{font-size:11px;fill:#666}
.legend{display:flex;gap:18px;margin:10px 0 0;color:#191919} .sw{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.pair{display:flex;gap:20px} table{border-collapse:collapse;margin:6px 0 0;font-size:12.5px} td,th{padding:3px 10px;border-bottom:1px solid #e6e6e6;text-align:right} th:first-child,td:first-child{text-align:left} th{color:#666;font-weight:600}
</style><main>
<h1>${data.title}</h1><p>${data.subtitle}</p>
<div class="legend"><span><span class="sw" style="background:${BLUE}"></span>trained splat alone</span><span><span class="sw" style="background:${ORANGE}"></span>fused splat (trained + SHARP)</span></div>
${data.fusions
  .map((f) => {
    const errMax = 0.12, fineMax = 1.25; // the same scales for every fusion, so that they compare
    return `<h2>${f.name}</h2><p>${f.note}</p><div class="pair">
<div><h3>Error against the video's frame (0 = identical; lower is better)</h3>${bars(f.rows, [{ key: "trained", color: BLUE }, { key: "fused", color: ORANGE }], errMax, 0.03, (v) => v.toFixed(2))}</div>
<div><h3>Fine contrast (1 = as much fine detail as the video's frame)</h3>${bars(f.rows, [{ key: "fineTrained", color: BLUE }, { key: "fineFused", color: ORANGE }], fineMax, 0.25, (v) => v.toFixed(2), { at: 1, label: "the video's frame" })}</div></div>
<table><tr><th>from SHARP's nearest frame</th><th>frames</th><th>error, trained</th><th>error, fused</th><th>fused ÷ trained</th><th>fine contrast, trained</th><th>fine contrast, fused</th></tr>
${f.rows.map((r) => `<tr><td>${r.label.replace("|", " ")}</td><td>${r.frames}</td><td>${r.trained.toFixed(4)}</td><td>${r.fused.toFixed(4)}</td><td>${(r.fused / r.trained).toFixed(1)}×</td><td>${r.fineTrained.toFixed(2)}</td><td>${r.fineFused.toFixed(2)}</td></tr>`).join("")}</table>`;
  })
  .join("")}
</main>`;
const b = await chromium.launch();
const p = await b.newPage({ viewport: { width: 1180, height: 800 }, deviceScaleFactor: 2 });
await p.setContent(html);
await (await p.$("main")).screenshot({ path: process.argv[3] });
await b.close();
console.log(process.argv[3]);
