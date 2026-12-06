// sharpen_chart_test37.mjs out.png : test 37, trainings from scratch on frames sharpened by 0 to 200 %, two subjects.
import { createRequire } from "node:module";
const { chromium } = createRequire(import.meta.url)("playwright");
const BLUE = "#257de0", ORANGE = "#e8662a";
// 14 held-out frames at the video's own size, never sharpened, cameras fitted: [sharpen %, PSNR dB, SSIM, fine contrast, Gaussians, minutes]
const subjects = [
  { name: "grey dragon head", colour: BLUE, rows: [[0, 25.15, 0.9337, 0.789, 320125, 4.9], [50, 25.03, 0.9335, 0.813, 323016, 5.0], [100, 25.11, 0.9333, 0.841, 326455, 5.0], [150, 25.02, 0.9331, 0.871, 328759, 4.9], [200, 24.96, 0.9321, 0.903, 330468, 5.0]] },
  { name: "fish character", colour: ORANGE, rows: [[0, 27.35, 0.9402, 0.780, 362831, 4.2], [100, 27.07, 0.9371, 0.939, 366368, 4.1]] },
];
function plot(k, lo, hi, step, fmt, digits, line) {
  const W = 540, H = 300, L = 46, R = 130, T = 14, B = 40, PAD = 18;
  const x = (v) => L + PAD + ((W - L - R - PAD) * v) / 200, y = (v) => T + ((H - T - B) * (hi - v)) / (hi - lo);
  let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">`;
  for (let t = lo; t <= hi + 1e-9; t += step) s += `<line x1="${L}" x2="${W - R}" y1="${y(t)}" y2="${y(t)}" stroke="#e6e6e6"/><text x="${L - 8}" y="${y(t) + 4}" text-anchor="end" class="tick">${fmt(t)}</text>`;
  if (line != null) s += `<line x1="${L}" x2="${W - R}" y1="${y(line)}" y2="${y(line)}" stroke="#191919" stroke-dasharray="3 3"/><text x="${W - R + 8}" y="${y(line) + 4}" class="tick" fill="#191919">the video</text>`;
  for (const v of [0, 50, 100, 150, 200]) s += `<text x="${x(v)}" y="${H - B + 18}" text-anchor="middle" class="tick">${v === 0 ? "off" : v + "%"}</text>`;
  s += `<text x="${(L + W - R) / 2}" y="${H - 4}" text-anchor="middle" class="tick">frames sharpened by</text>`;
  subjects.forEach((sub, n) => {
    s += `<polyline fill="none" stroke="${sub.colour}" stroke-width="2" points="${sub.rows.map((r) => `${x(r[0])},${y(r[k])}`).join(" ")}"/>`;
    for (const r of sub.rows) {
      s += `<circle cx="${x(r[0])}" cy="${y(r[k])}" r="5" fill="${sub.colour}" stroke="#fff" stroke-width="2"/>`;
      s += `<text x="${x(r[0])}" y="${y(r[k]) + (n && r[0] === 0 ? 20 : -10)}" text-anchor="middle" class="tick" fill="#191919" paint-order="stroke" stroke="#fff" stroke-width="4" stroke-linejoin="round">${r[k].toFixed(digits)}</text>`;
    }
    const last = sub.rows[sub.rows.length - 1];
    s += `<text x="${x(last[0]) + 12}" y="${y(last[k]) + 4}" class="tick" fill="#191919">${sub.name}</text>`;
  });
  return s + "</svg>";
}
const html = `<!doctype html><meta charset="utf-8"><style>
body{margin:0;background:#fff;color:#191919;font:14px/1.4 -apple-system,"Segoe UI",Inter,Helvetica,Arial,sans-serif}
main{width:1120px;padding:26px 30px}
h1{font-size:21px;margin:0 0 4px} h3{font-size:13px;font-weight:600;margin:14px 0 0} p{margin:2px 0;color:#555}
.pair{display:flex;gap:24px} .tick{font-size:12px;fill:#666}
.key span{display:inline-block;width:11px;height:11px;border-radius:3px;margin:0 6px 0 16px;vertical-align:-1px} .key{margin:10px 0 0;color:#191919}
table{border-collapse:collapse;margin-top:16px;width:100%} th,td{padding:5px 10px;border-bottom:1px solid #e6e6e6;text-align:right;font-variant-numeric:tabular-nums} th{font-weight:600;color:#555;font-size:12px} td:first-child,th:first-child,td:nth-child(2),th:nth-child(2){text-align:left}
</style><main>
<h1>Test 37 · How much to sharpen the frames (grey dragon, fish character)</h1>
<p>Trainings from scratch, 15,000 steps each, on the same frames and cameras, the frames sharpened first by an unsharp mask of one pixel. Every splat is scored against the video's own frames, not sharpened: 14 frames kept out of the training.</p>
<p class="key">${subjects.map((s, i) => `<span style="background:${s.colour}${i ? "" : ";margin-left:0"}"></span>${s.name}`).join("")}</p>
<div class="pair">
<div><h3>Fine contrast (1 = as much as the video's frame)</h3>${plot(3, 0.7, 1.0, 0.1, (v) => v.toFixed(1), 2, 1)}</div>
<div><h3>Likeness to the video's frames (PSNR, dB; higher is better)</h3>${plot(1, 24, 28, 1, (v) => v.toFixed(0), 1, null)}</div>
</div>
<table><tr><th>subject</th><th>frames sharpened by</th><th>PSNR, dB</th><th>SSIM</th><th>fine contrast</th><th>Gaussians</th><th>minutes of training (L40S)</th></tr>
${subjects.flatMap((s) => s.rows.map((r, i) => `<tr><td>${i ? "" : s.name}</td><td>${r[0] ? r[0] + "%" : "off (the control)"}</td><td>${r[1].toFixed(2)}</td><td>${r[2].toFixed(3)}</td><td>${r[3].toFixed(3)}</td><td>${r[4].toLocaleString("en")}</td><td>${r[5].toFixed(1)}</td></tr>`)).join("")}</table>
<p style="margin-top:10px">The scales do not start at zero. The PSNR of 14 frames wobbles by about 0.2 dB from one training to the next.</p>
</main>`;
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1180, height: 600 }, deviceScaleFactor: 2 });
await page.setContent(html);
await (await page.$("main")).screenshot({ path: process.argv[2] });
await browser.close();
