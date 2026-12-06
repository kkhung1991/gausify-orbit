// upscale_chart_test35.mjs out.png : test 35, trainings from scratch on the video's frames as they are, sharpened, and at twice the size.
import { createRequire } from "node:module";
const { chromium } = createRequire(import.meta.url)("playwright");
const BLUE = "#257de0", ORANGE = "#e8662a";
// 14 held-out frames at the video's own size, cameras fitted: [name, frames, PSNR dB, SSIM, fine contrast, Gaussians, minutes of training, sharpened]
const rows = [
  ["control", "as they are (1292×1604)", 25.15, 0.9337, 0.789, 320125, 4.9, 0],
  ["sharpen", "sharpened (same size)", 25.12, 0.9338, 0.829, 324000, 4.9, 1],
  ["more gaussians", "as they are, room for 3× the Gaussians", 24.99, 0.936, 0.794, 750307, 9.3, 0],
  ["lanczos2", "2× by plain resampling (2584×3208)", 25.05, 0.933, 0.793, 746161, 23.6, 0],
  ["esrgan2", "2× by Real-ESRGAN", 25.0, 0.9321, 0.786, 731921, 23.5, 0],
  ["esrgan2 then sharpen", "2× by Real-ESRGAN, then sharpened", 24.92, 0.9303, 0.845, 754954, 23.5, 1],
];
function bars(k, lo, hi, step, fmt) {
  const W = 520, rowH = 34, T = 8, L = 150, R = 54, H = T + rows.length * rowH + 26;
  const x = (v) => L + ((W - L - R) * (v - lo)) / (hi - lo);
  let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">`;
  for (let t = lo; t <= hi + 1e-9; t += step) s += `<line x1="${x(t)}" x2="${x(t)}" y1="${T}" y2="${H - 24}" stroke="#e6e6e6"/><text x="${x(t)}" y="${H - 8}" text-anchor="middle" class="tick">${fmt(t)}</text>`;
  rows.forEach((row, i) => {
    const y0 = T + i * rowH + 6, h = rowH - 12, end = x(row[k]);
    s += `<text x="${L - 8}" y="${y0 + h / 2 + 4}" text-anchor="end" class="tick" fill="#191919">${row[0]}</text>`;
    s += `<line x1="${L}" x2="${W - R}" y1="${y0 + h / 2}" y2="${y0 + h / 2}" stroke="#f0f0f0"/>`;
    s += `<circle cx="${end}" cy="${y0 + h / 2}" r="6" fill="${row[7] ? ORANGE : BLUE}" stroke="#fff" stroke-width="2"/>`;
    s += `<text x="${end + 11}" y="${y0 + h / 2 + 4}" class="tick" fill="#191919" paint-order="stroke" stroke="#fff" stroke-width="4" stroke-linejoin="round">${row[k].toFixed(k === 4 ? 3 : 2)}</text>`;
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
<h1>Test 35 · Training on sharpened and on upscaled frames (grey dragon)</h1>
<p>Six trainings from scratch, 15,000 steps each, on the same 206 frames and cameras. Every splat is then scored the same way: against the video's own frames at their own size, 14 frames kept out of the training.</p>
<p class="key"><span style="background:${BLUE};margin-left:0"></span>frames not sharpened<span style="background:${ORANGE}"></span>frames sharpened before training</p>
<div class="pair">
<div><h3>Fine contrast (1 = as much as the video's frame)</h3>${bars(4, 0.7, 0.9, 0.05, (v) => v.toFixed(2))}</div>
<div><h3>Likeness to the video's frames (PSNR, dB; higher is better)</h3>${bars(2, 24, 25.5, 0.5, (v) => v.toFixed(1))}</div>
</div>
<table><tr><th>training</th><th>the frames it trained on</th><th>PSNR, dB</th><th>SSIM</th><th>fine contrast</th><th>Gaussians</th><th>minutes of training (L40S)</th></tr>
${rows.map((r) => `<tr><td>${r[0]}</td><td>${r[1]}</td><td>${r[2].toFixed(2)}</td><td>${r[3].toFixed(3)}</td><td>${r[4].toFixed(3)}</td><td>${(r[5] % 1000 ? "" : "about ") + r[5].toLocaleString("en")}</td><td>${r[6].toFixed(1)}</td></tr>`).join("")}</table>
<p style="margin-top:10px">The scales do not start at zero: the differences are small, and the scores of 14 frames wobble by about 0.2 dB from one training to the next. Upscaling the 220 frames with Real-ESRGAN took 6.5 to 8 minutes more.</p>
</main>`;
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1180, height: 600 }, deviceScaleFactor: 2 });
await page.setContent(html);
await (await page.$("main")).screenshot({ path: process.argv[2] });
await browser.close();
