---
title: Gausify Orbit
emoji: 🪐
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 7860
pinned: false
suggested_hardware: a10g-small
startup_duration_timeout: 1h
short_description: Orbit videos to Gaussian Splats, trained on this Space's GPU
---

# Gausify Orbit

Turns an orbit video into a Gaussian Splat. Frames, cutout and camera poses
run in your browser (desktop Chrome or Edge with WebGPU); training runs on
this Space's GPU with gsplat, and the splat comes back to the page. With
"Cutout and poses on the host" the Space's GPU does those two as well and
the browser only extracts and uploads the frames.

- **Hardware:** on the free CPU tier the app works and trains in your browser
  ("Train on → This browser"). For gsplat pick a GPU under Settings → Space
  hardware, and set a sleep time there: a GPU Space bills while it runs.
- **Each start on a GPU** compiles gsplat's CUDA code for that GPU, a few
  minutes (Logs → Container shows `[warm-up]` lines). The page is up
  meanwhile; a training started early waits for it.
- **Use it in its own tab** (the ⋮ menu → "Open in new tab", or the
  `*.hf.space` address) if the embedded page gets in the way of dropping
  files or of WebGPU.
- Projects live in your browser's storage, not on the Space.

Built from <https://github.com/kkhung1991/gausify-orbit> (`docs/host.md`,
`host/space/`).
