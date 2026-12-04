#!/bin/sh
# What the Space's container runs. The image is built without compiling
# anything for CUDA: Hugging Face's build machines run out of memory doing it.
# So on a GPU Space the compiling happens here, beside the server, while the
# page is already up: gsplat's CUDA code (the first job would compile it
# otherwise, and waits for this one if it starts meanwhile), then the optional
# fused-ssim kernel, which makes training about a quarter faster. Both are
# redone at each start of the Space: its disk doesn't outlive the container.

if nvidia-smi >/dev/null 2>&1; then
  (
    echo "[warm-up] compiling gsplat's CUDA code: a few minutes"
    python host/train_gsplat.py --self-test 2>&1 | sed 's/^/[warm-up] /'
    if python -c 'import fused_ssim' 2>/dev/null; then
      echo "[warm-up] fused-ssim is installed"
    elif pip install -q --user --no-build-isolation "git+https://github.com/rahul-goel/fused-ssim" 2>&1 | tail -n 5 | sed 's/^/[warm-up] /' && python -c 'import fused_ssim' 2>/dev/null; then
      echo "[warm-up] fused-ssim built: jobs started from now on use it"
    else
      echo "[warm-up] fused-ssim didn't build: training uses the slower SSIM in PyTorch"
    fi
  ) &
else
  echo "No NVIDIA GPU on this hardware: the app trains in the browser. For gsplat, pick a GPU under Settings -> Space hardware."
fi

exec node host/server.mjs --listen 0.0.0.0 --port 7860 --behind-proxy --serve dist-web --python python --work /tmp/gausify-host
