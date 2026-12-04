# Gausify Orbit with its training host, as a Hugging Face Space (docs/host.md).
# The Space serves the app and trains with gsplat on the Space's GPU: frames,
# cutout and poses still run in the visitor's browser.
#
# Put this file and README.md at the root of a Docker Space. It builds from
# the public repository, so the Space's own repository holds nothing else.
# On free CPU hardware the app runs and trains in the browser only; gsplat
# needs GPU hardware (Settings → Space hardware; set a sleep time there).

# ---------- the app: Brush as WebAssembly, then the page ----------
FROM node:22-bookworm AS web
ARG GAUSIFY_REPO=https://github.com/kkhung1991/gausify-orbit
# A commit, tag or branch of that repository.
ARG GAUSIFY_REF=main
RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates build-essential pkg-config \
    && rm -rf /var/lib/apt/lists/*
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
ENV PATH=/root/.cargo/bin:$PATH
RUN cargo install wasm-pack --locked
RUN corepack enable
WORKDIR /src
RUN git init -q . && git remote add origin "$GAUSIFY_REPO" && git fetch -q --depth 1 origin "$GAUSIFY_REF" && git checkout -q FETCH_HEAD
RUN pnpm install --frozen-lockfile
RUN pnpm web:wasm
RUN pnpm web:build

# ---------- the host: gsplat on CUDA ----------
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel
COPY --from=web /usr/local/bin/node /usr/local/bin/node
# The cards Spaces offer (T4 7.5, A100 8.0, A10G 8.6, L4 and L40S 8.9): the
# build has no GPU to ask.
ENV TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9" \
    TORCH_EXTENSIONS_DIR=/opt/torch_extensions \
    PIP_NO_CACHE_DIR=1 PIP_ROOT_USER_ACTION=ignore
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN pip install gsplat pillow numpy ninja
# Faster SSIM; training works without it.
RUN pip install --no-build-isolation "git+https://github.com/rahul-goel/fused-ssim" || echo "fused-ssim not built: SSIM in PyTorch"
# gsplat compiles its CUDA code on first use (several minutes): do it now,
# so that the first job doesn't. If this fails, the first job does it.
RUN mkdir -p "$TORCH_EXTENSIONS_DIR" \
    && (python -c "from gsplat.cuda import _backend; assert _backend._C is not None" || echo "gsplat not compiled at build: the first job will") \
    && chmod -R a+rwX "$TORCH_EXTENSIONS_DIR"
WORKDIR /app
COPY --from=web /src/host ./host
COPY --from=web /src/dist-web ./dist-web
COPY --from=web /src/package.json ./package.json
# Spaces run as user 1000.
RUN (useradd -m -u 1000 user || true) && mkdir -p /tmp/gausify-host && chown -R 1000 /app /tmp/gausify-host
USER 1000
ENV HOME=/tmp
EXPOSE 7860
# --behind-proxy: who reaches a private Space is Hugging Face's decision.
CMD ["node", "host/server.mjs", "--listen", "0.0.0.0", "--port", "7860", "--behind-proxy", "--serve", "dist-web", "--python", "python", "--work", "/tmp/gausify-host"]
