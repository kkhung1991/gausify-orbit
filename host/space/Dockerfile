# Gausify Orbit with its training host, as a Hugging Face Space (docs/host.md).
# The Space serves the app and trains with gsplat on the Space's GPU; frames,
# cutout and poses run in the visitor's browser, or the last two on the
# Space's GPU as well ("Cutout and poses on the host"). With WITH_SHARP=1 the
# image also holds Apple's SHARP (research use only) for "Detail from SHARP".
#
# Put this file and README.md at the root of a Docker Space. It builds from
# the public repository, so the Space's own repository holds nothing else.
# On free CPU hardware the app runs and trains in the browser only; gsplat
# needs GPU hardware (Settings → Space hardware; set a sleep time there),
# and compiles its CUDA code for that GPU each time the Space starts
# (start.sh): a few minutes during which the page is already up.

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
ENV TORCH_EXTENSIONS_DIR=/opt/torch_extensions \
    PIP_NO_CACHE_DIR=1 PIP_ROOT_USER_ACTION=ignore
# The X11 libraries are pycolmap's; EGL, OpenGL, OpenMP and libusb are
# Open3D's (0.20 doesn't import without libusb: no mesh, and no SHARP).
RUN apt-get update && apt-get install -y --no-install-recommends git libsm6 libice6 libx11-6 libxext6 libegl1 libgl1 libgomp1 libusb-1.0-0 && rm -rf /var/lib/apt/lists/*
# onnxruntime and pycolmap: the cutout and the poses on the host, built for
# CUDA 12 as this image's PyTorch (onnxruntime-gpu 1.27 and later are built
# for CUDA 13). Open3D: a mesh of the trained splat on the host. Naming torch
# keeps pip from replacing it.
RUN pip install gsplat pillow numpy ninja "onnxruntime-gpu[cuda,cudnn]<1.27" pycolmap-cuda12 open3d uv "torch==2.5.1"
# Nothing is compiled for CUDA here: Hugging Face's build machines run out of
# memory doing it (exit code 137). start.sh does it when the Space starts on
# a GPU, into this directory.
RUN mkdir -p "$TORCH_EXTENSIONS_DIR" && chmod -R a+rwX "$TORCH_EXTENSIONS_DIR"
WORKDIR /app
COPY --from=web /src/host ./host
COPY --from=web /src/dist-web ./dist-web
COPY --from=web /src/package.json ./package.json
# The gallery (docs/host.md): the tests' pictures and notes as they are at
# this commit, with small pictures for its lists. The model files, and tests
# filed since, come from a bucket attached to the Space at /data, if one is.
COPY --from=web /src/docs/reports/tests ./docs/reports/tests
RUN python docs/reports/tests/gallery.py --thumbs
ENV GAUSIFY_GALLERY=/data
# Spaces run as user 1000.
RUN (useradd -m -u 1000 user || true) && mkdir -p /tmp/gausify-host /opt/sharp-cache && chown -R 1000 /app /tmp/gausify-host /opt/sharp-cache
USER 1000
ENV HOME=/tmp
# Apple's SHARP, for "Detail from SHARP" (docs/host.md): only with
# WITH_SHARP=1, because its model may be used for research only and it adds
# several GB: its own Python 3.13 and PyTorch in host/.sharp, and the model.
# Set up as the Space's user, into places that user can read. setup.sh's own
# verdict counts the missing GPU of the build machine, so the last line is
# what decides: SHARP imports, or the build fails.
ARG WITH_SHARP=0
ENV TORCH_HOME=/opt/sharp-cache/torch UV_PYTHON_INSTALL_DIR=/opt/sharp-cache/python
RUN if [ "$WITH_SHARP" = 1 ]; then \
      UV_CACHE_DIR=/tmp/uv-cache bash host/setup.sh --sharp; \
      rm -rf /tmp/uv-cache; \
      host/.sharp/venv/bin/python -c 'import sharp, torch; print("SHARP with torch", torch.__version__)'; \
    fi
EXPOSE 7860
# --behind-proxy: who reaches a private Space is Hugging Face's decision.
CMD ["sh", "host/space/start.sh"]
