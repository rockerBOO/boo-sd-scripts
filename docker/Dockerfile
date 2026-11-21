# Training image for boo-sd-scripts (MOSS-Image LoRA etc).
#
# Built and pushed by .github/workflows/image.yml; pulled by Runpod with
#   runpodctl pod create --template-id <moss-train template>
# or directly
#   runpodctl pod create --image ghcr.io/rockerboo/boo-sd-scripts:locked ...
#
# One build, from the committed uv.lock: the container's own stack plus this project's pinned
# dependencies. Nothing is upgraded here -- an image that silently moves torch or transformers
# versions is exactly what makes a training result unreproducible.
#
# Weights are NOT baked in. 29 GB would bloat every pull, and they belong on the pod volume:
#   hf download Comfy-Org/MOSS-Image --local-dir /workspace/models
#
# The base image owns CUDA + the NVIDIA driver match; uv owns Python. Do not install a torch
# from a different CUDA generation than the base, or the pod can fail to start on hosts whose
# driver predates it.

# Fully qualified: buildah/podman do not resolve short names, Docker accepts either.
# Newest torch Runpod bakes into a CUDA 13.0 image (2026-11-18 build), so the heavy layers are
# already present. cu13.0 rather than cu13.2: the latter is a bet on the host driver version.
ARG BASE=docker.io/runpod/pytorch:2.2.0-rc.229-cu1300-torch2130-ubuntu2404
FROM ${BASE}

ARG CUDA_EXTRA=cu130
# Provenance only: the submodule ref is resolved and checked out by the CI runner (or by you) before
# the build. Doing it here would need sd-scripts/.git, which is a gitfile pointing outside the
# submodule directory and therefore cannot exist inside an image layer.
ARG SD_SCRIPTS_VERSION=unknown

ENV DEBIAN_FRONTEND=noninteractive \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/boo-sd-scripts/.venv \
    HF_HOME=/workspace/.cache/huggingface \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    PATH=/opt/boo-sd-scripts/.venv/bin:/usr/local/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
        git tmux rsync jq curl ca-certificates openssh-server \
    && rm -rf /var/lib/apt/lists/* \
    && (command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh)

WORKDIR /opt/boo-sd-scripts

# sd-scripts is a submodule: `git clone --recurse-submodules` or checkout with submodules.
# Copied before the rest so a source-only change reuses the dependency layer.
COPY pyproject.toml uv.lock README.md ./
COPY sd-scripts ./sd-scripts
# Fail the build rather than ship an image whose sd-scripts submodule is an empty directory:
# `git clone` without --recurse-submodules is exactly how that ImportError reaches a training pod.
RUN test -f sd-scripts/train_network.py && test -f sd-scripts/moss_image_train_network.py \
    || { echo "sd-scripts submodule is empty or incomplete: build with --recurse-submodules / actions checkout submodules: recursive" >&2; exit 1; }
# Dependencies only: the project itself is not installed yet, so src/ and README.md are not needed
# here. This layer is the expensive one and only changes when uv.lock does.
RUN uv sync --frozen --extra "${CUDA_EXTRA}" --no-install-project

COPY src ./src
# Now install the project against the already-resolved environment.
RUN uv sync --frozen --extra "${CUDA_EXTRA}"

# Fail the build, not the pod, if torch cannot see a GPU build.
RUN python -c "import torch; print('torch', torch.__version__, 'cuda-build', torch.version.cuda)" \
    && python -c "import diffusers, transformers; print('transformers', transformers.__version__, 'diffusers', diffusers.__version__)" \
    && command -v uv && command -v accelerate && command -v hf \
    && python -c "import boo_sd_scripts._sd_scripts, moss_image_train_network as m, library.moss_image_train_utils as u; print('trainer ok:', m.__file__)"


RUN mkdir -p /workspace/models /workspace/out
VOLUME ["/workspace"]

LABEL boo.sd_scripts_version="${SD_SCRIPTS_VERSION}" \
      org.opencontainers.image.title="boo-sd-scripts" \
      org.opencontainers.image.description="sd-scripts training extensions (MOSS-Image LoRA, TDM)" \
      boo.uv_lock="frozen" \
      org.opencontainers.image.source="https://github.com/rockerBOO/boo-sd-scripts"

# Base image's entrypoint/ssh setup is kept; nothing of ours needs to auto-start.
