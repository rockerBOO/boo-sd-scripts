# Runpod worker image: the published training image plus a Serverless handler.
#
# Runpod's Hub and GitHub builders read .runpod/Dockerfile in preference to any other, so this is the
# file a Hub listing would build. It is a thin layer on purpose: the 22.9GB stack (CUDA base, torch,
# the venv, sd-scripts) is built once by .github/workflows/image.yml and reused here by tag.
#
# Nothing in the pod path uses this file. Pods run the base image directly.
#
#   podman build -f .runpod/Dockerfile --build-arg BASE=ghcr.io/rockerboo/boo-sd-scripts:latest .
#
# Known gap before a Hub submission: Runpod builds from a GitHub *release archive*, and an archive
# does not contain submodule contents, so building docker/Dockerfile there would fail at the
# sd-scripts check. This file sidesteps that by consuming the already-built image instead.

ARG BASE=ghcr.io/rockerboo/boo-sd-scripts:latest
FROM ${BASE}

ARG RUNPOD_SDK=runpod>=1.7.0

# Only the worker image needs the serverless SDK; leaving it out of the training image keeps that
# image's dependency set exactly what uv.lock pins.
RUN uv pip install --python /opt/boo-sd-scripts/.venv/bin/python "${RUNPOD_SDK}" \
    && /opt/boo-sd-scripts/.venv/bin/python -c "import runpod; print('runpod', runpod.__version__)"

COPY handler.py /opt/boo-sd-scripts/handler.py
RUN /opt/boo-sd-scripts/.venv/bin/python -c "import ast,sys; ast.parse(open('/opt/boo-sd-scripts/handler.py').read()); print('handler parses')"

ENV PYTHONUNBUFFERED=1
EXPOSE 8000

# The base image keeps the vendor entrypoint that starts sshd for interactive pod use. A worker is
# started by the SDK instead, on the port Runpod proxies.
ENTRYPOINT []
CMD ["/opt/boo-sd-scripts/.venv/bin/python", "-u", "/opt/boo-sd-scripts/handler.py"]
