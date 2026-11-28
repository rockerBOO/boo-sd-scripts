# boo-sd-scripts

Training extensions for [sd-scripts](https://github.com/kohya-ss/sd-scripts), vendored as a git submodule.

## Extensions

- [TDM](docs/tdm.md): Trajectory Distribution Matching, distills MOSS-Image into a low-step, guidance-distilled LoRA
- [MOSS-Image fused kernels](docs/moss-image-fused-kernels.md): faster MOSS-Image LoRA training steps
  (`--fused_kernels --fused_lora --convrot_bucket_autotune`)
- [Self-Flow](docs/self-flow.md): self-supervised flow matching, adds a representation loss against an EMA teacher to MOSS-Image LoRA training

## Setup

```bash
git clone --recurse-submodules <this repo>
cd boo-sd-scripts
uv sync --extra cu130   # or cpu / cu124 / cu128 / cu132
```

Set `SD_SCRIPTS_PATH` to use a different sd-scripts checkout instead of the submodule.

## Images

Two shapes, one stack. Both are built by `.github/workflows/image.yml`:

| tag | what it is | who uses it |
|---|---|---|
| `:latest`, `:<sha>` | the training image: CUDA base + `uv.lock` + sd-scripts, vendor entrypoint kept | `runpodctl pod create --image ...`, and the local podman build |
| `:worker`, `:<sha>-worker` | `:latest` + `handler.py` + the `runpod` SDK, started by the SDK | Runpod Serverless / the Hub |

The worker variant is a thin layer on the training image (`FROM ghcr.io/rockerboo/boo-sd-scripts`), so it
builds in seconds and cannot drift from the stack a pod gets. It is rebuilt on every push, which is
what keeps it from rotting.

### Publishing to the Runpod Hub

The Hub builds and tests a repo from a GitHub **release** and expects a Serverless worker:
`handler.py`, a Dockerfile, `.runpod/hub.json` and `.runpod/tests.json`. Those files are here, and
`.runpod/Dockerfile` is what the Hub builder picks up (it takes precedence over the root).

```bash
git tag v0.2.0 && git push origin v0.2.0   # release.yml creates the release; the Hub indexes it
```

Then submit the repo in the Runpod console. Two things to know before doing that:

- Runpod builds from a release archive, and **archives do not contain submodule contents**. That is why
  the worker image is `FROM` the published training image instead of rebuilding it: `docker/Dockerfile`
  run from an archive would fail its sd-scripts check (by design — it fails rather than shipping an
  empty `sd-scripts`).
- The worker trains from weights on disk. `hub.json` points at `/workspace/models`; a network volume at
  `/workspace` is the practical way to supply 30GB of DiT + text encoder, and it is also what keeps a
  finished LoRA after the worker exits.

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format .
```
