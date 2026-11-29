# AGENTS.md

Notes for AI agents working in this repo. Project rules are in [CLAUDE.md](CLAUDE.md); adding an extension is in
[docs/agents/features.md](docs/agents/features.md).

## Starting and watching a training (run control)

sd-scripts has an experimental agent interface, `--run_control` (kohya-ss/sd-scripts#2498, `schema_version` 1). It
makes the training write its state to plain files and accept commands from outside. The upstream guide is the source
of truth; read it before you start a run you will watch:

- [sd-scripts/docs/agent_guide.md](sd-scripts/docs/agent_guide.md): the procedure, what you may do on your own, the pitfalls
- [sd-scripts/docs/run_control.md](sd-scripts/docs/run_control.md): the file formats and command options

This section covers only what is different in this repo.

### Requirements

The submodule must be at `890c282` or later (the docs commit of #2498; `88ff6b5` has it). Check with
`git -C sd-scripts merge-base --is-ancestor 890c282 HEAD`. Older pins do not have `--run_control`.

### Our launchers support it

`src/boo_sd_scripts/moss_image/train_network.py` and `src/boo_sd_scripts/tdm/moss_image_train_network_tdm.py` build
their parsers from `moss_image_train_network.setup_parser()`, and their trainers use the upstream `NetworkTrainer.train`.
That means `--run_control`, `--console_log_simple`, the status and event files, and all commands work without any
changes here.

### Starting a run

Put the settings in the arm's TOML (one complete TOML per arm, and the launcher passes only `--config_file`):

```toml
output_dir = "output"
output_name = "moss-tdm-arm-a-2026-11-29"   # new name per run: the <output_name>_run directory is reused otherwise
run_control = true
console_log_simple = true                    # plain log lines, since stdout is redirected
sample_prompts = "configs/prompts.txt"       # every prompt you may want later, see below
```

Start it detached, with stdout and stderr going to a log file, so it outlives your shell command:

```bash
setsid nohup uv run --no-sync accelerate launch src/boo_sd_scripts/tdm/moss_image_train_network_tdm.py \
  --config_file configs/arm-a.toml > logs/arm-a.log 2>&1 < /dev/null &
```

The run directory is `<output_dir>/<output_name>_run/`. It appears only after the models load and the latent and
text-encoder caching finishes. Until then the log file is the only source of information. Tell the user both paths,
so another session can take over the watching.

### Watching and acting

`run_control_cli.py` needs only the standard library, so any Python can run it:

```bash
python sd-scripts/tools/run_control_cli.py output/<name>_run status
python sd-scripts/tools/run_control_cli.py output/<name>_run sample --index 0 2 --seed 42
python sd-scripts/tools/run_control_cli.py output/<name>_run save            # or save_state
python sd-scripts/tools/run_control_cli.py output/<name>_run stop            # only if the user asked, see below
python sd-scripts/tools/analyze_run_loss.py output/<name>_run                # loss by timestep, resolution, subset
```

Defaults, from the upstream guide: report progress, ETA, VRAM, anomalies and new samples. You may run `sample`,
`save` or `save_state` now and then when it helps. Never `pause` or `stop` unless the user asked, or gave you a
condition for it in their own words before they left. Look at the sample images, not just the loss.

### Differences from upstream in this repo

- **New prompts mid-run: use `python -m boo_sd_scripts.run_control_sample_prompt`, not the upstream tool.** MOSS-Image
  runs cache the text-encoder outputs, so `sample --prompt` with new text is rejected. Upstream's
  `tools/run_control_sample_prompt.py` encodes the prompt in its own process instead, but it picks the text encoder
  from `script` in `manifest.json`. It only knows `moss_image_train_network.py`, so it rejects our `train_network.py`
  and `moss_image_train_network_tdm.py` runs. The wrapper registers the MOSS-Image encoder for them and then runs the
  upstream tool unchanged, with the same options and exit codes. It needs the training's environment, and the run must
  have been started with a prompt file:

  ```bash
  uv run --no-sync python -m boo_sd_scripts.run_control_sample_prompt output/<name>_run \
    --prompt "a cat on the sofa --w 1024 --h 1024" --seed 42
  ```

  The text encoder runs on CPU by default (float32, slow but it leaves the training's GPU alone). Pass `--device cuda`
  only if the GPU has room. Still put the prompts you know you'll want in the prompt file, as reserved prompts
  (`--s 0`) if they are only needed on demand. Those work through `sample --index` with no extra encoding.
- **TDM: `loss.jsonl` holds the generator objective, not a denoising loss.** Per-sample losses are recorded inside
  `process_batch`, before `post_process_loss` adds the fake-score loss. The recorded timestep is the generator sigma
  (`sigma_g`) times the timestep scale. The `status.json` loss does include the fake-score term. So read
  `analyze_run_loss.py` residuals for TDM as relative to the generator objective only.
- **Run control and wandb log independently**, so keep wandb logging on for every arm.
- **Runpod:** the run directory is on the pod. Run the CLI there, over `ssh`. Copy the `_run`
  directory back together with the checkpoints and samples. On Community pods, keep copying it while the job runs.
- **Privacy:** `manifest.json`, `loss.jsonl` and the log contain local paths. Do not paste them into issues or
  external services without the user's consent.
