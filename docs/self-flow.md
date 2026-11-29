# Self-Flow

Self-supervised flow matching for MOSS-Image LoRA training: the model learns to predict the features of a cleaner
view of the image from a view with mixed noise levels, alongside the usual flow matching loss. No external encoder.

- Paper: Chefer, Esser, Lorenz, Podell, Raja, Tong, Torralba, Rombach. *Self-Supervised Flow Matching for Scalable
  Multi-Modal Synthesis*. [arXiv:2603.06507](https://arxiv.org/abs/2603.06507)
- Project page: [bfl.ai/research/self-flow](https://bfl.ai/research/self-flow)

## How it works

Each step draws two noise levels per image. A random subset of tokens (the mask) is noised at the cleaner level and
the rest at the noisier level, and every token is conditioned on its own noise level. An EMA copy of the LoRA (the
teacher) sees the image uniformly at the cleaner level. The loss is

    L = L_gen + gamma * L_rep

where `L_gen` is flow matching on the mixed-noise input and `L_rep` is the negative cosine similarity between the
student's features at block `l` (through a projection head) and the teacher's features at a deeper block `k`.

## Usage

```bash
accelerate launch src/boo_sd_scripts/self_flow/moss_image_train_network_self_flow.py \
    --network_module boo_sd_scripts.self_flow.self_flow_network \
    --self_flow_gamma 0.8 \
    --self_flow_mask_ratio 0.25 \
    --self_flow_ema_decay 0.999 \
    <...normal MOSS-Image LoRA training args...>
```

Other flags of `moss_image_train_network.py` work as usual, except `--ip_noise_gamma` and `--dim_from_weights`
(rejected) and `--show_timesteps` (not handled by this script). The `--log_grad_metrics*` options work too.

Each save writes three files:

| File | Content |
| --- | --- |
| `<name>.safetensors` | the student LoRA, a plain LoRA file |
| `<name>-ema.safetensors` | the EMA (teacher) LoRA: the smoother one, but weak after a short run (see [EMA decay and run length](#ema-decay-and-run-length)) |
| `<name>-proj.safetensors` | the projection head: only needed to resume |

Sample images during training are generated with the EMA weights. Validation loss is plain flow matching with the
student weights (no masking, no teacher), so it can be compared with a plain LoRA run.

## Flags

| Flag | Default | Meaning |
| --- | --- | --- |
| `--self_flow_gamma` | `0.8` | weight of `L_rep`; `0` disables it and skips the teacher forward |
| `--self_flow_gamma_warmup_steps` | `0` | ramp gamma linearly from 0 over this many optimizer steps |
| `--self_flow_mask_ratio` | `0.25` | mask ratio `R_M`, in `[0, 0.5]`; `0` disables masking |
| `--self_flow_ema_decay` | `0.999` | teacher EMA decay; choose it from the run length (see below) |
| `--self_flow_student_layer` | `int(0.3 * blocks)` = 12 | block of the student features (`l`) |
| `--self_flow_teacher_layer` | `int(0.7 * blocks)` = 29 | block of the teacher features (`k`), must be greater than `l` |
| `--self_flow_rep_loss` | `cosine` | `cosine` or `l1` |
| `--self_flow_second_timestep_gap` | none | keep the second noise level within this gap below the first |
| `--self_flow_mismatch_prob` | `0.0` | experimental, see below |
| `--self_flow_mismatch_ratio` | `1.0` | experimental, see below |
| `--self_flow_teacher_corrupt` | `none` | experimental: `noise`, `shuffle` or `drop` |
| `--self_flow_teacher_corrupt_ratio` | `0.25` | fraction of teacher tokens corrupted |
| `--self_flow_teacher_corrupt_scale` | `1.0` | noise std relative to the feature std (`noise` only) |
| `--self_flow_weights_ema` | none | `-ema` file to resume the teacher from |
| `--self_flow_weights_proj` | none | `-proj` file to resume the projection head from |

To resume: `--network_weights <name>.safetensors --self_flow_weights_ema <name>-ema.safetensors
--self_flow_weights_proj <name>-proj.safetensors`.

## EMA decay and run length

The EMA is updated once per optimizer step: `ema = decay * ema + (1 - decay) * student`. It starts as a copy of the
LoRA at the start of training, which for a fresh LoRA has no effect (`lora_up` is zero), or of `--self_flow_weights_ema`.
The same EMA is the teacher, the weights used for sample images, and the `-ema` file, so one decay sets all three.

After `n` steps the starting value still has weight `decay^n`, and the EMA trails the student by about
`1 / (1 - decay)` steps (the averaging window):

| `--self_flow_ema_decay` | Window (steps) | Half-life (steps) | Steps until 5% of the start is left |
| --- | --- | --- | --- |
| `0.99` | 100 | 69 | 300 |
| `0.995` | 200 | 139 | 600 |
| `0.999` (default) | 1,000 | 693 | 3,000 |
| `0.9995` | 2,000 | 1,386 | 6,000 |
| `0.9999` (paper) | 10,000 | 6,931 | 30,000 |

What this means for a run:

- **Short runs give a weak EMA.** When the run is shorter than a few windows, the EMA is still mostly its start. In a
  300-step run from a fresh LoRA at the default 0.999 (`0.999^300 = 0.74`), the `-ema` file had about a fifth of the
  student's strength (median block weight 0.040 against 0.209; same rank structure). The sample images of such a run
  are weak for the same reason and understate what the student has learned.
- **Pick the decay from the run length.** For an `-ema` file near full strength at the end, keep the window well below
  the run length. A window of 5 to 10% of the total steps is a starting point (not yet tested here): `0.99` for a few
  hundred steps, `0.999` from about 10,000 steps.
- **The trade-off.** A higher decay gives a smoother, slower teacher and a smoother `-ema` file that lags further
  behind. A lower decay follows the student closely: stronger, noisier, and a teacher that differs less from the
  student. The decay also changes training itself, because it changes the teacher.
- **Blending after training.** The student and `-ema` files hold the same keys, and the EMA is an average of the LoRA
  factors, so `t * student + (1 - t) * ema` on each tensor gives a file in between (the 300-step run above at
  `t = 0.5`: median block weight 0.118). This changes the saved file only, not the teacher used in training.
- **Resuming.** With `--self_flow_weights_ema` the EMA continues from the file. Without it, the EMA restarts as a copy
  of the loaded student.

## Experiment arms

| Arm | Setting |
| --- | --- |
| Paper method | defaults |
| No `L_rep` (dual-timestep scheduling only) | `--self_flow_gamma 0` |
| No masking | `--self_flow_mask_ratio 0` |
| Constrained second timestep (paper Fig. 11a) | `--self_flow_second_timestep_gap 0.2` |
| L1 objective (paper Fig. 11a) | `--self_flow_rep_loss l1` |
| Timestep mismatch | `--self_flow_mismatch_prob p --self_flow_mismatch_ratio r` |
| Teacher corruption | `--self_flow_teacher_corrupt noise` / `shuffle` / `drop` |

**Constrained second timestep.** The second noise level is clamped at 0, so some teacher views (and masked student
tokens) are fully clean. This arm is therefore incompatible with `--weighting_scheme sigma_sqrt` (infinite weight at
sigma 0) and is rejected with it.

**Timestep mismatch.** With probability `mismatch_prob` per step, a fraction `mismatch_ratio` of the masked (cleaner)
tokens are told the noisier timestep, so the conditioning is wrong about their noise level. This departs from the
paper on purpose; the effect can be artistically interesting, and it degrades the method.

**Teacher corruption.** A fraction of the teacher's feature tokens is corrupted before `L_rep`: `noise` adds Gaussian
noise (a degraded target), `shuffle` permutes the selected tokens (a spatially wrong target), `drop` leaves them out of
the loss (the control: less signal, not wrong signal).

## Logged metrics

`loss/gen`, `loss/rep`, and under `self_flow/`: `gamma`, `feat_cosine_sim`, `sigma_student_mean`, `sigma_teacher_mean`,
`sigma_gap` (the largest gap in the batch), `actual_mask_ratio`, `mismatch_token_frac`, `corrupt_token_frac`,
`rep_clean`, `rep_corrupted`, `ema_weight_drift`. `rep_corrupted` is logged only when corrupted tokens count in the
loss, that is with `--self_flow_teacher_corrupt noise` or `shuffle`.

## Memory options

`--gradient_checkpointing`, `--cpu_offload_checkpointing`, `--unsloth_offload_checkpointing`, `--blocks_to_swap` and
`--compile` are supported, with the same mutual exclusions as plain MOSS-Image training. Self-Flow adds one no-grad
teacher forward per step. The per-token conditioning itself is cheap: a sample only ever has two timesteps, so the
blocks receive the modulation of both plus one weight per token, not a modulation per token (which would be
`6 * (image tokens + text tokens) * 3072` values per sample, about 160 MB in bf16 at 1024x1024 with 512 text tokens).

The GPU-only paths (`--blocks_to_swap`, `--unsloth_offload_checkpointing`, `--compile`) are covered by opt-in tests:
`uv run --no-sync pytest tests/self_flow/test_gpu.py --run-gpu`.

## Differences from the paper

- LoRA fine-tuning: the teacher is an EMA of the LoRA weights, and the default decay is 0.999 (paper: 0.9999 at
  pretraining scale).
- The projection head has two layers.
- The mask: per sample a fair coin picks `R_M` or `1 - R_M` as the masked fraction, and masked tokens are always the
  cleaner ones. This has the same distribution as the paper's Eq. 4.
- Text tokens are modulated with the mean of the image-token modulation (MOSS-Image is single-stream with one shared
  modulation; the paper does not cover this case).
- `--ip_noise_gamma` and `--dim_from_weights` are not supported: they are rejected at startup by an assertion that
  names the flag and the reason.
- `--fused_kernels` is supported: the trainer installs a fused block forward that takes the two-level modulation
  (`self_flow/moss_image_fused.py`, one extra Triton kernel; CUDA and triton only, not with `--compile`). `--fused_lora`
  also applies. `--convrot_bucket_autotune` is untested with Self-Flow. Measured on a 19-step probe (RTX 5070 Ti, INT8
  DiT, batch 4 at 1024, `--blocks_to_swap 26`, `--split_attn`, same batches): `--fused_kernels --fused_lora` against
  `--compile` took 11.6 s/step against 14.9 and peaked at 11.3 GB of torch memory against 14.0, with the same loss.

## Code layout

`boo_sd_scripts/self_flow/core/` is the method itself in pure torch, with no sd-scripts imports, so it can be shared
with other trainers. A model plugs in through `ModelAdapter` (`moss_image_adapter.py` here); a trainer drives
`SelfFlowStep`. `moss_image_adapter.py` re-implements the MOSS-Image forward for per-token timesteps without
modifying sd-scripts; its tests check it against the upstream forward.

## Behaviour notes and limitations

- Loss weighting is per token. `SelfFlowOutput.sigma_tokens` (`[B, N]`, the sigma each token of the student input
  was conditioned on) drives `compute_loss_weighting_for_sd3`, so the masked (cleaner) and unmasked tokens of one sample
  get different weights under non-constant `--weighting_scheme` values. `sigma_sqrt` gives large weights to the cleaner
  masked tokens. Under timestep mismatch this is the told (wrong) level for mismatched tokens, so their loss weight and
  the logged timestep follow the told level, not the true noise level.
- Gradient clipping: `--max_grad_norm` clips the LoRA and the projection head separately, so the head's gradients do
  not scale down the LoRA's (the LoRA is clipped as in a plain LoRA run). The `grad/*` metrics of `--log_grad_metrics`
  include the head; `--log_grad_metrics_per_module` reports it separately as `grad_module/rep_proj`.
- With `--compile`, the patched blocks are traced twice: once for the 3-D shared modulation and once for the 2-D
  packed two-level modulation. The upstream attention code has graph breaks that plain MOSS-Image training also hits.
- Companion files: the `-ema` and `-proj` files are written next to each LoRA save. They are not removed by
  `--save_last_n_*` rotation and are not uploaded to Hugging Face by the upstream upload path (which only handles the
  main file). The EMA and `-proj` files are saved at `--save_precision`.
- Resume: the EMA state and the Self-Flow step counter are not part of accelerate's `--save_state`. Resuming needs
  `--self_flow_weights_ema` (and `--self_flow_weights_proj`), and the gamma warmup restarts from step 0 on resume.
- `--torch_compile` (accelerate dynamo) has no effect on the Self-Flow training forwards: they call the DiT's
  submodules directly rather than the compiled model forward. Use `--compile` (per-block) instead.
- `--block_swap_h2d_only` is untested with Self-Flow.
- LoRA dropout (`--network_dropout` and the `rank_dropout` / `module_dropout` network args) also applies in the
  teacher forward (the network stays in train mode), so teacher targets are stochastic when dropout is on.

## Development and testing

```bash
uv run --no-sync pytest tests/self_flow
```

When running from a git worktree whose venv editable install points at another checkout, set `PYTHONPATH=src`, e.g.
`PYTHONPATH=src uv run --no-sync python src/boo_sd_scripts/self_flow/moss_image_train_network_self_flow.py ...`.
(pytest already has `pythonpath = ["src"]` in pyproject.toml and does not need it.)
