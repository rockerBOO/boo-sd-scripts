# Faster MOSS-Image LoRA training: fused kernels

Three opt-in flags on the MOSS-Image LoRA trainer that cut the time of a training step by about half on a 16 GB card,
use about 2.3 GB less VRAM, and leave the loss unchanged. Nothing in sd-scripts is modified.

```bash
accelerate launch src/boo_sd_scripts/moss_image/train_network.py <your usual moss-image options> \
  --fused_kernels --fused_lora --convrot_bucket_autotune
```

Measurements, dead ends and open questions are in the [experiment log](moss-image-fused-kernels-log.md).

## Results

Same seed, data and config in every row: ConvRot INT8 DiT and text encoder, batch 4 at 1024 with bucketing, rank-16
LoRA, gradient checkpointing, `--blocks_to_swap 26`, `--split_attn`, bf16, 30 steps. Time is the whole 30-step run
divided by 30, so it includes warm-up. Loss agrees to three digits across all rows on each card.

RTX 5080 (16 GB):

| Setup | Flags | s/step | vs normal | Peak VRAM |
|---|---|---|---|---|
| Normal | none | 10.36 | | 14.4 GB |
| Compile | `--compile` | 10.47 | +1% | 14.4 GB |
| Normal + autotune fix | `--convrot_bucket_autotune` | 8.21 | -21% | 14.4 GB |
| Compile + autotune fix | `--compile --convrot_bucket_autotune` | 8.25 | -20% | 14.4 GB |
| Compile + fused LoRA + autotune fix | `--compile --fused_lora --convrot_bucket_autotune` | 7.52 | -27% | 14.4 GB |
| Fused | `--fused_kernels --fused_lora` | 7.18 | -31% | 12.1 GB |
| Compile, fixed + autotune fix | `--compile --compile_inner_forward --convrot_bucket_autotune` | 7.40 | -29% | 12.9 GB |
| Compile, fixed + fused LoRA + autotune fix | `--compile --compile_inner_forward --fused_lora --convrot_bucket_autotune` | 5.63 | -46% | 12.3 GB |
| **Fused + autotune fix (recommended)** | `--fused_kernels --fused_lora --convrot_bucket_autotune` | **5.03** | **-51%** | 12.1 GB |
| Fused + autotune fix + int8 backward | the above plus `--convrot_int8_bwd int8` | 4.63 | -55% | 12.1 GB |

RTX 5070 Ti (16 GB), measured before the autotune fix existed:

| Setup | Flags | s/step | vs normal | Peak VRAM |
|---|---|---|---|---|
| Normal | none | 12.2 | | 15.4 GB |
| Compile | `--compile` | 12.0 | -2% | 15.4 GB |
| Compile + fused LoRA | `--compile --fused_lora` | 11.2 | -9% | 15.4 GB |
| Fused | `--fused_kernels --fused_lora` | 8.3 | -32% | 13.0 GB |

Not measured yet: the autotune fix on the RTX 5070 Ti. All numbers are single 30-step runs, except the recommended
row, which was run twice (5.03 and 5.19).

## Why it is faster

A MOSS-Image block spends its time in three places: the six big matrix multiplies, attention, and the small
per-element operations between them (normalisation, modulation, the q/k rotation, the feed-forward activation). The
per-element operations look cheap, but each one is a separate pass that reads and writes the whole activation tensor,
which at batch 4 and 1024 px is 17,000 rows of 3,072 values. In normal training they take about a third of the block's
time, and the GPU spends that time moving memory, not computing.

- **`--fused_kernels`** runs each chain of per-element operations as one pass over the tensor, forward and backward.
  Fewer passes means less time, and because the backward is written by hand it keeps fewer intermediate tensors, which
  is where the 2.3 GB of VRAM comes from.
- **`--fused_lora`** adds the LoRA update into the layer's output in one operation, with no separate temporary.
- **`--convrot_bucket_autotune`** fixes a cost that is easy to miss. The INT8 matrix multiply picks its fastest
  configuration by timing six candidates the first time it sees a new input size. With bucketing and variable caption
  lengths the size is new on almost every step, so the timing ran on almost every step: about 2.3 s of each 7.2 s step.
  The flag makes sizes in the same power-of-two range share one result, so the timing runs a handful of times at the
  start and never again.

The hardware counters agree with this picture. On the RTX 5080, going from normal to the recommended flags:

| | Normal | Recommended |
|---|---|---|
| Time the GPU's matrix (tensor) units are busy | 27% | 38% |
| Time the GPU's memory is being read or written | 49% | 39% |
| Energy per step | about 3050 J | about 1560 J |

## What does not change

- **The result.** Fused kernels differ from the normal path by one to two bf16 rounding steps; loss matches to three
  digits on every step. The autotune fix is bit-identical: it changes which tiling the kernel uses, not what it
  computes.
- **Your config.** All the flags are off by default and independent of the rest of the options.
- **sd-scripts.** The submodule is untouched; the flags patch the trainer's own objects at start-up.

## Flags

| Flag | What it does | Needs |
|---|---|---|
| `--fused_kernels` | Fused norm + modulation, q/k norm + RoPE and SiTU-GLU in the 42 main blocks | CUDA and Triton; LoRA training (norm weights frozen); cannot be combined with `--compile` |
| `--fused_lora` | One-operation LoRA update on DiT LoRA modules | Modules with any dropout active fall back to the normal forward |
| `--convrot_bucket_autotune` | Tunes the INT8 matrix multiply once per power-of-two range of rows | Only has an effect with a ConvRot INT8 checkpoint; works with or without the other flags |
| `--compile_inner_forward` | Makes `--compile` take effect under gradient checkpointing (see below) | `--compile`; not for use with `--fused_kernels` |

Related options that already exist in sd-scripts:

- `--split_attn`: use it whenever the batch size is above 1. Without it, padded captions make attention about three
  times slower.
- `--convrot_int8_bwd int8`: also runs the backward matrix multiplies in INT8. It was 8% faster again in the table
  above, but it quantises gradients. Over 30 steps the loss is the same and a random-weight check gives a gradient
  cosine similarity of 0.9994 against the default; it has not been checked on a full training run, so it is not part
  of the recommendation.

## Compared with `--compile`

`--compile` and `--fused_kernels` cannot be used together, so it is one or the other.

**Plain `--compile` does nothing in this setup.** On the RTX 5080 it had the same time per step as normal, the same
VRAM and the same hardware counters. The cause is the combination of gradient checkpointing with a ConvRot INT8 model
or block swap. sd-scripts keeps the Linear layers out of compilation for those models, and the compiler cannot follow
a checkpoint whose body contains excluded code, so it gives up at the checkpoint and the whole block runs uncompiled.
The compiler's own log confirms it: only two small wrapper functions are compiled.

**`--compile_inner_forward` fixes that.** It compiles the function the checkpoint calls, so the block body is compiled
even with gradient checkpointing on. Use it together with `--compile`:

| On the RTX 5080, with the autotune fix | s/step, whole run | s/step, steps 16-30 | Peak VRAM |
|---|---|---|---|
| Normal | 8.21 | 8.6 | 14.4 GB |
| `--compile` | 8.25 | 8.6 | 14.4 GB |
| `--compile --compile_inner_forward` | 7.40 | 6.6 | 12.9 GB |
| `--compile --compile_inner_forward --fused_lora` | 5.63 | 5.4 | 12.3 GB |
| `--fused_kernels --fused_lora` (recommended) | 5.03, 5.19 | 5.1 | 12.1 GB |

With the fix and fused LoRA, compile comes within about 5% of the fused kernels on steady-state steps. The fused
kernels are still ahead over a whole run because they have no compile warm-up (compile recompiled about 65 times in
30 steps as new bucket and caption sizes appeared), and they use slightly less VRAM. On a long run the two are close,
so compile with the fix is a reasonable choice if you would rather not depend on the hand-written kernels. These are
single 30-step runs.

## Limits

- Only the 42 main DiT blocks are fused; the text-refiner blocks and the final layer run as before.
- Full fine-tuning is not supported by `--fused_kernels` (it needs the norm weights frozen).
- Measured on two 16 GB cards with block swap. Cards with more memory, other batch sizes and other resolutions have not
  been measured.
- The lower VRAM use should allow a smaller `--blocks_to_swap`; this has not been tried.
- The GPU tests (`tests/moss_image/test_fused_kernels.py`, `test_int8_autotune.py`) need a CUDA card and are skipped in
  CI.
