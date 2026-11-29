# MOSS-Image fused kernels: experiment log

Measurements, dead ends and open questions behind [the user guide](moss-image-fused-kernels.md). Read that first for
what the flags do and how to use them. Status as of 2026-11-28. Sections are in the order the work happened, so earlier
sections predate later findings (in particular, everything before "Training on the RTX 5080" predates
`--convrot_bucket_autotune`).

## What exists

Two opt-in flags on `src/boo_sd_scripts/moss_image/train_network.py`:

- `--fused_kernels`: the elementwise chains of the 42 main DiT blocks run as Triton kernels with hand-written backward
  (`fused_kernels.py`): RMSNorm + modulation, q/k RMSNorm + RoPE, SiTU-GLU. Needs frozen norm weights. Cannot be combined
  with `--compile`.
- `--fused_lora`: the LoRA update is accumulated into the original Linear output with one `addmm` (`fused_lora.py`).
  Falls back to the normal forward when any dropout is active. Works with or without `--compile`.

Tests: `tests/moss_image/test_fused_kernels.py` (CUDA only), `tests/moss_image/test_fused_lora.py`.

Tools in `bench/`:

| File | Purpose |
|---|---|
| `moss_block_bench.py` | single-block microbenchmark, per-chain breakdown, attention mask vs split |
| `parse_train_log.py` | seconds per step and loss from a training log |
| `dump_wandb_history.py` | loss / grad metrics per step, or `--stats` system metrics, from local wandb files |

## Single-block benchmark

One block, batch 1, 4352 tokens (4096 image + 256 text), bf16 autocast, RTX 5070 Ti, median of 20.

| Variant | fwd ms | fwd+bwd ms | vs eager |
|---|---|---|---|
| eager | 19.86 | 48.95 | |
| `torch.compile` | 15.03 | 37.29 | -24% |
| fused kernels | 14.57 | 34.48 | -30% |
| eager, rank-16 LoRA on six linears | 22.27 | 53.58 | |
| eager + fused LoRA | 20.49 | 50.84 | -5% |
| fused kernels, LoRA | 17.03 | 39.84 | -26% |
| fused kernels + fused LoRA | 15.32 | 37.22 | -31% |

Eager time per block (fwd+bwd ms): linears about 23, attention 10.4, q/k norm + RoPE 6.0, SiTU-GLU 5.7,
norm + modulation 4.5, gated residual 0.5. Elementwise share: 28% forward, 33% forward+backward.
Fused vs eager output: max abs diff 0.031 at mean magnitude 0.80 (1-2 bf16 ulps).

Attention with padded captions, batch 2 (lengths 256 and 128), fwd / fwd+bwd ms: no mask 5.77 / 20.18, boolean mask
14.73 / 60.62, `--split_attn` 6.39 / 22.36. Runs with batch > 1 should pass `--split_attn`.

## Real training comparison

30 steps per arm, same seed, data and config. ConvRot INT8 DiT and text encoder, batch 4 at 1024 with bucketing,
gradient checkpointing, `--blocks_to_swap 26 --block_swap_h2d_only --use_pinned_memory_for_block_swap`, bf16, LoRA rank 16
(`networks.lora_generic`), AdamW8bit, no Self-Flow. Deviations from the base: `split_attn = true`, `compile` set per arm,
no sampling.

| Arm | Flags | s/step (2nd half median) | Total | Peak VRAM | Tensor pipe active | DRAM active | Loss @30 |
|---|---|---|---|---|---|---|---|
| `eager` | none | 14.0 | 367 s | 15.4 GB | 26% | 46% | 0.509 |
| `compile` | `--compile` | 13.0 | 361 s | 15.4 GB | 27% | 47% | 0.508 |
| `compile_fl` | `--compile --fused_lora` | 12.0 | 335 s | 15.4 GB | 29% | 44% | 0.509 |
| `fused` | `--fused_kernels --fused_lora` | 9.0 | 248 s | 13.0 GB | 39% | 32% | 0.508 |

- `fused` is 36% faster per step than `eager` and 25% faster than `compile_fl`, with 2.4 GB less VRAM.
- Loss agrees across arms to three digits on every step.
- Other system means (eager / fused): SM occupancy 34% / 22%, power 232 W / 250 W, GPU utilisation 100% / 93%.
- PCIe receive rate was roughly 0.7-0.8 GB/s in every arm (block swap traffic).

Caveats: one run per arm; step times come from tqdm at 1 s resolution with bucketed batches (about +-0.5 s); peak VRAM is
whole-GPU from nvidia-smi and includes about 1 GB of desktop. The fused arm's gain is larger than the block benchmark
predicted and the reason is not confirmed (candidates: gradient checkpointing runs the forward twice; the other arms ran
at the card's memory ceiling).

Raw logs are kept locally (not committed).
wandb project `moss-fused-kernels`, group `fused-kernels`, runs `fused-test-<arm>`.

## Gradient-norm outliers

Pre-clip `grad/norm`; typical steps are 0.01-0.04 in all arms.

| Step | eager | compile | compile_fl | fused |
|---|---|---|---|---|
| 10 | 0.107 | 0.080 | 0.158 | 0.083 |
| 11 | 0.017 | 0.086 | 0.021 | 0.019 |
| 17 | 0.088 | 0.154 | 0.233 | 0.116 |
| 25 | 0.032 | 0.034 | 0.198 | 0.033 |

- Present in every arm including eager, mostly on the same steps (same batch and timestep), so not caused by the fused
  paths. `grad/mean_norm` and `grad/max` spike in proportion.
- Magnitude differs up to 6x between arms on the same step while loss agrees to 3-4 digits: the spikes are sensitive to
  small numerical differences.
- Location moves: blocks 34-36 in eager at step 10; block 0 in compile, compile_fl and fused at step 17.
- All far below `max_grad_norm = 1.0`, so nothing was clipped.
- Cause not investigated.

## Metrics to add

1. Latent tokens per second per step, logged to wandb (comparable across buckets and batch sizes). Headline number.
2. Step phase timing with GPU sync: data wait, forward, backward, optimizer, block-swap transfer.
3. Torch peak allocated and reserved memory per step (real headroom, without desktop and allocator slack).
4. Energy per sample from wandb's `energyJoules` counter.
5. Tensor pipeline active (up) and DRAM active (down) as hardware targets. Fused is at 39% / 32%.
6. One-batch gradient check against eager (cosine similarity, norm ratio, fixed batch and timestep) as the correctness
   gate for any new kernel.

## Candidate speed passes

1. Lower `--blocks_to_swap` on the fused arm using the freed 2.4 GB (try 26, 20, 14).
2. Profile one fused training step to rank remaining time by kernel. Unknown so far: what the ConvRot INT8 linears do per
   call (per-forward dequantisation would be a prime target).
3. Explain why `--compile` gave 7% in training against 24% on a single block.
4. Smaller kernel follow-ups if the profile supports them: fold the gated residual into neighbouring kernels; q/k/v as
   one GEMM.

Judged not worthwhile so far: hand-written GEMMs, text-refiner blocks, final norm, RoPE table, time embedding, grad
metrics collection.

## ConvRot INT8 linear path (in progress)

Priority set on 2026-11-28: wall-clock speed first (time spent computing, not moving data), memory fit second. Training
settings may be changed for experiments, with same-settings comparisons preferred.

The single-block benchmark above used plain bf16 linears. The real runs use ConvRot INT8 linears
(`sd-scripts/library/convrot_int8_utils.py`, `convrot_int8_kernels.py`), which are a different code path:

- Forward, per Linear: Hadamard rotation of the input (batched matmul, group size 256), row-wise int8 quantization
  (Triton), int8 GEMM with dequant epilogue (Triton, autotuned; not cuBLAS, not tensor cores).
- Backward, default `--convrot_int8_bwd bf16`: transient dequantization of the whole weight (int8 -> bf16, times scale),
  bf16 GEMM, rotation of the result. `--convrot_int8_bwd int8` reuses the int8 GEMM and quantizes the gradient.
- q, k and v read the same tensor, so its rotation and quantization run three times per block forward.

Linears were about 60% of block time with bf16 weights, so this path is the likely place for the remaining time. A rough
check also says block swap is not dominant: fused block time x 42 blocks x batch 4, with the forward counted twice for
gradient checkpointing, already comes to about 8.8 s of the measured 9.0 s/step. Both statements need the measurement
below before they are trusted.

Added:

- `bench/convrot_linear_bench.py`: per-shape timing of the shipped path, its pieces, a plain bf16 Linear, and the two
  backward modes, with error against fp32.
- `moss_block_bench.py --convrot [--convrot_bwd int8] [--profile]`: the block benchmark on ConvRot INT8 linears, with a
  GPU kernel time table.
- Shared q/k/v input (`--fused_shared_qkv`, `fused_convrot.py`): rotate + quantize the q/k/v input once, and rotate the
  summed gradient once in backward. Tried and removed: no measurable gain in training (table below). The code is in
  local branch `worktree-moss-fused-kernels`, not in this history.
- `bench/int8_bwd_fidelity.py`: LoRA gradient drift of the int8 backward mode through a stack of random-weight blocks.

### Measured on a rented RTX 5080 (2026-11-28)

Runpod Community pod, 16 GB, torch 2.14.1+cu130, triton 3.8.0 (same versions as the local machine). Random weights; no
model or dataset was uploaded. All 11 GPU tests pass. Raw logs are kept locally (not committed).

One Linear, 17408 rows (batch 4 x 4352 tokens), ms:

| Shape | bf16 cuBLAS fwd | ConvRot fwd (rotate / quantize / int8 GEMM) | ConvRot bwd, bf16 mode | ConvRot bwd, int8 mode |
|---|---|---|---|---|
| q/k/v/o 3072 -> 3072 | 2.80 | 1.39 (0.33 / 0.23 / 0.93) | 3.50 | 1.87 |
| ffn_up_gate 3072 -> 16384 | 15.07 | 5.07 (0.33 / 0.22 / 4.63) | 15.86 | 7.88 |
| ffn_down 8192 -> 3072 | 7.36 | 3.49 (0.80 / 0.55 / 2.24) | 8.70 | 3.90 |

- The int8 forward GEMM is 2-3x faster than a bf16 cuBLAS GEMM. The default backward is a bf16 GEMM (dequantizing the
  weight costs only 0.1-0.5 ms), so backward is where the linear time is: 38.6 ms per block against 14.1 ms forward.
- Error against the fp32 weights: 0.9% for the bf16 backward (this is the weight quantization), 1.3-1.4% for the int8
  backward.

One block, batch 4, ConvRot INT8 linears, rank-16 LoRA, fwd / fwd+bwd ms:

| Variant | bwd bf16 | bwd int8 |
|---|---|---|
| eager | 55.9 / 167.1 | 56.1 / 148.8 |
| fused kernels | 37.4 / 114.7 | 37.4 / 96.3 |
| fused kernels + fused LoRA | 29.7 / 102.2 | 29.8 / 83.6 |
| + shared q/k/v input | 28.7 / 100.5 | not supported yet |

Without LoRA: eager 44.3 / 142.8, fused 26.0 / 91.2, fused + shared q/k/v 25.0 / 89.7.

GPU kernel time of the fastest bf16-backward variant (100 ms per fwd+bwd):

| Share | What |
|---|---|
| 40% | bf16 cuBLAS GEMMs: the backward of the six linears (plus small LoRA GEMMs) |
| 31% | attention: flash backward 21%, forward 9%, helpers 1% |
| 10% | int8 GEMM (forward of the six linears) |
| 6% | the fused Triton kernels, forward and backward together |
| 4% | bf16 elementwise adds (gradient accumulation) |
| 1% | row-wise quantization |
| rest | copies, addcmul, small GEMMs |

Reading: the elementwise work that started this project is down to about 6% of block time. About 80% is now GEMM and
attention on tensor cores. The largest single remaining lever is the backward GEMM: `--convrot_int8_bwd int8` is an
existing sd-scripts option that cuts block fwd+bwd by 18% (about 14% of a step once the checkpointing forward is added).

Gradient drift of the int8 backward, 42 random-weight blocks, 320 tokens (`int8_bwd_fidelity.py`): cosine similarity of
the LoRA-up gradients against the bf16 backward is 0.9990 at block 0 (farthest from the loss), 0.9998 at block 41,
0.9994 overall; norm ratio 1.001. Two runs of the bf16 backward against each other give 0.99987 at block 0. This is a
proxy with random weights; the real check is the `fused_int8` training arm.

Training arms added: `fused_int8` (`--convrot_int8_bwd int8`) and the `_bt` arms
(`--convrot_bucket_autotune`).

### Training on the RTX 5080: the int8 GEMM was re-autotuned on most steps

Same config and flags as the local comparison (batch 4 at 1024 with bucketing, swap 26, split_attn, gradient
checkpointing, 30 steps). s/step is total time over 30 steps. Loss at step 30 is 0.507 to 0.508 in every arm.

| Arm | s/step | Peak VRAM |
|---|---|---|
| eager (stock sd-scripts) | 10.36 | 14.39 GB |
| eager + `--convrot_bucket_autotune` | 8.21 | 14.39 GB |
| fused (`--fused_kernels --fused_lora`) | 7.18, 7.18 | 12.05 GB |
| fused + `--fused_shared_qkv` | 7.79, 7.81 | 12.03 GB |
| fused + `--convrot_int8_bwd int8` | 8.98, 8.93 | 12.05 GB |
| fused + bucket autotune | 5.03 | 12.05 GB |
| fused + shared q/k/v + bucket autotune | 5.02 | 12.03 GB |
| fused + int8 backward + bucket autotune | 4.63 | 12.05 GB |

Two values = the arm run twice, the second time in reverse order, to rule out a run-order effect.

Without the bucketing flag, shared q/k/v and the int8 backward were slower in training although the block benchmark
had them faster. Cause: the int8 GEMM kernels in `convrot_int8_kernels.py` use `triton.autotune(key=["m", "n", "k"])`.
`m` is batch x tokens, which changes with the bucket and the text length, so nearly every step sees new keys and
re-times all six tile configurations for each Linear shape. With `TRITON_PRINT_AUTOTUNING=1` over 8 steps: fused spent
18.3 s of 58 s in autotuning (21 keys), fused with the int8 backward 38.5 s of 72 s (42 keys, the backward adds three
shapes). The block benchmark uses one fixed shape and never pays this.

`--convrot_bucket_autotune` (`int8_autotune.py`) replaces the tuners' cache with one that rounds `m` up to a power of
two, so tuning happens once per range. Output is bit-identical (integer accumulation; tested). Nothing in `sd-scripts/`
is edited. Results: 30% less time per step for fused, 21% for stock eager; the int8 backward becomes the fastest arm
(8% under fused); shared q/k/v shows no measurable gain in training. Stock to best arm on this card: 10.36 to 4.63
s/step. An upstream fix in sd-scripts (bucketed key, or `cache_results=True`) would help every ConvRot INT8 user.

Not explained: why shared q/k/v was 9% slower than fused before the flag, with the same kernel and shapes. It was
removed from the branch after these runs.

### System metrics of the RTX 5080 training arms

wandb system samples, mean over the last 60% of each run (10 to 21 samples per run, so treat differences of a few
points as noise). J/step = mean power x s/step.

| Arm | s/step | Tensor pipe | of which half-precision MMA | DRAM active | SM occupancy | Power | J/step |
|---|---|---|---|---|---|---|---|
| eager | 10.36 | 27.5% | 11.7% | 49.3% | 36.0% | 294 W | 3050 |
| eager + bucket autotune | 8.21 | 22.7% | 15.2% | 57.4% | 39.0% | 269 W | 2210 |
| fused | 7.18 | 40.0% | 17.3% | 33.1% | 21.9% | 317 W | 2275 |
| fused + bucket autotune | 5.03 | 37.9% | 25.3% | 38.8% | 20.3% | 310 W | 1560 |
| fused + int8 backward | 8.95 | 40.8% | 7.3% | 31.6% | 25.3% | 328 W | 2930 |
| fused + int8 backward + bucket autotune | 4.63 | 37.0% | 15.2% | 43.2% | 25.5% | 306 W | 1420 |

- Fused against eager: tensor pipe up by about 12 points, DRAM active down by about 16, SM occupancy down by about 15.
  Same direction as on the RTX 5070 Ti.
- Removing the re-tuning lowers the total tensor-pipe figure slightly but raises the half-precision MMA share (17% to
  25% in fused). Reading, not verified: the autotune benchmark runs the int8 GEMM many extra times, and that work
  counts as tensor-pipe activity, so the total is inflated in the arms without the flag. The half-precision MMA share
  (bf16 GEMMs and attention) is the cleaner indicator of useful compute between those arms.
- The int8 backward moves backward GEMM time out of half-precision MMA (25% to 15%), as expected.
- Energy per step falls with time per step: about half of stock for fused + bucket autotune.
- `pcieRxBytes` in these files is a running counter, not a rate; it is not compared here.

### `--compile` on the RTX 5080

Run after a pod restart (environment rebuilt from the lockfile, same torch and triton). Control: fused + bucket
autotune again, 5.19 s/step against 5.03 before the restart.

| Arm | s/step (total / 30) | s/step, steps 16-30 | Peak VRAM | Tensor pipe | DRAM active |
|---|---|---|---|---|---|
| eager | 10.36 | 11.00 | 14.39 GB | 27.5% | 49.3% |
| compile | 10.47 | 11.00 | 14.39 GB | 27.5% | 49.2% |
| eager + bucket autotune | 8.21 | 8.60 | 14.39 GB | 22.7% | 57.4% |
| compile + bucket autotune | 8.25 | 8.60 | 14.39 GB | 22.7% | 57.4% |
| compile + fused LoRA + bucket autotune | 7.52 | 7.80 | 14.35 GB | 25.0% | 54.5% |
| fused + bucket autotune | 5.19 | 5.13 | 12.05 GB | 37.8% | 38.7% |

`--compile` is indistinguishable from eager here in time, memory and hardware counters. The log shows the blocks being
compiled with the inductor backend and "Disabling Linear layers from torch.compile". Not investigated: whether the
compiled code is actually what runs under gradient checkpointing and block swap. The earlier single-block benchmark
(plain bf16 linears, no checkpointing) had compile 24% faster than eager, so the gap is in how training uses it.
`--fused_lora` gives about 9% on top of compile.

### Why `--compile` did nothing, and `--compile_inner_forward`

sd-scripts compiles each block (`blocks[i] = torch.compile(block)`), and the block's `forward` passes `self._forward`
to `torch.utils.checkpoint.checkpoint`. That function is decorated with `@torch._disable_dynamo` ("TorchDynamo does not
trigger again on the frames created by utils.checkpoint innards").

First guess, wrong in general: that a checkpoint always stops compilation. A CPU probe showed torch 2.14 tracing
through a checkpoint as a higher-order op (`tag_activation_checkpoint` with a `wrap_body` subgraph). It only fails when
the body contains code excluded from compilation, and sd-scripts wraps every Linear's forward in
`torch._dynamo.disable()` when the model is ConvRot INT8 or uses block swap. The trace then breaks at the checkpoint
call, the checkpoint runs with dynamo disabled, and the block body is eager. `tests/moss_image/test_compile_inner.py`
reproduces both halves on CPU.

Confirmed on the real model with `TORCH_LOGS=graph_breaks,recompiles` (4 steps): stock `--compile` compiles only
`forward` and `_checkpointed_forward`, with a graph break at the checkpoint call and no frames from `_forward`.

`--compile_inner_forward` (`compile_inner.py`) compiles `block._forward` itself. The log then shows `_forward` and the
attention code compiled in pieces (resume functions at each excluded Linear), about 65 recompiles over 30 steps as
bucket and caption sizes change, never reaching the cache limit of 32 per function.

| Arm (all with bucket autotune) | s/step (total / 30) | s/step, steps 16-30 | Peak VRAM | Tensor pipe | DRAM active |
|---|---|---|---|---|---|
| compile | 8.25 | 8.60 | 14.39 GB | 22.7% | 57.4% |
| compile + inner forward | 7.40 | 6.60 | 12.89 GB | 26.1% | 38.5% |
| compile + inner forward + fused LoRA | 5.63 | 5.40 | 12.31 GB | 34.2% | 35.7% |
| fused kernels + fused LoRA | 5.03, 5.19 | 5.13 | 12.05 GB | 37.8% | 38.7% |

- With the fix, compile + fused LoRA is within about 5% of the fused kernels on steady-state steps and 8 to 12% behind
  over the 30-step run, which includes compile warm-up.
- Fused LoRA matters more under compile than expected: 6.6 to 5.4 s/step. Not investigated why (the stock LoRA forward
  may add graph breaks or recompiles).
- Compile's VRAM saving (1.5 to 2.1 GB) is close to the fused kernels' (2.3 GB).
- Power in the compile + inner forward arm averaged 236 W against about 300 W elsewhere; with 15 samples this may be
  noise or time spent compiling on the CPU.

## Open items

- `--compile_inner_forward` on a long run: total recompiles, and whether any function reaches the cache limit.
- Why fused LoRA gives 18% under compile.
- The bucketed arms were not run on the RTX 5070 Ti.
- Persist the bucketed autotune table to disk (saves an estimated 5 to 15 s per run, not per step).
- Quality check of `--convrot_int8_bwd int8` on a longer run (30 steps only shows equal loss).
- Why the fused gain in training exceeds the block benchmark.
- Cause of the gradient-norm outliers.
- Repeat runs for variance; current numbers are single runs.
- `tests/test_sd_scripts_path.py::test_default_path_is_repo_submodule` fails in this worktree only because the submodule
  is not checked out there.
