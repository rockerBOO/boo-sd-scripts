# Single-block microbenchmark for MOSS-Image: where does a main block spend its time?
#
# One MossImageBlock (dim 3072, 24 heads, ffn 8192) in bf16 under autocast, frozen weights, gradient flowing through
# the input (the same activations path a LoRA run backpropagates through).
#
#   SD_SCRIPTS_PATH=<sd-scripts> PYTHONPATH=src uv run --no-sync python bench/moss_block_bench.py --arms eager,compile
#
# Footprint: 1 process, GPU, about 2 GB VRAM, under a minute without the compile arm.

import argparse
import statistics
import time

import torch

import boo_sd_scripts._sd_scripts  # noqa: F401
from library import moss_image_models as mm
from library.attention import AttentionParams, attention

DIM, FFN, HEADS = 3072, 8192, 24


def timed(fn, warmup: int, iters: int) -> float:
    """Median wall time of fn in ms (synchronized)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(samples)


EXTRA_LEAVES: list = []  # trainable parameters (LoRA) that the backward must also produce gradients for


def fwd_bwd(fn, inputs, autocast=True):
    """Returns (forward-only closure, forward+backward closure) for fn(*inputs)."""

    def forward():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            fn(*inputs)

    def both():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            out = fn(*inputs)
        leaves = [t for t in inputs if isinstance(t, torch.Tensor) and t.requires_grad] + EXTRA_LEAVES
        torch.autograd.grad(out, leaves, grad_outputs=torch.ones_like(out), allow_unused=True)

    return forward, both


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--grid", type=int, default=64, help="latent token grid side (64 = 1024px)")
    p.add_argument("--text", type=int, default=256)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--arms", default="eager", help="comma list: eager,compile,fused,fused_lora (needs --lora_rank)")
    p.add_argument("--lora_rank", type=int, default=0, help="attach networks.lora_generic LoRA (fp32) to the six linears")
    p.add_argument("--attn_variants", action="store_true", help="time attention with padded text (B=2): mask vs split")
    p.add_argument("--convrot", action="store_true", help="quantize the six linears to ConvRot INT8 (as in the real runs)")
    p.add_argument("--convrot_bwd", default="bf16", choices=["bf16", "int8"], help="--convrot_int8_bwd mode of the linears")
    p.add_argument("--profile", action="store_true", help="GPU kernel time table of the fastest fused arm (fwd+bwd)")
    p.add_argument("--no_chains", action="store_true", help="skip the per-chain breakdown")
    args = p.parse_args()

    dev, dt = "cuda", torch.bfloat16
    torch.manual_seed(0)
    B, N, T = args.batch, args.grid * args.grid, args.text
    L = N + T

    block = mm.MossImageBlock(DIM, FFN, HEADS).to(dev, dt).requires_grad_(False)
    for lin in (block.proj.q, block.proj.k, block.proj.v, block.proj.o, block.proj.ffn_up_gate, block.proj.ffn_down):
        torch.nn.init.normal_(lin.weight, std=0.02)
    if args.convrot:
        from library import convrot_int8_kernels as ck
        from library.convrot_int8_utils import _patch_convrot_int8_linear

        for lin in (block.proj.q, block.proj.k, block.proj.v, block.proj.o, block.proj.ffn_up_gate, block.proj.ffn_down):
            wq, ws = ck.quantize_int8_convrot_weight(lin.weight.float(), 256)
            lin.weight = torch.nn.Parameter(wq, requires_grad=False)
            lin.register_buffer("scale_weight", ws)
            _patch_convrot_int8_linear(lin, 256, args.convrot_bwd)
    mask = torch.ones(B, T, dtype=torch.int32, device=dev)
    rope = mm.MossImageRoPE(DIM // HEADS, 10000.0)(args.grid, args.grid, T, mask.sum(1)).to(dt)
    attn_params = AttentionParams.create_attention_params_from_mask("torch", False, N, mask)
    x = torch.randn(B, L, DIM, device=dev, dtype=dt, requires_grad=True)
    mod = (0.1 * torch.randn(B, 6, DIM, device=dev)).to(dt)

    print("linears: " + (f"ConvRot INT8 (bwd {args.convrot_bwd})" if args.convrot else "plain bf16"))
    print(f"B={B} L={L} (image {N} + text {T}), bf16 autocast, {torch.cuda.get_device_name()}, torch {torch.__version__}")
    print(f"{'what':<34}{'fwd ms':>9}{'fwd+bwd ms':>12}")

    def report(name, fn, inputs):
        f, fb = fwd_bwd(fn, inputs)
        tf, tfb = timed(f, args.warmup, args.iters), timed(fb, args.warmup, args.iters)
        print(f"{name:<34}{tf:>9.2f}{tfb:>12.2f}", flush=True)
        return tf, tfb

    loras = []
    if args.lora_rank > 0:
        from networks.lora_generic import LoRAModule

        for name in ("q", "k", "v", "o", "ffn_up_gate", "ffn_down"):
            lora = LoRAModule(f"lora_{name}", getattr(block.proj, name), 1.0, args.lora_rank, args.lora_rank // 2).to(dev)
            torch.nn.init.normal_(lora.lora_up.weight, std=0.01)
            lora.apply_to()
            loras.append(lora)
            EXTRA_LEAVES.extend(lora.parameters())
        print(f"LoRA rank {args.lora_rank} (fp32 weights) on q/k/v/o/ffn_up_gate/ffn_down")

    arms = args.arms.split(",")
    results = {}
    if "eager" in arms:
        results["eager"] = report("block: eager", lambda x: block._forward(x, rope, mod, attn_params), (x,))
    if "fused" in arms:
        from boo_sd_scripts.moss_image import fused_kernels

        fblock = fused_kernels.fuse_block(block)
        results["fused"] = report("block: fused kernels", lambda x: fblock._forward(x, rope, mod, attn_params), (x,))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ref = block._forward(x, rope, mod, attn_params).float()
            got = fblock._forward(x, rope, mod, attn_params).float()
        print(f"  fused vs eager: max abs diff {(ref - got).abs().max().item():.4g}, ref abs mean {ref.abs().mean().item():.4g}")
    if "compile" in arms:
        cblock = torch.compile(mm.MossImageBlock._forward)
        t0 = time.perf_counter()
        results["compile"] = report("block: torch.compile", lambda x: cblock(block, x, rope, mod, attn_params), (x,))
        print(f"  (compile arm wall time incl. compilation: {time.perf_counter() - t0:.0f}s)")

    if "fused_lora" in arms:
        from boo_sd_scripts.moss_image import fused_kernels, fused_lora

        assert loras, "fused_lora needs --lora_rank"
        assert all(fused_lora.fuse_lora_module(lora) for lora in loras)
        results["fused_lora"] = report("block: eager + fused LoRA", lambda x: block._forward(x, rope, mod, attn_params), (x,))
        fblock = fused_kernels.fuse_block(block)
        results["all"] = report("block: fused kernels + fused LoRA", lambda x: fblock._forward(x, rope, mod, attn_params), (x,))

    if args.profile:
        from torch.profiler import ProfilerActivity, profile

        from boo_sd_scripts.moss_image import fused_kernels

        pblock = fused_kernels.fuse_block(block)
        _, fb = fwd_bwd(lambda x: pblock._forward(x, rope, mod, attn_params), (x,))
        for _ in range(3):
            fb()
        torch.cuda.synchronize()
        n = 10
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(n):
                fb()
            torch.cuda.synchronize()
        rows = {}
        for ev in prof.events():
            if ev.device_type.name == "CUDA":
                rows[ev.name] = rows.get(ev.name, 0.0) + ev.device_time
        total = sum(rows.values())
        print(f"\nGPU kernels, fused fwd+bwd, per iteration (sum {total / n / 1e3:.2f} ms):")
        for name, t in sorted(rows.items(), key=lambda kv: -kv[1])[:28]:
            print(f"  {t / n / 1e3:>8.2f} ms {100 * t / total:>5.1f}%  {name[:110]}")

    if args.attn_variants:
        # Two samples with different caption lengths: the non-split path passes a boolean mask to SDPA.
        print(f"\nattention with padded text, B=2 (text lengths {T} and {T // 2}):")
        mask2 = torch.ones(2, T, dtype=torch.int32, device=dev)
        mask2[1, T // 2 :] = 0
        qkv2 = [torch.randn(2, L, HEADS, DIM // HEADS, device=dev, dtype=dt, requires_grad=True) for _ in range(3)]
        for label, split, m in (("no mask (full lengths)", False, None), ("mask", False, mask2), ("split_attn", True, mask2)):
            ap = AttentionParams.create_attention_params_from_mask("torch", split, N, m)
            f, fb = fwd_bwd(lambda q, k, v, ap=ap: attention([q, k, v], attn_params=ap), qkv2)
            torch.cuda.reset_peak_memory_stats()
            tf, tfb = timed(f, args.warmup, args.iters), timed(fb, args.warmup, args.iters)
            peak = torch.cuda.max_memory_allocated() / 2**20
            print(f"  {label:<32}{tf:>9.2f}{tfb:>12.2f}   peak {peak:.0f} MiB", flush=True)

    if args.no_chains:
        return

    # Per-chain breakdown (eager), on tensors of the shapes the block really uses.
    print("\nchains in isolation (eager), per block:")

    def leaf(*shape):
        return torch.randn(*shape, device=dev, dtype=dt, requires_grad=True)

    total_f = total_fb = 0.0

    def chain(name, fn, inputs, times=1):
        nonlocal total_f, total_fb
        f, fb = fwd_bwd(fn, inputs)
        tf, tfb = times * timed(f, args.warmup, args.iters), times * timed(fb, args.warmup, args.iters)
        total_f, total_fb = total_f + tf, total_fb + tfb
        print(f"  {name:<32}{tf:>9.2f}{tfb:>12.2f}", flush=True)

    scale, shift, gate = mod[:, 0], mod[:, 1], mod[:, 2]
    chain("norm + modulation (x2)", lambda x: block.norm1(x) * (1 + scale[:, None]) + shift[:, None], (x,), 2)
    qraw = leaf(B, L, HEADS, DIM // HEADS)
    chain("q/k norm + rope (x2)", lambda q: mm.apply_rope(block.q_norm(q), rope), (qraw,), 2)
    hg = leaf(B, L, 2 * FFN)
    chain("situ_glu", lambda hg: mm.situ_glu(*hg.chunk(2, -1)), (hg,))
    o = leaf(B, L, DIM)
    chain("residual + gate (x2)", lambda x, o: x + o * gate[:, None], (x, o), 2)
    elem_f, elem_fb = total_f, total_fb
    chain("linear q/k/v/o (x4)", lambda x: block.proj.q(x), (x,), 4)
    chain("linear ffn_up_gate", lambda x: block.proj.ffn_up_gate(x), (x,))
    h = leaf(B, L, FFN)
    chain("linear ffn_down", lambda h: block.proj.ffn_down(h), (h,))
    q, k, v = (leaf(B, L, HEADS, DIM // HEADS) for _ in range(3))
    chain("attention (sdpa)", lambda q, k, v: attention([q, k, v], attn_params=attn_params), (q, k, v))
    print(f"  {'sum of chains':<32}{total_f:>9.2f}{total_fb:>12.2f}")
    print(f"  {'elementwise share':<32}{100 * elem_f / total_f:>8.1f}%{100 * elem_fb / total_fb:>11.1f}%")


if __name__ == "__main__":
    main()
