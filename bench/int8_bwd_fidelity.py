# How far do LoRA gradients drift when the ConvRot INT8 linears use --convrot_int8_bwd int8 instead of bf16?
#
# A stack of MOSS-Image blocks with random weights (a proxy, not the trained model): same input, same forward, the two
# backward modes. The int8 mode quantizes the gradient at every Linear, so the error compounds toward the first blocks.
# Reports, per block, the cosine similarity and norm ratio of the LoRA-up gradients (int8 mode vs bf16 mode).
#
#   SD_SCRIPTS_PATH=<sd-scripts> PYTHONPATH=src uv run --no-sync python bench/int8_bwd_fidelity.py --blocks 42
#
# Footprint: 1 process, GPU, about 6-8 GB VRAM at 42 blocks (grid 32), under a minute.

import argparse

import torch

import boo_sd_scripts._sd_scripts  # noqa: F401
from library import convrot_int8_kernels as ck
from library import moss_image_models as mm
from library.attention import AttentionParams
from library.convrot_int8_utils import _patch_convrot_int8_linear
from networks.lora_generic import LoRAModule

DIM, FFN, HEADS = 3072, 8192, 24
NAMES = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--blocks", type=int, default=42)
    p.add_argument("--grid", type=int, default=32)
    p.add_argument("--text", type=int, default=128)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--rank", type=int, default=16)
    args = p.parse_args()

    dev, dt = "cuda", torch.bfloat16
    torch.manual_seed(0)
    blocks, linears, loras = [], [], []
    for i in range(args.blocks):
        block = mm.MossImageBlock(DIM, FFN, HEADS).to(dev, dt).requires_grad_(False)
        for name in NAMES:
            lin = getattr(block.proj, name)
            torch.nn.init.normal_(lin.weight, std=0.02)
            wq, ws = ck.quantize_int8_convrot_weight(lin.weight.float(), 256)
            lin.weight = torch.nn.Parameter(wq, requires_grad=False)
            lin.register_buffer("scale_weight", ws)
            _patch_convrot_int8_linear(lin, 256, "bf16")
            lora = LoRAModule(f"lora_{i}_{name}", lin, 1.0, args.rank, args.rank).to(dev)
            lora.apply_to()
            linears.append(lin)
            loras.append(lora)
        blocks.append(block)

    B, N, T = args.batch, args.grid * args.grid, args.text
    mask = torch.ones(B, T, dtype=torch.int32, device=dev)
    rope = mm.MossImageRoPE(DIM // HEADS, 10000.0)(args.grid, args.grid, T, mask.sum(1)).to(dt)
    attn_params = AttentionParams.create_attention_params_from_mask("torch", False, N, mask)
    x0 = torch.randn(B, N + T, DIM, device=dev, dtype=dt)
    mod = (0.1 * torch.randn(B, 6, DIM, device=dev)).to(dt)
    target = torch.randn(B, N + T, DIM, device=dev)
    ups = [lora.lora_up.weight for lora in loras]

    def grads(mode):
        for lin in linears:
            lin._convrot_bwd_mode = mode
        with torch.autocast("cuda", dtype=dt):
            x = x0
            for block in blocks:
                x = block._forward(x, rope, mod, attn_params)
        loss = torch.nn.functional.mse_loss(x.float(), target)
        return loss.item(), [g.float() for g in torch.autograd.grad(loss, ups)]

    loss_a, ga = grads("bf16")
    loss_b, gb = grads("int8")
    _loss_c, gc = grads("bf16")  # run-to-run floor of the reference mode
    print(f"{args.blocks} blocks, {N + T} tokens, batch {B}; loss bf16 {loss_a:.6f} int8 {loss_b:.6f}")
    print("cosine similarity / norm ratio of LoRA-up gradients vs the bf16 backward (block 0 is farthest from the loss)")
    print(f"{'block':>5}  {'int8 cos':>9} {'int8 norm':>10}   {'bf16 rerun cos':>14}")

    def stats(ref, got):
        r, g = torch.cat([t.flatten() for t in ref]), torch.cat([t.flatten() for t in got])
        return torch.nn.functional.cosine_similarity(r, g, dim=0).item(), (g.norm() / r.norm()).item()

    per = len(NAMES)
    show = sorted(set(list(range(0, args.blocks, max(1, args.blocks // 14))) + [args.blocks - 1]))
    for i in show:
        sl = slice(i * per, (i + 1) * per)
        cos, ratio = stats(ga[sl], gb[sl])
        print(f"{i:>5}  {cos:>9.4f} {ratio:>10.4f}   {stats(ga[sl], gc[sl])[0]:>14.6f}")
    cos, ratio = stats(ga, gb)
    print(f"{'all':>5}  {cos:>9.4f} {ratio:>10.4f}   {stats(ga, gc)[0]:>14.6f}")
    print(f"peak allocated {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
