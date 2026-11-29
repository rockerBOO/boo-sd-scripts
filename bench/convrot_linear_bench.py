# Where does a ConvRot INT8 Linear spend its time, forward and backward, at MOSS-Image shapes?
#
# Compares the shipped path (rotate -> row-wise quantize -> Triton int8 GEMM; backward = transient dequant + bf16 GEMM
# + rotate) with a plain bf16 Linear and with the pieces in isolation, so a candidate kernel can be judged against the
# part it would replace.
#
#   SD_SCRIPTS_PATH=<sd-scripts> PYTHONPATH=src uv run --no-sync python bench/convrot_linear_bench.py
#
# Footprint: 1 process, GPU, about 3 GB VRAM at the default batch 4, about a minute (Triton autotunes each shape once).

import argparse
import statistics
import time

import torch
import torch.nn.functional as F

import boo_sd_scripts._sd_scripts  # noqa: F401
import triton
from library import convrot_int8_kernels as ck
from library.convrot_int8_utils import ConvRotInt8LinearFn

GS = 256
BF = torch.bfloat16


def timed(fn, warmup: int, iters: int) -> float:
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


def int8_gemm(x_int8, x_scale, wq, w_scale, out_dtype=BF):
    """The int8 GEMM + dequant epilogue alone (what int8_linear runs after rotating and quantizing x)."""
    m, k = x_int8.shape
    n = wq.shape[0]
    out = torch.empty((m, n), device=x_int8.device, dtype=out_dtype)
    ck._int8_matmul_dequant_per_row_kernel[lambda meta: (triton.cdiv(m, meta["block_m"]) * triton.cdiv(n, meta["block_n"]),)](
        a_ptr=x_int8, b_ptr=wq, c_ptr=out, a_scale_ptr=x_scale, b_scale_ptr=w_scale, bias_ptr=x_int8,
        m=m, n=n, k=k,
        stride_am=x_int8.stride(0), stride_ak=x_int8.stride(1), stride_bk=wq.stride(1), stride_bn=wq.stride(0),
        stride_cm=out.stride(0), stride_cn=out.stride(1), has_bias=False,
    )  # fmt: skip
    return out


def rel_err(got, ref):
    return ((got.float() - ref).norm() / ref.norm()).item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--tokens", type=int, default=4352, help="tokens per sample (4096 image + 256 text at 1024px)")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=15)
    args = p.parse_args()

    dev = "cuda"
    torch.manual_seed(0)
    M = args.batch * args.tokens
    h = ck._build_hadamard(GS, device=dev, dtype=BF)
    print(f"M={M} rows (batch {args.batch} x {args.tokens}), bf16, {torch.cuda.get_device_name()}, torch {torch.__version__}")

    for name, K, N, per_block in (("q/k/v/o", 3072, 3072, 4), ("ffn_up_gate", 3072, 16384, 1), ("ffn_down", 8192, 3072, 1)):
        w = torch.randn(N, K, device=dev) * 0.02
        wq, ws = ck.quantize_int8_convrot_weight(w, GS)  # int8 [N, K] in the rotated basis, fp32 [N, 1]
        ws_flat = ws.reshape(N).contiguous()
        w_bf = w.to(BF)
        x = torch.randn(M, K, device=dev, dtype=BF, requires_grad=True)
        g = torch.randn(M, N, device=dev, dtype=BF)
        with torch.no_grad():
            ref_out = F.linear(x.float(), w)
            ref_gx = g.float() @ w

        print(f"\n{name}: {K} -> {N}  (x{per_block} per block)")
        print(f"  {'':<46}{'ms':>9}{'rel err':>11}")

        def row(label, fn, err=None):
            t = timed(fn, args.warmup, args.iters)
            print(f"  {label:<46}{t:>9.2f}" + (f"{err:>11.2e}" if err is not None else ""), flush=True)
            return t

        def nograd(fn):
            def run():
                with torch.no_grad():
                    return fn()

            return run

        # ---- forward
        shipped = lambda: ConvRotInt8LinearFn.apply(x, wq, ws, None, GS, "bf16")  # noqa: E731
        dequant_fwd = lambda: F.linear(ck._rotate_activation(x, h, GS), wq.to(BF) * ws.to(BF))  # noqa: E731
        with torch.no_grad():
            x_rot = ck._rotate_activation(x, h, GS)
            x_int8, x_scale = ck.triton_quantize_rowwise(x_rot)
            w_rot = wq.to(BF) * ws.to(BF)
        print("  forward")
        row("bf16 F.linear (cuBLAS)", nograd(lambda: F.linear(x, w_bf)), rel_err(F.linear(x.detach(), w_bf), ref_out))
        row("ConvRot int8, as shipped", nograd(shipped), rel_err(shipped().detach(), ref_out))
        row("  rotate x", nograd(lambda: ck._rotate_activation(x, h, GS)))
        row("  quantize x row-wise", nograd(lambda: ck.triton_quantize_rowwise(x_rot)))
        row("  int8 GEMM + dequant", nograd(lambda: int8_gemm(x_int8, x_scale, wq, ws_flat)))
        row("rotate + dequant W + bf16 GEMM", nograd(dequant_fwd), rel_err(dequant_fwd().detach(), ref_out))
        row("  bf16 GEMM on a ready W_rot", nograd(lambda: F.linear(x_rot, w_rot)))

        # ---- backward (gradient to x only: the base weight is frozen)
        def bwd_of(mode):
            out = ConvRotInt8LinearFn.apply(x, wq, ws, None, GS, mode)
            return lambda: torch.autograd.grad(out, x, g, retain_graph=True)[0]

        out_bf = F.linear(x, w_bf)
        print("  backward")
        bwd_plain = lambda: torch.autograd.grad(out_bf, x, g, retain_graph=True)[0]  # noqa: E731
        row("bf16 F.linear (cuBLAS)", bwd_plain, rel_err(bwd_plain(), ref_gx))
        for mode in ("bf16", "int8"):
            fn = bwd_of(mode)
            row(f"ConvRot, --convrot_int8_bwd {mode}", fn, rel_err(fn(), ref_gx))
        row("  dequant W (int8 -> bf16, scale)", nograd(lambda: wq.to(BF) * ws.to(BF)))
        row("  bf16 GEMM g @ W_rot", nograd(lambda: g @ w_rot))
        row("  rotate grad", nograd(lambda: ck._rotate_activation(x_rot, h, GS)))
        del w, wq, ws, w_bf, x, g, ref_out, ref_gx, x_rot, x_int8, x_scale, w_rot, out_bf
        torch.cuda.empty_cache()

    print(f"\npeak allocated {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
