"""`--fused_kernels` for Self-Flow: the fused MOSS-Image block forward with the packed two-level modulation.

`moss_image.fused_kernels` fuses RMSNorm + modulation for one modulation per sample. Self-Flow gives every token one of
two modulations (`moss_image_adapter.per_token_modulation`), so this module adds that one kernel: a token's gain and
shift are `low + weight * delta`, computed in registers. The q/k norm + RoPE and SiTU-GLU kernels are reused as they are.

CUDA and triton only: import this module only when `--fused_kernels` is set.
"""

import torch
import triton
import triton.language as tl

from boo_sd_scripts.moss_image import fused_kernels
from boo_sd_scripts.moss_image.fused_kernels import EPS, FusedBlockForward, qk_norm_rope, situ_glu
from boo_sd_scripts.self_flow.moss_image_adapter import _block_forward, _raw_block


@triton.jit
def _norm_mod2_fwd(
    x_ptr, w_ptr, gain_ptr, dgain_ptr, shift_ptr, dshift_ptr, t_ptr, out_ptr, L, eps, D: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    x = tl.load(x_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = row // L
    t = tl.load(t_ptr + row).to(tl.float32)  # this token's weight: 0 lower timestep, 1 higher
    gain = tl.load(gain_ptr + b * D + cols, mask=mask, other=0.0).to(tl.float32)
    gain += t * tl.load(dgain_ptr + b * D + cols, mask=mask, other=0.0).to(tl.float32)
    shift = tl.load(shift_ptr + b * D + cols, mask=mask, other=0.0).to(tl.float32)
    shift += t * tl.load(dshift_ptr + b * D + cols, mask=mask, other=0.0).to(tl.float32)
    out = x * r * w * gain + shift
    tl.store(out_ptr + row * D + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _norm_mod2_bwd(x_ptr, w_ptr, gain_ptr, dgain_ptr, t_ptr, go_ptr, gx_ptr, L, eps, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    x = tl.load(x_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    z = x * r
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = row // L
    t = tl.load(t_ptr + row).to(tl.float32)
    gain = tl.load(gain_ptr + b * D + cols, mask=mask, other=0.0).to(tl.float32)
    gain += t * tl.load(dgain_ptr + b * D + cols, mask=mask, other=0.0).to(tl.float32)
    go = tl.load(go_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    gz = go * gain * w
    gx = r * (gz - z * (tl.sum(gz * z, axis=0) / D))
    tl.store(gx_ptr + row * D + cols, gx.to(gx_ptr.dtype.element_ty), mask=mask)


class _NormMod2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, gain, dgain, shift, dshift, token_weight):
        B, L, D = x.shape
        x, gain, dgain, shift, dshift = (t.contiguous() for t in (x, gain, dgain, shift, dshift))
        token_weight = token_weight.contiguous()
        out = torch.empty(x.shape, device=x.device, dtype=weight.dtype)
        _norm_mod2_fwd[(B * L,)](
            x, weight, gain, dgain, shift, dshift, token_weight, out, L, EPS, D=D, BLOCK=fused_kernels._pow2(D)
        )
        ctx.save_for_backward(x, weight, gain, dgain, token_weight)
        return out

    @staticmethod
    def backward(ctx, go):
        if any(ctx.needs_input_grad[1:]):
            raise NotImplementedError("the two-level fused norm has no gradient for the norm weight or the modulation")
        x, weight, gain, dgain, token_weight = ctx.saved_tensors
        B, L, D = x.shape
        gx = torch.empty_like(x)
        _norm_mod2_bwd[(B * L,)](
            x, weight, gain, dgain, token_weight, go.contiguous(), gx, L, EPS, D=D, BLOCK=fused_kernels._pow2(D)
        )
        return gx, None, None, None, None, None, None


def norm_mod2(x, weight, gain, dgain, shift, dshift, token_weight) -> torch.Tensor:
    """RMSNorm(x) * weight * (gain + t * dgain) + (shift + t * dshift), with t the token's weight.

    x: [B, L, D], weight: [D] (frozen), gain / dgain / shift / dshift: [B, D], token_weight: [B, L]. Only x gets a gradient.
    """
    return _NormMod2.apply(x, weight, gain, dgain, shift, dshift, token_weight)


class FusedPerTokenForward(FusedBlockForward):
    """`FusedBlockForward` that also accepts Self-Flow's packed two-level modulation [B, 12 * D + S]."""

    def _forward(self, x, rope, modulation, attn_params):
        if modulation.ndim == 3:  # shared modulation: the plain fused path
            return super()._forward(x, rope, modulation, attn_params)
        if modulation.ndim == 4:  # one modulation per token: no kernel for it, use the eager per-token forward
            return _block_forward(self.block, x, rope, modulation, attn_params)

        from library.attention import attention

        blk, proj, heads = self.block, self.block.proj, self.block.heads
        dim = x.shape[-1]
        # rows: 0 shift_a, 1 scale_a, 2 gate_a, 3 shift_f, 4 scale_f, 5 gate_f
        low = modulation[:, : 6 * dim].unflatten(1, (6, dim))
        delta = modulation[:, 6 * dim : 12 * dim].unflatten(1, (6, dim))
        weight = modulation[:, 12 * dim :]  # [B, S]
        token = weight[:, :, None]

        y = norm_mod2(x, blk.norm1.weight, 1 + low[:, 1], delta[:, 1], low[:, 0], delta[:, 0], weight)
        q, k, v = proj.q(y), proj.k(y), proj.v(y)
        del y
        q = qk_norm_rope(q.unflatten(-1, (heads, -1)), blk.q_norm.weight, rope)
        k = qk_norm_rope(k.unflatten(-1, (heads, -1)), blk.k_norm.weight, rope)
        v = v.unflatten(-1, (heads, -1))
        qkv = [q.to(v.dtype), k.to(v.dtype), v]
        del q, k, v
        # gate = low + weight * delta, applied as two terms so that no [B, S, D] gate is kept for the backward pass
        out = proj.o(attention(qkv, attn_params=attn_params))
        x = torch.addcmul(x, out, low[:, 2, None])
        x = torch.addcmul(x, out * token, delta[:, 2, None])
        del out
        y = norm_mod2(x, blk.norm2.weight, 1 + low[:, 4], delta[:, 4], low[:, 3], delta[:, 3], weight)
        out = proj.ffn_down(situ_glu(proj.ffn_up_gate(y)))
        del y
        x = torch.addcmul(x, out, low[:, 5, None])
        return torch.addcmul(x, out * token, delta[:, 5, None])


def install_fused_per_token_blocks(dit) -> None:
    """Replace the block forward (eager per-token or plain fused) with the fused per-token one. Blocks must not be compiled."""
    for block in dit.layers:
        block = _raw_block(block)
        block._forward = FusedPerTokenForward(block)._forward
