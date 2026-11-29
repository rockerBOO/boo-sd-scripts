# Fused Triton kernels for the elementwise chains of a MOSS-Image main block (prototype).
#
# Eager PyTorch runs each chain as many full passes over [B, L, 3072] / [B, L, 8192] tensors (with fp32 temporaries in
# the RMSNorms) and saves every intermediate for backward. Each kernel here does one chain in a single pass, computes
# in fp32 in registers, and has a hand-written backward that only needs the chain inputs.
#
#   norm_mod       RMSNorm(x) * weight * gain + shift           (norm1 / norm2 with the timestep modulation)
#   qk_norm_rope   RoPE(RMSNorm(x) * weight)                    (q_norm / k_norm followed by apply_rope)
#   situ_glu       4 tanh(g/4) sigmoid(g) * 25 tanh(h/25)       (FFN activation)
#
# Numerics: the reference rounds to the compute dtype (bf16) after every op; the kernels round once at the end, so
# results differ from the reference at bf16 rounding level (they are closer to the fp32 result).
# The norm weights must be frozen (true for LoRA training): the kernels do not produce weight gradients.

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

EPS = 1e-6

# region kernels


@triton.jit
def _norm_mod_fwd(x_ptr, w_ptr, gain_ptr, shift_ptr, out_ptr, L, eps, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    x = tl.load(x_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = row // L
    gain = tl.load(gain_ptr + b * D + cols, mask=mask, other=0.0).to(tl.float32)
    shift = tl.load(shift_ptr + b * D + cols, mask=mask, other=0.0).to(tl.float32)
    out = x * r * w * gain + shift
    tl.store(out_ptr + row * D + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _norm_mod_bwd(x_ptr, w_ptr, gain_ptr, go_ptr, gx_ptr, L, eps, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    x = tl.load(x_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    z = x * r
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = row // L
    gain = tl.load(gain_ptr + b * D + cols, mask=mask, other=0.0).to(tl.float32)
    go = tl.load(go_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    gz = go * gain * w
    gx = r * (gz - z * (tl.sum(gz * z, axis=0) / D))
    tl.store(gx_ptr + row * D + cols, gx.to(gx_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _qk_norm_rope_fwd(x_ptr, w_ptr, rope_ptr, out_ptr, n_rows, H, eps, D: tl.constexpr, HALF: tl.constexpr, ROWS: tl.constexpr):
    # one row = one (batch, token, head) vector of D = head_dim; the rotation pairs element i with i + HALF
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    rmask = (rows < n_rows)[:, None]
    cols = tl.arange(0, HALF)[None, :]
    off = rows[:, None] * D + cols
    a = tl.load(x_ptr + off, mask=rmask, other=0.0).to(tl.float32)
    b = tl.load(x_ptr + off + HALF, mask=rmask, other=0.0).to(tl.float32)
    r = tl.rsqrt((tl.sum(a * a, axis=1) + tl.sum(b * b, axis=1)) / D + eps)[:, None]
    a = a * r * tl.load(w_ptr + cols).to(tl.float32)
    b = b * r * tl.load(w_ptr + cols + HALF).to(tl.float32)
    roff = (rows // H)[:, None] * D + cols  # rope is [B * L, D] = [sin (HALF) | cos (HALF)]
    s = tl.load(rope_ptr + roff, mask=rmask, other=0.0).to(tl.float32)
    c = tl.load(rope_ptr + roff + HALF, mask=rmask, other=0.0).to(tl.float32)
    tl.store(out_ptr + off, (a * c - b * s).to(out_ptr.dtype.element_ty), mask=rmask)
    tl.store(out_ptr + off + HALF, (b * c + a * s).to(out_ptr.dtype.element_ty), mask=rmask)


@triton.jit
def _qk_norm_rope_bwd(
    x_ptr, w_ptr, rope_ptr, go_ptr, gx_ptr, n_rows, H, eps, D: tl.constexpr, HALF: tl.constexpr, ROWS: tl.constexpr
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    rmask = (rows < n_rows)[:, None]
    cols = tl.arange(0, HALF)[None, :]
    off = rows[:, None] * D + cols
    a = tl.load(x_ptr + off, mask=rmask, other=0.0).to(tl.float32)
    b = tl.load(x_ptr + off + HALF, mask=rmask, other=0.0).to(tl.float32)
    r = tl.rsqrt((tl.sum(a * a, axis=1) + tl.sum(b * b, axis=1)) / D + eps)[:, None]
    za = a * r
    zb = b * r
    roff = (rows // H)[:, None] * D + cols
    s = tl.load(rope_ptr + roff, mask=rmask, other=0.0).to(tl.float32)
    c = tl.load(rope_ptr + roff + HALF, mask=rmask, other=0.0).to(tl.float32)
    goa = tl.load(go_ptr + off, mask=rmask, other=0.0).to(tl.float32)
    gob = tl.load(go_ptr + off + HALF, mask=rmask, other=0.0).to(tl.float32)
    # transpose of the rotation, then the norm weight
    gza = (goa * c + gob * s) * tl.load(w_ptr + cols).to(tl.float32)
    gzb = (gob * c - goa * s) * tl.load(w_ptr + cols + HALF).to(tl.float32)
    m = ((tl.sum(gza * za, axis=1) + tl.sum(gzb * zb, axis=1)) / D)[:, None]
    tl.store(gx_ptr + off, (r * (gza - za * m)).to(gx_ptr.dtype.element_ty), mask=rmask)
    tl.store(gx_ptr + off + HALF, (r * (gzb - zb * m)).to(gx_ptr.dtype.element_ty), mask=rmask)


@triton.jit
def _situ_glu_fwd(hg_ptr, out_ptr, n, F: tl.constexpr, BLOCK: tl.constexpr):
    # hg is [rows, 2F] = [hidden | gate]; out is [rows, F]
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    hoff = idx + (idx // F) * F
    h = tl.load(hg_ptr + hoff, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(hg_ptr + hoff + F, mask=mask, other=0.0).to(tl.float32)
    out = (4.0 * libdevice.tanh(g * 0.25) * tl.sigmoid(g)) * (25.0 * libdevice.tanh(h * 0.04))
    tl.store(out_ptr + idx, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _situ_glu_bwd(hg_ptr, go_ptr, ghg_ptr, n, F: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    hoff = idx + (idx // F) * F
    h = tl.load(hg_ptr + hoff, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(hg_ptr + hoff + F, mask=mask, other=0.0).to(tl.float32)
    go = tl.load(go_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    th = libdevice.tanh(h * 0.04)
    tg = libdevice.tanh(g * 0.25)
    sg = tl.sigmoid(g)
    gate = 4.0 * tg * sg  # A(g)
    dgate = (1.0 - tg * tg) * sg + gate * (1.0 - sg)  # A'(g)
    gh = go * gate * (1.0 - th * th)  # d/dh 25 tanh(h/25) = 1 - tanh^2
    gg = go * (25.0 * th) * dgate
    tl.store(ghg_ptr + hoff, gh.to(ghg_ptr.dtype.element_ty), mask=mask)
    tl.store(ghg_ptr + hoff + F, gg.to(ghg_ptr.dtype.element_ty), mask=mask)


# endregion

# region autograd functions


def _pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


class _NormMod(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, gain, shift):
        B, L, D = x.shape
        x, gain, shift = x.contiguous(), gain.contiguous(), shift.contiguous()
        out = torch.empty(x.shape, device=x.device, dtype=weight.dtype)
        _norm_mod_fwd[(B * L,)](x, weight, gain, shift, out, L, EPS, D=D, BLOCK=_pow2(D))
        ctx.save_for_backward(x, weight, gain)
        return out

    @staticmethod
    def backward(ctx, go):
        x, weight, gain = ctx.saved_tensors
        B, L, D = x.shape
        go = go.contiguous()
        gx = ggain = gshift = None
        if ctx.needs_input_grad[0]:
            gx = torch.empty_like(x)
            _norm_mod_bwd[(B * L,)](x, weight, gain, go, gx, L, EPS, D=D, BLOCK=_pow2(D))
        if ctx.needs_input_grad[2]:  # only when the modulation is trained; not on the hot path
            xf = x.float()
            z = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + EPS)
            ggain = (go.float() * z * weight.float()).sum(1).to(gain.dtype)
        if ctx.needs_input_grad[3]:
            gshift = go.float().sum(1).to(go.dtype)
        return gx, None, ggain, gshift


class _QKNormRope(torch.autograd.Function):
    ROWS = 32

    @staticmethod
    def forward(ctx, x, weight, rope):
        B, L, H, D = x.shape
        x = x.contiguous()
        rope = rope.expand(B, L, D).contiguous()
        out = torch.empty_like(x)
        n_rows = B * L * H
        grid = (triton.cdiv(n_rows, _QKNormRope.ROWS),)
        _qk_norm_rope_fwd[grid](x, weight, rope, out, n_rows, H, EPS, D=D, HALF=D // 2, ROWS=_QKNormRope.ROWS)
        ctx.save_for_backward(x, weight, rope)
        return out

    @staticmethod
    def backward(ctx, go):
        x, weight, rope = ctx.saved_tensors
        B, L, H, D = x.shape
        gx = torch.empty_like(x)
        n_rows = B * L * H
        grid = (triton.cdiv(n_rows, _QKNormRope.ROWS),)
        _qk_norm_rope_bwd[grid](x, weight, rope, go.contiguous(), gx, n_rows, H, EPS, D=D, HALF=D // 2, ROWS=_QKNormRope.ROWS)
        return gx, None, None


class _SituGlu(torch.autograd.Function):
    BLOCK = 1024

    @staticmethod
    def forward(ctx, hg):
        hg = hg.contiguous()
        F = hg.shape[-1] // 2
        out = torch.empty(*hg.shape[:-1], F, device=hg.device, dtype=hg.dtype)
        n = out.numel()
        _situ_glu_fwd[(triton.cdiv(n, _SituGlu.BLOCK),)](hg, out, n, F=F, BLOCK=_SituGlu.BLOCK)
        ctx.save_for_backward(hg)
        return out

    @staticmethod
    def backward(ctx, go):
        (hg,) = ctx.saved_tensors
        F = hg.shape[-1] // 2
        ghg = torch.empty_like(hg)
        n = go.numel()
        _situ_glu_bwd[(triton.cdiv(n, _SituGlu.BLOCK),)](hg, go.contiguous(), ghg, n, F=F, BLOCK=_SituGlu.BLOCK)
        return ghg


def norm_mod(x: torch.Tensor, weight: torch.Tensor, gain: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """RMSNorm(x) * weight * gain + shift. x: [B, L, D], weight: [D] (frozen), gain / shift: [B, D]."""
    return _NormMod.apply(x, weight, gain, shift)


def qk_norm_rope(x: torch.Tensor, weight: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """apply_rope(RMSNorm(x) * weight, rope). x: [B, L, H, D], weight: [D] (frozen), rope: [B or 1, L, D]."""
    return _QKNormRope.apply(x, weight, rope)


def situ_glu(hidden_gate: torch.Tensor) -> torch.Tensor:
    """SiTU-GLU on the un-chunked ffn_up_gate output [..., 2F] = [hidden | gate]. Returns [..., F]."""
    return _SituGlu.apply(hidden_gate)


# endregion

# region block


class FusedBlockForward:
    """Drop-in replacement for MossImageBlock._forward that uses the fused kernels (same math, same parameters)."""

    def __init__(self, block):
        self.block = block
        for norm in (block.norm1, block.norm2, block.q_norm, block.k_norm):
            if norm.weight.requires_grad:
                raise ValueError("fused kernels need frozen RMSNorm weights")

    def _forward(self, x, rope, modulation, attn_params):
        from library.attention import attention

        blk, proj, heads = self.block, self.block.proj, self.block.heads
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
        y = norm_mod(x, blk.norm1.weight, 1 + scale_a, shift_a)
        q, k, v = proj.q(y), proj.k(y), proj.v(y)
        del y
        q = qk_norm_rope(q.unflatten(-1, (heads, -1)), blk.q_norm.weight, rope)
        k = qk_norm_rope(k.unflatten(-1, (heads, -1)), blk.k_norm.weight, rope)
        v = v.unflatten(-1, (heads, -1))
        qkv = [q.to(v.dtype), k.to(v.dtype), v]
        del q, k, v
        x = torch.addcmul(x, proj.o(attention(qkv, attn_params=attn_params)), gate_a[:, None])
        y = norm_mod(x, blk.norm2.weight, 1 + scale_f, shift_f)
        return torch.addcmul(x, proj.ffn_down(situ_glu(proj.ffn_up_gate(y))), gate_f[:, None])


def fuse_block(block) -> FusedBlockForward:
    return FusedBlockForward(block)


# endregion
