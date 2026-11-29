import pytest
import torch

pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("fused kernels are CUDA only", allow_module_level=True)

from boo_sd_scripts.moss_image import fused_kernels as fk
from library import moss_image_models as mm
from library.attention import AttentionParams

DEV = "cuda"


def _check(ref_fn, fused_fn, inputs, rtol=1e-4, atol=1e-5):
    """Forward and input gradients of fused_fn match ref_fn (fp32)."""
    ref, got = ref_fn(*inputs), fused_fn(*inputs)
    torch.testing.assert_close(got, ref, rtol=rtol, atol=atol)
    grad_out = torch.randn_like(ref)
    leaves = [t for t in inputs if t.requires_grad]
    for g_ref, g_got in zip(torch.autograd.grad(ref, leaves, grad_out), torch.autograd.grad(got, leaves, grad_out)):
        torch.testing.assert_close(g_got, g_ref, rtol=rtol, atol=atol)


def _leaf(*shape, scale=1.0):
    return (scale * torch.randn(*shape, device=DEV)).requires_grad_(True)


def test_situ_glu_matches_reference():
    torch.manual_seed(0)
    hg = _leaf(2, 5, 2 * 96, scale=8.0)  # wide range: both tanh saturate for part of the values
    _check(lambda hg: mm.situ_glu(*hg.chunk(2, -1)), fk.situ_glu, (hg,))


def test_norm_mod_matches_reference():
    torch.manual_seed(0)
    B, L, D = 2, 7, 48  # D not a power of two: exercises the column mask
    norm = mm.MossImageRMSNorm(D).to(DEV).requires_grad_(False)
    norm.weight.copy_(torch.randn(D, device=DEV))
    x, scale, shift = _leaf(B, L, D), _leaf(B, D, scale=0.2), _leaf(B, D)
    _check(
        lambda x, scale, shift: norm(x) * (1 + scale[:, None]) + shift[:, None],
        lambda x, scale, shift: fk.norm_mod(x, norm.weight, 1 + scale, shift),
        (x, scale, shift),
    )


@pytest.mark.parametrize("rope_batch", [1, 3])
def test_qk_norm_rope_matches_reference(rope_batch):
    torch.manual_seed(0)
    B, H, D, grid, T = 3, 5, 16, 3, 4  # B * L * H = 195 rows: not a multiple of the 32-row tile
    norm = mm.MossImageRMSNorm(D).to(DEV).requires_grad_(False)
    norm.weight.copy_(torch.randn(D, device=DEV))
    text_lens = torch.tensor([4, 2, 3], device=DEV)  # per-sample rope tables differ
    rope = mm.MossImageRoPE(D, 10000.0)(grid, grid, T, text_lens)[:rope_batch]
    x = _leaf(B, grid * grid + T, H, D)
    _check(lambda x: mm.apply_rope(norm(x), rope), lambda x: fk.qk_norm_rope(x, norm.weight, rope), (x,))


def test_fused_block_matches_reference():
    torch.manual_seed(0)
    B, dim, heads, grid, T = 2, 64, 4, 3, 5
    block = mm.MossImageBlock(dim, 96, heads).to(DEV).requires_grad_(False)
    for norm in (block.norm1, block.norm2, block.q_norm, block.k_norm):
        norm.weight.copy_(1 + 0.3 * torch.randn_like(norm.weight))
    mask = torch.ones(B, T, dtype=torch.int32, device=DEV)
    rope = mm.MossImageRoPE(dim // heads, 10000.0)(grid, grid, T, mask.sum(1))
    attn_params = AttentionParams.create_attention_params_from_mask("torch", False, grid * grid, mask)
    x, mod = _leaf(B, grid * grid + T, dim), _leaf(B, 6, dim, scale=0.2)
    fused = fk.fuse_block(block)
    _check(
        lambda x, mod: block._forward(x, rope, mod, attn_params),
        lambda x, mod: fused._forward(x, rope, mod, attn_params),
        (x, mod),
        rtol=1e-3,
        atol=1e-4,
    )


def test_fused_block_rejects_trainable_norm_weights():
    block = mm.MossImageBlock(64, 96, 4).to(DEV)
    with pytest.raises(ValueError, match="frozen"):
        fk.fuse_block(block)
