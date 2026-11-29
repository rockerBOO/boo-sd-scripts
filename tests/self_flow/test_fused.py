"""`--fused_kernels` with Self-Flow's packed two-level modulation. CUDA and triton only."""

import pytest
import torch

pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("fused kernels are CUDA only", allow_module_level=True)

import boo_sd_scripts._sd_scripts  # noqa: F401
from boo_sd_scripts.self_flow import moss_image_adapter as mia
from boo_sd_scripts.self_flow import moss_image_fused as fused
from library import moss_image_models as mm
from library.attention import AttentionParams

DEV = "cuda"


def _packed(batch, dim, tokens, seed=0):
    """Packed modulation [B, 12 * D + S] with a 0/1 weight per token (and a fractional one, as text tokens get)."""
    g = torch.Generator().manual_seed(seed)
    low, delta = 0.2 * torch.randn(batch, 6 * dim, generator=g), 0.2 * torch.randn(batch, 6 * dim, generator=g)
    weight = (torch.rand(batch, tokens, generator=g) < 0.5).float()
    weight[:, -1] = 0.37
    return torch.cat((low, delta, weight), 1).to(DEV)


def test_norm_mod2_matches_reference():
    torch.manual_seed(0)
    B, L, D = 2, 7, 48  # D not a power of two: exercises the column mask
    norm = mm.MossImageRMSNorm(D).to(DEV).requires_grad_(False)
    norm.weight.copy_(torch.randn(D, device=DEV))
    x = torch.randn(B, L, D, device=DEV, requires_grad=True)
    gain, dgain, shift, dshift = (torch.randn(B, D, device=DEV) for _ in range(4))
    token = torch.rand(B, L, device=DEV)

    ref = norm(x) * (gain[:, None] + token[:, :, None] * dgain[:, None]) + shift[:, None] + token[:, :, None] * dshift[:, None]
    got = fused.norm_mod2(x, norm.weight, gain, dgain, shift, dshift, token)
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-5)
    grad_out = torch.randn_like(ref)
    (g_ref,), (g_got,) = torch.autograd.grad(ref, x, grad_out), torch.autograd.grad(got, x, grad_out)
    torch.testing.assert_close(g_got, g_ref, rtol=1e-4, atol=1e-5)


def _block_setup():
    torch.manual_seed(0)
    B, dim, heads, grid, T = 2, 64, 4, 3, 5
    block = mm.MossImageBlock(dim, 96, heads).to(DEV).requires_grad_(False)
    for norm in (block.norm1, block.norm2, block.q_norm, block.k_norm):
        norm.weight.copy_(1 + 0.3 * torch.randn_like(norm.weight))
    mask = torch.ones(B, T, dtype=torch.int32, device=DEV)
    rope = mm.MossImageRoPE(dim // heads, 10000.0)(grid, grid, T, mask.sum(1))
    attn_params = AttentionParams.create_attention_params_from_mask("torch", False, grid * grid, mask)
    x = torch.randn(B, grid * grid + T, dim, device=DEV, requires_grad=True)
    return block, x, rope, attn_params, B, dim, grid * grid + T


def _assert_same(ref, got, x):
    torch.testing.assert_close(got, ref, rtol=1e-3, atol=1e-4)
    grad_out = torch.randn_like(ref)
    (g_ref,), (g_got,) = torch.autograd.grad(ref, x, grad_out), torch.autograd.grad(got, x, grad_out)
    torch.testing.assert_close(g_got, g_ref, rtol=1e-3, atol=1e-4)


def test_fused_block_matches_eager_for_packed_modulation():
    block, x, rope, attn_params, B, dim, tokens = _block_setup()
    mod = _packed(B, dim, tokens)
    ref = mia._block_forward(block, x, rope, mod, attn_params)
    got = fused.FusedPerTokenForward(block)._forward(x, rope, mod, attn_params)
    _assert_same(ref, got, x)


@pytest.mark.parametrize("shape", ["shared", "per_token"])
def test_fused_block_other_modulation_forms_match_eager(shape):
    block, x, rope, attn_params, B, dim, tokens = _block_setup()
    mod = 0.2 * torch.randn((B, 6, dim) if shape == "shared" else (B, 6, tokens, dim), device=DEV)
    ref = mia._block_forward(block, x, rope, mod, attn_params)
    got = fused.FusedPerTokenForward(block)._forward(x, rope, mod, attn_params)
    _assert_same(ref, got, x)


def test_install_replaces_the_eager_per_token_forward():
    dit = mm.MossImage(
        dim=64, ffn_dim=96, num_heads=4, num_layers=2, text_dim=24, freq_dim=16, latent_channels=8, rope_base=10000.0,
        attn_mode="torch", split_attn=False,
    ).to(DEV).requires_grad_(False)  # fmt: skip
    mia.install_per_token_blocks(dit)
    x, ctx = torch.randn(2, 8, 4, 4, device=DEV), torch.randn(2, 5, 24, device=DEV)
    timesteps = torch.where(torch.rand(2, 16, device=DEV) < 0.5, 200.0, 800.0)
    timesteps[:, 0], timesteps[:, 1] = 200.0, 800.0  # both levels present in every sample
    ref, ref_features = mia.per_token_forward(dit, x, timesteps, ctx, capture_layer=0)

    fused.install_fused_per_token_blocks(dit)
    assert all(isinstance(block._forward.__self__, fused.FusedPerTokenForward) for block in dit.layers)
    got, got_features = mia.per_token_forward(dit, x, timesteps, ctx, capture_layer=0)
    torch.testing.assert_close(got, ref, rtol=1e-3, atol=1e-4)
    torch.testing.assert_close(got_features, ref_features, rtol=1e-3, atol=1e-4)
