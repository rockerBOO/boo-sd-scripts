"""Dual-Timestep Scheduling (Self-Flow, arXiv:2603.06507, Sec. 3.3).

Noise level is sigma in [0, 1]: x_sigma = (1 - sigma) * x0 + sigma * noise. Tokens are the spatial positions of the model
input, row-major, so per-token tensors are [B, N]. "Masked" tokens are the ones that take the cleaner noise level.
"""

import torch
from torch import Tensor

from . import rng


def assign_min_max(sigma_a: Tensor, sigma_b: Tensor) -> tuple[Tensor, Tensor]:
    """Per sample: (cleaner, noisier) of the two draws."""
    return torch.minimum(sigma_a, sigma_b), torch.maximum(sigma_a, sigma_b)


def constrain_second(sigma_a: Tensor, gap: float, generator: torch.Generator | None = None) -> Tensor:
    """A second noise level at most `gap` cleaner than the first (paper ablation, Fig. 11a: s in [t - 0.2, t])."""
    u = rng.rand(sigma_a.shape, sigma_a.device, generator).to(sigma_a.dtype)
    return (sigma_a - gap * u).clamp_min(0.0)


def sample_mask(
    batch: int, n_tokens: int, mask_ratio: float, device, generator: torch.Generator | None = None
) -> tuple[Tensor, Tensor]:
    """Mask of the tokens that take the cleaner noise level.

    Per sample a fair coin picks `mask_ratio` or `1 - mask_ratio` as the masked fraction, then tokens are drawn
    independently. Masked tokens are always the cleaner ones, and the coin keeps the per-token marginal noise distribution
    equal to p(t) for any ratio (distribution-equivalent to paper Eq. 4). `mask_ratio = 0` disables masking: every sample
    is uniformly at the noisier or at the cleaner level.

    Returns (mask [B, N] bool, effective_ratio [B]).
    """
    coin = rng.rand((batch,), device, generator) < 0.5
    effective = torch.where(
        coin, torch.full((batch,), mask_ratio, device=device), torch.full((batch,), 1.0 - mask_ratio, device=device)
    )
    mask = rng.rand((batch, n_tokens), device, generator) < effective[:, None]
    return mask, effective


def _spatial(per_token: Tensor, like: Tensor) -> Tensor:
    """[B, N] -> [B, 1, *spatial] of `like`."""
    return per_token.reshape(like.shape[0], 1, *like.shape[2:]).to(like.dtype)


def noisy_input(latents: Tensor, noise: Tensor, sigma: Tensor) -> Tensor:
    """Input noised uniformly at sigma [B]."""
    s = sigma.reshape(-1, *([1] * (latents.ndim - 1))).to(latents.dtype)
    return (1.0 - s) * latents + s * noise


def mix_noisy_input(latents: Tensor, noise: Tensor, sigma_min: Tensor, sigma_max: Tensor, mask: Tensor) -> Tensor:
    """Input with masked tokens noised at sigma_min and the others at sigma_max (paper Eq. 5)."""
    s = _spatial(torch.where(mask, sigma_min[:, None], sigma_max[:, None]), latents)
    return (1.0 - s) * latents + s * noise


def per_token_sigmas(
    sigma_min: Tensor,
    sigma_max: Tensor,
    mask: Tensor,
    mismatch_prob: float = 0.0,
    mismatch_ratio: float = 1.0,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """The noise level each token is conditioned on.

    Unmasked tokens get sigma_max and masked tokens sigma_min (their true levels). Timestep mismatch (experimental): one
    gate per step opens with probability `mismatch_prob`; when open, each masked token is told sigma_max (wrong: its
    input is cleaner than that) with probability `mismatch_ratio`.

    Returns (sigma_tokens [B, N], mismatch_mask [B, N] bool).
    """
    mismatch = torch.zeros_like(mask)
    if mismatch_prob > 0.0 and rng.rand((1,), mask.device, generator).item() < mismatch_prob:
        mismatch = mask & (rng.rand(mask.shape, mask.device, generator) < mismatch_ratio)
    told_clean = mask & ~mismatch
    return torch.where(told_clean, sigma_min[:, None], sigma_max[:, None]), mismatch
