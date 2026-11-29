"""Corruption of the teacher features before the representation loss (experimental; not in the paper)."""

import torch
from torch import Tensor

from . import rng

CORRUPT_MODES = ("none", "noise", "shuffle", "drop")


def corrupt_teacher(
    features: Tensor, mode: str, ratio: float, scale: float, generator: torch.Generator | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    """Corrupt a random `ratio` of the teacher tokens.

    - none: unchanged.
    - noise: add `scale * std * eps` (std = per-sample std of the features). A degraded target.
    - shuffle: permute the selected tokens of each sample among themselves. A spatially wrong target.
    - drop: features unchanged, the selected tokens are excluded from the loss. The control: less signal, not wrong signal.

    Args:
        features: [B, N, D]
    Returns:
        (features', corrupt_mask [B, N] bool, loss_mask [B, N] bool: tokens that count in the loss)
    """
    batch, n_tokens, _ = features.shape
    everything = torch.ones(batch, n_tokens, dtype=torch.bool, device=features.device)
    if mode == "none":
        return features, ~everything, everything

    selected = rng.rand((batch, n_tokens), features.device, generator) < ratio
    if mode == "drop":
        return features, selected, ~selected
    if mode == "noise":
        std = features.float().std(dim=(1, 2), keepdim=True)
        eps = rng.randn(features.shape, features.device, generator)
        noisy = features + (scale * std * eps).to(features.dtype)
        return torch.where(selected[..., None], noisy, features), selected, everything
    if mode == "shuffle":
        out = features.clone()
        for b in range(batch):
            index = selected[b].nonzero(as_tuple=True)[0]
            if index.numel() > 1:
                device = generator.device if generator is not None else None  # randperm needs the generator's device
                perm = torch.randperm(index.numel(), generator=generator, device=device).to(index.device)
                out[b, index] = features[b, index[perm]]
        return out, selected, everything
    raise ValueError(f"unknown teacher corruption mode: {mode!r} (expected one of {CORRUPT_MODES})")
