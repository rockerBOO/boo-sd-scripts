"""Representation alignment loss (Self-Flow Eq. 6) and its projection head."""

import torch.nn.functional as F
from torch import Tensor, nn

REP_LOSSES = ("cosine", "l1")


def build_projection_head(hidden_dim: int) -> nn.Sequential:
    """MLP that maps student features to the teacher feature space (two layers; the paper's is larger)."""
    return nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))


def representation_loss(student: Tensor, teacher: Tensor, proj: nn.Module, kind: str) -> Tensor:
    """Per-token loss [B, N] between projected student features and teacher features, computed in float32.

    cosine: negative cosine similarity (paper). l1: mean absolute error over the feature dim (paper ablation).
    """
    param = next(proj.parameters(), None)
    projected = proj(student if param is None else student.to(param.dtype)).float()
    teacher = teacher.float()
    if kind == "cosine":
        return -F.cosine_similarity(projected, teacher, dim=-1)
    if kind == "l1":
        return (projected - teacher).abs().mean(-1)
    raise ValueError(f"unknown representation loss: {kind!r} (expected one of {REP_LOSSES})")


def masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    """Mean of `values` over the True entries of `mask`; a zero that keeps the graph when the mask is empty."""
    if not mask.any():
        return values.sum() * 0.0
    return values[mask].mean()


def effective_gamma(gamma: float, global_step: int, warmup_steps: int) -> float:
    """Linear warmup of the L_rep weight: 0 -> gamma over `warmup_steps`, then constant."""
    if warmup_steps <= 0:
        return gamma
    return gamma * min(1.0, global_step / warmup_steps)
