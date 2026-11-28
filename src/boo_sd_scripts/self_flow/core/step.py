"""One Self-Flow training step, independent of the model and the training framework.

The trainer supplies the two noise-level draws (it owns the timestep sampler) and computes the generation loss from
`SelfFlowOutput.pred` (it owns the target convention and loss weighting). Everything in between happens here.

Noise levels differ per token, so the trainer should weight the generation loss per token from
`SelfFlowOutput.sigma_tokens` ([B, N]), not from the per-sample `sigma_student`.
"""

import dataclasses
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Protocol

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from . import corrupt, losses, schedule


@dataclass(frozen=True)
class SelfFlowConfig:
    gamma: float = 0.8  # weight of L_rep (paper Eq. 7); 0 disables it and skips the teacher forward
    gamma_warmup_steps: int = 0
    mask_ratio: float = 0.25  # paper R_M, in [0, 0.5]; 0 disables masking
    ema_decay: float = 0.999  # paper: 0.9999 at pretraining scale
    student_layer: int | None = None  # paper l; default int(0.3 * num_layers)
    teacher_layer: int | None = None  # paper k; default int(0.7 * num_layers)
    rep_loss: str = "cosine"
    second_timestep_gap: float | None = None  # ablation: second timestep within `gap` below the first
    mismatch_prob: float = 0.0  # experimental: per-step gate for timestep mismatch
    mismatch_ratio: float = 1.0  # experimental: fraction of masked tokens mismatched when the gate is open
    teacher_corrupt: str = "none"  # experimental: none | noise | shuffle | drop
    teacher_corrupt_ratio: float = 0.25
    teacher_corrupt_scale: float = 1.0

    def resolve_layers(self, num_layers: int) -> "SelfFlowConfig":
        """Fill unset capture layers from the model depth and check them."""
        student = self.student_layer if self.student_layer is not None else int(0.3 * num_layers)
        teacher = self.teacher_layer if self.teacher_layer is not None else int(0.7 * num_layers)
        if not (0 <= student < num_layers and 0 <= teacher < num_layers):
            raise ValueError(f"feature layers ({student}, {teacher}) out of range for a model with {num_layers} blocks")
        if student >= teacher:
            raise ValueError(f"student layer ({student}) must be less than teacher layer ({teacher})")
        return dataclasses.replace(self, student_layer=student, teacher_layer=teacher)


class ModelAdapter(Protocol):
    """What a model architecture provides to Self-Flow."""

    num_layers: int
    hidden_dim: int

    def forward(self, x: Tensor, sigma_tokens: Tensor, cond: Any, capture_layer: int | None) -> tuple[Tensor, Tensor | None]:
        """Run the model with a noise level per token.

        Args:
            x: model input [B, C, *spatial]
            sigma_tokens: [B, N] in [0, 1], N = number of spatial positions, row-major
            cond: conditioning, opaque to the core
            capture_layer: block whose output features are returned, or None
        Returns:
            (prediction shaped like x, features [B, N, hidden_dim] or None)

        Gradients follow the caller's context (the teacher forward runs under torch.no_grad()).
        """
        ...


@dataclass
class SelfFlowOutput:
    pred: Tensor  # student prediction for the mixed-noise input
    rep_loss: Tensor | None  # scalar L_rep, None when gamma is 0
    gamma: float  # effective gamma for this step
    # [B] the noisier of the two sigma draws per sample, i.e. the level of the unmasked tokens. NOT the noise level of
    # every token (masked tokens sit at the cleaner level): weight the loss from `sigma_tokens` instead.
    sigma_student: Tensor
    sigma_tokens: Tensor  # [B, N] per-token sigma the student forward received (after any mismatch); use for loss weighting
    metrics: dict[str, float]


class SelfFlowStep:
    def __init__(self, config: SelfFlowConfig):
        if config.student_layer is None or config.teacher_layer is None:
            raise ValueError("SelfFlowStep needs a config with resolved layers: call config.resolve_layers(num_layers)")
        self.config = config

    def run(
        self,
        adapter: ModelAdapter,
        teacher_weights: Callable[[], AbstractContextManager],
        proj: nn.Module,
        latents: Tensor,
        noise: Tensor,
        sigma_a: Tensor,
        sigma_b: Tensor,
        cond: Any,
        global_step: int,
        generator: torch.Generator | None = None,
    ) -> SelfFlowOutput:
        """
        Args:
            teacher_weights: returns a context manager that puts the teacher (EMA) weights in the model
            proj: projection head applied to the student features
            latents, noise: [B, C, *spatial]
            sigma_a, sigma_b: [B] two independent draws from the trainer's noise-level distribution
        """
        cfg = self.config
        batch = latents.shape[0]
        n_tokens = latents[0, 0].numel()

        if cfg.second_timestep_gap is not None:
            sigma_b = schedule.constrain_second(sigma_a, cfg.second_timestep_gap, generator)
        sigma_min, sigma_max = schedule.assign_min_max(sigma_a, sigma_b)
        mask, _ = schedule.sample_mask(batch, n_tokens, cfg.mask_ratio, latents.device, generator)
        x_mixed = schedule.mix_noisy_input(latents, noise, sigma_min, sigma_max, mask)
        sigma_tokens, mismatch = schedule.per_token_sigmas(
            sigma_min, sigma_max, mask, cfg.mismatch_prob, cfg.mismatch_ratio, generator
        )

        gamma = losses.effective_gamma(cfg.gamma, global_step, cfg.gamma_warmup_steps)
        masked = int(mask.sum().item())
        metrics = {
            "self_flow/gamma": gamma,
            "self_flow/sigma_student_mean": sigma_max.float().mean().item(),
            "self_flow/sigma_teacher_mean": sigma_min.float().mean().item(),
            "self_flow/sigma_gap": (sigma_max - sigma_min).float().max().item(),
            "self_flow/actual_mask_ratio": mask.float().mean().item(),
            "self_flow/mismatch_token_frac": (int(mismatch.sum().item()) / masked) if masked else 0.0,
        }

        if gamma <= 0.0:
            pred, _ = adapter.forward(x_mixed, sigma_tokens, cond, None)
            return SelfFlowOutput(
                pred=pred, rep_loss=None, gamma=0.0, sigma_student=sigma_max, sigma_tokens=sigma_tokens, metrics=metrics
            )

        x_clean = schedule.noisy_input(latents, noise, sigma_min)
        with teacher_weights(), torch.no_grad():
            _, feat_teacher = adapter.forward(x_clean, sigma_min[:, None].expand(batch, n_tokens), cond, cfg.teacher_layer)
        pred, feat_student = adapter.forward(x_mixed, sigma_tokens, cond, cfg.student_layer)
        if feat_teacher is None or feat_student is None:
            raise RuntimeError(
                f"Self-Flow: the model adapter returned no features (student={feat_student is not None},"
                f" teacher={feat_teacher is not None})"
            )

        feat_teacher = feat_teacher.detach().to(feat_student.device)
        feat_teacher, corrupted, loss_mask = corrupt.corrupt_teacher(
            feat_teacher, cfg.teacher_corrupt, cfg.teacher_corrupt_ratio, cfg.teacher_corrupt_scale, generator
        )
        per_token = losses.representation_loss(feat_student, feat_teacher, proj, cfg.rep_loss)
        rep_loss = losses.masked_mean(per_token, loss_mask)

        with torch.no_grad():
            detached = per_token.detach()
            if cfg.rep_loss == "cosine":
                cosine = -detached
            else:
                param = next(proj.parameters(), None)
                projected = proj(feat_student.detach() if param is None else feat_student.detach().to(param.dtype))
                cosine = F.cosine_similarity(projected.float(), feat_teacher.float(), dim=-1)
            metrics["self_flow/feat_cosine_sim"] = losses.masked_mean(cosine, loss_mask).item()
            metrics["self_flow/corrupt_token_frac"] = corrupted.float().mean().item()
            metrics["self_flow/rep_clean"] = losses.masked_mean(detached, loss_mask & ~corrupted).item()
            if (loss_mask & corrupted).any():
                metrics["self_flow/rep_corrupted"] = losses.masked_mean(detached, loss_mask & corrupted).item()

        return SelfFlowOutput(
            pred=pred, rep_loss=rep_loss, gamma=gamma, sigma_student=sigma_max, sigma_tokens=sigma_tokens, metrics=metrics
        )
