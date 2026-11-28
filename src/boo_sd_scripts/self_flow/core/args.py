"""Self-Flow command line flags, shared by every trainer that uses the core."""

import argparse

from .corrupt import CORRUPT_MODES
from .losses import REP_LOSSES
from .step import SelfFlowConfig

_DEFAULTS = SelfFlowConfig()


def add_self_flow_arguments(parser: argparse.ArgumentParser) -> None:
    d = _DEFAULTS
    parser.add_argument(
        "--self_flow_gamma",
        type=float,
        default=d.gamma,
        help="Weight of the representation loss L_rep (paper Eq. 7). 0 disables it and skips the teacher forward.",
    )
    parser.add_argument(
        "--self_flow_gamma_warmup_steps",
        type=int,
        default=d.gamma_warmup_steps,
        help="Linearly ramp gamma from 0 over this many optimizer steps. 0 disables warmup.",
    )
    parser.add_argument(
        "--self_flow_mask_ratio",
        type=float,
        default=d.mask_ratio,
        help="Token mask ratio R_M of dual-timestep scheduling, in [0, 0.5] (paper Eq. 4). 0 disables masking.",
    )
    parser.add_argument(
        "--self_flow_ema_decay",
        type=float,
        default=d.ema_decay,
        help="EMA decay of the teacher weights. The paper uses 0.9999 at pretraining scale; 0.999 suits short LoRA runs.",
    )
    parser.add_argument(
        "--self_flow_student_layer",
        type=int,
        default=None,
        help="Block whose output is the student feature (paper l). Default: int(0.3 * number of blocks).",
    )
    parser.add_argument(
        "--self_flow_teacher_layer",
        type=int,
        default=None,
        help="Block whose output is the teacher feature (paper k, must be > student). Default: int(0.7 * number of blocks).",
    )
    parser.add_argument(
        "--self_flow_rep_loss",
        type=str,
        default=d.rep_loss,
        choices=REP_LOSSES,
        help="Representation loss: cosine (paper) or l1 (paper ablation).",
    )
    parser.add_argument(
        "--self_flow_second_timestep_gap",
        type=float,
        default=None,
        help="Ablation: constrain the second timestep to within this gap below the first (paper Fig. 11a uses 0.2).",
    )
    parser.add_argument(
        "--self_flow_mismatch_prob",
        type=float,
        default=d.mismatch_prob,
        help="Experimental: per-step probability of timestep mismatch (masked tokens are told the noisier timestep).",
    )
    parser.add_argument(
        "--self_flow_mismatch_ratio",
        type=float,
        default=d.mismatch_ratio,
        help="Experimental: fraction of masked tokens mismatched when the mismatch gate is open.",
    )
    parser.add_argument(
        "--self_flow_teacher_corrupt",
        type=str,
        default=d.teacher_corrupt,
        choices=CORRUPT_MODES,
        help="Experimental: corrupt the teacher features before L_rep. noise: add Gaussian noise; shuffle: permute tokens;"
        " drop: exclude tokens from the loss (control).",
    )
    parser.add_argument(
        "--self_flow_teacher_corrupt_ratio",
        type=float,
        default=d.teacher_corrupt_ratio,
        help="Experimental: fraction of teacher tokens corrupted.",
    )
    parser.add_argument(
        "--self_flow_teacher_corrupt_scale",
        type=float,
        default=d.teacher_corrupt_scale,
        help="Experimental: noise std relative to the feature std (--self_flow_teacher_corrupt noise).",
    )
    parser.add_argument(
        "--self_flow_weights_ema",
        type=str,
        default=None,
        help="EMA (teacher) companion file `<name>-ema.safetensors` to resume from.",
    )
    parser.add_argument(
        "--self_flow_weights_proj",
        type=str,
        default=None,
        help="Projection head companion file `<name>-proj.safetensors` to resume from.",
    )


def config_from_args(args: argparse.Namespace) -> SelfFlowConfig:
    return SelfFlowConfig(
        gamma=args.self_flow_gamma,
        gamma_warmup_steps=args.self_flow_gamma_warmup_steps,
        mask_ratio=args.self_flow_mask_ratio,
        ema_decay=args.self_flow_ema_decay,
        student_layer=args.self_flow_student_layer,
        teacher_layer=args.self_flow_teacher_layer,
        rep_loss=args.self_flow_rep_loss,
        second_timestep_gap=args.self_flow_second_timestep_gap,
        mismatch_prob=args.self_flow_mismatch_prob,
        mismatch_ratio=args.self_flow_mismatch_ratio,
        teacher_corrupt=args.self_flow_teacher_corrupt,
        teacher_corrupt_ratio=args.self_flow_teacher_corrupt_ratio,
        teacher_corrupt_scale=args.self_flow_teacher_corrupt_scale,
    )


def validate_config(config: SelfFlowConfig) -> None:
    def check(ok: bool, message: str) -> None:
        if not ok:
            raise ValueError(message)

    check(config.gamma >= 0.0, f"--self_flow_gamma ({config.gamma}) must be >= 0")
    check(config.gamma_warmup_steps >= 0, f"--self_flow_gamma_warmup_steps ({config.gamma_warmup_steps}) must be >= 0")
    check(0.0 <= config.mask_ratio <= 0.5, f"--self_flow_mask_ratio ({config.mask_ratio}) must be in [0, 0.5]")
    check(0.0 <= config.ema_decay < 1.0, f"--self_flow_ema_decay ({config.ema_decay}) must be in [0, 1)")
    for name, layer in (("student", config.student_layer), ("teacher", config.teacher_layer)):
        check(layer is None or layer >= 0, f"--self_flow_{name}_layer ({layer}) must be >= 0")
    if config.student_layer is not None and config.teacher_layer is not None:
        check(
            config.student_layer < config.teacher_layer,
            f"--self_flow_student_layer ({config.student_layer}) must be less than --self_flow_teacher_layer"
            f" ({config.teacher_layer})",
        )
    check(config.rep_loss in REP_LOSSES, f"--self_flow_rep_loss ({config.rep_loss}) must be one of {REP_LOSSES}")
    gap = config.second_timestep_gap
    check(gap is None or 0.0 < gap <= 1.0, f"--self_flow_second_timestep_gap ({gap}) must be in (0, 1]")
    check(0.0 <= config.mismatch_prob <= 1.0, f"--self_flow_mismatch_prob ({config.mismatch_prob}) must be in [0, 1]")
    check(0.0 <= config.mismatch_ratio <= 1.0, f"--self_flow_mismatch_ratio ({config.mismatch_ratio}) must be in [0, 1]")
    check(
        config.teacher_corrupt in CORRUPT_MODES,
        f"--self_flow_teacher_corrupt ({config.teacher_corrupt}) must be one of {CORRUPT_MODES}",
    )
    check(
        0.0 <= config.teacher_corrupt_ratio <= 1.0,
        f"--self_flow_teacher_corrupt_ratio ({config.teacher_corrupt_ratio}) must be in [0, 1]",
    )
    check(config.teacher_corrupt_scale >= 0.0, f"--self_flow_teacher_corrupt_scale ({config.teacher_corrupt_scale}) must be >= 0")
