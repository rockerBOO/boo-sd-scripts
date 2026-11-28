"""Self-Flow (arXiv:2603.06507), independent of the model and of the training framework.

This package imports only torch and the standard library, so it can be shared with other trainers (boo-musubi-tuner).
A model architecture plugs in through `ModelAdapter`; a trainer drives `SelfFlowStep`.
"""

from .args import add_self_flow_arguments, config_from_args, validate_config
from .ema import EmaState
from .losses import build_projection_head
from .step import ModelAdapter, SelfFlowConfig, SelfFlowOutput, SelfFlowStep

__all__ = [
    "EmaState",
    "ModelAdapter",
    "SelfFlowConfig",
    "SelfFlowOutput",
    "SelfFlowStep",
    "add_self_flow_arguments",
    "build_projection_head",
    "config_from_args",
    "validate_config",
]
