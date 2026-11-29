"""LoRA network for Self-Flow: the LoRA (saved as a plain LoRA) plus the projection head and the EMA teacher weights.

Use it with `--network_module boo_sd_scripts.self_flow.self_flow_network`. Saving writes three files:
    <name>.safetensors        the student LoRA (loadable by any sd-scripts tool)
    <name>-ema.safetensors    the EMA (teacher) LoRA: usually the better one to use
    <name>-proj.safetensors   the projection head: only needed to resume training
"""

import os

import torch
from safetensors.torch import load_file, save_file

import boo_sd_scripts._sd_scripts  # noqa: F401  (must come before the sd-scripts imports)
from boo_sd_scripts.self_flow.core import EmaState, build_projection_head
from networks import lora_generic

PROJ_PREFIX = "rep_proj."


def companion_paths(file: str) -> tuple[str, str]:
    """(EMA file, projection head file) that belong to a saved LoRA file."""
    stem, ext = os.path.splitext(file)
    return f"{stem}-ema{ext}", f"{stem}-proj.safetensors"


class SelfFlowNetwork(lora_generic.LoRANetwork):
    rep_proj: torch.nn.Sequential
    ema: EmaState | None
    ema_decay: float
    optimizer_steps: int

    def attach_self_flow(self, hidden_dim: int) -> None:
        self.rep_proj = build_projection_head(hidden_dim)
        self.ema = None
        self.ema_decay = 0.999
        self.optimizer_steps = 0
        self._ema_pending = False

    def lora_named_parameters(self) -> dict[str, torch.nn.Parameter]:
        """The LoRA parameters (everything but the projection head). Needs a prior apply_to()."""
        return {name: param for name, param in self.named_parameters() if not name.startswith(PROJ_PREFIX)}

    def get_trainable_params(self):
        """What upstream clips with --max_grad_norm: the LoRA only. The trainer clips the projection head separately, so the
        head's gradient norm does not scale down the LoRA gradients (the LoRA is clipped as in a plain LoRA run)."""
        return self.lora_named_parameters().values()

    # EMA teacher

    def init_ema(self, ema_file: str | None = None) -> None:
        """Start the EMA from the current LoRA weights, or from a saved `-ema` file. Call after the weights are loaded."""
        self.ema = EmaState.from_params(self.lora_named_parameters())
        if ema_file is not None:
            self.ema.load_state_dict(load_file(ema_file))

    def mark_optimizer_step(self) -> None:
        """Call once per real optimizer step. The EMA update itself is deferred to `flush_ema` (after optimizer.step())."""
        self.optimizer_steps += 1
        self._ema_pending = True

    def flush_ema(self) -> None:
        if self.ema is not None and self._ema_pending:
            self.ema.update(self.lora_named_parameters(), self.ema_decay)
        self._ema_pending = False

    def teacher_weights(self):
        """Context manager: the EMA weights are in the LoRA for the duration of the block."""
        if self.ema is None:
            raise RuntimeError("SelfFlowNetwork.init_ema() has not been called")
        return self.ema.swapped(self.lora_named_parameters())

    # projection head

    def load_projection_head(self, file: str) -> None:
        self.rep_proj.load_state_dict(load_file(file))

    def prepare_optimizer_params_with_multiple_te_lrs(self, text_encoder_lr, unet_lr, default_lr):
        params, descriptions = super().prepare_optimizer_params_with_multiple_te_lrs(text_encoder_lr, unet_lr, default_lr)
        params.append({"params": list(self.rep_proj.parameters()), "lr": unet_lr if unet_lr is not None else default_lr})
        descriptions.append("self-flow projection head")
        return params, descriptions

    # saving

    def save_weights(self, file, dtype, metadata):
        self.flush_ema()
        ema_file, proj_file = companion_paths(file)

        # Hide the projection head while the base class serializes state_dict(): the main file stays a plain LoRA.
        proj = self._modules.pop("rep_proj")
        try:
            super().save_weights(file, dtype, metadata)
            if self.ema is not None:
                with self.ema.swapped(self.lora_named_parameters()):
                    super().save_weights(ema_file, dtype, dict(metadata) if metadata else metadata)
        finally:
            self._modules["rep_proj"] = proj

        state = {k: v.detach().clone().to("cpu") for k, v in self.rep_proj.state_dict().items()}
        if dtype is not None:
            state = {k: v.to(dtype) for k, v in state.items()}
        save_file(state, proj_file)


# `--base_weights` merges plain LoRA files into the base model; no projection head is involved.
create_network_from_weights = lora_generic.create_network_from_weights


def create_network(
    multiplier, network_dim, network_alpha, vae, text_encoder, unet, neuron_dropout=None, **kwargs
) -> SelfFlowNetwork:
    network = lora_generic.create_network(multiplier, network_dim, network_alpha, vae, text_encoder, unet, neuron_dropout, **kwargs)
    # Re-class the plain LoRANetwork instead of duplicating create_network() (same approach as tdm_network).
    network.__class__ = SelfFlowNetwork
    network.attach_self_flow(unet.dim)
    return network
