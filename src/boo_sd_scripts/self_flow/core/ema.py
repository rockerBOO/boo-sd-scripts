"""Exponential moving average of a set of named tensors (the Self-Flow teacher weights)."""

from collections.abc import Mapping
from contextlib import contextmanager

import torch
from torch import Tensor


class EmaState:
    """Shadow copy of named tensors. Floating shadows are kept in float32 whatever the live dtype is."""

    def __init__(self, shadow: dict[str, Tensor]):
        self.shadow = shadow

    @classmethod
    def from_params(cls, named: Mapping[str, Tensor]) -> "EmaState":
        return cls({k: (v.detach().float().clone() if v.is_floating_point() else v.detach().clone()) for k, v in named.items()})

    @torch.no_grad()
    def update(self, named: Mapping[str, Tensor], decay: float) -> None:
        """shadow = decay * shadow + (1 - decay) * live."""
        for key, shadow in self.shadow.items():
            live = named[key].detach().to(device=shadow.device)
            if shadow.is_floating_point():
                shadow.lerp_(live.to(shadow.dtype), 1.0 - decay)
            else:
                shadow.copy_(live)

    @contextmanager
    def swapped(self, named: Mapping[str, Tensor]):
        """Put the shadow values into the live tensors (in place) for the duration of the block."""
        backup = {key: named[key].detach().clone() for key in self.shadow}
        try:
            with torch.no_grad():
                for key, shadow in self.shadow.items():
                    named[key].copy_(shadow.to(device=named[key].device, dtype=named[key].dtype))
            yield
        finally:
            with torch.no_grad():
                for key, value in backup.items():
                    named[key].copy_(value)

    @torch.no_grad()
    def drift(self, named: Mapping[str, Tensor]) -> float:
        """Mean over tensors of the L2 distance between live and shadow values."""
        distances = [
            torch.linalg.vector_norm(named[key].detach().float().to(shadow.device) - shadow)
            for key, shadow in self.shadow.items()
            if shadow.is_floating_point()
        ]
        return torch.stack(distances).mean().item() if distances else 0.0

    def state_dict(self) -> dict[str, Tensor]:
        return dict(self.shadow)

    @torch.no_grad()
    def load_state_dict(self, state: Mapping[str, Tensor]) -> None:
        """Load values for every shadow key. Extra keys in `state` are ignored (a LoRA file also holds alphas)."""
        missing = [key for key in self.shadow if key not in state]
        if missing:
            raise KeyError(f"EMA state is missing keys: {missing[:5]}{'...' if len(missing) > 5 else ''}")
        for key, shadow in self.shadow.items():
            shadow.copy_(state[key].to(device=shadow.device, dtype=shadow.dtype))
