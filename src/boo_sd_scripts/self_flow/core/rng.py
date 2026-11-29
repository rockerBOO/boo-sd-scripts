"""Random draws that honour an optional generator on any device (a CPU generator cannot fill a CUDA tensor directly)."""

import torch
from torch import Tensor


def rand(shape, device, generator: torch.Generator | None = None) -> Tensor:
    if generator is None:
        return torch.rand(shape, device=device)
    return torch.rand(shape, generator=generator, device=generator.device).to(device)


def randn(shape, device, generator: torch.Generator | None = None) -> Tensor:
    if generator is None:
        return torch.randn(shape, device=device)
    return torch.randn(shape, generator=generator, device=generator.device).to(device)
