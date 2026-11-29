# Fused LoRA forward for Linear targets (prototype).
#
# networks.lora_generic.LoRAModule computes `org + lora_up(lx) * multiplier * scale`: one GEMM that materializes the
# full-width update, then three elementwise passes over it (two multiplies, one add), each with its own backward.
# Here the update is accumulated into the original output by a single addmm (GEMM with alpha), so the full-width
# tensor is written once. Same math, same parameters; the dropout variants fall back to the original forward.

import types

import torch


def _fused_forward(self, x):
    if self.training and (self.dropout is not None or self.rank_dropout is not None or self.module_dropout is not None):
        return self._unfused_forward(x)
    return add_lora(self, self.org_forward(x), x)


def add_lora(lora, org, x):
    """org + lora_up(lora_down(x)) * multiplier * scale, accumulated into org by one addmm."""
    lx = lora.lora_down(x)
    out = torch.addmm(
        org.reshape(-1, org.shape[-1]),
        lx.reshape(-1, lx.shape[-1]),
        lora.lora_up.weight.t(),
        alpha=lora.multiplier * lora.scale,
    )
    return out.view(org.shape)


def fuse_lora_module(lora) -> bool:
    """Swap in the fused forward on an applied LoRAModule with Linear down/up. Returns False if it is not eligible."""
    if not isinstance(lora.lora_down, torch.nn.Linear) or not isinstance(lora.lora_up, torch.nn.Linear):
        return False
    if getattr(lora, "_unfused_forward", None) is not None:
        return True
    # apply_to() stored the bound LoRA forward on the original Linear: find it through org_forward's owner
    org_module = lora.org_forward.__self__
    lora._unfused_forward = lora.forward
    lora.forward = types.MethodType(_fused_forward, lora)
    org_module.forward = lora.forward
    return True
