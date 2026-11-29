import torch

from boo_sd_scripts.moss_image import fused_lora
from networks.lora_generic import LoRAModule


def _make(multiplier=0.7, **kwargs):
    torch.manual_seed(0)
    linear = torch.nn.Linear(24, 40, bias=False).requires_grad_(False)
    lora = LoRAModule("lora_test", linear, multiplier=multiplier, lora_dim=4, alpha=2, **kwargs)
    torch.nn.init.normal_(lora.lora_up.weight, std=0.1)  # zero init would hide a wrong update
    lora.apply_to()
    return linear, lora


def test_fused_lora_matches_reference_forward_and_grads():
    linear, lora = _make()
    x = torch.randn(2, 5, 24, requires_grad=True)
    leaves = [x, lora.lora_down.weight, lora.lora_up.weight]
    ref = linear(x)
    grad_out = torch.randn_like(ref)
    ref_grads = torch.autograd.grad(ref, leaves, grad_out)

    assert fused_lora.fuse_lora_module(lora)
    got = linear(x)  # the Linear's patched forward now runs the fused path
    torch.testing.assert_close(got, ref)
    for g_got, g_ref in zip(torch.autograd.grad(got, leaves, grad_out), ref_grads):
        torch.testing.assert_close(g_got, g_ref)


def test_fused_lora_falls_back_with_dropout():
    linear, lora = _make(rank_dropout=0.5)
    assert fused_lora.fuse_lora_module(lora)
    x = torch.randn(2, 5, 24)
    lora.train()
    torch.manual_seed(1)
    got = linear(x)
    torch.manual_seed(1)
    torch.testing.assert_close(got, lora._unfused_forward(x))
    lora.eval()  # no dropout in eval: fused path, equals the plain LoRA result
    torch.testing.assert_close(linear(x), lora._unfused_forward(x))
