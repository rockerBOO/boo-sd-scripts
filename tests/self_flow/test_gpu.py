"""Memory options that need a CUDA device. Opt in with `pytest --run-gpu tests/self_flow/test_gpu.py`."""

import pytest
import torch

import boo_sd_scripts._sd_scripts  # noqa: F401
from boo_sd_scripts.self_flow import moss_image_adapter as mia
from boo_sd_scripts.self_flow import self_flow_network
from boo_sd_scripts.self_flow.core import SelfFlowConfig, SelfFlowStep
from library import moss_image_models
from library.custom_offloading_utils import BlockSwapConfig

pytestmark = pytest.mark.gpu

SMALL_CONFIG = {
    "dim": 64,
    "ffn_dim": 96,
    "num_heads": 4,
    "num_layers": 6,
    "text_dim": 24,
    "freq_dim": 16,
    "latent_channels": 8,
    "rope_base": 10000.0,
}
DEVICE = torch.device("cuda")


def _build(seed=0):
    torch.manual_seed(seed)
    dit = moss_image_models.MossImage(**SMALL_CONFIG, attn_mode="torch", split_attn=False)
    dit.requires_grad_(False)
    net = self_flow_network.create_network(1.0, 4, 4.0, None, [None], dit)
    net.apply_to([None], dit, apply_text_encoder=False, apply_unet=True)
    net.requires_grad_(True)
    for lora in net.unet_loras:
        torch.nn.init.normal_(lora.lora_up.weight, std=0.05)
    mia.install_per_token_blocks(dit)
    return dit, net


def _inputs(seed=1):
    g = torch.Generator().manual_seed(seed)
    latents, noise = torch.randn(2, 8, 4, 4, generator=g), torch.randn(2, 8, 4, 4, generator=g)
    ctx = torch.randn(2, 5, 24, generator=g)
    return latents.to(DEVICE), noise.to(DEVICE), ctx.to(DEVICE), torch.ones(2, 5, dtype=torch.int32, device=DEVICE)


def _self_flow_step(dit, net, checkpointing=False):
    latents, noise, ctx, mask = _inputs()
    if checkpointing:
        ctx.requires_grad_(True)
    net.init_ema()
    step = SelfFlowStep(SelfFlowConfig().resolve_layers(dit.num_layers))
    sigma_a, sigma_b = torch.tensor([0.2, 0.9], device=DEVICE), torch.tensor([0.7, 0.4], device=DEVICE)
    out = step.run(
        mia.MossImageAdapter(dit),
        net.teacher_weights,
        net.rep_proj,
        latents,
        noise,
        sigma_a,
        sigma_b,
        (ctx, mask),
        0,
        torch.Generator().manual_seed(2),
    )
    loss = (out.pred.float() - (noise - latents)).pow(2).mean() + out.gamma * out.rep_loss
    loss.backward()
    return loss, [p.grad.detach().cpu() for p in net.parameters()]


def _assert_trained(loss, grads):
    assert torch.isfinite(loss)
    assert all(torch.isfinite(g).all() for g in grads)
    assert sum(float(g.abs().sum()) for g in grads) > 0


def _reference():
    dit, net = _build()
    dit.to(DEVICE)
    net.to(DEVICE)
    return _self_flow_step(dit, net)


def test_plain_step_on_gpu():
    _assert_trained(*_reference())


def test_unsloth_offload_checkpointing_matches_plain():
    ref_loss, ref_grads = _reference()
    dit, net = _build()
    dit.to(DEVICE).train()
    net.to(DEVICE)
    dit.enable_gradient_checkpointing(unsloth_offload=True)
    assert all(b.training and b.gradient_checkpointing and b.unsloth_offload_checkpointing for b in dit.layers)
    loss, grads = _self_flow_step(dit, net, checkpointing=True)
    _assert_trained(loss, grads)
    assert torch.allclose(loss, ref_loss, atol=1e-5)
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(grads, ref_grads))


def test_block_swap_matches_plain():
    ref_loss, ref_grads = _reference()
    dit, net = _build()
    dit.enable_block_swap(2, BlockSwapConfig(device=DEVICE, supports_backward=True))
    dit.move_to_device_except_swap_blocks(DEVICE)
    dit.prepare_block_swap_before_forward()
    net.to(DEVICE)
    assert dit.blocks_to_swap == 2
    assert next(dit.layers[-1].parameters()).device.type == "cpu"  # an offloaded block
    loss, grads = _self_flow_step(dit, net)
    _assert_trained(loss, grads)
    assert torch.allclose(loss, ref_loss, atol=1e-5)
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(grads, ref_grads))

    # A second step works straight after the backward, as in the training loop: no manual reset in between (the backward
    # hooks restore the block placement, and the next forward is the no-grad teacher).
    net.zero_grad()
    loss, grads = _self_flow_step(dit, net)
    _assert_trained(loss, grads)
    assert torch.allclose(loss, ref_loss, atol=1e-5)
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(grads, ref_grads))


def test_compiled_blocks_match_plain_and_upstream_forward():
    ref_loss, ref_grads = _reference()
    dit, net = _build()
    dit.to(DEVICE)
    net.to(DEVICE)
    latents, _, ctx, mask = _inputs()
    with torch.no_grad():
        expected_uniform = dit(latents, torch.tensor([300.0, 700.0], device=DEVICE), ctx, mask)

    for index in range(len(dit.layers)):  # what library.compile_utils.compile_transformer does per block
        dit.layers[index] = torch.compile(dit.layers[index])
    assert all(isinstance(b, torch._dynamo.eval_frame.OptimizedModule) for b in dit.layers)

    loss, grads = _self_flow_step(dit, net)
    _assert_trained(loss, grads)
    assert torch.allclose(loss, ref_loss, atol=1e-4)
    assert all(torch.allclose(a, b, atol=1e-4) for a, b in zip(grads, ref_grads))

    with torch.no_grad():  # sampling and validation still go through the upstream forward
        assert torch.allclose(dit(latents, torch.tensor([300.0, 700.0], device=DEVICE), ctx, mask), expected_uniform, atol=1e-4)
