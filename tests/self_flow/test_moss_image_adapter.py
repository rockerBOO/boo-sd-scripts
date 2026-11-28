import pytest
import torch

import boo_sd_scripts._sd_scripts  # noqa: F401
from boo_sd_scripts.self_flow import moss_image_adapter as mia
from library import moss_image_models

SMALL_CONFIG = {
    "dim": 64,
    "ffn_dim": 96,
    "num_heads": 4,
    "num_layers": 3,
    "text_dim": 24,
    "freq_dim": 16,
    "latent_channels": 8,
    "rope_base": 10000.0,
}


def make_dit(seed=0):
    torch.manual_seed(seed)
    return moss_image_models.MossImage(**SMALL_CONFIG, attn_mode="torch", split_attn=False).eval()


def inputs(batch=2, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, 8, 4, 4, generator=g)
    ctx = torch.randn(batch, 5, 24, generator=g)
    mask = torch.ones(batch, 5, dtype=torch.int32)
    mask[0, 3:] = 0  # one right-padded sample
    return x, ctx, mask


def test_install_is_idempotent_and_removable():
    dit = make_dit()
    mia.install_per_token_blocks(dit)
    first = dit.layers[0]._forward
    mia.install_per_token_blocks(dit)
    assert dit.layers[0]._forward is first
    assert all("_forward" in vars(block) for block in dit.layers)
    mia.remove_per_token_blocks(dit)
    assert all("_forward" not in vars(block) for block in dit.layers)


def test_patched_block_equals_original_for_shared_modulation():
    dit = make_dit()
    x, ctx, mask = inputs()
    with torch.no_grad():
        expected = dit(x, torch.tensor([300.0, 700.0]), ctx, mask)
        mia.install_per_token_blocks(dit)
        actual = dit(x, torch.tensor([300.0, 700.0]), ctx, mask)
    assert torch.allclose(actual, expected, atol=1e-6)


def test_uniform_per_token_forward_equals_dit_forward():
    dit = make_dit()
    x, ctx, mask = inputs()
    t = torch.tensor([300.0, 700.0])
    with torch.no_grad():
        expected = dit(x, t, ctx, mask)
        mia.install_per_token_blocks(dit)
        actual, features = mia.per_token_forward(dit, x, t[:, None].expand(2, 16), ctx, mask)
    assert features is None
    assert torch.allclose(actual, expected, atol=1e-6)


def test_per_token_path_matches_shared_path_for_uniform_timesteps():
    # collapse_uniform=False forces the [B, 6, N + L, D] modulation: it must agree with the shared path
    dit = make_dit()
    mia.install_per_token_blocks(dit)
    x, ctx, mask = inputs()
    t = torch.tensor([300.0, 700.0])[:, None].expand(2, 16)
    with torch.no_grad():
        shared, _ = mia.per_token_forward(dit, x, t, ctx, mask)
        per_token, _ = mia.per_token_forward(dit, x, t, ctx, mask, collapse_uniform=False)
    assert torch.allclose(per_token, shared, atol=1e-4)


def test_modulation_shapes():
    dit = make_dit()
    t = torch.full((2, 16), 500.0)
    mod, head = mia.per_token_modulation(dit, t, text_len=5)
    assert mod.shape == (2, 6, 64) and head.shape == (2, 1, 2, 64)
    t = t.clone()
    t[0, 0] = 100.0
    # two timesteps per sample: packed as [lower (6 * D), higher - lower (6 * D), weight per token (N + L)]
    packed, head = mia.per_token_modulation(dit, t, text_len=5)
    assert packed.shape == (2, 12 * 64 + 21) and head.shape == (2, 16, 2, 64)
    mod, dense_head = mia.per_token_modulation(dit, t, text_len=5, two_level=False)
    assert mod.shape == (2, 6, 21, 64) and dense_head.shape == (2, 16, 2, 64)
    # text tokens share the mean image-token modulation
    assert torch.allclose(mod[:, :, 16:], mod[:, :, :16].mean(2, keepdim=True).expand(-1, -1, 5, -1), atol=1e-6)
    # the packed form expands to the per-token modulation
    low, delta = packed[:, : 6 * 64].view(2, 6, 1, 64), packed[:, 6 * 64 : 12 * 64].view(2, 6, 1, 64)
    assert torch.allclose(low + packed[:, 12 * 64 :, None][:, None] * delta, mod, atol=1e-5)
    assert torch.allclose(head, dense_head, atol=1e-5)
    # the sample whose tokens all agree has zero delta
    assert torch.equal(delta[1], torch.zeros_like(delta[1]))
    # more than two timesteps in a sample: one modulation per token
    t[0, 1] = 900.0
    mod, _ = mia.per_token_modulation(dit, t, text_len=5)
    assert mod.shape == (2, 6, 21, 64)


def test_two_level_forward_matches_the_per_token_forward():
    dit = make_dit()
    mia.install_per_token_blocks(dit)
    x, ctx, mask = inputs()
    t = torch.full((2, 16), 700.0)
    t[0, :5] = 200.0
    t[1, 3:12] = 450.0
    x.requires_grad_(True)
    packed, packed_features = mia.per_token_forward(dit, x, t, ctx, mask, capture_layer=1)
    dense, dense_features = mia.per_token_forward(dit, x, t, ctx, mask, capture_layer=1, two_level=False)
    assert torch.allclose(packed, dense, atol=1e-5)
    assert torch.allclose(packed_features, dense_features, atol=1e-5)
    (grad_packed,) = torch.autograd.grad(packed.sum(), x)
    (grad_dense,) = torch.autograd.grad(dense.sum(), x)
    assert torch.allclose(grad_packed, grad_dense, atol=1e-5)


def test_changing_one_token_timestep_changes_the_output():
    dit = make_dit()
    mia.install_per_token_blocks(dit)
    x, ctx, mask = inputs()
    t = torch.full((2, 16), 500.0)
    t2 = t.clone()
    t2[0, 3] = 50.0
    with torch.no_grad():
        a, _ = mia.per_token_forward(dit, x, t, ctx, mask)
        b, _ = mia.per_token_forward(dit, x, t2, ctx, mask)
    assert not torch.allclose(a[0], b[0], atol=1e-5)
    assert torch.allclose(a[1], b[1], atol=1e-6)  # the other sample is untouched


def test_per_token_timesteps_need_the_block_patch():
    dit = make_dit()
    x, ctx, mask = inputs()
    t = torch.full((2, 16), 500.0)
    t[0, 0] = 100.0
    with pytest.raises(RuntimeError, match="install_per_token_blocks"):
        mia.per_token_forward(dit, x, t, ctx, mask)


def test_captured_features_shape_and_gradient():
    dit = make_dit()
    mia.install_per_token_blocks(dit)
    x, ctx, mask = inputs()
    t = torch.full((2, 16), 500.0)
    t[0, 0] = 100.0
    pred, features = mia.per_token_forward(dit, x, t, ctx, mask, capture_layer=1)
    assert pred.shape == x.shape and features.shape == (2, 16, 64)
    features.sum().backward()
    assert dit.layers[1].proj.q.weight.grad is not None
    assert dit.layers[2].proj.q.weight.grad is None  # features are taken before the last block


def test_capture_layer_out_of_range_raises():
    dit = make_dit()
    x, ctx, mask = inputs()
    with pytest.raises(ValueError, match="capture_layer"):
        mia.per_token_forward(dit, x, torch.full((2, 16), 500.0), ctx, mask, capture_layer=3)


@pytest.mark.parametrize("cpu_offload", [False, True])
def test_gradient_checkpointing_gives_the_same_gradients(cpu_offload):
    def grads(checkpointing):
        dit = make_dit().train()
        mia.install_per_token_blocks(dit)
        if checkpointing:
            dit.enable_gradient_checkpointing(cpu_offload=cpu_offload)
        x, ctx, mask = inputs()
        ctx.requires_grad_(True)
        t = torch.full((2, 16), 500.0)
        t[0, :8] = 100.0
        pred, features = mia.per_token_forward(dit, x, t, ctx, mask, capture_layer=1)
        (pred.pow(2).mean() + features.pow(2).mean()).backward()
        return [p.grad for p in dit.parameters() if p.grad is not None]

    plain, checkpointed = grads(False), grads(True)
    assert len(plain) == len(checkpointed) > 0
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(plain, checkpointed))


def test_adapter_converts_sigma_and_exposes_model_size():
    dit = make_dit()
    mia.install_per_token_blocks(dit)
    adapter = mia.MossImageAdapter(dit)
    assert (adapter.num_layers, adapter.hidden_dim) == (3, 64)
    x, ctx, mask = inputs()
    sigma = torch.tensor([0.3, 0.7])[:, None].expand(2, 16)
    with torch.no_grad():
        pred, features = adapter.forward(x, sigma, (ctx, mask), 1)
        expected = dit(x, torch.tensor([300.0, 700.0]), ctx, mask)
    assert torch.allclose(pred, expected, atol=1e-4)  # float32 0.3 * 1000 is not exactly 300
    assert features.shape == (2, 16, 64)
