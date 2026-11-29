import os

import torch
from safetensors.torch import load_file

import boo_sd_scripts._sd_scripts  # noqa: F401
from boo_sd_scripts.self_flow import self_flow_network
from library import moss_image_models
from networks import lora_generic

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


def make(seed=0):
    torch.manual_seed(seed)
    dit = moss_image_models.MossImage(**SMALL_CONFIG, attn_mode="torch", split_attn=False).eval()
    net = self_flow_network.create_network(1.0, 4, 4.0, None, [None], dit)
    net.apply_to([None], dit, apply_text_encoder=False, apply_unet=True)
    for lora in net.unet_loras:
        torch.nn.init.normal_(lora.lora_up.weight, std=0.05)
    return dit, net


def test_create_network_adds_a_projection_head():
    _, net = make()
    assert isinstance(net, self_flow_network.SelfFlowNetwork) and isinstance(net, lora_generic.LoRANetwork)
    assert net.rep_proj[0].in_features == 64 and net.rep_proj[2].out_features == 64
    assert net.ema is None and net.optimizer_steps == 0


def test_lora_named_parameters_exclude_the_head():
    _, net = make()
    names = set(net.lora_named_parameters())
    assert names and not any(name.startswith("rep_proj.") for name in names)
    assert names | {f"rep_proj.{n}" for n, _ in net.rep_proj.named_parameters()} == {n for n, _ in net.named_parameters()}


def test_trainable_params_for_clipping_are_the_lora_only():
    _, net = make()
    ids = [id(p) for p in net.get_trainable_params()]
    assert len(ids) == len(set(ids))
    assert set(ids) == {id(p) for p in net.lora_named_parameters().values()}
    assert not set(ids) & {id(p) for p in net.rep_proj.parameters()}


def test_optimizer_params_include_the_head_at_the_unet_lr():
    _, net = make()
    params, descriptions = net.prepare_optimizer_params_with_multiple_te_lrs(None, 2e-4, 1e-4)
    head_ids = {id(p) for p in net.rep_proj.parameters()}
    assert {id(p) for p in params[-1]["params"]} == head_ids
    assert params[-1]["lr"] == 2e-4 and descriptions[-1] == "self-flow projection head"
    lora_ids = {id(p) for group in params[:-1] for p in group["params"]}
    assert lora_ids == {id(p) for p in net.lora_named_parameters().values()}
    params, _ = net.prepare_optimizer_params_with_multiple_te_lrs(None, None, 1e-4)
    assert params[-1]["lr"] == 1e-4


def test_ema_updates_only_after_an_optimizer_step():
    _, net = make()
    net.init_ema()
    net.ema_decay = 0.5
    name, param = next(iter(net.lora_named_parameters().items()))
    before = net.ema.shadow[name].clone()
    with torch.no_grad():
        param.add_(1.0)
    net.flush_ema()  # nothing pending
    assert torch.equal(net.ema.shadow[name], before)
    net.mark_optimizer_step()
    assert net.optimizer_steps == 1
    net.flush_ema()
    assert torch.allclose(net.ema.shadow[name], before + 0.5)
    net.flush_ema()  # applied once
    assert torch.allclose(net.ema.shadow[name], before + 0.5)


def test_teacher_weights_swaps_the_ema_in():
    _, net = make()
    net.init_ema()
    _, param = next(iter(net.lora_named_parameters().items()))
    original = param.detach().clone()
    with torch.no_grad():
        param.add_(1.0)
    with net.teacher_weights():
        assert torch.allclose(param.detach(), original)
    assert torch.allclose(param.detach(), original + 1.0)


def test_save_writes_a_plain_lora_and_the_companions(tmp_path):
    _, net = make()
    net.init_ema()
    name, param = next(iter(net.lora_named_parameters().items()))
    original = param.detach().clone()
    with torch.no_grad():
        param.add_(1.0)  # the student moves away from the EMA
    file = str(tmp_path / "out.safetensors")
    net.save_weights(file, torch.float32, {"ss_test": "1"})
    ema_file, proj_file = self_flow_network.companion_paths(file)
    assert ema_file.endswith("out-ema.safetensors") and proj_file.endswith("out-proj.safetensors")

    main, ema, proj = load_file(file), load_file(ema_file), load_file(proj_file)
    assert not any(key.startswith("rep_proj.") for key in main)
    assert set(main) == set(ema)
    assert torch.allclose(main[name], param.detach()) and torch.allclose(ema[name], original)
    assert set(proj) == set(net.rep_proj.state_dict())
    assert "rep_proj" in net._modules  # restored after saving
    assert torch.allclose(param.detach(), main[name])  # the student weights are back in place


def test_companions_round_trip_into_a_new_network(tmp_path):
    _, net = make()
    net.init_ema()
    next(iter(net.lora_named_parameters().values())).data.add_(1.0)
    file = str(tmp_path / "out.safetensors")
    net.save_weights(file, torch.float32, None)
    ema_file, proj_file = self_flow_network.companion_paths(file)

    _, fresh = make(seed=5)
    fresh.load_weights(file)
    fresh.load_projection_head(proj_file)
    fresh.init_ema(ema_file)
    for key, value in net.rep_proj.state_dict().items():
        assert torch.equal(fresh.rep_proj.state_dict()[key], value)
    for key, value in net.ema.shadow.items():
        assert torch.allclose(fresh.ema.shadow[key], value)
    for key, value in net.lora_named_parameters().items():
        assert torch.allclose(fresh.lora_named_parameters()[key], value)


def test_save_flushes_a_pending_ema_update(tmp_path):
    _, net = make()
    net.init_ema()
    net.ema_decay = 0.0  # the EMA jumps to the live weights on update
    name, param = next(iter(net.lora_named_parameters().items()))
    with torch.no_grad():
        param.add_(1.0)
    net.mark_optimizer_step()
    file = str(tmp_path / "out.safetensors")
    net.save_weights(file, torch.float32, None)
    assert torch.allclose(load_file(self_flow_network.companion_paths(file)[0])[name], param.detach())


def test_save_without_ema_writes_no_ema_file(tmp_path):
    _, net = make()
    file = str(tmp_path / "out.safetensors")
    net.save_weights(file, torch.float32, None)
    ema_file, proj_file = self_flow_network.companion_paths(file)
    assert ema_file.endswith("out-ema.safetensors") and not os.path.exists(ema_file)
    assert os.path.exists(proj_file)
