import argparse
import contextlib
import dataclasses
from typing import ClassVar

import pytest
import torch

import boo_sd_scripts._sd_scripts  # noqa: F401
from boo_sd_scripts.self_flow import moss_image_train_network_self_flow as sf_trainer
from boo_sd_scripts.self_flow import self_flow_network
from boo_sd_scripts.self_flow.core import SelfFlowConfig
from library import moss_image_models
from moss_image_train_network import MossImageNetworkTrainer

SMALL_CONFIG = {
    "dim": 64,
    "ffn_dim": 96,
    "num_heads": 4,
    "num_layers": 4,
    "text_dim": 24,
    "freq_dim": 16,
    "latent_channels": 8,
    "rope_base": 10000.0,
}


class _Accelerator:
    device = torch.device("cpu")
    trackers: ClassVar[list] = []

    def autocast(self):
        return contextlib.nullcontext()

    def unwrap_model(self, model):
        return model

    def __init__(self):
        self.clip_calls = []

    def reduce(self, tensor, reduction="mean"):
        return tensor

    def clip_grad_norm_(self, parameters, max_norm):
        self.clip_calls.append(([id(p) for p in parameters], max_norm))


def _args(**overrides):
    values = {f"self_flow_{f.name}": getattr(SelfFlowConfig(), f.name) for f in dataclasses.fields(SelfFlowConfig)}
    values.update(
        self_flow_weights_ema=None,
        self_flow_weights_proj=None,
        network_module=sf_trainer.SELF_FLOW_NETWORK_MODULE,
        dim_from_weights=False,
        ip_noise_gamma=None,
        ip_noise_gamma_random_strength=False,
        gradient_checkpointing=False,
        timestep_sampling="uniform",
        sigmoid_scale=1.0,
        discrete_flow_shift=1.0,
        weighting_scheme="logit_normal",
        logit_mean=0.0,
        logit_std=1.0,
        mode_scale=1.29,
        max_grad_norm=1.0,
        log_grad_metrics=False,
        log_grad_metrics_per_module=False,
        log_grad_metrics_block_regex=None,
        sample_at_first=False,
        sample_every_n_steps=None,
        sample_every_n_epochs=None,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def _setup(args=None, seed=0):
    args = args or _args()
    torch.manual_seed(seed)
    dit = moss_image_models.MossImage(**SMALL_CONFIG, attn_mode="torch", split_attn=False)
    net = self_flow_network.create_network(1.0, 4, 4.0, None, [None], dit)
    trainer = sf_trainer.MossImageSelfFlowTrainer()
    trainer._sf_args = args
    trainer._grad_args = args
    trainer._grad_logs = {}
    accelerator = _Accelerator()
    trainer.post_process_network(args, accelerator, net, [None], dit)
    net.apply_to([None], dit, apply_text_encoder=False, apply_unet=True)
    net.requires_grad_(True)
    for lora in net.unet_loras:
        torch.nn.init.normal_(lora.lora_up.weight, std=0.05)
    sf_trainer.install_per_token_blocks(dit)
    latents = torch.randn(2, 8, 4, 4)
    conds = [torch.randn(2, 5, 24), torch.ones(2, 5, dtype=torch.int32)]
    scheduler = trainer.get_noise_scheduler(args, accelerator.device)
    return trainer, accelerator, dit, net, latents, conds, scheduler, args


def _step(setup, is_train=True):
    trainer, accelerator, dit, net, latents, conds, scheduler, args = setup
    return trainer.get_noise_pred_and_target(
        args, accelerator, scheduler, latents, {}, conds, dit, net, torch.float32, True, is_train=is_train
    )


def test_training_step_outputs():
    setup = _setup()
    trainer, _, _, net, latents, *_ = setup
    pred, target, timesteps, weighting = _step(setup)
    assert pred.shape == latents.shape and pred.requires_grad
    assert target.shape == latents.shape and not target.requires_grad
    assert timesteps.shape == (2,) and (timesteps >= 0).all() and (timesteps <= 1000).all()
    assert weighting.shape == (2, 1, 4, 4)  # per token: [B, 1, H, W] of the latents
    assert trainer._rep_loss is not None and trainer._rep_loss.ndim == 0 and trainer._gamma == 0.8
    assert net.ema is not None  # created lazily on the first step
    assert "self_flow/ema_weight_drift" in trainer._sf_logs and "self_flow/feat_cosine_sim" in trainer._sf_logs


def _capture_step_output(trainer, args, dit, monkeypatch):
    step = trainer._get_step(args, dit)
    seen = {}
    run = step.run

    def capture(*a, **k):
        seen["out"] = run(*a, **k)
        return seen["out"]

    monkeypatch.setattr(step, "run", capture)
    return seen


def test_weighting_and_timesteps_follow_the_per_token_sigmas(monkeypatch):
    setup = _setup(_args(weighting_scheme="sigma_sqrt"))
    trainer, _, dit, *_rest, args = setup
    seen = _capture_step_output(trainer, args, dit, monkeypatch)
    _, _, timesteps, weighting = _step(setup)
    sigma_tokens = seen["out"].sigma_tokens
    assert weighting.shape == (2, 1, 4, 4)
    assert torch.allclose(weighting, sigma_tokens.view(2, 1, 4, 4).float() ** -2.0)
    # masked and unmasked tokens of one sample sit at different noise levels, so they get different weights
    # (a sample whose two draws coincide, or whose mask is empty or full, has one level: allow that, but not for both)
    counts = [weighting[i].unique().numel() for i in range(2)]
    assert all(c <= 2 for c in counts) and any(c == 2 for c in counts)
    assert torch.allclose(timesteps, sigma_tokens.float().mean(1) * 1000)


def test_total_loss_trains_lora_and_head_but_not_the_ema():
    setup = _setup()
    trainer, _, _, net, *_rest, args = setup
    pred, target, timesteps, weighting = _step(setup)
    shadow_before = {k: v.clone() for k, v in net.ema.shadow.items()}
    loss = ((pred.float() - target.float()).pow(2) * weighting).mean(dim=(1, 2, 3))
    loss = trainer.post_process_loss(loss, args, timesteps, None)
    loss.mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.lora_named_parameters().values())
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in net.rep_proj.parameters())
    assert all(torch.equal(v, shadow_before[k]) for k, v in net.ema.shadow.items())
    assert trainer._rep_loss is None  # consumed
    assert "loss/gen" in trainer._sf_logs and "loss/rep" in trainer._sf_logs


def test_post_process_loss_adds_gamma_times_rep_loss():
    trainer = sf_trainer.MossImageSelfFlowTrainer()
    trainer._rep_loss, trainer._gamma = torch.tensor(-0.5), 0.8
    out = trainer.post_process_loss(torch.tensor([1.0, 3.0]), _args(), None, None)
    assert torch.allclose(out, torch.tensor([0.6, 2.6]))
    assert trainer._sf_logs["loss/gen"] == pytest.approx(2.0) and trainer._sf_logs["loss/rep"] == pytest.approx(-0.5)
    assert torch.allclose(trainer.post_process_loss(torch.tensor([1.0]), _args(), None, None), torch.tensor([1.0]))


def test_validation_step_is_plain_flow_matching():
    setup = _setup()
    trainer, accelerator, dit, net, latents, conds, scheduler, args = setup
    torch.manual_seed(7)
    pred, target, timesteps, _ = _step(setup, is_train=False)
    torch.manual_seed(7)
    expected = MossImageNetworkTrainer.get_noise_pred_and_target(
        trainer, args, accelerator, scheduler, latents, {}, conds, dit, net, torch.float32, True, is_train=False
    )
    assert torch.allclose(pred, expected[0], atol=1e-6) and torch.allclose(target, expected[1])
    assert torch.equal(timesteps, expected[2])
    assert trainer._rep_loss is None and not pred.requires_grad


def test_gamma_zero_has_no_rep_loss():
    setup = _setup(_args(self_flow_gamma=0.0))
    trainer = setup[0]
    pred, *_ = _step(setup)
    assert trainer._rep_loss is None and pred.requires_grad


def test_ema_update_follows_the_optimizer_step():
    setup = _setup(_args(self_flow_ema_decay=0.5))
    trainer, accelerator, dit, net, *_rest, args = setup
    _step(setup)
    assert net.ema_decay == 0.5
    name, param = next(iter(net.lora_named_parameters().items()))
    before = net.ema.shadow[name].clone()
    trainer.all_reduce_network(accelerator, net)  # a real optimizer step is about to happen
    with torch.no_grad():
        param.add_(1.0)  # optimizer.step()
    assert torch.equal(net.ema.shadow[name], before)
    trainer.on_step_start(args, accelerator, net, [None], dit, {}, torch.float32, is_train=True)
    assert torch.allclose(net.ema.shadow[name], before + 0.5)
    assert net.optimizer_steps == 1


def test_projection_head_is_clipped_separately_from_the_lora():
    setup = _setup(_args(max_grad_norm=0.5))
    trainer, accelerator, _, net, *_ = setup
    trainer.all_reduce_network(accelerator, net)
    assert accelerator.clip_calls == [([id(p) for p in net.rep_proj.parameters()], 0.5)]
    assert net.optimizer_steps == 1


def test_projection_head_is_not_clipped_without_max_grad_norm():
    setup = _setup(_args(max_grad_norm=0.0))
    trainer, accelerator, _, net, *_ = setup
    trainer.all_reduce_network(accelerator, net)
    assert accelerator.clip_calls == []
    assert net.optimizer_steps == 1


def test_gamma_warmup_uses_optimizer_steps():
    setup = _setup(_args(self_flow_gamma_warmup_steps=10))
    trainer, accelerator, _, net, *_ = setup
    _step(setup)
    assert trainer._rep_loss is None  # step 0: gamma is 0
    for _ in range(5):
        trainer.all_reduce_network(accelerator, net)
    _step(setup)
    assert trainer._gamma == pytest.approx(0.4)


def test_gradient_checkpointing_step_runs():
    setup = _setup(_args(gradient_checkpointing=True))
    trainer, _, dit, net, *_rest, args = setup
    dit.train()
    dit.enable_gradient_checkpointing()
    pred, target, timesteps, weighting = _step(setup)
    loss = trainer.post_process_loss(((pred - target).pow(2) * weighting).mean(dim=(1, 2, 3)), args, timesteps, None)
    loss.mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.lora_named_parameters().values())


def test_step_logs_include_self_flow_metrics(monkeypatch):
    from boo_sd_scripts.moss_image.train_network import BooMossImageNetworkTrainer

    monkeypatch.setattr(BooMossImageNetworkTrainer, "generate_step_logs", lambda self, *a, **k: {"loss/current": 1.0})
    trainer = sf_trainer.MossImageSelfFlowTrainer()
    trainer._sf_logs = {"self_flow/gamma": 0.8}
    assert trainer.generate_step_logs() == {"loss/current": 1.0, "self_flow/gamma": 0.8}


def test_metadata_records_the_config():
    trainer = sf_trainer.MossImageSelfFlowTrainer()
    metadata = {}
    trainer.update_metadata(metadata, _args(self_flow_teacher_corrupt="noise"))
    assert metadata["ss_self_flow"] == "True"
    assert metadata["ss_self_flow_gamma"] == "0.8" and metadata["ss_self_flow_teacher_corrupt"] == "noise"
    assert all(isinstance(v, str) for k, v in metadata.items() if k.startswith("ss_self_flow"))


def test_sampling_uses_the_ema_weights(monkeypatch):
    setup = _setup(_args(sample_every_n_steps=1))
    trainer, accelerator, dit, net, *_rest, args = setup
    _step(setup)
    name, param = next(iter(net.lora_named_parameters().items()))
    ema_value = net.ema.shadow[name].clone()
    with torch.no_grad():
        param.add_(1.0)
    seen = {}
    monkeypatch.setattr(
        MossImageNetworkTrainer, "sample_images", lambda self, *a, **k: seen.setdefault("value", param.detach().clone())
    )
    trainer.sample_images(accelerator, args, None, 1, accelerator.device, None, None, None, dit)
    assert torch.allclose(seen["value"], ema_value)
    assert torch.allclose(param.detach(), ema_value + 1.0)  # the student is restored


def test_is_sampling_step():
    f = sf_trainer.is_sampling_step
    assert not f(_args(), None, 0) and f(_args(sample_at_first=True), None, 0)
    assert not f(_args(), None, 10)
    assert f(_args(sample_every_n_steps=5), None, 10) and not f(_args(sample_every_n_steps=5), None, 11)
    assert not f(_args(sample_every_n_steps=5), 1, 10)
    assert f(_args(sample_every_n_epochs=2), 2, 10) and not f(_args(sample_every_n_epochs=2), 3, 10)
    assert not f(_args(sample_every_n_epochs=2), None, 10)


def test_validate_self_flow_args():
    sf_trainer.validate_self_flow_args(_args())
    with pytest.raises(AssertionError, match="network_module"):
        sf_trainer.validate_self_flow_args(_args(network_module="networks.lora_generic"))
    with pytest.raises(AssertionError, match="dim_from_weights"):
        sf_trainer.validate_self_flow_args(_args(dim_from_weights=True))
    with pytest.raises(AssertionError, match="ip_noise_gamma"):
        sf_trainer.validate_self_flow_args(_args(ip_noise_gamma=0.1))
    with pytest.raises(AssertionError, match="fused_kernels"):
        sf_trainer.validate_self_flow_args(_args(fused_kernels=True))
    with pytest.raises(AssertionError, match="self_flow_second_timestep_gap.*sigma_sqrt"):
        sf_trainer.validate_self_flow_args(_args(self_flow_second_timestep_gap=0.2, weighting_scheme="sigma_sqrt"))
    sf_trainer.validate_self_flow_args(_args(self_flow_second_timestep_gap=0.2))
    sf_trainer.validate_self_flow_args(_args(weighting_scheme="sigma_sqrt"))
    with pytest.raises(ValueError, match="mask_ratio"):
        sf_trainer.validate_self_flow_args(_args(self_flow_mask_ratio=0.9))


def test_resume_flags_load_the_companions(tmp_path):
    setup = _setup()
    net = setup[3]
    _step(setup)
    next(iter(net.lora_named_parameters().values())).data.add_(1.0)
    file = str(tmp_path / "out.safetensors")
    net.save_weights(file, torch.float32, None)
    ema_file, proj_file = self_flow_network.companion_paths(file)

    resumed = _setup(_args(self_flow_weights_ema=ema_file, self_flow_weights_proj=proj_file), seed=9)
    fresh = resumed[3]
    assert all(torch.equal(v, net.rep_proj.state_dict()[k]) for k, v in fresh.rep_proj.state_dict().items())
    fresh.load_weights(file)
    _step(resumed)
    assert all(torch.allclose(v, net.ema.shadow[k]) for k, v in fresh.ema.shadow.items())


def test_parser_has_self_flow_and_grad_metric_flags():
    args = sf_trainer.setup_parser().parse_args([])
    assert args.self_flow_gamma == 0.8 and args.self_flow_mask_ratio == 0.25
    assert hasattr(args, "log_grad_metrics")
