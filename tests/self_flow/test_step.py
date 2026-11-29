from contextlib import contextmanager

import pytest
import torch

from boo_sd_scripts.self_flow.core import SelfFlowConfig, SelfFlowStep, build_projection_head


class FakeAdapter:
    """Records calls. Features depend on the input so teacher and student differ."""

    num_layers = 10
    hidden_dim = 6

    def __init__(self, drop_features=False):
        self.calls = []
        self.drop_features = drop_features
        self.weight = torch.nn.Parameter(torch.ones(()))

    def forward(self, x, sigma_tokens, cond, capture_layer):
        self.calls.append(
            {"x": x, "sigma": sigma_tokens, "layer": capture_layer, "grad": torch.is_grad_enabled(), "teacher": self.in_teacher}
        )
        pred = x * self.weight
        if capture_layer is None or self.drop_features:
            return pred, None
        tokens = x.flatten(2).transpose(1, 2)  # [B, N, C]
        return pred, torch.cat((tokens, tokens), -1)[..., : self.hidden_dim] * self.weight

    in_teacher = False

    @contextmanager
    def teacher_weights(self):
        self.in_teacher = True
        try:
            yield
        finally:
            self.in_teacher = False


def _inputs(batch=4):
    g = torch.Generator().manual_seed(0)
    latents, noise = torch.randn(batch, 3, 4, 4, generator=g), torch.randn(batch, 3, 4, 4, generator=g)
    sigma_a, sigma_b = torch.rand(batch, generator=g), torch.rand(batch, generator=g)
    return latents, noise, sigma_a, sigma_b


def _run(config, adapter=None, global_step=0, seed=3):
    adapter = adapter or FakeAdapter()
    step = SelfFlowStep(config.resolve_layers(adapter.num_layers))
    proj = build_projection_head(adapter.hidden_dim)
    latents, noise, sigma_a, sigma_b = _inputs()
    gen = torch.Generator().manual_seed(seed)
    out = step.run(adapter, adapter.teacher_weights, proj, latents, noise, sigma_a, sigma_b, "cond", global_step, gen)
    return out, adapter, proj, (latents, noise, sigma_a, sigma_b)


def test_resolve_layers_defaults_and_order():
    config = SelfFlowConfig().resolve_layers(42)
    assert (config.student_layer, config.teacher_layer) == (12, 29)
    assert SelfFlowConfig(student_layer=2, teacher_layer=5).resolve_layers(10).teacher_layer == 5
    with pytest.raises(ValueError, match="student"):
        SelfFlowConfig(student_layer=5, teacher_layer=5).resolve_layers(10)
    with pytest.raises(ValueError, match="range"):
        SelfFlowConfig(teacher_layer=10).resolve_layers(10)


def test_step_requires_resolved_layers():
    with pytest.raises(ValueError, match="resolve_layers"):
        SelfFlowStep(SelfFlowConfig())


def test_teacher_then_student_forward():
    out, adapter, _, (latents, noise, sigma_a, sigma_b) = _run(SelfFlowConfig())
    teacher, student = adapter.calls
    assert teacher["teacher"] and not teacher["grad"] and teacher["layer"] == 7
    assert not student["teacher"] and student["grad"] and student["layer"] == 3
    lo, hi = torch.minimum(sigma_a, sigma_b), torch.maximum(sigma_a, sigma_b)
    assert torch.allclose(teacher["sigma"], lo[:, None].expand(4, 16))
    assert torch.allclose(teacher["x"], (1 - lo.view(-1, 1, 1, 1)) * latents + lo.view(-1, 1, 1, 1) * noise)
    assert torch.equal(out.sigma_student, hi)
    assert out.pred.shape == latents.shape and out.pred.requires_grad
    # each student token is conditioned on its true level: sigma_min or sigma_max of its sample
    assert ((student["sigma"] == lo[:, None]) | (student["sigma"] == hi[:, None])).all()
    assert out.sigma_tokens.shape == (4, 16)
    assert out.sigma_tokens is student["sigma"]


def test_student_input_agrees_with_its_sigma_map():
    out, adapter, _, (latents, noise, _, _) = _run(SelfFlowConfig(mask_ratio=0.4))
    student = adapter.calls[-1]
    s = out.sigma_tokens.view(4, 1, 4, 4)
    assert torch.allclose(student["x"], (1 - s) * latents + s * noise)
    assert out.sigma_tokens.unique().numel() > 1  # the map really is per token


def test_rep_loss_trains_projection_and_student_only():
    out, adapter, proj, _ = _run(SelfFlowConfig())
    assert out.gamma == 0.8 and out.rep_loss.ndim == 0
    out.rep_loss.backward()
    assert proj[0].weight.grad is not None and adapter.weight.grad is not None


def test_gamma_zero_skips_the_teacher():
    out, adapter, _, _ = _run(SelfFlowConfig(gamma=0.0))
    assert len(adapter.calls) == 1 and adapter.calls[0]["layer"] is None
    assert out.rep_loss is None and out.gamma == 0.0
    assert out.sigma_tokens.shape == (4, 16)
    assert out.sigma_tokens is adapter.calls[0]["sigma"]


def test_gamma_warmup_at_step_zero_skips_the_teacher():
    out, adapter, _, _ = _run(SelfFlowConfig(gamma_warmup_steps=10), global_step=0)
    assert out.rep_loss is None and len(adapter.calls) == 1
    out, adapter, _, _ = _run(SelfFlowConfig(gamma_warmup_steps=10), global_step=5)
    assert out.gamma == pytest.approx(0.4) and len(adapter.calls) == 2


def test_missing_features_raise():
    with pytest.raises(RuntimeError, match="features"):
        _run(SelfFlowConfig(), adapter=FakeAdapter(drop_features=True))


def test_second_timestep_gap_limits_the_gap():
    out, _, _, _ = _run(SelfFlowConfig(second_timestep_gap=0.2))
    assert out.metrics["self_flow/sigma_gap"] <= 0.2 + 1e-6


def test_metrics_keys():
    out, _, _, _ = _run(SelfFlowConfig())
    assert set(out.metrics) == {
        "self_flow/gamma",
        "self_flow/feat_cosine_sim",
        "self_flow/sigma_student_mean",
        "self_flow/sigma_teacher_mean",
        "self_flow/sigma_gap",
        "self_flow/actual_mask_ratio",
        "self_flow/mismatch_token_frac",
        "self_flow/corrupt_token_frac",
        "self_flow/rep_clean",
    }
    assert out.metrics["self_flow/mismatch_token_frac"] == 0.0


def test_corruption_and_mismatch_are_reported():
    config = SelfFlowConfig(teacher_corrupt="shuffle", teacher_corrupt_ratio=0.5, mismatch_prob=1.0, mismatch_ratio=1.0)
    out, _, _, _ = _run(config)
    assert out.metrics["self_flow/corrupt_token_frac"] > 0.2
    assert "self_flow/rep_corrupted" in out.metrics
    assert out.metrics["self_flow/mismatch_token_frac"] == pytest.approx(1.0)


def test_drop_corruption_excludes_tokens_from_the_loss():
    full, _, _, _ = _run(SelfFlowConfig())
    dropped, _, _, _ = _run(SelfFlowConfig(teacher_corrupt="drop", teacher_corrupt_ratio=0.5))
    assert not torch.allclose(full.rep_loss, dropped.rep_loss)
    assert dropped.metrics["self_flow/rep_clean"] == pytest.approx(dropped.rep_loss.item(), abs=1e-6)


def test_l1_still_reports_cosine_similarity():
    out, _, _, _ = _run(SelfFlowConfig(rep_loss="l1"))
    assert out.rep_loss.item() >= 0.0
    assert -1.0 <= out.metrics["self_flow/feat_cosine_sim"] <= 1.0
