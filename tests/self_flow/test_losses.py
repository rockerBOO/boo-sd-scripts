import pytest
import torch

from boo_sd_scripts.self_flow.core import losses


def test_projection_head_shape_and_structure():
    head = losses.build_projection_head(16)
    assert [type(m).__name__ for m in head] == ["Linear", "GELU", "Linear"]
    assert head(torch.randn(2, 5, 16)).shape == (2, 5, 16)


def test_cosine_loss_is_minus_one_for_aligned_features():
    x = torch.randn(2, 5, 16)
    per_token = losses.representation_loss(x, 3.0 * x, torch.nn.Identity(), "cosine")
    assert per_token.shape == (2, 5)
    assert torch.allclose(per_token, torch.full((2, 5), -1.0), atol=1e-5)


def test_l1_loss_is_mean_absolute_error():
    x = torch.zeros(1, 2, 4)
    t = torch.tensor([[[1.0, 1.0, 1.0, 1.0], [0.0, 2.0, 0.0, 2.0]]])
    assert torch.allclose(losses.representation_loss(x, t, torch.nn.Identity(), "l1"), torch.tensor([[1.0, 1.0]]))


def test_representation_loss_is_float32_and_differentiable_through_the_head():
    head = losses.build_projection_head(8).half()
    student = torch.randn(1, 3, 8, dtype=torch.float16, requires_grad=True)
    per_token = losses.representation_loss(student, torch.randn(1, 3, 8), head, "cosine")
    assert per_token.dtype == torch.float32
    per_token.mean().backward()
    assert student.grad is not None and head[0].weight.grad is not None


def test_unknown_loss_raises():
    with pytest.raises(ValueError, match="representation loss"):
        losses.representation_loss(torch.zeros(1, 1, 2), torch.zeros(1, 1, 2), torch.nn.Identity(), "l2")


def test_masked_mean():
    values = torch.tensor([[1.0, 3.0], [5.0, 7.0]])
    mask = torch.tensor([[True, False], [True, True]])
    assert torch.allclose(losses.masked_mean(values, mask), torch.tensor(13.0 / 3))
    empty = losses.masked_mean(values.requires_grad_(True), torch.zeros(2, 2, dtype=torch.bool))
    assert empty.item() == 0.0 and empty.requires_grad


def test_effective_gamma_warmup():
    assert losses.effective_gamma(0.8, 0, 0) == 0.8
    assert losses.effective_gamma(0.8, 0, 100) == 0.0
    assert losses.effective_gamma(0.8, 50, 100) == pytest.approx(0.4)
    assert losses.effective_gamma(0.8, 500, 100) == 0.8
