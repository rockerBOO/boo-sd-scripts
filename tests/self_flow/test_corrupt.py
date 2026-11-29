import pytest
import torch

from boo_sd_scripts.self_flow.core import corrupt


def _features(seed=0):
    return torch.randn(4, 512, 8, generator=torch.Generator().manual_seed(seed))


def _gen(seed=1):
    return torch.Generator().manual_seed(seed)


def test_none_is_identity():
    f = _features()
    out, corrupted, loss_mask = corrupt.corrupt_teacher(f, "none", 0.5, 1.0, _gen())
    assert out is f and not corrupted.any() and loss_mask.all()


def test_drop_keeps_features_and_excludes_selected_tokens():
    f = _features()
    out, corrupted, loss_mask = corrupt.corrupt_teacher(f, "drop", 0.25, 1.0, _gen())
    assert torch.equal(out, f)
    assert torch.equal(loss_mask, ~corrupted)
    assert 0.2 < corrupted.float().mean().item() < 0.3


def test_noise_changes_only_selected_tokens_with_relative_scale():
    f = _features()
    out, corrupted, loss_mask = corrupt.corrupt_teacher(f, "noise", 0.25, 2.0, _gen())
    assert loss_mask.all()
    assert torch.equal(out[~corrupted], f[~corrupted])
    delta = (out - f)[corrupted]
    expected = 2.0 * f.std().item()
    assert abs(delta.std().item() - expected) / expected < 0.1


def test_shuffle_permutes_within_selected_tokens_of_each_sample():
    f = _features()
    out, corrupted, loss_mask = corrupt.corrupt_teacher(f, "shuffle", 0.5, 1.0, _gen())
    assert loss_mask.all()
    assert torch.equal(out[~corrupted], f[~corrupted])
    for b in range(f.shape[0]):
        a = out[b][corrupted[b]]
        ref = f[b][corrupted[b]]
        assert not torch.equal(a, ref)
        assert torch.allclose(a.sort(0).values, ref.sort(0).values)  # same multiset of token vectors per channel


def test_shuffle_is_deterministic_under_a_seeded_generator():
    f = _features()
    out_a, corrupted_a, _ = corrupt.corrupt_teacher(f, "shuffle", 0.5, 1.0, _gen(3))
    out_b, corrupted_b, _ = corrupt.corrupt_teacher(f, "shuffle", 0.5, 1.0, _gen(3))
    assert torch.equal(corrupted_a, corrupted_b) and torch.equal(out_a, out_b)
    out_c, _, _ = corrupt.corrupt_teacher(f, "shuffle", 0.5, 1.0, _gen(4))
    assert not torch.equal(out_a, out_c)


@pytest.mark.gpu
def test_shuffle_accepts_a_cuda_generator():
    f = _features().cuda()
    g = torch.Generator(device="cuda").manual_seed(3)
    out, corrupted, _ = corrupt.corrupt_teacher(f, "shuffle", 0.5, 1.0, g)
    assert out.device == f.device
    assert torch.equal(out[~corrupted], f[~corrupted]) and not torch.equal(out[corrupted], f[corrupted])


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="teacher corruption"):
        corrupt.corrupt_teacher(_features(), "blur", 0.5, 1.0)
