import torch

from boo_sd_scripts.self_flow.core import schedule


def _gen(seed=0):
    return torch.Generator().manual_seed(seed)


def test_assign_min_max_is_per_sample():
    a, b = torch.tensor([0.2, 0.9]), torch.tensor([0.7, 0.1])
    lo, hi = schedule.assign_min_max(a, b)
    assert torch.equal(lo, torch.tensor([0.2, 0.1]))
    assert torch.equal(hi, torch.tensor([0.7, 0.9]))


def test_constrain_second_is_within_gap_below_first():
    a = torch.rand(4096, generator=_gen())
    b = schedule.constrain_second(a, 0.2, _gen(1))
    assert (b <= a).all() and (b >= (a - 0.2).clamp_min(0.0) - 1e-7).all() and (b >= 0).all()
    assert (a - b).max() > 0.15  # the gap is actually used


def test_sample_mask_fraction_is_ratio_or_complement():
    mask, effective = schedule.sample_mask(64, 4096, 0.25, torch.device("cpu"), _gen())
    assert mask.shape == (64, 4096) and mask.dtype == torch.bool
    assert set(effective.tolist()) == {0.25, 0.75}
    frac = mask.float().mean(1)
    assert torch.allclose(frac, effective, atol=0.04)
    assert abs(mask.float().mean().item() - 0.5) < 0.1  # the coin restores the per-token marginal


def test_sample_mask_ratio_zero_is_all_or_nothing():
    mask, _ = schedule.sample_mask(32, 16, 0.0, torch.device("cpu"), _gen())
    per_sample = mask.float().mean(1)
    assert set(per_sample.tolist()) <= {0.0, 1.0}
    assert per_sample.sum() not in (0, 32)  # both outcomes occur


def test_mix_noisy_input_uses_clean_level_on_masked_tokens():
    g = _gen()
    latents, noise = torch.randn(2, 3, 2, 2, generator=g), torch.randn(2, 3, 2, 2, generator=g)
    lo, hi = torch.tensor([0.1, 0.2]), torch.tensor([0.8, 0.9])
    mask = torch.tensor([[True, False, False, True], [False, False, True, True]])
    mixed = schedule.mix_noisy_input(latents, noise, lo, hi, mask)
    clean, noisy = schedule.noisy_input(latents, noise, lo), schedule.noisy_input(latents, noise, hi)
    spatial = mask.view(2, 1, 2, 2).expand_as(latents)
    assert torch.allclose(mixed[spatial], clean[spatial])
    assert torch.allclose(mixed[~spatial], noisy[~spatial])


def test_noisy_input_is_the_flow_interpolation():
    latents, noise = torch.ones(1, 1, 1, 1), torch.zeros(1, 1, 1, 1)
    assert torch.allclose(schedule.noisy_input(latents, noise, torch.tensor([0.25])), torch.full((1, 1, 1, 1), 0.75))


def test_per_token_sigmas_without_mismatch():
    lo, hi = torch.tensor([0.1]), torch.tensor([0.8])
    mask = torch.tensor([[True, False, True]])
    sig, mismatch = schedule.per_token_sigmas(lo, hi, mask)
    assert torch.allclose(sig, torch.tensor([[0.1, 0.8, 0.1]]))
    assert not mismatch.any()


def test_per_token_sigmas_mismatch_tells_masked_tokens_the_noisy_level():
    lo, hi = torch.full((8,), 0.1), torch.full((8,), 0.8)
    mask = torch.rand(8, 256, generator=_gen()) < 0.5
    sig, mismatch = schedule.per_token_sigmas(lo, hi, mask, mismatch_prob=1.0, mismatch_ratio=1.0, generator=_gen(1))
    assert torch.equal(mismatch, mask)
    assert torch.allclose(sig, torch.full_like(sig, 0.8))

    sig, mismatch = schedule.per_token_sigmas(lo, hi, mask, mismatch_prob=1.0, mismatch_ratio=0.5, generator=_gen(1))
    assert not (mismatch & ~mask).any()  # only masked tokens can be mismatched
    ratio = mismatch.sum().item() / mask.sum().item()
    assert 0.4 < ratio < 0.6
    assert torch.allclose(sig[mismatch], torch.tensor(0.8)) and torch.allclose(sig[mask & ~mismatch], torch.tensor(0.1))


def test_per_token_sigmas_gate_closed_means_no_mismatch():
    lo, hi = torch.full((4,), 0.1), torch.full((4,), 0.8)
    mask = torch.ones(4, 16, dtype=torch.bool)
    opened = 0
    g = _gen()
    for _ in range(200):
        _, mismatch = schedule.per_token_sigmas(lo, hi, mask, mismatch_prob=0.3, mismatch_ratio=1.0, generator=g)
        assert mismatch.all() or not mismatch.any()  # one gate per step
        opened += int(mismatch.any())
    assert 35 < opened < 90
