import pytest
import torch

from boo_sd_scripts.self_flow.core.ema import EmaState


def _params():
    return {"a": torch.nn.Parameter(torch.ones(3)), "b": torch.nn.Parameter(torch.full((2, 2), 2.0))}


def test_from_params_clones():
    params = _params()
    ema = EmaState.from_params(params)
    with torch.no_grad():
        params["a"].add_(1.0)
    assert torch.equal(ema.shadow["a"], torch.ones(3))
    assert not ema.shadow["a"].requires_grad


def test_update_is_a_lerp_toward_the_live_values():
    params = _params()
    ema = EmaState.from_params(params)
    with torch.no_grad():
        params["a"].fill_(11.0)
    ema.update(params, decay=0.9)
    assert torch.allclose(ema.shadow["a"], torch.full((3,), 2.0))
    assert torch.equal(ema.shadow["b"], torch.full((2, 2), 2.0))


def test_shadow_is_float32_for_low_precision_params():
    params = {"a": torch.nn.Parameter(torch.ones(2, dtype=torch.float16))}
    ema = EmaState.from_params(params)
    assert ema.shadow["a"].dtype == torch.float32
    with ema.swapped(params):
        assert params["a"].dtype == torch.float16


def test_swapped_puts_shadow_in_place_and_restores():
    params = _params()
    ema = EmaState.from_params(params)
    with torch.no_grad():
        params["a"].fill_(5.0)
    with ema.swapped(params):
        assert torch.equal(params["a"].detach(), torch.ones(3))
    assert torch.equal(params["a"].detach(), torch.full((3,), 5.0))
    assert params["a"].requires_grad


def test_swapped_restores_on_exception():
    params = _params()
    ema = EmaState.from_params(params)
    with torch.no_grad():
        params["a"].fill_(5.0)
    with pytest.raises(RuntimeError), ema.swapped(params):
        raise RuntimeError("boom")
    assert torch.equal(params["a"].detach(), torch.full((3,), 5.0))


def test_drift_is_mean_l2_distance():
    params = _params()
    ema = EmaState.from_params(params)
    assert ema.drift(params) == 0.0
    with torch.no_grad():
        params["a"].add_(2.0)  # distance sqrt(3 * 4)
    assert ema.drift(params) == pytest.approx((12**0.5) / 2)


def test_state_dict_round_trip_ignores_extra_keys_and_requires_all():
    params = _params()
    ema = EmaState.from_params(params)
    state = {k: v + 1 for k, v in ema.state_dict().items()}
    state["alpha"] = torch.tensor(4.0)
    ema.load_state_dict(state)
    assert torch.equal(ema.shadow["a"], torch.full((3,), 2.0))
    with pytest.raises(KeyError, match="b"):
        ema.load_state_dict({"a": torch.ones(3)})
