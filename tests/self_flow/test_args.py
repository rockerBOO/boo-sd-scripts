import argparse
import dataclasses
import shlex

import pytest

from boo_sd_scripts.self_flow.core import SelfFlowConfig, add_self_flow_arguments, config_from_args, validate_config


def _parse(argv):
    parser = argparse.ArgumentParser()
    add_self_flow_arguments(parser)
    return parser.parse_args(argv)


def test_defaults_match_the_config_dataclass():
    args = _parse([])
    assert config_from_args(args) == SelfFlowConfig()
    assert args.self_flow_weights_ema is None and args.self_flow_weights_proj is None


def test_every_config_field_has_a_flag():
    args = _parse([])
    for field in dataclasses.fields(SelfFlowConfig):
        assert hasattr(args, f"self_flow_{field.name}")


def test_flags_reach_the_config():
    args = _parse(
        shlex.split(
            "--self_flow_gamma 0.5 --self_flow_gamma_warmup_steps 100 --self_flow_mask_ratio 0.1 --self_flow_ema_decay 0.9999"
            " --self_flow_student_layer 8 --self_flow_teacher_layer 30 --self_flow_rep_loss l1 --self_flow_second_timestep_gap 0.2"
            " --self_flow_mismatch_prob 0.8 --self_flow_mismatch_ratio 0.4 --self_flow_teacher_corrupt noise"
            " --self_flow_teacher_corrupt_ratio 0.5 --self_flow_teacher_corrupt_scale 2.0"
        )
    )
    assert config_from_args(args) == SelfFlowConfig(
        gamma=0.5,
        gamma_warmup_steps=100,
        mask_ratio=0.1,
        ema_decay=0.9999,
        student_layer=8,
        teacher_layer=30,
        rep_loss="l1",
        second_timestep_gap=0.2,
        mismatch_prob=0.8,
        mismatch_ratio=0.4,
        teacher_corrupt="noise",
        teacher_corrupt_ratio=0.5,
        teacher_corrupt_scale=2.0,
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"gamma": -0.1},
        {"gamma_warmup_steps": -1},
        {"mask_ratio": 0.6},
        {"mask_ratio": -0.1},
        {"ema_decay": 1.0},
        {"ema_decay": -0.1},
        {"student_layer": 5, "teacher_layer": 5},
        {"student_layer": -1},
        {"rep_loss": "l2"},
        {"second_timestep_gap": 0.0},
        {"second_timestep_gap": 1.5},
        {"mismatch_prob": 1.5},
        {"mismatch_ratio": -0.5},
        {"teacher_corrupt": "blur"},
        {"teacher_corrupt_ratio": 1.5},
        {"teacher_corrupt_scale": -1.0},
    ],
)
def test_validate_config_rejects(overrides):
    with pytest.raises(ValueError):
        validate_config(dataclasses.replace(SelfFlowConfig(), **overrides))


def test_validate_config_accepts_defaults_and_edges():
    validate_config(SelfFlowConfig())
    validate_config(SelfFlowConfig(mask_ratio=0.0, gamma=0.0, second_timestep_gap=1.0, ema_decay=0.0))
