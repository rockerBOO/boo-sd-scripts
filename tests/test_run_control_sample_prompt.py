import json
import sys

import pytest
import torch

from boo_sd_scripts import run_control_sample_prompt as wrapper

MOSS_ARGS = {"moss_max_token_length": 512, "cache_text_encoder_outputs": True, "sample_prompts": "prompts.txt"}


@pytest.mark.parametrize(
    ("script", "args", "expected"),
    [
        ("moss_image_train_network_tdm.py", MOSS_ARGS, "moss_image_train_network.py"),
        ("train_network.py", MOSS_ARGS, "moss_image_train_network.py"),
        ("train_network.py", {"cache_text_encoder_outputs": True}, None),  # upstream SD 1.x/2.x
        ("anima_train_network.py", {}, None),  # upstream already knows it
    ],
)
def test_encoder_for(script, args, expected):
    assert wrapper.encoder_for({"script": script, "args": args}) == expected


def test_encoder_for_without_manifest():
    assert wrapper.encoder_for(None) is None


def _run_dir(tmp_path, script):
    run_dir = tmp_path / "lora_run"
    (run_dir / "commands").mkdir(parents=True)
    (run_dir / "manifest.json").write_text(json.dumps({"script": script, "args": MOSS_ARGS, "cwd": str(tmp_path)}))
    (run_dir / "status.json").write_text(json.dumps({"state": "running"}))
    return run_dir


def test_tdm_run_sends_te_outputs(tmp_path, monkeypatch):
    """The upstream tool, given a TDM manifest, encodes with the MOSS-Image encoder and writes a sample command."""
    module = wrapper.load_upstream()
    encoded = []

    def fake_encoder(train_args, texts, device, blocks_to_swap):
        encoded.extend(texts)
        return {text: [torch.zeros(1, 4)] for text in texts}

    module.ENCODERS["moss_image_train_network.py"] = fake_encoder
    monkeypatch.setattr(wrapper, "load_upstream", lambda: module)
    run_dir = _run_dir(tmp_path, "moss_image_train_network_tdm.py")
    monkeypatch.setattr(sys, "argv", ["x", str(run_dir), "--prompt", "a cat --w 512 --h 512", "--no_wait"])

    assert wrapper.main() == 0
    assert encoded == ["a cat", ""]
    commands = list((run_dir / "commands").glob("*.json"))
    assert len(commands) == 1
    command = json.loads(commands[0].read_text())
    assert command["command"] == "sample"
    assert command["te_outputs"].startswith("te_outputs/")
    assert (run_dir / "commands" / command["te_outputs"]).is_file()


def test_upstream_rejects_tdm_without_wrapper(tmp_path, monkeypatch, capsys):
    """Guards the reason for the wrapper: if upstream starts accepting our launchers, this can go."""
    module = wrapper.load_upstream()
    run_dir = _run_dir(tmp_path, "moss_image_train_network_tdm.py")
    monkeypatch.setattr(sys, "argv", ["x", str(run_dir), "--prompt", "a cat", "--no_wait"])
    assert module.main() == 1
    assert "is not supported" in capsys.readouterr().err
