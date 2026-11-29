"""`sd-scripts/tools/run_control_sample_prompt.py` for the trainings started with this repo's launchers.

The upstream tool picks the text encoder by `script` in `manifest.json` and knows only the upstream script names, so it
rejects `train_network.py` (src/boo_sd_scripts/moss_image) and `moss_image_train_network_tdm.py`. This wrapper
registers the MOSS-Image encoder for them, then runs the upstream tool unchanged.

Usage (in the Python environment of the training; the text encoder runs on CPU unless --device is given):
    uv run --no-sync python -m boo_sd_scripts.run_control_sample_prompt <run directory> --prompt "a cat --w 1024 --h 1024"
"""

import importlib.util
import json
import os
import sys
from types import ModuleType

from boo_sd_scripts._sd_scripts import sd_scripts_path

# launcher basename -> upstream script whose encoder it uses
LAUNCHER_ENCODERS = {
    "moss_image_train_network_tdm.py": "moss_image_train_network.py",
    "train_network.py": "moss_image_train_network.py",  # only for MOSS-Image args, see encoder_for
}
MOSS_IMAGE_ARG = "moss_max_token_length"  # present only in MOSS-Image trainings


def load_upstream() -> ModuleType:
    path = sd_scripts_path() / "tools" / "run_control_sample_prompt.py"
    spec = importlib.util.spec_from_file_location("run_control_sample_prompt", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def encoder_for(manifest: dict | None) -> str | None:
    """The upstream script name whose encoder this run needs, or None to leave the upstream lookup as it is."""
    if not manifest:
        return None
    upstream = LAUNCHER_ENCODERS.get(manifest.get("script"))
    if upstream is None:
        return None
    # upstream train_network.py (SD 1.x / 2.x) has the same basename as our MOSS-Image launcher
    if MOSS_IMAGE_ARG not in (manifest.get("args") or {}):
        return None
    return upstream


def register(module: ModuleType, run_dir: str) -> None:
    try:
        with open(os.path.join(run_dir, module.MANIFEST_FILE), encoding="utf-8") as f:
            manifest = json.load(f)
    except (OSError, ValueError):
        return  # the upstream tool reports a missing or unreadable manifest
    upstream = encoder_for(manifest)
    if upstream is not None:
        module.ENCODERS.setdefault(manifest["script"], module.ENCODERS[upstream])


def main() -> int:
    module = load_upstream()
    run_dir = module.setup_parser().parse_known_args()[0].run_dir
    register(module, os.path.abspath(run_dir))
    return module.main()


if __name__ == "__main__":
    sys.exit(main())
