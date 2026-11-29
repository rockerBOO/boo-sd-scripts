"""The core must stay framework-free so boo-musubi-tuner can use it: importing it must not load sd-scripts or a trainer."""

import os
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"
FORBIDDEN = ("library", "networks", "train_network", "moss_image_train_network", "accelerate", "musubi_tuner", "diffusers")

SCRIPT = f"""
import sys
import boo_sd_scripts.self_flow.core
loaded = [name for name in {FORBIDDEN!r} if name in sys.modules]
loaded += [name for name in sys.modules if name.startswith("boo_sd_scripts.") and not name.startswith("boo_sd_scripts.self_flow")]
print(",".join(loaded))
sys.exit(1 if loaded else 0)
"""


def test_core_imports_nothing_from_sd_scripts_or_trainers():
    env = dict(os.environ, PYTHONPATH=str(SRC))
    result = subprocess.run([sys.executable, "-c", SCRIPT], check=False, capture_output=True, text=True, env=env)
    assert result.returncode == 0, f"core imported forbidden modules: {result.stdout.strip()}\n{result.stderr[-2000:]}"


def test_core_sources_do_not_reference_frameworks():
    core = SRC / "boo_sd_scripts" / "self_flow" / "core"
    for path in core.glob("*.py"):
        text = path.read_text()
        for name in ("_sd_scripts", "import library", "from library", "import accelerate", "musubi_tuner"):
            assert name not in text, f"{path.name} references {name}"
