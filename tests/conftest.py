import pytest
import torch

import boo_sd_scripts._sd_scripts  # noqa: F401  (puts sd-scripts on sys.path for all tests)


def pytest_addoption(parser):
    parser.addoption("--run-gpu", action="store_true", default=False, help="run tests marked gpu (needs CUDA)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-gpu") and torch.cuda.is_available():
        return
    reason = "needs --run-gpu" if not config.getoption("--run-gpu") else "CUDA is not available"
    skip = pytest.mark.skip(reason=reason)
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)
