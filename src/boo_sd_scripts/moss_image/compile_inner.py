# sd-scripts' --compile wraps each DiT block in torch.compile. With gradient checkpointing the block's forward only
# hands block._forward to torch.utils.checkpoint.checkpoint. torch.compile can trace through a checkpoint, but not when
# the body contains functions excluded from compilation, and sd-scripts excludes the Linear layers whenever the model
# is ConvRot INT8 or uses block swap. The trace then breaks at the checkpoint call, which runs with dynamo disabled, so
# the whole block body stays eager (measured: same step time, VRAM and GPU counters as without --compile).
# Compiling block._forward itself makes the checkpoint call a function that is already compiled.

import torch


def compile_inner_forward(blocks, backend="inductor", mode="default", dynamic=None) -> int:
    """Replace _forward of each block (unwrapping torch.compile'd blocks) with its compiled version."""
    count = 0
    for block in blocks:
        block = getattr(block, "_orig_mod", block)
        block._forward = torch.compile(block._forward, backend=backend, mode=mode, dynamic=dynamic)
        count += 1
    return count
