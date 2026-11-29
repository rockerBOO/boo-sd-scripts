import torch
from torch.utils.checkpoint import checkpoint

from boo_sd_scripts.moss_image.compile_inner import compile_inner_forward


def _checkpointed_forward(module, forward_fn, *args):  # same call shape as sd-scripts' moss_image_models
    return checkpoint(forward_fn, *args, use_reentrant=False)


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(8, 8)
        # sd-scripts excludes the ConvRot INT8 / block-swapped Linear layers from compilation in the same way
        self.lin.forward = torch._dynamo.disable()(self.lin.forward)

    def _forward(self, x):
        return torch.sin(self.lin(x)) * 2 + x

    def forward(self, x):
        return _checkpointed_forward(self, self._forward, x)


def _run(inner: bool):
    """Compile a block the way sd-scripts' --compile does, optionally with compile_inner_forward. Returns the node
    names of every compiled graph, the output, and the input and weight gradients."""
    graphs = []

    def backend(gm, example_inputs):  # records each compiled graph, runs it uncompiled
        graphs.append([str(node.target) for node in gm.graph.nodes])
        return gm.forward

    torch.manual_seed(0)
    block = _Block()
    wrapped = torch.compile(block, backend=backend)
    if inner:
        assert compile_inner_forward([wrapped], backend=backend) == 1
    x = torch.randn(4, 8, requires_grad=True)
    out = wrapped(x)
    out.sum().backward()
    nodes = [name for graph in graphs for name in graph]
    return nodes, out.detach(), x.grad, block.lin.weight.grad


def test_block_body_is_only_compiled_with_inner_forward():
    nodes, out, gx, gw = _run(inner=False)
    assert not any("sin" in name for name in nodes), "the outer compile now reaches the block body: the flag is obsolete"
    nodes_in, out_in, gx_in, gw_in = _run(inner=True)
    assert any("sin" in name for name in nodes_in), f"the block body was not compiled: {nodes_in}"
    assert torch.allclose(out_in, out)
    assert torch.allclose(gx_in, gx)
    assert torch.allclose(gw_in, gw)
