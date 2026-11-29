import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="ConvRot INT8 Triton kernels need CUDA")


def test_bucket_key():
    from boo_sd_scripts.moss_image.int8_autotune import _bucket

    assert _bucket((4352, 3072, 3072, "torch.int8")) == (8192, 3072, 3072, "torch.int8")
    assert _bucket((8192, 8, 8)) == (8192, 8, 8)
    assert _bucket((8193, 8, 8)) == (16384, 8, 8)
    assert _bucket((1, 8, 8)) == (1, 8, 8)


def test_one_tuning_per_bucket_and_same_output():
    from boo_sd_scripts.moss_image import int8_autotune
    from library import convrot_int8_kernels as ck

    torch.manual_seed(0)
    wq, ws = ck.quantize_int8_convrot_weight(torch.randn(512, 512), 256)
    wq, ws = wq.cuda(), ws.cuda()
    x = torch.randn(700, 512, device="cuda", dtype=torch.bfloat16)

    def run(rows):
        return ck.int8_linear(x[:rows], wq, ws, convrot=True, convrot_groupsize=256)

    ref = run(700)  # exact-key tuning (unless another test patched the tuners first: then this is already bucketed)
    assert int8_autotune.bucket_autotune() >= 1
    tuner = ck._int8_matmul_dequant_per_row_kernel if ws.numel() > 1 else ck._int8_matmul_dequant_kernel
    before = len(tuner.cache)
    outs = [run(rows) for rows in (700, 650, 600, 513)]  # all in the (512, 1024] bucket
    assert len(tuner.cache) <= before + 1
    assert torch.equal(outs[0], ref)
    assert torch.equal(outs[2], ref[:600])
    run(400)  # next bucket down
    assert len(tuner.cache) <= before + 2
