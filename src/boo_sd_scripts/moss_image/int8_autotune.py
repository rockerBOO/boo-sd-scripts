# The ConvRot INT8 GEMM kernels in sd-scripts are autotuned with key (m, n, k), where m is the row count
# (batch x tokens). With bucketing and variable text length m is new on almost every step, so every step re-times all
# six tile configurations for each Linear shape: measured 2.3 s per step of a 7.2 s step (RTX 5080, batch 4 at 1024),
# twice that with --convrot_int8_bwd int8. bucket_autotune() makes the tuners share one result per power-of-two range
# of m. The chosen tiling changes speed only: the integer accumulation gives the same output for every configuration.

import boo_sd_scripts._sd_scripts  # noqa: F401  (must come before the sd-scripts imports)
from library import convrot_int8_kernels as ck

KERNELS = ("_int8_matmul_dequant_kernel", "_int8_matmul_dequant_per_row_kernel")


def _bucket(key: tuple) -> tuple:
    m = key[0]
    return (1 << max(int(m) - 1, 0).bit_length(), *key[1:]) if isinstance(m, int) else key


class _BucketedCache(dict):
    """Autotuner.cache whose first key element (m) is rounded up to a power of two."""

    def __contains__(self, key):
        return super().__contains__(_bucket(key))

    def __getitem__(self, key):
        return super().__getitem__(_bucket(key))

    def __setitem__(self, key, value):
        super().__setitem__(_bucket(key), value)


def bucket_autotune() -> int:
    """Patch the int8 GEMM autotuners in place. Returns how many were patched (0 when the kernels are not built)."""
    patched = 0
    for name in KERNELS:
        tuner = getattr(ck, name, None)
        if tuner is None or not hasattr(tuner, "cache") or list(getattr(tuner, "keys", []))[:1] != ["m"]:
            continue
        if not isinstance(tuner.cache, _BucketedCache):
            cache = _BucketedCache()
            for key, config in tuner.cache.items():
                cache[key] = config
            tuner.cache = cache
        patched += 1
    return patched
