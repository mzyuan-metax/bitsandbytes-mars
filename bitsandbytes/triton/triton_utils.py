import functools


@functools.lru_cache(None)
def is_triton_available():
    try:
        # torch>=2.2.0
        from torch.utils._triton import has_triton, has_triton_package

        return has_triton_package() and has_triton()
    except ImportError:
        try:
            from torch._inductor.utils import has_triton

            return has_triton()
        except Exception:
            # Mars HTHPCC adaptation: some torch builds (e.g. the hpcc stack)
            # cannot import torch._inductor.utils outside of a full compile
            # flow (lazy inductor config). Treat triton as unavailable so the
            # native kernels remain the only path instead of crashing import.
            return False
