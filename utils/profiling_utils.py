import os
from contextlib import contextmanager

import torch


_NVTX_ENABLED = os.environ.get("ED3DGS_NVTX", "0").lower() in {"1", "true", "yes", "on"}


@contextmanager
def nvtx_range(message):
    """Emit an NVTX range only when profiling is explicitly enabled."""
    if not _NVTX_ENABLED:
        yield
        return

    torch.cuda.nvtx.range_push(message)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()
