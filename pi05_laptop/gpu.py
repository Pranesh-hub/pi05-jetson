"""Waiting for the GPU, and how much memory is left."""
import platform
import time

import torch

JETSON = platform.machine() == "aarch64"


def doze(event):
    """Wait for the GPU asleep. On the Jetson, CPU and GPU share one current limit: a CPU core that waits awake (synchronize, .cpu(), a full queue) makes the
    GPU brake, 191 instead of 179 ms per answer. A laptop has no such limit, there the plain way is quicker."""
    if not JETSON:
        event.synchronize(); return
    while not event.query():
        time.sleep(1e-4)


def memory() -> str:
    free, total = torch.cuda.mem_get_info()
    return f"{torch.cuda.memory_reserved() / 2**30:.2f} GB used by PyTorch, {free / 2**30:.2f} of {total / 2**30:.2f} GB free"
