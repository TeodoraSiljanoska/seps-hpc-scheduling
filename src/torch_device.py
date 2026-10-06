"""Pick best available PyTorch device (CUDA > MPS > CPU) for forecaster training."""

from __future__ import annotations

import torch


def get_training_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
