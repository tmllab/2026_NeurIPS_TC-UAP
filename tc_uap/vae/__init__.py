"""Video VAE backends.

To add a backend, subclass :class:`VideoVAE`, add its default checkpoint path to
``DEFAULT_MODEL_PATHS`` and a branch to :func:`load_vae`.
"""
from __future__ import annotations

import torch

from .base import VideoVAE

# Checkpoint used when --model_path is not given (the download locations in the README).
DEFAULT_MODEL_PATHS = {
    "ltx": "checkpoints/ltx-2.3-22b-dev.safetensors",
    "wan": "checkpoints/Wan2.2-TI2V-5B-Diffusers",
}

BACKENDS = tuple(DEFAULT_MODEL_PATHS)


def load_vae(backend: str, model_path: str | None = None,
             device: str = "cuda", dtype: torch.dtype = torch.bfloat16) -> VideoVAE:
    backend = backend.lower()
    if backend not in DEFAULT_MODEL_PATHS:
        raise ValueError(f"Unknown backend {backend!r}; choose from {BACKENDS}")
    model_path = model_path or DEFAULT_MODEL_PATHS[backend]
    if backend == "ltx":
        from .ltx import LTXVideoVAE
        return LTXVideoVAE(model_path, device, dtype)
    from .wan import WanVideoVAE
    return WanVideoVAE(model_path, device, dtype)


__all__ = ["BACKENDS", "DEFAULT_MODEL_PATHS", "VideoVAE", "load_vae"]
