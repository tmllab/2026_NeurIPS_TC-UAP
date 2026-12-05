"""Minimal video-VAE interface used by TC-UAP.

TC-UAP requires a differentiable encoder (and a decoder for evaluation).
To support a new video diffusion model, subclass :class:`VideoVAE` and
register it in ``tc_uap/vae/__init__.py``.
"""
from __future__ import annotations

import torch


class VideoVAE:
    """Wraps a 3D video VAE.

    Attributes:
        name: Identifier used in file names and logs.
        spatial_factor: Spatial downsampling factor r_h = r_w (paper Eq. 4).
            Input height and width must be divisible by it.
        temporal_factor: Temporal downsampling factor r_t (paper Eq. 4).
            A causal video VAE encodes the first frame on its own and every
            following group of r_t frames into one latent frame, so a clip of
            T frames gives (T - 1) / r_t + 1 latent frames and T must equal
            1 + r_t * k.
    """

    name: str = "base"
    spatial_factor: int = 1
    temporal_factor: int = 1

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """[B, 3, T, H, W] float in [-1, 1] -> latent (float32). Must be differentiable."""
        raise NotImplementedError

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Latent -> [B, 3, T, H, W] float32 in roughly [-1, 1]."""
        raise NotImplementedError

    def is_valid_len(self, n: int) -> bool:
        """Whether the VAE accepts a clip of n frames (n = 1 + r_t * k)."""
        return n >= 1 and (n - 1) % self.temporal_factor == 0
