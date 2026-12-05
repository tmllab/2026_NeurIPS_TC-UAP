"""Wan 2.1 / 2.2 video VAE (via diffusers ``AutoencoderKLWan``)."""
from __future__ import annotations

import torch

from .base import VideoVAE


class WanVideoVAE(VideoVAE):
    temporal_factor = 4

    def __init__(self, model_path: str, device: str = "cuda",
                 dtype: torch.dtype = torch.bfloat16):
        from diffusers import AutoencoderKLWan

        print(f"[vae=wan] loading VAE from {model_path} (subfolder='vae')")
        self.vae = AutoencoderKLWan.from_pretrained(
            model_path, subfolder="vae", torch_dtype=dtype,
        ).to(device).eval()
        for p in self.vae.parameters():
            p.requires_grad_(False)

        # Wan 2.2 (TI2V-5B) adds a 2x2 patchify on top of the 8x conv downsampling.
        patch_size = getattr(self.vae.config, "patch_size", None) or 1
        self.spatial_factor = 8 * patch_size
        self.name = "wan2.2" if patch_size > 1 else "wan2.1"
        print(f"  detected {self.name}: spatial={self.spatial_factor}, temporal={self.temporal_factor}")

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.vae.encode(x)
        # Use the posterior mode (not a sample) so the objective is deterministic.
        return out.latent_dist.mode().float()

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = self.vae.decode(z.to(torch.bfloat16)).sample
        return x.float()
