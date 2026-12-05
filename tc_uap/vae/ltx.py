"""LTX-2 / LTX-2.3 video VAE (via Lightricks' ``ltx-core``)."""
from __future__ import annotations

import torch

from .base import VideoVAE


class LTXVideoVAE(VideoVAE):
    name = "ltx"
    spatial_factor = 32
    temporal_factor = 8

    def __init__(self, model_path: str, device: str = "cuda",
                 dtype: torch.dtype = torch.bfloat16):
        from ltx_core.loader.single_gpu_model_builder import SingleGPUModelBuilder
        from ltx_core.model.video_vae import (
            VAE_DECODER_COMFY_KEYS_FILTER,
            VAE_ENCODER_COMFY_KEYS_FILTER,
            VideoDecoderConfigurator,
            VideoEncoderConfigurator,
        )

        device = torch.device(device)
        print(f"[vae=ltx] loading encoder/decoder from {model_path}")
        self.encoder = SingleGPUModelBuilder(
            model_path=model_path,
            model_class_configurator=VideoEncoderConfigurator,
            model_sd_ops=VAE_ENCODER_COMFY_KEYS_FILTER,
        ).build(device=device, dtype=dtype).eval()
        self.decoder = SingleGPUModelBuilder(
            model_path=model_path,
            model_class_configurator=VideoDecoderConfigurator,
            model_sd_ops=VAE_DECODER_COMFY_KEYS_FILTER,
        ).build(device=device, dtype=dtype).eval()
        for p in list(self.encoder.parameters()) + list(self.decoder.parameters()):
            p.requires_grad_(False)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = self.encoder(x)
        return z.float()

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = self.decoder(z.to(torch.bfloat16))
        return x.float()
