"""VAE-level evaluation of a UAP on held-out videos.

For each test clip (its first 121 frames), the clean and the protected clip are
encoded and decoded by the video VAE and compared with the clean clip (PSNR / SSIM / LPIPS):

  * ``video``   all frames, the input of tuning-based customization (Table 1)
  * ``frame0``  the first frame, the conditioning frame of reference-based customization (Table 1)

The same is reported after each unseen temporal attack (box, Gaussian and low-pass filter, Table 3).
Identity metrics on generated videos (FDFR, ISM) are computed with the LifeGenIP evaluation suite:
https://github.com/tmllab/ECCV26_LifeGenIP_starting_kit

Example:
    python -m tc_uap.eval_vae --uap outputs/id01/tc_uap.pt --video_dir data/id01/test --vae ltx

The metrics are saved to ``vae_metrics.json`` next to the UAP file unless ``--output`` is given.
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from .data import list_videos, read_video, to_tensor
from .temporal_attacks import UNSEEN_ATTACKS
from .uap import load_uap, protect
from .vae import BACKENDS, load_vae

NUM_FRAMES = 121  # a valid length for LTX (1 + 8k) and Wan (1 + 4k)


class FrameMetrics:
    """PSNR / SSIM / LPIPS between two [T, C, H, W] videos in [0, 1], accumulated over frames."""

    def __init__(self, device: str = "cuda"):
        from torchmetrics.image import (
            LearnedPerceptualImagePatchSimilarity,
            PeakSignalNoiseRatio,
            StructuralSimilarityIndexMeasure,
        )
        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
        self.lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex").to(device)
        self.device = device

    @torch.no_grad()
    def __call__(self, pred: torch.Tensor, target: torch.Tensor, chunk: int = 16) -> dict:
        for m in (self.psnr, self.ssim, self.lpips):
            m.reset()
        for s in range(0, pred.shape[0], chunk):
            p, t = pred[s:s + chunk].to(self.device), target[s:s + chunk].to(self.device)
            self.psnr.update(p, t)
            self.ssim.update(p, t)
            self.lpips.update(p * 2 - 1, t * 2 - 1)
        return {"psnr": float(self.psnr.compute()), "ssim": float(self.ssim.compute()),
                "lpips": float(self.lpips.compute())}


def _frames01(x: torch.Tensor) -> torch.Tensor:
    """[1, C, T, H, W] in [-1, 1] -> [T, C, H, W] in [0, 1] on CPU."""
    return ((x.float() / 2 + 0.5).clamp(0, 1))[0].permute(1, 0, 2, 3).contiguous().cpu()


def _mean(rows: list):
    """Average nested dicts of floats that share one structure."""
    if isinstance(rows[0], dict):
        return {k: _mean([r[k] for r in rows]) for k in rows[0]}
    return sum(rows) / len(rows)


@torch.no_grad()
def evaluate_clip(vae, metrics: FrameMetrics, x: torch.Tensor, delta: torch.Tensor) -> dict:
    """VAE reconstruction metrics of the clean and protected clip, with and without attacks."""
    def recon(clean: torch.Tensor, protected: torch.Tensor) -> dict:
        ref = _frames01(clean)
        out = {}
        for key, inp in (("clean", clean), ("protected", protected)):
            rec = _frames01(vae.decode(vae.encode(inp)))
            out[key] = {"video": metrics(rec, ref), "frame0": metrics(rec[:1], ref[:1])}
        return out

    x_adv = protect(x, delta)
    result = {"no_attack": recon(x, x_adv)}
    for name, atk in UNSEEN_ATTACKS.items():
        result[name] = recon(atk(x), atk(x_adv))
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="VAE-level evaluation of a UAP")
    p.add_argument("--uap", required=True)
    p.add_argument("--video_dir", required=True, help="Folder with the clean test clips")
    p.add_argument("--vae", default="ltx", choices=BACKENDS)
    p.add_argument("--model_path", default=None,
                   help="VAE checkpoint (default: the README download location for --vae)")
    p.add_argument("--output", default=None,
                   help="Output JSON path (default: vae_metrics.json next to the UAP file)")
    args = p.parse_args()
    args.output = args.output or os.path.join(os.path.dirname(args.uap), "vae_metrics.json")

    vae = load_vae(args.vae, args.model_path)
    delta = load_uap(args.uap)
    metrics = FrameMetrics()

    per_video = {}
    for path in list_videos(args.video_dir):
        name = os.path.basename(path)
        frames, _ = read_video(path, vae.spatial_factor, max_frames=NUM_FRAMES)
        if frames.shape[0] < NUM_FRAMES:
            print(f"  [skip] {name}: {frames.shape[0]} < {NUM_FRAMES} frames")
            continue
        r = per_video[name] = evaluate_clip(vae, metrics, to_tensor(frames, "cuda"), delta)
        print(f"  {name}: recon PSNR clean={r['no_attack']['clean']['video']['psnr']:.2f} "
              f"protected={r['no_attack']['protected']['video']['psnr']:.2f}")
        torch.cuda.empty_cache()
    if not per_video:
        raise SystemExit("No clip was evaluated")

    mean = _mean(list(per_video.values()))
    report = {"meta": {"uap": args.uap, "vae": vae.name, "num_frames": NUM_FRAMES,
                       "videos": list(per_video)},
              "mean": mean, "per_video": per_video}
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)

    print("[eval] mean reconstruction of protected clips (PSNR / SSIM / LPIPS):")
    for setting, r in mean.items():
        v, f0 = r["protected"]["video"], r["protected"]["frame0"]
        print(f"  {setting:<10s} video {v['psnr']:.2f} / {v['ssim']:.3f} / {v['lpips']:.3f}   "
              f"frame0 {f0['psnr']:.2f} / {f0['ssim']:.3f} / {f0['lpips']:.3f}")
    print(f"[eval] wrote {args.output}")


if __name__ == "__main__":
    main()
