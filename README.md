<div align="center">

# TC-UAP: Towards Video Protection Against Generative AI

**NeurIPS 2026**

[![arXiv](https://img.shields.io/badge/arXiv-2607.13336-BA787A)](https://arxiv.org/abs/2607.13336)
[![Project Page](https://img.shields.io/badge/Project-Page-BA7C5C)](https://saythe17.github.io/TC-UAP/)
[![Poster PDF](https://img.shields.io/badge/Poster-PDF-9880B1)](https://neurips.cc/media/PosterPDFs/NeurIPS%202026/153298.png)
[![Competition@ECCV 2026](https://img.shields.io/badge/Competition-%40ECCV%202026-6C8BAE)](https://lifegenip.cc/competition)

</div>

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="TC-UAP protects videos against tuning-based and reference-based customization">
</p>

## 📰 News

- **[2026-09]** <samp>TC-UAP</samp> has been accepted to
  [NeurIPS 2026](https://neurips.cc/virtual/2026/loc/sydney/poster/153298).
- **[2026-06]** This work provides the research basis of the
  [LifeGenIP Competition: Unlearnable Videos against Diffusion-based Customization](https://lifegenip.cc/competition),
  held with the [LifeGenIP Workshop](https://lifegenip.cc) at ECCV 2026.

## 📝 TODO

- [ ] Evaluation code for tuning-based (LoRA) and reference-based (I2V) customization, including video generation and identity metrics
- [ ] Data preprocessing scripts for TalkVid, HDTF, CelebV-HQ

## 🔧 Installation

```bash
git clone https://github.com/tmllab/2026_NeurIPS_TC-UAP.git
cd 2026_NeurIPS_TC-UAP

conda create --name tc_uap -y python=3.11
conda activate tc_uap

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[ltx]"
```

## 📦 Model Preparation

Download the video VAE of each target model to `checkpoints/`. Use `--model_path` for a custom location.

**LTX-2.3**

```bash
huggingface-cli download Lightricks/LTX-2.3 ltx-2.3-22b-dev.safetensors --local-dir checkpoints
```

**Wan2.2-TI2V-5B**

```bash
huggingface-cli download Wan-AI/Wan2.2-TI2V-5B-Diffusers --include "vae/*" \
    --local-dir checkpoints/Wan2.2-TI2V-5B-Diffusers
```

**Adding another video VAE.** Implement a subclass of [`VideoVAE`](tc_uap/vae/base.py), following the example in [`wan.py`](tc_uap/vae/wan.py).

## 🚀 Usage

**0. Data Preparation.** Split the clips of each identity into a training set and a test set.

```text
data/id01/
├── train/    # clips to optimize the UAP
└── test/     # clips to apply protection
```

**1. Train** an identity-level <samp>TC-UAP</samp> on the training clips, saved to `outputs/id01/tc_uap.pt`.

```bash
python -m tc_uap.train --video_dir data/id01/train --vae ltx
```

**2. Protect** the test clips. Videos are written as lossless mp4.

```bash
python -m tc_uap.apply --uap outputs/id01/tc_uap.pt --video_dir data/id01/test
```

**3. Evaluate** the VAE reconstruction of the protected clips.

```bash
python -m tc_uap.eval_vae --uap outputs/id01/tc_uap.pt --video_dir data/id01/test --vae ltx
```

The full pipeline is provided in [run.sh](run.sh):

```bash
bash run.sh
```

## 📄 Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{huang2026tcuap,
  title     = {{TC-UAP}: Towards Video Protection Against Generative {AI}},
  author    = {Huang, Yuxin and Gong, Mingming and Wang, Wanyu and Zhang, Jing and Liu, Tongliang},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```
