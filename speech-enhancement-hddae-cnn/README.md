# Speech Enhancement Using HDDAE and CNN Fusion

This repository contains a reproducible implementation of a two-stage ensemble speech enhancement system combining
Highway Denoising Autoencoders (HDDAE) and a CNN-based fusion network.

Technologies: Python, TensorFlow, SciPy, NumPy, Librosa, MATLAB (for PESQ/STOI & analysis)

## Repo structure

```
speech-enhancement-hddae-cnn/
├─ README.md
├─ requirements.txt
├─ .gitignore
├─ LICENSE
├─ Dockerfile
├─ configs/
│  ├─ hddae_cond1.yaml
│  └─ fusion.yaml
├─ python/
│  ├─ data_prep.py
│  ├─ features.py
│  ├─ utils.py
│  ├─ train_hddae.py
│  ├─ train_fusion.py
│  ├─ infer.py
│  └─ models/
│     ├─ hddae.py
│     └─ fusion_cnn.py
└─ matlab/
   ├─ eval_metrics.m
   └─ post_process.m
```

## Quick start

1. Create a Python virtual environment and install dependencies:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. Prepare data (place clean `.wav` files in `data/clean/` and RIRs in `data/rir/`) then run:

```bash
python python/data_prep.py --data_root ./data --out ./data/features
```

3. Train an HDDAE (example):

```bash
python python/train_hddae.py --config configs/hddae_cond1.yaml
```

4. Generate HDDAE outputs for fusion inputs, then train fusion CNN:

```bash
python python/train_fusion.py --config configs/fusion.yaml
```

5. Run inference and evaluate with MATLAB (PESQ/STOI):

```bash
python python/infer.py --models checkpoints/hddae_*.h5 --fusion checkpoints/fusion_cnn.h5 --out_dir ./enhanced/
```

Then run MATLAB `matlab/eval_metrics.m` with lists of clean and enhanced files.

## Notes

- This repository focuses on clarity and reproducibility. The code is intentionally straightforward; you can extend it with advanced losses, data augmentation, and distributed training.
- The MATLAB PESQ/STOI functions are not included for licensing reasons; add your local copies and toolboxes to `matlab/` or your MATLAB path.

