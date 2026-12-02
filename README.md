# CycleGAN: Happy ↔ Sad Facial Expression Translation (FER-2013)

Course project (TP1), ESI Algeria.

## Description
PyTorch implementation of CycleGAN for unpaired image-to-image translation
between the Happy and Sad domains of FER-2013 (48x48 grayscale faces).

## Contents
- `TP01_CycleGAN_FER2013.ipynb`: full implementation (data loading,
  generators/discriminators, cycle-consistency training, results)

## Dataset
FER-2013, filtered to Happy and Sad only:
https://www.kaggle.com/datasets/msambare/fer2013/data

Expected structure:
dataSet/train/{happy,sad}, dataSet/test/{happy,sad}

## Setup
pip install torch torchvision albumentations tqdm matplotlib pillow
Edit `root_dir` and `CHECKPOINT_DIR` in the notebook (paths are set for Kaggle).

## Main settings
lr 2e-4, batch size 16, 50 epochs, lambda_cycle 10, 6 residual blocks, mixed precision.

