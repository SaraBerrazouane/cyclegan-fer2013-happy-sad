# CycleGAN : Happy ↔ Sad Facial Expression Translation

A PyTorch implementation of **CycleGAN for unpaired image-to-image translation**, exploring facial expression transformation between the Happy and Sad classes of the FER-2013 dataset.

This course project was developed as part of TP1 at ESI Algeria.

## Overview

The objective is to learn mappings between two facial expression domains:

- **Happy → Sad:** Transform images of happy facial expressions into sad expressions.
- **Sad → Happy:** Transform images of sad facial expressions into happy expressions.

Unlike paired image translation, CycleGAN does not require corresponding input and target images. Instead, it learns from two independent image domains using adversarial and cycle-consistency objectives.

## Model Architecture

The implementation includes:

- Two generators learning transformations between the Happy and Sad domains.
- Two discriminators distinguishing real images from generated images.
- Residual blocks in the generator architecture.
- Adversarial loss for realistic image generation.
- Cycle-consistency loss to preserve image content across forward and reverse transformations.

### Main Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Dataset | FER-2013 |
| Image dimensions | 48 × 48 |
| Image channels | 1 (grayscale) |
| Learning rate | 0.0002 |
| Batch size | 16 |
| Epochs | 50 |
| Residual blocks | 6 |
| Cycle-consistency weight | 10 |
| Mixed precision | Enabled |

## Dataset

The project uses the [FER-2013 dataset](https://www.kaggle.com/datasets/msambare/fer2013/data), filtered to retain only the Happy and Sad expression categories.

The expected directory structure is:

```text
dataSet/
├── train/
│   ├── happy/
│   └── sad/
└── test/
    ├── happy/
    └── sad/
```

The dataset is not included in this repository. Download it separately and organize the images according to the structure above.

## Project Contents

| File | Description |
|---|---|
| `TP01_CycleGAN_FER2013.ipynb` | Complete implementation, including data loading, model definitions, training, and result visualization. |

## Installation and Usage

Clone the repository:

```bash
git clone https://github.com/SaraBerrazouane/cyclegan-fer2013-facial-expression-translation.git
cd cyclegan-fer2013-facial-expression-translation
```

Install the dependencies:

```bash
pip install torch torchvision albumentations tqdm matplotlib pillow
```

Download and organize the FER-2013 dataset using the directory structure described above.

Open the notebook:

```bash
jupyter notebook TP01_CycleGAN_FER2013.ipynb
```

Before running it, update `root_dir` and `CHECKPOINT_DIR` to match your local dataset and checkpoint directories. The notebook paths are initially configured for Kaggle.

## Technologies

- Python
- PyTorch
- Torchvision
- Albumentations
- CycleGAN
- Generative Adversarial Networks (GANs)
- Matplotlib
- Jupyter Notebook
