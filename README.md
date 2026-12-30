# CycleGAN: Happy ↔ Sad Faces

**Changes a face from happy to sad, and back, without needing paired photos.**

## Approach

- **Two generators** (with residual blocks), one for each direction
- **Two PatchGAN discriminators** that judge if images look real
- **Cycle-consistency loss**, so a face translated there and back stays the same face

## Data

The happy and sad images from [FER-2013](https://www.kaggle.com/datasets/msambare/fer2013/data).

## Tech stack

Python · PyTorch · Albumentations · Kaggle GPU

## Run it

Open `TP01_CycleGAN_FER2013.ipynb` on Kaggle, add the dataset, update the data paths and run all cells.

This is an academic lab project. Results are evaluated visually.
