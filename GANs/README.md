# Introduction

The reference for implementing PGGGAN generator and discriminator are taken from original PGGAN paper [Progressive Growing of GANs for Improved Quality, Stability, and Variation](https://arxiv.org/abs/1710.10196).
The four special features that make PGGAN generate high-resolution images are :

1) Progressive growing (of model and layers)
2) Minibatch standard deviation on Discriminator
3) Normalization with PixelNorm
4) Equalized Learning Rate 


# Implementation
This project has two folders namely PGGAN and cPGGAN for Progressive Growing of GANs, and conditional Progressive Growing of GANs respectively. The entire project has been implemented using PyTorch deep learning framework. Both folders consist of the same python files as follows.

1. `model.py` : implementation of generator, discriminator, and four special features of PGGAN.
2. `utils.py`: additional utility functions that are used in this project such as saving/loading checkpoints etc. 
3. `config.py` : PGGAN model configuration information 
4. `train.py` : to train PGGAN model
5. `predict_pggan.py` : to generate synthetic images

# Training
Since [ImageFolder](https://pytorch.org/vision/main/generated/torchvision.datasets.ImageFolder.html) is used as data loader, follow the respective data folder structure to load images for model training.

Now, Edit the `config.py` file to match the setup you want to use. Then run `train.py`

Training the PGGAN may take up to 28 hours, and once training is finished use `predict_pggan.py` to generate synthetic chest X-ray images
