# GAN-based Synthetic Chest X-ray Generation for Training Lung Disease Classification Systems

Master's thesis project (Medical Engineering, Friedrich-Alexander-Universität Erlangen-Nürnberg) exploring whether GAN-generated synthetic chest X-ray images can substitute real chest X-ray images for training thoracic abnormality classification systems — addressing the data scarcity and privacy constraints common in medical imaging research.

**Author:** Ankitha Rama Krishna Reddy
**Advisors:** Kai Packhäuser, M.Sc.; Florian Thamm, M.Sc.; Prof. Dr.-Ing. Andreas Maier
**Lab:** Lehrstuhl für Mustererkennung (Pattern Recognition Lab), Department Informatik, FAU Erlangen-Nürnberg

## Overview

Public medical imaging datasets are limited by patient data privacy and security constraints, which restricts the scale of data available to train intelligent diagnostic systems. This project investigates generating synthetic chest X-ray images with deep learning as a way around that bottleneck, and evaluates how well those synthetic images hold up as training data for a real diagnostic task.

The pipeline:
1. Explore, reduce, and analyze the NIH ChestX-ray14 dataset.
2. Train several GAN architectures to generate realistic synthetic chest X-rays.
3. Evaluate the realism of the generated images using the Fréchet Inception Distance (FID).
4. Train a DenseNet121-based thoracic abnormality classifier on **real** chest X-rays and evaluate it.
5. Train the same classifier architecture on **synthetic** chest X-rays and evaluate it.
6. Compare AUC scores between the real-trained and synthetic-trained classifiers.

### Key results
- Best FID score of **34.80** achieved across all abnormality classes for the generated synthetic chest X-rays.
- The DenseNet121 classifier trained on synthetic X-rays achieved an acceptable deviation in AUC compared to the classifier trained on real X-rays — indicating synthetic data can meaningfully substitute for real data in this setting.

## Architectures explored

- **cGAN** (Conditional GAN)
- **ACGAN** (Auxiliary Classifier GAN)
- **PGGAN** (Progressive Growing GAN)
- **cPGGAN** (Conditional Progressive Growing GAN) — the primary architecture used for the final pipeline, trained up to 512×512 resolution
- **U-Net** — referenced architecture for image-to-image comparisons
- **DenseNet121** — thoracic abnormality classification system

## Dataset

[NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC) — a large public dataset of frontal-view chest X-rays labeled for 14 thoracic disease categories. Data reduction and analysis steps are described in the thesis and should be applied before training.

> Note: the dataset itself is not included in this repository. Download it separately from the source above.

## Repository structure

```
.
├── Abnormality_Classification_Network/   # DenseNet121-based thoracic abnormality classifier
├── FID/                                  # Fréchet Inception Distance computation
│                                          # (adapted from github.com/mseitzer/pytorch-fid)
├── GANs/                                 # PGGAN and Conditional PGGAN implementations
└── docs/
```

Each subfolder has its own `README.md` with implementation-specific details.

## Steps to reproduce

1. Download the ChestX-ray14 dataset and apply the data reduction techniques described in the thesis.
2. Train the cPGGAN network up to 512×512 resolution, generating synthetic chest X-ray images such that the number of samples per label matches the ChestX-ray14 dataset.
3. Calculate FID scores between the generated synthetic images and the real chest X-ray dataset (see `FID/`).
4. Train the abnormality classification network (see `Abnormality_Classification_Network/`) separately on the real and synthetic datasets, and compare AUC scores.

## Evaluation methods

- **FID (Fréchet Inception Distance)** — measures realism/similarity of generated images to real images. See the [original FID paper](https://arxiv.org/abs/1706.08500).
- **AUC-ROC** — used to compare classifier performance between real-data-trained and synthetic-data-trained models.

## Citation

If you use this work, please cite:

```
Ankitha Rama Krishna Reddy, "GAN-based Synthetic Chest X-ray Generation for
Training Lung Disease Classification Systems," Master's Thesis,
Friedrich-Alexander-Universität Erlangen-Nürnberg, 2022.
```

## Acknowledgements

This work was carried out at the Pattern Recognition Lab (Informatik 5), FAU Erlangen-Nürnberg, under the supervision of Kai Packhäuser, Florian Thamm, and Prof. Dr.-Ing. Andreas Maier. FID computation adapted from [mseitzer/pytorch-fid](https://github.com/mseitzer/pytorch-fid).

## License

MIT License

Copyright (c) 2026 Ankitha-Reddy

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
