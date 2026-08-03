# Introduction

This classification system used DensNet-121 as the backbone architecture with AUC scores. 


# Implementation
The folder consists of the same python files as follows.

1. `model.py` : Implementation DensNet-121 classifier
2. `cxr_dataset.py`: CXR-14 dataset loader in PyTorch
3. `retrain.py`: to retrain DensNet-121 classification model for a given dataset
4. `eval_model` : to evaluate classification model during training and predictions
5. `classifier.py` : This file loads a pre-trained classification model, and classifies the images 
6. `bootstrap.py` : to run bootstrap classification

# Training
Edit images folders details in the `retrain.py` file, and then run this file.

To DensNet-121 classification model, it may take up to 30 minutes, and once training is finished use `classifier.py` to classify synthetic chest X-ray images, and real chest X-ray images
