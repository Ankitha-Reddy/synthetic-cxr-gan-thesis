# Abnormality Classification Network

Thoracic abnormality classification system used to compare model performance when trained on **real** vs. **synthetic** chest X-ray images. Backbone architecture is **DenseNet-121** (via `torchvision.models`, ImageNet-pretrained, fine-tuned on chest X-ray data), predicting 14 thoracic disease labels and evaluated with per-label AUC.

Built on top of the [reproduce-chexnet](https://github.com/jrzech/reproduce-chexnet) framework.

## Predicted labels

```
Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass, Nodule, Pneumonia,
Pneumothorax, Consolidation, Edema, Emphysema, Fibrosis,
Pleural_Thickening, Hernia
```

## Files

| File | Purpose |
|---|---|
| `cxr_dataset.py` | PyTorch `Dataset` class for loading CXR-14 images and labels from a CSV, with `train`/`val`/`test` fold filtering and optional single-finding filtering |
| `model.py` | DenseNet-121 model definition and training loop (`train_cnn`, `train_model`), including checkpointing and per-epoch loss logging |
| `retrain.py` | Entry point to fine-tune DenseNet-121 on a given image/label dataset — set your paths here and run |
| `eval_model.py` | Runs the trained model on the test fold and computes per-label AUC |
| `classifier.py` | Loads a saved checkpoint and runs inference on a folder of images (no ground-truth labels required) — used to classify synthetic or unlabeled real images |
| `bootstrap.py` | Bootstrapped AUC estimation (400 resamples by default) with 95% confidence intervals, for statistical comparison between real- and synthetic-trained models |

## Requirements

- Python 3
- PyTorch + torchvision
- pandas, numpy, scikit-learn, scipy
- PIL (Pillow)
- CUDA-capable GPU (training and inference assume `.cuda()` throughout — CPU is not supported as-is)

## Setup

Before running anything, update the hardcoded paths in each file to match your environment:
- `retrain.py`: `PATH_TO_IMAGES`, `CSV_FILE`
- `classifier.py`: `PATH_TO_IMAGES`, checkpoint path
- `eval_model.py`: `PATH_TO_IMAGES`, checkpoint path (in the `__main__` block)
- `bootstrap.py`: `path_to_images`, `path_to_labels`, checkpoint path

> These currently point to an HPC cluster path structure (`/home/vault/...`, `/home/woody/...`) specific to the original training environment — replace with your own local or cluster paths.

Expected CSV label file: one row per image, with an `Image_Index` column, a `fold` column (`train`/`val`/`test`), and one binary column per label above.

## Training

1. Set `PATH_TO_IMAGES` and `CSV_FILE` in `retrain.py`.
2. Run:
   ```bash
   python retrain.py
   ```
3. Training runs up to 100 epochs (early-stops after 3 epochs with no val-loss improvement) and typically takes on the order of 30 minutes on a single GPU, depending on dataset size. The best checkpoint is saved automatically during training.

## Evaluation & inference

- **Evaluate on the labeled test fold** (computes AUC per label):
  ```bash
  python eval_model.py
  ```
- **Classify a folder of images** without ground-truth labels (e.g. synthetic images):
  ```bash
  python classifier.py
  ```
- **Bootstrapped AUC with confidence intervals** (for comparing real-trained vs. synthetic-trained models):
  ```bash
  python bootstrap.py
  ```

## Notes

- Both `model.py`'s training checkpoint path and several output CSV paths are currently hardcoded — consider parameterizing these (e.g. via `argparse` or a config file) if you plan to reuse this across multiple experiments or share the repo publicly.
- `classifier.py` and `bootstrap.py` assign dummy zero labels to unlabeled images purely to reuse the same `Dataset`/`DataLoader` plumbing as the labeled pipeline — the zero labels themselves aren't used for anything meaningful in classification-only mode.
