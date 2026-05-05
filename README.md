# Diabetic Retinopathy Detection

Automated diabetic retinopathy (DR) grading from retinal fundus images on the Kaggle [EyePACS dataset](https://www.kaggle.com/competitions/diabetic-retinopathy-detection) (~88k images, 5 severity classes). The project progresses from a custom CNN baseline to a 4-model ensemble of pretrained backbones, reaching a **quadratic weighted kappa (QWK) of 0.837** on the held-out Kaggle test set — placing it close to the top of the original 2015 leaderboard.

This was a university group project (Eberhard Karls Universität Tübingen, 2025) by [Constantin Carl](https://github.com/ConstantinCarl), [Jonathan Roth](https://github.com/JonathanRoth11), and [Peter Thurner](https://github.com/Programmierpeet).

---

## Results

| Setup | Backbones | QWK (Test) | Accuracy | Training time |
|-------|-----------|:----------:|:--------:|:-------------:|
| Single             | EfficientNet-B4                                        | 0.821 | 81.5% |  4h 15m |
| Dual ensemble      | EfficientNet-B4 + Swin-T                               | 0.823 | 81.8% | 10h 40m |
| **Quad ensemble**  | **EfficientNet-B4 + Swin-T + ConvNeXt-B + EffNetV2-M** | **0.837** | **82.3%** | **18h 20m** |

**For context:** the 2015 Kaggle competition winner reached ~0.85 QWK, with 4th place at 0.837 and 3rd at 0.839. The current state of the art on this dataset is 0.901 (Chilukoti et al., 2024).

---

## Approach

The core challenge of this dataset is the combination of severe class imbalance (>70% of images are healthy) and the ordinal nature of the labels — confusing grade 0 with grade 4 is much worse than confusing grade 2 with grade 3. The pipeline addresses both:

**Preprocessing.** Each fundus image is fit to its retinal circle (largest connected component of bright pixels, radius set at the 95th percentile of distances from the centroid), cropped, padded, and high-boost filtered (Gaussian blur with σ=15, boost weight 4). The filter emphasizes vessels and small lesions. All images are resized to 384×384 before training.

**Class balancing.** A `WeightedRandomSampler` rebalances minority classes at the batch level without overcompensating. On-the-fly augmentation (color jitter, flips, rotations, small affine transforms) provides invariance to acquisition artifacts. Separately, `pos_weight` in the loss handles within-sample threshold imbalance from ordinal encoding.

**Ordinal regression.** Instead of 5-way softmax, the head predicts 4 binary thresholds (`y > 0`, `y > 1`, `y > 2`, `y > 3`) with `BCEWithLogitsLoss`, so the order of classes is explicitly encoded in the loss. The final grade is the count of thresholds exceeded. Decision boundaries are then tuned post-hoc on the validation split via coordinate descent to directly maximize QWK, initialized at label-aware quantiles of the score distribution so the starting point already reflects the class frequencies.

**Training stability.** Linear warmup (10% of steps) followed by cosine decay; AdamW with weight decay 1e-4; FP16 mixed precision via `GradScaler` with gradient clipping; an exponential moving average (decay 0.999) of the weights, used for evaluation and checkpointing; classification head bias initialized to logit priors from the training class distribution.

**Test-time augmentation.** 8 deterministic geometric augmentations (identity, hflip, vflip, three rotations, two flip+rotate compositions) averaged at inference time.

**Ensembling.** Each model trains on its own GPU. Logits are gathered on the primary GPU and combined by weighted average. CNN backbones (EfficientNet-B4, ConvNeXt-B, EffNetV2-M) capture local texture; Swin-T (Vision Transformer) captures global structure. Loss is the mean of per-model losses, allowing all backbones to be optimized jointly under one optimizer and LR schedule.

---

## Repository structure

```
.
├── retina_common.py              # Shared utilities (dataset, EMA, ordinal loss, TTA, threshold tuning, schedulers)
├── circle_crop_resize_filter_V2.ipynb   # Preprocessing pipeline (run once on the raw EyePACS images)
│
├── ownModel.py                   # Custom CNN baseline with CrossEntropyLoss
├── train_single.py               # EfficientNet-B4, 1 GPU
├── train_dual.py                 # EffNet-B4 + Swin-T, 2 GPUs
├── train_quad.py                 # EffNet-B4 + Swin-T + ConvNeXt-B + EffNetV2-M, 4 GPUs
├── evaluate.py                   # Test-set evaluation (auto-detects setup from checkpoint)
├── requirements.txt
└── images/
    ├── preprocessing_example.png # original vs. preprocessed fundus images
    └── quad_confusion_matrix.png # confusion matrix of the quad ensemble on the test set
```

---

## How to run

### 1. Setup

```bash
pip install -r requirements.txt
```

### 2. Preprocess images

Run `circle_crop_resize_filter_V2.ipynb` once on the raw EyePACS images. Output: 512×512 cropped, padded, high-boost filtered JPEGs.

### 3. Train

Each script has a config block at the top (paths, batch size, hyperparameters). Set those, then run:

```bash
python train_single.py    # 1 GPU
python train_dual.py      # 2 GPUs (cuda:0, cuda:1)
python train_quad.py      # 4 GPUs (cuda:0..cuda:3)
```

Each writes a checkpoint with EMA weights, dataset normalization stats, and the tuned thresholds.

### 4. Evaluate on the test set

Set `CHECKPOINT`, `CSV_PATH`, and `IMAGES_DIR` at the top of `evaluate.py`, then:

```bash
python evaluate.py
```

The script auto-detects the setup (Single / Dual / Quad) from the checkpoint, applies the saved thresholds, and prints QWK, per-class accuracy, and a confusion matrix.

---

## Visualizations

Preprocessing pipeline (left: original; right: circle-cropped + high-boost filtered):

<img src="images/preprocessing_example.png" width="400"/>

Confusion matrix on the held-out test set (Quad ensemble, row-normalized):

<img src="images/quad_confusion_matrix.png" width="400"/>

---

## Lessons learned

- **Validate your splits before trusting your numbers.** An early version of this project applied augmentation before the train/val split, which leaked near-duplicates across the split and inflated QWK to a meaningless 0.96 on a simple ResNet50. Catching this was a really important thing learned in the project.
- **Class 1 (mild DR) is genuinely hard.** Even the best ensemble reaches only ~30% recall on grade 1, since the visual difference from grade 0 is subtle and grade 1 examples are rare. Improving this is the most valuable open direction.
- **Threshold tuning is cheap and consistently improves QWK.** Decoding ordinal scores at fixed sigmoid 0.5 wastes performance because it ignores the actual score distribution.
- **Multi-GPU ensembling with one optimizer over all parameters works well.** The shared LR schedule and gradient clipping keep models in sync, and per-GPU model placement keeps each forward pass isolated.

---

## Future work

- Two-eyes-per-patient input (DR is usually bilateral, so combining both fundus images per patient should improve robustness; several top Kaggle competitors used this).
- More aggressive minority-class handling (generative augmentation specifically for grade 1).
- Test-set-balanced evaluation, since the original test set is dominated by grade 0 and overall accuracy is therefore inflated.
- Hyperparameter search at scale (the available compute limited this project to a small number of full training runs).

---

## References

- Original Kaggle competition: [Diabetic Retinopathy Detection (2015)](https://www.kaggle.com/competitions/diabetic-retinopathy-detection)
- Current SOTA: Chilukoti et al., *A reliable diabetic retinopathy grading via transfer learning and ensemble learning with quadratic weighted kappa metric*, BMC Medical Informatics and Decision Making, 2024
