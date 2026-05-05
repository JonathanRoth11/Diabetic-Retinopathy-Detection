# Evaluate a saved checkpoint on the test set
# Works for Single, Dual, and Quad setups — auto-detected from the checkpoint

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from tqdm import tqdm

import torch
from torch import amp
from torch.utils.data import DataLoader

import retina_common as rc


# --------------------------------------------------------------------
# Paths & hyperparameters
# --------------------------------------------------------------------

CHECKPOINT = "best_ckpt.pth"
CSV_PATH   = "/input/workingdataset/trainLabels_subset_5000.csv"
IMAGES_DIR = Path("/input/workingdataset/train_cropped_resized_filtered_subset5000")
BATCH_SIZE = 16
USE_TTA    = True


# --------------------------------------------------------------------
# Load checkpoint & detect setup
# --------------------------------------------------------------------

ckpt = torch.load(CHECKPOINT, map_location="cpu")

arch = ckpt["arch"]
# arch is a string for Single, a dict for Dual/Quad
is_single = isinstance(arch, str)
is_dual   = isinstance(arch, dict) and len(arch) == 2
is_quad   = isinstance(arch, dict) and len(arch) == 4

DATASET_MEAN = ckpt["dataset_mean"]
DATASET_STD  = ckpt["dataset_std"]
THRESHOLDS   = ckpt["thresholds"]

print(f"Checkpoint: {CHECKPOINT}")
print(f"Setup: {'Single' if is_single else 'Dual' if is_dual else 'Quad'}")
print(f"Epoch: {ckpt['epoch']}")
print(f"QWK tuned: {ckpt.get('qwk_tuned') or ckpt.get('metric_value'):.4f}")
print(f"Thresholds: {[round(t, 4) for t in THRESHOLDS]}\n")


# --------------------------------------------------------------------
# Data
# --------------------------------------------------------------------

_, test_df  = rc.load_and_split_dataframe(CSV_PATH, IMAGES_DIR, verbose=False)
_, eval_tf  = rc.build_transforms(DATASET_MEAN, DATASET_STD, img_size=(384, 384))
test_ds     = rc.RetinaDataset(test_df, IMAGES_DIR, transform=eval_tf)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
print(f"Test set: {len(test_ds)} images")


# --------------------------------------------------------------------
# Build models & load EMA weights
# --------------------------------------------------------------------

if is_single:
    device  = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model   = rc.build_efficientnet_b4(num_outputs=4).to(device)
    model.load_state_dict(ckpt["ema_state"])
    models  = [model]
    devices = [device]
    alphas  = [1.0]

elif is_dual:
    assert torch.cuda.device_count() >= 2, "Dual checkpoint requires 2 GPUs."
    DEV_B4, DEV_SWIN = torch.device("cuda:0"), torch.device("cuda:1")
    b4   = rc.build_efficientnet_b4(num_outputs=4).to(DEV_B4)
    swin = rc.build_swin_t(num_outputs=4).to(DEV_SWIN)
    b4.load_state_dict(ckpt["b4_state"])
    swin.load_state_dict(ckpt["swin_state"])
    models  = [b4,     swin    ]
    devices = [DEV_B4, DEV_SWIN]
    alpha   = ckpt.get("alpha", 0.5)
    alphas  = [alpha, 1 - alpha]

else: # Quad
    assert torch.cuda.device_count() >= 4, "Quad checkpoint requires 4 GPUs."
    DEVS = [torch.device(f"cuda:{i}") for i in range(4)]
    b4   = rc.build_efficientnet_b4(num_outputs=4).to(DEVS[0])
    swin = rc.build_swin_t(num_outputs=4).to(DEVS[1])
    cnx  = rc.build_convnext_b(num_outputs=4).to(DEVS[2])
    ev2  = rc.build_efficientnet_v2_m(num_outputs=4).to(DEVS[3])
    for m, name, dev in zip([b4, swin, cnx, ev2], ["b4", "swin", "cnx", "ev2"], DEVS):
        m.load_state_dict(ckpt[f"{name}_state"])
    models  = [b4,      swin,    cnx,     ev2    ]
    devices = DEVS
    alphas  = ckpt.get("alphas", [0.25, 0.25, 0.25, 0.25])

DEV_ENS = devices[0]  # combine logits here
for m in models:
    m.eval()

print(f"Loaded {len(models)} model(s), ensemble alphas: {alphas}")


# --------------------------------------------------------------------
# Evaluate
# --------------------------------------------------------------------

@torch.no_grad()
def evaluate(use_tta: bool = True) -> None:
    all_labels, all_scores = [], []

    for images, labels in tqdm(test_loader, desc="Evaluating"):
        if use_tta:
            logits_per_model = [rc.tta_logits(m, images, d) for m, d in zip(models, devices)]
        else:
            logits_per_model = []
            for m, d in zip(models, devices):
                with amp.autocast("cuda", dtype=torch.float16):
                    logits_per_model.append(m(images.to(d, non_blocking=True)).float())

        # Weighted ensemble on DEV_ENS
        logits_ens = sum(a * l.float().to(DEV_ENS) for a, l in zip(alphas, logits_per_model))

        scores = rc.logits_to_scores(logits_ens)
        all_labels.extend(labels.tolist())
        all_scores.extend(scores.tolist())

    all_scores = np.array(all_scores)

    # Apply saved thresholds (re-tuning here would be data leakage)
    preds_tuned = rc.apply_thresholds(all_scores, THRESHOLDS).tolist()

    qwk_tuned  = cohen_kappa_score(all_labels, preds_tuned, weights="quadratic")
    acc_tuned  = np.mean(np.array(preds_tuned) == np.array(all_labels))
    acc_cls    = rc.per_class_accuracy(all_labels, preds_tuned)

    print(f"\n{'='*50}")
    print(f"QWK (tuned thresholds): {qwk_tuned:.4f}")
    print(f"Overall accuracy: {acc_tuned:.4f}")
    print(f"Per-class accuracy: {[round(a, 3) for a in acc_cls]}")
    print(f"TTA: {'on' if use_tta else 'off'}")
    print(f"{'='*50}\n")

    cm = confusion_matrix(all_labels, preds_tuned)
    print(f"Confusion matrix (true rows * pred cols):\n{cm}\n")

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=range(5), yticklabels=range(5))
    ax.set_xlabel("Predicted (tuned)")
    ax.set_ylabel("Actual")
    ax.set_title(f"Test Set - {'Single' if is_single else 'Dual' if is_dual else 'Quad'}| QWK={qwk_tuned:.4f}")
    plt.tight_layout()
    plt.savefig("confusion_matrix_test.png", dpi=150)
    plt.show()
    print("Confusion matrix saved to confusion_matrix_test.png")


evaluate(use_tta=USE_TTA)
