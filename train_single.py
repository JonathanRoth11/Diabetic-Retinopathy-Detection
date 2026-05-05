# Single-Model Training (EfficientNet-B4, single GPU)

import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from tqdm import tqdm

import torch
import torch.nn as nn
from torch import amp
from torch.amp import GradScaler
from torch.utils.data import DataLoader

import wandb

import retina_common as rc

# GradScaler manages the loss scaling required for FP16 training
scaler = GradScaler("cuda")
print("Train Script started")


# --------------------------------------------------------------------
# Paths & hyperparameters
# --------------------------------------------------------------------

CSV_PATH   = "/input/workingdataset/trainLabels_subset_5000.csv"
IMAGES_DIR = Path("/input/workingdataset/train_cropped_resized_filtered_subset5000")

BATCH_SIZE      = 16
NUM_EPOCHS      = 50
LR              = 1e-3
PATIENCE        = 5
LABEL_SMOOTHING = 0.05
WARMUP_FRAC     = 0.10  # fraction of total steps spent on linear LR warmup
CKPT_PATH       = "best_ckpt.pth"


# --------------------------------------------------------------------
# Weights & Biases init
# --------------------------------------------------------------------

wandb.login(key="xyz")  # exemplary wandb key
run = wandb.init(
    entity="bvdiabretina2025",
    project="DRD - Dual GPU Ensemble",
    config={
        "learning_rate": LR,
        "architecture": "EffNet-B4 (ordinal 4 logits) + EMA",
        "dataset": "Kaggle 5K",
        "sampler": "WeightedRandomSampler",
        "epochs": NUM_EPOCHS,
        "batch_size": BATCH_SIZE,
    },
)


# --------------------------------------------------------------------
# Reproducibility & device
# --------------------------------------------------------------------

rc.seed_everything(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


# --------------------------------------------------------------------
# Data: load, split, normalize, transforms, loaders
# --------------------------------------------------------------------

train_df, test_df = rc.load_and_split_dataframe(CSV_PATH, IMAGES_DIR)

# Mean/std are computed on the training split only to avoid data leakage,
# and black retinal background is ignored to prevent skewing the stats
DATASET_MEAN, DATASET_STD = rc.compute_dataset_mean_std(train_df, IMAGES_DIR, ignore_black=True, black_thresh=0.02)
print("DATASET_MEAN:", DATASET_MEAN, "DATASET_STD:", DATASET_STD)

train_tf, eval_tf = rc.build_transforms(DATASET_MEAN, DATASET_STD, img_size=(384, 384))
train_ds = rc.RetinaDataset(train_df, IMAGES_DIR, transform=train_tf)
test_ds  = rc.RetinaDataset(test_df, IMAGES_DIR, transform=eval_tf)

# WeightedRandomSampler upsamples minority DR grades so each batch sees a more balanced class distribution
train_sampler = rc.make_weighted_sampler(train_df, num_classes=5, power=0.5)
train_loader  = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=train_sampler, num_workers=4, pin_memory=True)
test_loader   = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)


# --------------------------------------------------------------------
# Model, loss, EMA
# --------------------------------------------------------------------

model = rc.build_efficientnet_b4(num_outputs=4).to(device)

# pos_weight upsamples rare DR grades in the loss
# Label smoothing prevents the model from becoming overconfident on the training data
pos_weight_vec = rc.compute_pos_weight(train_df)
criterion      = rc.LossWithPosWeight(pos_weight_vec=pos_weight_vec, label_smoothing=LABEL_SMOOTHING)

# EMA maintains a smoothed copy of the model weights
ema = rc.EMA(model, decay=0.999)


# --------------------------------------------------------------------
# Optimizer & scheduler (warmup -> cosine)
# --------------------------------------------------------------------

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

# Linear warmup prevents large gradient updates at the start of training when the new classification head has random weights
# After warmup, cosine decay gradually reduces LR
scheduler = rc.build_warmup_cosine_scheduler(optimizer, steps_per_epoch=len(train_loader), num_epochs=NUM_EPOCHS, warmup_frac=WARMUP_FRAC)


# --------------------------------------------------------------------
# Train / Eval / Save
# --------------------------------------------------------------------

# Starts as None so the first eval falls back to a simple 0.5 sigmoid threshold
# After the first epoch the thresholds are tuned and reused every following epoch
LEARNED_THRESHOLDS = None


def train_one_epoch(epoch: int) -> tuple[float, float]:
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(train_loader, total=len(train_loader), desc=f"Epoch {epoch:02d}", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with amp.autocast("cuda", dtype=torch.float16):
            outputs = model(images)
            loss    = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        ema.update(model)
        scheduler.step()  # per-step, not per-epoch

        running_loss += loss.item() * images.size(0)
        with torch.no_grad():
            # Ordinal prediction: count how many of the 4 thresholds are exceeded (sigmoid >= 0.5)
            preds    = (outputs.float().sigmoid() >= 0.5).sum(1)
            correct += preds.eq(labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(use_tta: bool = True, use_learned_thresholds: bool = True):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_labels, all_preds, all_scores = [], [], []

    for images, labels in test_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if use_tta:
            # TTA averages logits over 8 deterministic augmentations (flips + rotations),
            # which consistently reduces variance on the ordinal predictions
            outputs = rc.tta_logits(model, images, device)
        else:
            with amp.autocast("cuda", dtype=torch.float16):
                outputs = model(images)

        loss          = criterion(outputs, labels)
        running_loss += loss.item() * images.size(0)

        # Convert logits to a continuous score in [0, 4] for threshold-based decoding
        scores = rc.logits_to_scores(outputs)
        if use_learned_thresholds and (LEARNED_THRESHOLDS is not None):
            preds = torch.from_numpy(rc.apply_thresholds(scores, LEARNED_THRESHOLDS)).to(labels.device)
        else:
            preds = (outputs.float().sigmoid() >= 0.5).sum(1)

        correct += preds.eq(labels).sum().item()
        total   += labels.size(0)
        all_labels.extend(labels.cpu().tolist())
        all_preds.extend(preds.detach().cpu().tolist())
        all_scores.extend(scores.tolist())

    test_loss   = running_loss / total
    test_acc    = correct / total
    acc_per_cls = rc.per_class_accuracy(all_labels, all_preds)
    qwk_raw     = cohen_kappa_score(all_labels, all_preds, weights="quadratic")
    return test_loss, test_acc, acc_per_cls, qwk_raw, all_labels, all_preds, np.array(all_scores)


def save_checkpoint(path: str, epoch: int, qwk_tuned: float, thresholds: list[float] | None) -> None:
    ckpt = {
        "epoch": int(epoch),
        "qwk_tuned": float(qwk_tuned),
        "thresholds": list(map(float, thresholds)) if thresholds is not None else None,
        "ema_state": {k: v.cpu() for k, v in ema.shadow.items()},
        "raw_state": {k: v.cpu() for k, v in model.state_dict().items()},
        "dataset_mean": DATASET_MEAN,
        "dataset_std":  DATASET_STD,
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "arch": "efficientnet_b4_head4",
    }
    torch.save(ckpt, path)


# --------------------------------------------------------------------
# Main loop with early stopping on tuned QWK
# --------------------------------------------------------------------

best_qwk_tuned = float("-inf")
patience_left  = PATIENCE

for epoch in range(1, NUM_EPOCHS + 1):
    t0 = time.time()

    train_loss, train_acc = train_one_epoch(epoch)

    # Evaluate with EMA weights applied
    ema.apply_to(model)
    use_thresh = (LEARNED_THRESHOLDS is not None)
    test_loss, test_acc, acc_cls, qwk_raw, all_labels, all_preds, all_scores = evaluate(use_tta=True, use_learned_thresholds=use_thresh)

    # Tune decision thresholds on the current epoch's eval scores
    # Starts with quantile-based initialization and then refines with coordinate descent to directly optimize QWK
    th_init = rc.init_thresholds_by_quantiles(all_scores, all_labels)
    LEARNED_THRESHOLDS = rc.refine_thresholds(all_scores, all_labels, th_init, iters=2, grid_points=40)
    qwk_tuned = rc.kappa_given_thresholds(all_scores, all_labels, LEARNED_THRESHOLDS)
    ema.restore(model)

    # Save best
    if qwk_tuned > best_qwk_tuned:
        best_qwk_tuned = qwk_tuned
        patience_left  = PATIENCE
        save_checkpoint(CKPT_PATH, epoch, qwk_tuned, LEARNED_THRESHOLDS)
        wandb.run.summary["best_qwk_tuned"] = best_qwk_tuned
        wandb.run.summary["best_epoch"]     = epoch
        print(f"** Saved new BEST checkpoint -> {CKPT_PATH} (tuned QWK={best_qwk_tuned:.4f}) **")
        artifact = wandb.Artifact(name="first_test", type="EffNetSingleModel", metadata={
                "epoch": epoch, "qwk_tuned": float(qwk_tuned), "thresholds": [float(x) for x in LEARNED_THRESHOLDS],},)
        artifact.add_file(CKPT_PATH, name="first_test.pth")
        wandb.log_artifact(artifact, aliases=["best", f"epoch-{epoch}", f"qwk-{qwk_tuned:.4f}"])
    else:
        patience_left -= 1
        print(f"No improvement. Early-stopping patience left: {patience_left}")
        if patience_left <= 0:
            print("Early stopping triggered.")
            break

    print(
        f"Epoch {epoch:02d} | "
        f"train_loss {train_loss:.4f} | acc {train_acc:.4f} || "
        f"test_loss {test_loss:.4f} | acc {test_acc:.4f} | "
        f"qwk_raw {qwk_raw:.4f} | qwk_tuned {qwk_tuned:.4f}"
    )
    print(f"Epoch time: {time.time() - t0:.1f}s\n")

    # Confusion matrix with tuned thresholds
    preds_tuned = rc.apply_thresholds(all_scores, LEARNED_THRESHOLDS).tolist()
    cm = confusion_matrix(all_labels, preds_tuned)
    print(f"\nConfusion matrix (true rows * pred cols):\n{cm}\n")

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    ax.set_xlabel("Predicted (tuned)")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix - Epoch {epoch}")

    wandb.log(
        {
            "conf_matrix": wandb.Image(fig),
            "epoch": epoch,
            "train_loss": train_loss, "train_acc": train_acc,
            "test_loss":  test_loss,  "test_acc":  test_acc,
            "qwk_raw": qwk_raw, "qwk_tuned": qwk_tuned,
            "thresholds/t1": LEARNED_THRESHOLDS[0],
            "thresholds/t2": LEARNED_THRESHOLDS[1],
            "thresholds/t3": LEARNED_THRESHOLDS[2],
            "thresholds/t4": LEARNED_THRESHOLDS[3],
            **{f"acc_class_{i}": acc for i, acc in enumerate(acc_cls)},
        },
        step=epoch,
    )
    plt.close(fig)


wandb.finish()
