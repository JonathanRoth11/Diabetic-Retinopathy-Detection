# Dual-Model Training (EffNet-B4 + Swin-T, 2 GPUs)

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
# Paths, hyperparameters & ensemble config
# --------------------------------------------------------------------

CSV_PATH   = "/input/workingdataset/trainLabels_subset_5000.csv"
IMAGES_DIR = Path("/input/workingdataset/train_cropped_resized_filtered_subset5000")

BATCH_SIZE      = 16
NUM_EPOCHS      = 60
LR              = 3e-4
PATIENCE        = 5
CLIP_NORM       = 2.0  # max gradient norm before scaling down
LABEL_SMOOTHING = 0.05
WARMUP_FRAC     = 0.05  # fraction of total steps spent on linear LR warmup
ALPHA           = 0.5   # ensemble weight (B4 vs Swin-T)
BEST_CKPT       = "best_ckpt_dual.pth"


# --------------------------------------------------------------------
# Weights & Biases init
# --------------------------------------------------------------------

wandb.login(key="xyz")  # exemplary wandb key
run = wandb.init(
    entity="bvdiabretina2025",
    project="DRD - Dual GPU Ensemble",
    config={
        "learning_rate": LR,
        "architecture": "EffNetB4 + SwinT",
        "dataset": "Kaggle 5K",
        "sampler": "WRS 0.5",
        "augmentation": "OTF",
        "epochs": NUM_EPOCHS,
        "batch_size": BATCH_SIZE,
        "additional_info": "Dual model with EMA, TTA, thresholds + pos_weight + bias_init + FP16 safety",
        "clip_norm": CLIP_NORM,
        "alpha": ALPHA,
    },
)


# --------------------------------------------------------------------
# Reproducibility & devices
# --------------------------------------------------------------------

rc.seed_everything(42)
assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, "Needs 2 CUDA GPUs (cuda:0 and cuda:1)."

DEV_B4   = torch.device("cuda:0")
DEV_SWIN = torch.device("cuda:1")
DEV_ENS  = DEV_B4   # combine logits on cuda:0
print(f"Using devices -> B4: {DEV_B4}, SWIN: {DEV_SWIN}")


# --------------------------------------------------------------------
# Data: load, split, class-balancing stats, normalize, transforms, loaders
# --------------------------------------------------------------------

train_df, test_df = rc.load_and_split_dataframe(CSV_PATH, IMAGES_DIR)

# pos_weight upsamples rare DR grades in the loss
# bias_init shifts head outputs to match the dataset's class distribution at start
pos_weight_vec = rc.compute_pos_weight(train_df)
bias_init      = rc.compute_bias_init(train_df)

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
# Models on separate GPUs (with prior-bias init) + EMA
# --------------------------------------------------------------------

b4   = rc.build_efficientnet_b4(num_outputs=4).to(DEV_B4)
swin = rc.build_swin_t(num_outputs=4).to(DEV_SWIN)

# Apply the precomputed bias_init to each model's classification head
rc.set_head_bias(b4, ("classifier", 1), bias_init, DEV_B4)
rc.set_head_bias(swin, "head", bias_init, DEV_SWIN)

# EMA maintains a smoothed copy of each model's weights
ema_b4   = rc.EMA(b4, decay=0.999)
ema_swin = rc.EMA(swin, decay=0.999)


# --------------------------------------------------------------------
# Loss, optimizer, scheduler (warmup -> cosine)
# --------------------------------------------------------------------

# Label smoothing prevents the model from becoming overconfident on the training data
criterion = rc.LossWithPosWeight(pos_weight_vec=pos_weight_vec, label_smoothing=LABEL_SMOOTHING)

# Single optimizer over both models so they share LR schedule and gradient clipping
optimizer = torch.optim.AdamW(list(b4.parameters()) + list(swin.parameters()), lr=LR, weight_decay=1e-4)

# Linear warmup prevents large gradient updates at the start of training when the new classification heads have random weights
# After warmup, cosine decay gradually reduces LR
scheduler = rc.build_warmup_cosine_scheduler(optimizer, steps_per_epoch=len(train_loader), num_epochs=NUM_EPOCHS, warmup_frac=WARMUP_FRAC)


# --------------------------------------------------------------------
# Train / Eval / Save
# --------------------------------------------------------------------

# Starts as None so the first eval falls back to a simple 0.5 sigmoid threshold
# After the first epoch the thresholds are tuned and reused every following epoch
LEARNED_THRESHOLDS = None


# Ensemble logits by weighted averaging, ALPHA controls the contribution of each model
def _ensemble_logits(l_b4: torch.Tensor, l_swin: torch.Tensor) -> torch.Tensor:
    return ALPHA * l_b4.float().to(DEV_ENS) + (1 - ALPHA) * l_swin.float().to(DEV_ENS)


def train_one_epoch(epoch: int) -> tuple[float, float]:
    b4.train(); swin.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in tqdm(train_loader, total=len(train_loader), desc=f"Epoch {epoch:02d}", leave=False):
        labels_cpu = labels
        imgs_b4    = images.to(DEV_B4, non_blocking=True)
        imgs_swin  = images.to(DEV_SWIN, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with amp.autocast("cuda", dtype=torch.float16):
            out_b4   = b4(imgs_b4)
        with amp.autocast("cuda", dtype=torch.float16):
            out_swin = swin(imgs_swin)

        # Mean of per-model losses (each computed on its own device, then moved)
        loss_b4   = criterion(out_b4, labels)
        loss_swin = criterion(out_swin, labels)
        loss = 0.5 * (loss_b4.to(DEV_ENS) + loss_swin.to(DEV_ENS))

        scaler.scale(loss).backward()

        # Gradient clipping caps the gradient norm at CLIP_NORM to prevent exploding updates
        scaler.unscale_(optimizer)
        total_norm = torch.nn.utils.clip_grad_norm_(list(b4.parameters()) + list(swin.parameters()), CLIP_NORM)
        if not torch.isfinite(total_norm):
            optimizer.zero_grad(set_to_none=True)
            scaler.update()
            wandb.log({"grad/total_norm": float("nan"), "grad/skipped_step": 1}, commit=False)
            continue
        wandb.log({"grad/total_norm": float(total_norm), "grad/skipped_step": 0}, commit=False)

        scaler.step(optimizer)
        scaler.update()
        ema_b4.update(b4); ema_swin.update(swin)
        scheduler.step() # per-step

        running_loss += loss.item() * images.size(0)

        with torch.no_grad():
            # Ordinal prediction on the ensemble: count how many of the 4 thresholds are exceeded (sigmoid >= 0.5)
            logits_ens = _ensemble_logits(out_b4, out_swin)
            preds      = (torch.sigmoid(logits_ens).cpu() >= 0.5).sum(1)
            correct   += (preds == labels_cpu).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(use_tta: bool = True, use_learned_thresholds: bool = True):
    b4.eval(); swin.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_labels, all_preds, all_scores = [], [], []
    all_preds_b4, all_preds_swin = [], []

    for images, labels in test_loader:
        if use_tta:
            # TTA averages logits over 8 deterministic augmentations (flips + rotations),
            # which consistently reduces variance on the ordinal predictions
            l_b4   = rc.tta_logits(b4,   images, DEV_B4)
            l_swin = rc.tta_logits(swin, images, DEV_SWIN)
        else:
            with amp.autocast("cuda", dtype=torch.float16):
                l_b4   = b4(images.to(DEV_B4, non_blocking=True)).float()
            with amp.autocast("cuda", dtype=torch.float16):
                l_swin = swin(images.to(DEV_SWIN, non_blocking=True)).float()

        logits_ens = _ensemble_logits(l_b4, l_swin)
        probs_ens  = torch.sigmoid(logits_ens)

        loss = 0.5 * (criterion(l_b4, labels).to(DEV_ENS) + criterion(l_swin, labels).to(DEV_ENS))
        running_loss += loss.item() * images.size(0)

        # Per-model raw predictions (for separate QWK reporting)
        all_preds_b4.extend((torch.sigmoid(l_b4.float().cpu()) >= 0.5).sum(1).tolist())
        all_preds_swin.extend((torch.sigmoid(l_swin.float().cpu()) >= 0.5).sum(1).tolist())

        # Convert ensemble logits to a continuous score in [0, 4] for threshold-based decoding
        scores = probs_ens.sum(1).detach().cpu().numpy()
        if use_learned_thresholds and (LEARNED_THRESHOLDS is not None):
            preds = torch.from_numpy(rc.apply_thresholds(scores, LEARNED_THRESHOLDS))
        else:
            preds = (probs_ens.detach().cpu() >= 0.5).sum(1)

        correct += (preds == labels).sum().item()
        total   += labels.size(0)
        all_labels.extend(labels.tolist())
        all_preds.extend(preds.tolist())
        all_scores.extend(scores.tolist())

    test_loss   = running_loss / max(total, 1)
    test_acc    = correct / max(total, 1)
    acc_per_cls = rc.per_class_accuracy(all_labels, all_preds)
    qwk_ens     = cohen_kappa_score(all_labels, all_preds, weights="quadratic")
    qwk_b4      = cohen_kappa_score(all_labels, all_preds_b4, weights="quadratic")
    qwk_swin    = cohen_kappa_score(all_labels, all_preds_swin, weights="quadratic")
    return (test_loss, test_acc, acc_per_cls, qwk_ens, qwk_b4, qwk_swin, all_labels, all_preds, np.array(all_scores))


def save_checkpoint(path: str, epoch: int, qwk_tuned: float, thresholds: list[float]) -> None:
    ckpt = {
        "epoch": int(epoch),
        "metric_name": "qwk_tuned",
        "metric_value": float(qwk_tuned),
        "alpha": float(ALPHA),
        "thresholds": [float(x) for x in thresholds] if thresholds is not None else None,
        "dataset_mean": [float(x) for x in DATASET_MEAN],
        "dataset_std": [float(x) for x in DATASET_STD],
        "b4_state": {k: v.cpu() for k, v in ema_b4.shadow.items()},
        "swin_state": {k: v.cpu() for k, v in ema_swin.shadow.items()},
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "arch": {"b4": "efficientnet_b4_head4", "swin": "swin_t_head4"},
    }
    torch.save(ckpt, path)


# --------------------------------------------------------------------
# Main loop with EMA eval, threshold tuning, early stopping
# --------------------------------------------------------------------

best_qwk_tuned = float("-inf")
patience_left  = PATIENCE

for epoch in range(1, NUM_EPOCHS + 1):
    t0 = time.time()

    train_loss, train_acc = train_one_epoch(epoch)

    # Evaluate with EMA weights applied
    ema_b4.apply_to(b4); ema_swin.apply_to(swin)
    use_thresh = (LEARNED_THRESHOLDS is not None)
    (test_loss, test_acc, acc_cls, qwk_raw, qwk_b4, qwk_swin,
     all_labels, all_preds, all_scores) = evaluate(use_tta=True, use_learned_thresholds=use_thresh)

    # Tune decision thresholds on the current epoch's ensemble scores
    # Starts with quantile-based initialization and then refines with coordinate descent to directly optimize QWK
    th_init = rc.init_thresholds_by_quantiles(all_scores, all_labels)
    LEARNED_THRESHOLDS = rc.refine_thresholds(all_scores, all_labels, th_init, iters=2, grid_points=40)
    qwk_tuned = rc.kappa_given_thresholds(all_scores, all_labels, LEARNED_THRESHOLDS)
    ema_b4.restore(b4); ema_swin.restore(swin)

    # Save best
    if qwk_tuned > best_qwk_tuned:
        best_qwk_tuned = qwk_tuned
        patience_left  = PATIENCE
        save_checkpoint(BEST_CKPT, epoch, qwk_tuned, LEARNED_THRESHOLDS)
        wandb.run.summary["best_qwk_tuned"] = best_qwk_tuned
        wandb.run.summary["best_epoch"]     = epoch
        art = wandb.Artifact(
            name="best-ckpt-dual", type="model",
            metadata={"epoch": int(epoch), "qwk_tuned": float(qwk_tuned), "alpha": float(ALPHA),"thresholds": [float(x) for x in LEARNED_THRESHOLDS],},)
        art.add_file(BEST_CKPT, name="best_ckpt_dual.pth")
        wandb.log_artifact(art, aliases=["best", f"epoch-{epoch}", f"qwk-{qwk_tuned:.4f}"])
        print(f"** Saved BEST -> {BEST_CKPT} (QWK_tuned={best_qwk_tuned:.4f}) **")
    else:
        patience_left -= 1
        print(f"No improvement. Patience left: {patience_left}")
        if patience_left <= 0:
            print("Early stopping.")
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
    ax.set_xlabel("Predicted (tuned, ensemble)")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix - Epoch {epoch}")

    wandb.log(
        {
            "conf_matrix": wandb.Image(fig),
            "epoch": epoch,
            "train_loss": train_loss, "train_acc": train_acc,
            "test_loss":  test_loss,  "test_acc":  test_acc,
            "qwk_ensemble": qwk_raw, "qwk_b4": qwk_b4, "qwk_swin": qwk_swin,
            "qwk_tuned": qwk_tuned,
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
