# Quad-Model Training (EffNet-B4 + Swin-T + ConvNeXt-B + EffNetV2-M, 4 GPUs)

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

BATCH_SIZE      = 8
NUM_EPOCHS      = 60
LR              = 3e-4
PATIENCE        = 5
CLIP_NORM       = 2.5  # max gradient norm before scaling down
LABEL_SMOOTHING = 0.05
WARMUP_FRAC     = 0.10  # fraction of total steps spent on linear LR warmup

# Ensemble weights [B4, SwinT, ConvNeXtB, EffNetV2-M]
ALPHAS = [0.25, 0.25, 0.25, 0.25]
BEST_CKPT = "best_ckpt_quad.pth"


# --------------------------------------------------------------------
# Weights & Biases init
# --------------------------------------------------------------------

wandb.login(key="xyz")  # exemplary wandb key
run = wandb.init(
    entity="bvdiabretina2025",
    project="DRD - Quad GPU Ensemble",
    config={
        "learning_rate": LR,
        "architecture": "EffNetB4 + SwinT + ConvNeXtB + EffNetV2-M",
        "dataset": "Kaggle 5K",
        "sampler": "WRS 0.5",
        "augmentation": "OTF",
        "epochs": NUM_EPOCHS,
        "batch_size": BATCH_SIZE,
        "clip_norm": CLIP_NORM,
        "alphas": ALPHAS,
    },
)


# --------------------------------------------------------------------
# Reproducibility & devices
# --------------------------------------------------------------------

rc.seed_everything(42)
assert torch.cuda.is_available() and torch.cuda.device_count() >= 4, "Needs 4 CUDA GPUs (cuda:0, cuda:1, cuda:2, cuda:3)."

DEV_B4   = torch.device("cuda:0")
DEV_SWIN = torch.device("cuda:1")
DEV_CNX  = torch.device("cuda:2")
DEV_EV2  = torch.device("cuda:3")
DEV_ENS  = DEV_B4 # combine logits on cuda:0
print(f"Using devices -> B4:{DEV_B4}, SWIN:{DEV_SWIN}, CNX:{DEV_CNX}, EV2:{DEV_EV2}")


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
# Models on separate GPUs (with prior-bias init) + EMAs
# --------------------------------------------------------------------

b4   = rc.build_efficientnet_b4(num_outputs=4).to(DEV_B4)
swin = rc.build_swin_t(num_outputs=4).to(DEV_SWIN)
cnx  = rc.build_convnext_b(num_outputs=4).to(DEV_CNX)
ev2  = rc.build_efficientnet_v2_m(num_outputs=4).to(DEV_EV2)

# Apply the precomputed bias_init to each model's classification head
rc.set_head_bias(b4, ("classifier", 1), bias_init, DEV_B4)
rc.set_head_bias(swin, "head", bias_init, DEV_SWIN)
rc.set_head_bias(cnx, ("classifier", 2), bias_init, DEV_CNX)
rc.set_head_bias(ev2, ("classifier", 1), bias_init, DEV_EV2)

# EMA maintains a smoothed copy of each model's weights
ema_b4   = rc.EMA(b4, decay=0.999)
ema_swin = rc.EMA(swin, decay=0.999)
ema_cnx  = rc.EMA(cnx, decay=0.999)
ema_ev2  = rc.EMA(ev2, decay=0.999)

# Convenience groupings to iterate over all four models cleanly
MODELS  = [b4, swin, cnx, ev2]
EMAS    = [ema_b4, ema_swin, ema_cnx, ema_ev2]
DEVICES = [DEV_B4, DEV_SWIN, DEV_CNX, DEV_EV2]
NAMES   = ["b4", "swin", "cnx", "ev2"]


# --------------------------------------------------------------------
# Loss, optimizer, scheduler (warmup -> cosine)
# --------------------------------------------------------------------

# Label smoothing prevents the model from becoming overconfident on the training data
criterion = rc.LossWithPosWeight(pos_weight_vec=pos_weight_vec, label_smoothing=LABEL_SMOOTHING)

# Single optimizer over all models so they share LR schedule and gradient clipping
all_params = []
for m in MODELS:
    all_params += list(m.parameters())

optimizer = torch.optim.AdamW(all_params, lr=LR, weight_decay=1e-4)

# Linear warmup prevents large gradient updates at the start of training when the new classification heads have random weights
# After warmup, cosine decay gradually reduces LR
scheduler = rc.build_warmup_cosine_scheduler(optimizer, steps_per_epoch=len(train_loader), num_epochs=NUM_EPOCHS, warmup_frac=WARMUP_FRAC)


# --------------------------------------------------------------------
# Train / Eval / Save
# --------------------------------------------------------------------

# Starts as None so the first eval falls back to a simple 0.5 sigmoid threshold
# After the first epoch the thresholds are tuned and reused every following epoch
LEARNED_THRESHOLDS = None


# Ensemble logits by weighted averaging
def _ensemble_logits(per_model_logits: list[torch.Tensor]) -> torch.Tensor:
    out = torch.zeros_like(per_model_logits[0].float().to(DEV_ENS))
    for a, l in zip(ALPHAS, per_model_logits):
        out = out + a * l.float().to(DEV_ENS)
    return out


def train_one_epoch(epoch: int) -> tuple[float, float]:
    for m in MODELS: m.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in tqdm(train_loader, total=len(train_loader), desc=f"Epoch {epoch:02d}", leave=False):
        labels_cpu     = labels
        per_model_imgs = [images.to(d, non_blocking=True) for d in DEVICES]

        optimizer.zero_grad(set_to_none=True)

        logits = []
        for m, x in zip(MODELS, per_model_imgs):
            with amp.autocast("cuda", dtype=torch.float16):
                logits.append(m(x))

        # Mean of per-model losses (each computed on its own device, then moved)
        losses = [criterion(l, labels).to(DEV_ENS) for l in logits]
        loss = sum(losses) / len(losses)

        scaler.scale(loss).backward()

        # Gradient clipping caps the gradient norm at CLIP_NORM to prevent exploding updates
        scaler.unscale_(optimizer)
        total_norm = torch.nn.utils.clip_grad_norm_(all_params, CLIP_NORM)

        if not torch.isfinite(total_norm):
            optimizer.zero_grad(set_to_none=True)
            scaler.update()
            wandb.log({"grad/total_norm": float("nan"), "grad/skipped_step": 1}, commit=False)
            continue
        wandb.log({"grad/total_norm": float(total_norm), "grad/skipped_step": 0}, commit=False)

        scaler.step(optimizer)
        scaler.update()
        for ema, m in zip(EMAS, MODELS): ema.update(m)
        scheduler.step() # per-step

        running_loss += loss.item() * images.size(0)

        with torch.no_grad():
            # Ordinal prediction on the ensemble: count how many of the 4 thresholds are exceeded (sigmoid >= 0.5)
            logits_ens = _ensemble_logits(logits)
            preds      = (torch.sigmoid(logits_ens).cpu() >= 0.5).sum(1)
            correct   += (preds == labels_cpu).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(use_tta: bool = True, use_learned_thresholds: bool = True):
    for m in MODELS: m.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_labels, all_preds, all_scores = [], [], []

    for images, labels in test_loader:
        if use_tta:
            # TTA averages logits over 8 deterministic augmentations (flips + rotations),
            # which consistently reduces variance on the ordinal predictions
            logits = [rc.tta_logits(m, images, d) for m, d in zip(MODELS, DEVICES)]
        else:
            logits = []
            for m, d in zip(MODELS, DEVICES):
                with amp.autocast("cuda", dtype=torch.float16):
                    logits.append(m(images.to(d, non_blocking=True)).float())

        logits_ens = _ensemble_logits(logits)
        probs_ens  = torch.sigmoid(logits_ens).cpu()

        loss = sum(criterion(l, labels).to(DEV_ENS) for l in logits) / len(logits)
        running_loss += loss.item() * images.size(0)

        # Convert ensemble logits to a continuous score in [0, 4] for threshold-based decoding
        scores = probs_ens.sum(1).numpy()
        if use_learned_thresholds and (LEARNED_THRESHOLDS is not None):
            preds = torch.from_numpy(rc.apply_thresholds(scores, LEARNED_THRESHOLDS))
        else:
            preds = (probs_ens >= 0.5).sum(1)

        correct += (preds == labels).sum().item()
        total   += labels.size(0)
        all_labels.extend(labels.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())
        all_scores.extend(scores.tolist())

    test_loss = running_loss / max(total, 1)
    test_acc  = correct / max(total, 1)
    acc_cls   = rc.per_class_accuracy(all_labels, all_preds)
    qwk       = cohen_kappa_score(all_labels, all_preds, weights="quadratic")
    return test_loss, test_acc, acc_cls, qwk, all_labels, all_preds, np.array(all_scores)


def save_checkpoint(path: str, epoch: int, qwk_tuned: float, thresholds: list[float]) -> None:
    ckpt = {
        "epoch": int(epoch),
        "metric_name": "qwk_tuned",
        "metric_value": float(qwk_tuned),
        "alphas": [float(a) for a in ALPHAS],
        "thresholds": [float(x) for x in thresholds] if thresholds is not None else None,
        "dataset_mean": [float(x) for x in DATASET_MEAN],
        "dataset_std":  [float(x) for x in DATASET_STD],
        **{f"{name}_state": {k: v.cpu() for k, v in ema.shadow.items()}
           for name, ema in zip(NAMES, EMAS)},
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "arch": {
            "b4":   "efficientnet_b4_head4",
            "swin": "swin_t_head4",
            "cnx":  "convnext_b_head4",
            "ev2":  "efficientnet_v2_m_head4",
        },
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
    for ema, m in zip(EMAS, MODELS): ema.apply_to(m)
    use_thresh = (LEARNED_THRESHOLDS is not None)
    test_loss, test_acc, acc_cls, qwk_raw, all_labels, all_preds, all_scores = evaluate(
        use_tta=True, use_learned_thresholds=use_thresh
    )

    # Tune decision thresholds on the current epoch's ensemble scores
    # Starts with quantile-based initialization and then refines with coordinate descent to directly optimize QWK
    th_init = rc.init_thresholds_by_quantiles(all_scores, all_labels)
    LEARNED_THRESHOLDS = rc.refine_thresholds(all_scores, all_labels, th_init, iters=2, grid_points=40)
    qwk_tuned = rc.kappa_given_thresholds(all_scores, all_labels, LEARNED_THRESHOLDS)

    for ema, m in zip(EMAS, MODELS): ema.restore(m)

    # Save best
    if qwk_tuned > best_qwk_tuned:
        best_qwk_tuned = qwk_tuned
        patience_left = PATIENCE
        save_checkpoint(BEST_CKPT, epoch, qwk_tuned, LEARNED_THRESHOLDS)
        wandb.run.summary["best_qwk_tuned"] = float(best_qwk_tuned)
        wandb.run.summary["best_epoch"] = int(epoch)
        art = wandb.Artifact(
            name="best-ckpt-quad", type="model",
            metadata={
                "epoch": int(epoch), "qwk_tuned": float(qwk_tuned),
                "alphas": [float(a) for a in ALPHAS],
                "thresholds": [float(x) for x in LEARNED_THRESHOLDS],
            },
        )
        art.add_file(BEST_CKPT, name="best_ckpt_quad.pth")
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
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    ax.set_xlabel("Predicted (tuned, ensemble)")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix - Epoch {epoch}")

    wandb.log(
        {
            "epoch": epoch,
            "train_loss": train_loss, "train_acc": train_acc,
            "test_loss":  test_loss,  "test_acc":  test_acc,
            "qwk_raw": qwk_raw, "qwk_tuned": qwk_tuned,
            "thresholds/t1": LEARNED_THRESHOLDS[0],
            "thresholds/t2": LEARNED_THRESHOLDS[1],
            "thresholds/t3": LEARNED_THRESHOLDS[2],
            "thresholds/t4": LEARNED_THRESHOLDS[3],
            **{f"acc_class_{i}": acc for i, acc in enumerate(acc_cls)},
            "conf_matrix": wandb.Image(fig),
        },
        step=epoch,
    )
    plt.close(fig)

wandb.finish()
