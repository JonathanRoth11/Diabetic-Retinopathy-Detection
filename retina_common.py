from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
from torch import amp
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models
from torchvision.transforms import v2
from torchvision.transforms import functional as VF


# --------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------

def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------

class RetinaDataset(Dataset):
    def __init__(self, df: pd.DataFrame, data_dir: Path, transform=None):
        self.df = df.reset_index(drop=True)
        self.data_dir = Path(data_dir)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row      = self.df.iloc[idx]
        img_path = self.data_dir / f"{row['image']}.jpeg"
        image    = Image.open(img_path).convert("RGB")
        label    = int(row["level"])  # DR grade 0..4
        if self.transform:
            image = self.transform(image)
        return image, label


# --------------------------------------------------------------------
# Data loading / splitting
# --------------------------------------------------------------------

_EXTS = [".jpeg", ".jpg", ".png"]


# Read CSV, drop rows whose image is missing, return stratified train/test split
def load_and_split_dataframe(csv_path: Path, images_dir: Path,
                             test_size: float = 0.10, seed: int = 42,
                             verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:

    images_dir = Path(images_dir)
    df = pd.read_csv(csv_path)  # columns: image, level
    if verbose:
        print(f"Original images: {len(df)}")
    df["image"] = df["image"].astype(str).str.replace(".jpeg", "", regex=False)

    # Drop rows whose image file does not exist on disk
    def has_file(stem: str) -> bool:
        return any((images_dir / f"{stem}{ext}").exists() for ext in _EXTS)

    df = df[df["image"].apply(has_file)].reset_index(drop=True)
    if verbose:
        print(f"Filtered dataset size: {len(df)} rows (only images that exist).")

    # Stratify on level so the train/test class distributions match
    train_df, test_df = train_test_split(df, test_size=test_size, stratify=df["level"], random_state=seed)
    return train_df, test_df


# Per-channel mean/std over the dataset, optionally ignoring near-black retinal padding
def compute_dataset_mean_std(df_split: pd.DataFrame, root: Path,
                             img_size: tuple[int, int] = (384, 384),
                             ignore_black: bool = True, black_thresh: float = 0.02,
                             n_batches: int = 999_999) -> tuple[list[float], list[float]]:
    tmp_tf     = v2.Compose([v2.ToImage(), v2.Resize(img_size), v2.ToDtype(torch.float32, scale=True)])
    tmp_ds     = RetinaDataset(df_split, root, tmp_tf)
    tmp_loader = DataLoader(tmp_ds, batch_size=64, num_workers=4)

    sum1 = torch.zeros(3)
    sum2 = torch.zeros(3)
    cnt  = torch.zeros(3)
    with torch.no_grad():
        for bi, (x, _) in enumerate(tmp_loader):
            if ignore_black:
                # Mask out pixels where all channels are below black_thresh (retinal padding)
                m     = x.max(dim=1, keepdim=True).values
                m3    = (m > black_thresh).float().expand_as(x)
                sum1 += (x * m3).sum((0, 2, 3))
                sum2 += (x.pow(2) * m3).sum((0, 2, 3))
                cnt  += m3.sum((0, 2, 3))
            else:
                sum1 += x.sum((0, 2, 3))
                sum2 += x.pow(2).sum((0, 2, 3))
                n_pix = x.shape[0] * x.shape[2] * x.shape[3]
                cnt  += torch.tensor([n_pix, n_pix, n_pix], dtype=torch.float32)
            if bi + 1 >= n_batches:
                break

    cnt  = cnt.clamp_min(1.0)
    mean = (sum1 / cnt).clamp(0.0, 1.0)
    var  = (sum2 / cnt) - mean ** 2
    std  = var.clamp_min(1e-8).sqrt()
    return mean.tolist(), std.tolist()


# pos_weight vector for ordinal BCEWithLogitsLoss: neg/pos count per threshold k
def compute_pos_weight(train_df: pd.DataFrame, num_thresholds: int = 4) -> np.ndarray:
    labels_np = train_df["level"].to_numpy()
    n = len(labels_np)
    pos_counts = np.array([(labels_np > k).sum() for k in range(num_thresholds)], dtype=np.float32)
    neg_counts = n - pos_counts
    # clip(pos, 1) avoids divide-by-zero if a threshold has zero positives
    return (neg_counts / np.clip(pos_counts, 1, None)).astype(np.float32)


# Logit-prior bias initializer for the ordinal head: log(p / (1-p)) per threshold
def compute_bias_init(train_df: pd.DataFrame, num_thresholds: int = 4) -> np.ndarray:
    labels_np  = train_df["level"].to_numpy()
    n          = max(len(labels_np), 1)
    pos_counts = np.array([(labels_np > k).sum() for k in range(num_thresholds)], dtype=np.float32)
    # Clip to avoid log(0); 1e-4 / 1-1e-4 keeps the logit finite
    p          = np.clip(pos_counts / n, 1e-4, 1 - 1e-4)
    return np.log(p / (1.0 - p)).astype(np.float32)


# WeightedRandomSampler for imbalanced training, with weights = (1 / class_count) ** power
# power=0 disables, power=1 fully balances
def make_weighted_sampler(train_df: pd.DataFrame, num_classes: int = 5, power: float = 0.5) -> WeightedRandomSampler:
    labels              = train_df["level"].values
    class_sample_counts = np.bincount(labels, minlength=num_classes)
    class_weights       = (1.0 / class_sample_counts) ** power
    sample_weights      = class_weights[labels]
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )


# --------------------------------------------------------------------
# Transforms
# --------------------------------------------------------------------

def build_transforms(mean: list[float], std: list[float], img_size: tuple[int, int] = (384, 384)) -> tuple[v2.Compose, v2.Compose]:
    # Fill rotated/translated borders with the dataset mean color rather than black,
    # so the augmentation does not introduce extra "retinal padding" pixels
    fill_uint8 = [int(255 * m) for m in mean]
    train_tf = v2.Compose([
        v2.ToImage(), v2.Resize(img_size),
        v2.RandomApply([v2.ColorJitter(0.2, 0.2, 0.2, 0.02)], p=0.8),
        v2.RandomHorizontalFlip(0.5), v2.RandomVerticalFlip(0.15),
        v2.RandomRotation(15, fill=fill_uint8),
        v2.RandomAffine(0, translate=(0.05, 0.05), scale=(0.9, 1.1), fill=fill_uint8),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=mean, std=std),
    ])
    eval_tf = v2.Compose([
        v2.ToImage(), v2.Resize(img_size),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=mean, std=std),
    ])
    return train_tf, eval_tf


# --------------------------------------------------------------------
# Model builders
# --------------------------------------------------------------------

def _try_pretrained(weights_enum, model_fn):
    # Fall back to randomly initialized weights if the pretrained download fails
    try:
        return model_fn(weights=weights_enum.IMAGENET1K_V1)
    except Exception:
        return model_fn(weights=None)


def build_efficientnet_b4(num_outputs: int = 4) -> nn.Module:
    m = _try_pretrained(models.EfficientNet_B4_Weights, models.efficientnet_b4)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_outputs)
    return m


def build_swin_t(num_outputs: int = 4) -> nn.Module:
    m = _try_pretrained(models.Swin_T_Weights, models.swin_t)
    m.head = nn.Linear(m.head.in_features, num_outputs)
    return m


def build_convnext_b(num_outputs: int = 4) -> nn.Module:
    m = _try_pretrained(models.ConvNeXt_Base_Weights, models.convnext_base)
    m.classifier[2] = nn.Linear(m.classifier[2].in_features, num_outputs)
    return m


def build_efficientnet_v2_m(num_outputs: int = 4) -> nn.Module:
    m = _try_pretrained(models.EfficientNet_V2_M_Weights, models.efficientnet_v2_m)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_outputs)
    return m


# Set the bias of the model's classification head to the given values
def set_head_bias(model: nn.Module, head_attr: str, bias: np.ndarray, device: torch.device) -> None:
    head = model
    if isinstance(head_attr, str):
        head = getattr(head, head_attr)
    else:
        for a in head_attr:
            head = head[a] if isinstance(a, int) else getattr(head, a)
    with torch.no_grad():
        head.bias.copy_(torch.tensor(bias, device=device))


# --------------------------------------------------------------------
# EMA
# --------------------------------------------------------------------

# Exponential moving average of model parameters
class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {}
        self.float_keys: set[str] = set()
        for k, v in model.state_dict().items():
            self.shadow[k] = v.detach().clone()
            if torch.is_floating_point(v):
                self.float_keys.add(k)
        self._backup: dict[str, torch.Tensor]

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        # shadow = decay * shadow + (1 - decay) * current
        for k, v in model.state_dict().items():
            if k in self.float_keys:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k].copy_(v)

    @torch.no_grad()
    def apply_to(self, model: nn.Module) -> None:
        # Swap EMA weights into the model and stash the live weights for restore()
        self._backup = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=True)

    @torch.no_grad()
    def restore(self, model: nn.Module) -> None:
        if self._backup is not None:
            model.load_state_dict(self._backup, strict=True)
            self._backup = None


# --------------------------------------------------------------------
# Ordinal targets, loss, metrics
# --------------------------------------------------------------------

# Convert integer labels 0..num_classes-1 to ordinal binary targets for BCEWithLogitsLoss
def make_ordinal_targets(y: torch.Tensor, num_classes: int = 5, eps: float = 0.0) -> torch.Tensor:
    y = y.unsqueeze(1)  # (B, 1)
    cumulative = torch.arange(num_classes - 1, device=y.device)
    t = (y > cumulative).float()
    if eps > 0:
        t = t * (1 - 2 * eps) + eps
    return t


# BCEWithLogitsLoss for ordinal targets, with optional per-threshold pos_weight
class LossWithPosWeight:
    def __init__(self, pos_weight_vec: np.ndarray, label_smoothing: float = 0.0, num_classes: int = 5):
        self.pos_weight_vec  = pos_weight_vec
        self.label_smoothing = label_smoothing
        self.num_classes     = num_classes
        self._cache: dict[torch.device, nn.BCEWithLogitsLoss] = {}

    def __call__(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        dev = logits.device
        if dev not in self._cache:
            kwargs = {}
            if self.pos_weight_vec is not None:
                kwargs["pos_weight"] = torch.tensor(self.pos_weight_vec, device=dev)
            self._cache[dev] = nn.BCEWithLogitsLoss(**kwargs)
        tgt = make_ordinal_targets(labels.to(dev), self.num_classes, self.label_smoothing)
        return self._cache[dev](logits, tgt)


def per_class_accuracy(y_true, y_pred, num_classes: int = 5) -> list[float]:
    yt = torch.as_tensor(y_true, dtype=torch.long)
    yp = torch.as_tensor(y_pred, dtype=torch.long)
    correct_per_cls = torch.bincount(yt[yt == yp], minlength=num_classes).float()
    count_per_cls   = torch.bincount(yt, minlength=num_classes).float()
    return (correct_per_cls / count_per_cls.clamp(min=1)).tolist()


# --------------------------------------------------------------------
# Test-Time Augmentation
# --------------------------------------------------------------------

# 8 deterministic augmentations: identity + 3 flips/rotations + their compositions
TTA_FUNCS = [
    lambda x: x,
    lambda x: VF.hflip(x),
    lambda x: VF.vflip(x),
    lambda x: VF.rotate(x, 90),
    lambda x: VF.rotate(x, 180),
    lambda x: VF.rotate(x, 270),
    lambda x: VF.rotate(VF.hflip(x), 90),
    lambda x: VF.rotate(VF.vflip(x), 90),
]


# Apply TTA to a batch of images and average the model's logits over the augmentations
@torch.no_grad()
def tta_logits(model: nn.Module, batch_imgs: torch.Tensor, device: torch.device, dtype: torch.dtype = torch.float16) -> torch.Tensor:
    model.eval()
    B = batch_imgs.size(0)
    # Stack all (TTA x B) augmented images into a single forward pass for efficiency
    augs = torch.vstack([torch.stack([f(img) for img in batch_imgs.cpu()], dim=0) for f in TTA_FUNCS]).to(device, non_blocking=True)
    with amp.autocast("cuda", dtype=dtype):
        logits = model(augs)
    T = len(TTA_FUNCS)
    # Reshape back to [T, B, num_outputs] and average over the T augmentations
    return logits.float().view(T, B, -1).mean(dim=0)


# --------------------------------------------------------------------
# Threshold tuning
# --------------------------------------------------------------------

def apply_thresholds(scores: np.ndarray, thresholds: list[float]) -> np.ndarray:
    return np.digitize(scores, thresholds)  # returns 0..len(thresholds)


# Initial thresholds placed at the cumulative class-frequency quantiles of the score distribution
def init_thresholds_by_quantiles(scores: np.ndarray, y_true, num_classes: int = 5) -> list[float]:
    y_true = np.asarray(y_true)
    n      = len(y_true)
    counts = np.bincount(y_true, minlength=num_classes)
    cumulative = np.cumsum(counts)[:-1] / max(1, n)
    # Clip to avoid placing thresholds at the very edges of the distribution
    cumulative = np.clip(cumulative, 0.02, 0.98)
    return list(np.quantile(scores, cumulative))


def kappa_given_thresholds(scores: np.ndarray, y_true, th: list[float]) -> float:
    preds = apply_thresholds(scores, th)
    return cohen_kappa_score(y_true, preds, weights="quadratic")


# Coordinate descent to refine the thresholds to maximize quadratic Cohen kappa
def refine_thresholds(scores: np.ndarray, y_true, th0: list[float], iters: int = 2, grid_points: int = 40) -> list[float]:

    th         = th0.copy()
    smin, smax = float(np.min(scores)), float(np.max(scores))

    for _ in range(iters):
        # Optimize each threshold in turn over a grid bounded by its neighbors
        for i in range(len(th)):
            left  = th[i - 1] if i > 0 else smin
            right = th[i + 1] if i < len(th) - 1 else smax
            if right <= left:
                continue
            grid = np.linspace(left, right, grid_points + 2)[1:-1]
            best_k, best_t = -1.0, th[i]
            for t in grid:
                th_try    = th.copy()
                th_try[i] = float(t)
                k         = kappa_given_thresholds(scores, y_true, th_try)
                if k > best_k:
                    best_k, best_t = k, float(t)
            th[i] = best_t
        # Enforce strict monotonicity in case rounding produced equal neighbors
        for j in range(1, len(th)):
            if th[j] <= th[j - 1]:
                th[j] = th[j - 1] + 1e-4
    return th


# Convert model logits or probabilities to the sum-of-thresholds score used for ordinal regression
def logits_to_scores(logits_or_probs: torch.Tensor, already_probs: bool = False) -> np.ndarray:
    probs = logits_or_probs if already_probs else torch.sigmoid(logits_or_probs.float())
    return probs.sum(1).detach().cpu().numpy()


# --------------------------------------------------------------------
# Optimizer / scheduler
# --------------------------------------------------------------------

# Linear warmup followed by cosine decay, stepped per optimizer step
def build_warmup_cosine_scheduler(optimizer: torch.optim.Optimizer,
                                  steps_per_epoch: int, num_epochs: int,
                                  warmup_frac: float = 0.10,
                                  start_factor: float = 1 / 25,
                                  eta_min: float = 1e-6) -> torch.optim.lr_scheduler.SequentialLR:
    total_steps = steps_per_epoch * num_epochs
    warm_steps  = max(1, int(warmup_frac * total_steps))

    warmup_lr = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=start_factor, end_factor=1.0, total_iters=warm_steps)
    cosine_lr = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps - warm_steps), eta_min=eta_min)
    return torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup_lr, cosine_lr], milestones=[warm_steps])
