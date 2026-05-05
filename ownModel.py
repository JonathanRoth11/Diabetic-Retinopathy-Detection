# Own CNN Baseline (CNN, single GPU, standard CrossEntropyLoss)

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from skimage import io
from sklearn.metrics import confusion_matrix

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.transforms import v2
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler, random_split
import torchmetrics as tm

import wandb


# --------------------------------------------------------------------
# Paths & hyperparameters
# --------------------------------------------------------------------

CSV_PATH   = "/kaggle/input/fulldataset/train_labels.csv"
IMAGES_DIR = "/kaggle/input/fulldataset/train_cropped_resized_filtered/train_cropped_resized_filtered"
CKPT_PATH  = "best_ownmodel.pth"

DATASET_SIZE = 62805
TRAIN_SIZE   = int(0.9 * DATASET_SIZE)  # 90%
VAL_SIZE     = DATASET_SIZE - TRAIN_SIZE  # 10%
BATCH_SIZE   = 4
NUM_EPOCHS   = 50
LR           = 1e-3
PATIENCE     = 5
ALPHA        = 0.5  # sampler rebalancing strength: 0 = no rebalancing, 1 = full rebalancing


# --------------------------------------------------------------------
# Weights & Biases init
# --------------------------------------------------------------------

wandb.login(key="xyz")  # exemplary wandb key
run = wandb.init(
    entity="bvdiabretina2025",
    project="Diabetic Retinopathy Detection - Basic CNN",
    config={
        "learning_rate": LR,
        "architecture": "SecondCNN",
        "dataset": "Kaggle FullDataset with OTF Augmentation",
        "epochs": NUM_EPOCHS,
        "batch_size": BATCH_SIZE,
    },
)


# --------------------------------------------------------------------
# Reproducibility & device
# --------------------------------------------------------------------

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


# --------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------

class SampleDataset(Dataset):
    def __init__(self, csv_file: str, root_dir: str, transform=None):
        self.annotations = pd.read_csv(csv_file)

        # Ensure all filenames end with .jpeg
        self.filenames = self.annotations.iloc[:, 0].apply(
            lambda x: f"{x}.jpeg" if not str(x).lower().endswith(".jpeg") else x).tolist()

        self.labels    = self.annotations.iloc[:, 1].astype(int).tolist()
        self.root_dir  = root_dir
        self.transform = transform

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, index: int):
        img_path = os.path.join(self.root_dir, self.filenames[index])
        image    = io.imread(img_path)
        label    = torch.tensor(self.labels[index], dtype=torch.long)
        if self.transform:
            image = self.transform(image)
        return image, label


# --------------------------------------------------------------------
# Transforms
# --------------------------------------------------------------------

train_transform = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.RandomHorizontalFlip(p=0.5),
    v2.RandomVerticalFlip(p=0.15),
    v2.RandomRotation(12, interpolation=v2.InterpolationMode.BILINEAR),
    v2.RandomApply([v2.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=0.4),
    v2.RandomApply([v2.GaussianNoise(mean=0., sigma=0.04)], p=0.7),
    v2.RandomApply([v2.RandomErasing(p=1.0, scale=(0.01, 0.10), ratio=(0.3, 3.0), value=0)], p=0.25),
])

eval_transform = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
])


# --------------------------------------------------------------------
# Data: split, loaders
# --------------------------------------------------------------------

# Build the full dataset without transforms to get the labels for the sampler
full_dataset = SampleDataset(csv_file=CSV_PATH, root_dir=IMAGES_DIR, transform=None)

# Fixed-seed train/val split
generator = torch.Generator().manual_seed(42)
train_indices, val_indices = random_split(list(range(len(full_dataset))), [TRAIN_SIZE, VAL_SIZE], generator=generator)

# Wrap each split with its own transform via separate dataset instances
train_dataset = SampleDataset(csv_file=CSV_PATH, root_dir=IMAGES_DIR, transform=train_transform)
val_dataset   = SampleDataset(csv_file=CSV_PATH, root_dir=IMAGES_DIR, transform=eval_transform)
train_set     = Subset(train_dataset, train_indices.indices)
val_set       = Subset(val_dataset, val_indices.indices)

# WeightedRandomSampler upsamples minority DR grades so each batch sees a more balanced class distribution
train_targets  = [full_dataset.labels[i] for i in train_indices.indices]
num_classes    = len(np.unique(train_targets))
class_counts   = np.bincount(train_targets, minlength=num_classes)
class_weights  = (1.0 / class_counts) ** ALPHA
sample_weights = torch.tensor(class_weights[train_targets], dtype=torch.double)

train_sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, sampler=train_sampler, num_workers=4)
val_loader   = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)


# --------------------------------------------------------------------
# Model
# --------------------------------------------------------------------

class SecondCNN(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, dropout_prob: float = 0.5):
        super(SecondCNN, self).__init__()

        # Six conv blocks: each doubles channels (up to 512), halves spatial dims via MaxPool
        self.conv1 = nn.Conv2d(in_channels, 64,  kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm2d(64)
        self.act1  = nn.ELU(inplace=True)
        self.pool1 = nn.MaxPool2d(2, 2) # -> [64,  256, 256]

        self.conv2 = nn.Conv2d(64,  128, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm2d(128)
        self.act2  = nn.ELU(inplace=True)
        self.pool2 = nn.MaxPool2d(2, 2) # -> [128, 128, 128]

        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3   = nn.BatchNorm2d(256)
        self.act3  = nn.ELU(inplace=True)
        self.pool3 = nn.MaxPool2d(2, 2) # -> [256,  64,  64]

        self.conv4 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn4   = nn.BatchNorm2d(512)
        self.act4  = nn.ELU(inplace=True)
        self.pool4 = nn.MaxPool2d(2, 2) # -> [512,  32,  32]

        self.conv5 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.bn5   = nn.BatchNorm2d(512)
        self.act5  = nn.ELU(inplace=True)
        self.pool5 = nn.MaxPool2d(2, 2) # -> [512,  16,  16]

        self.conv6 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.bn6   = nn.BatchNorm2d(512)
        self.act6  = nn.ELU(inplace=True)
        self.pool6 = nn.MaxPool2d(2, 2) # -> [512,   8,   8]

        self.dropout = nn.Dropout(p=dropout_prob)

        # Flattened feature size: 512 * 8 * 8 = 32768
        self.fc1     = nn.Linear(512 * 8 * 8, 1024)
        self.bn_fc1  = nn.BatchNorm1d(1024)
        self.act_fc1 = nn.ELU(inplace=True)
        self.fc2     = nn.Linear(1024, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.act1(self.bn1(self.conv1(x))))
        x = self.pool2(self.act2(self.bn2(self.conv2(x))))
        x = self.pool3(self.act3(self.bn3(self.conv3(x))))
        x = self.pool4(self.act4(self.bn4(self.conv4(x))))
        x = self.pool5(self.act5(self.bn5(self.conv5(x))))
        x = self.pool6(self.act6(self.bn6(self.conv6(x))))
        x = x.view(x.size(0), -1) # flatten -> [B, 32768]
        x = self.dropout(self.act_fc1(self.bn_fc1(self.fc1(x))))
        return self.fc2(x)


# --------------------------------------------------------------------
# Model, loss, optimizer
# --------------------------------------------------------------------

model     = SecondCNN(in_channels=3, num_classes=5, dropout_prob=0.5).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)


# --------------------------------------------------------------------
# Train / Eval / Save
# --------------------------------------------------------------------

best_val_kappa   = float("-inf")
patience_left    = PATIENCE

for epoch in range(1, NUM_EPOCHS + 1):
    print(f"\nEpoch [{epoch}/{NUM_EPOCHS}]")

    # Training
    model.train()
    running_loss = 0.0
    for data, targets in tqdm(train_loader, desc="Training"):
        data, targets = data.to(device), targets.to(device)
        optimizer.zero_grad()
        loss = criterion(model(data), targets)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    avg_train_loss = running_loss / len(train_loader)

    # Validation
    model.eval()
    val_running_loss = 0.0
    val_acc   = tm.Accuracy(task="multiclass", num_classes=5).to(device)
    val_kappa = tm.CohenKappa(task="multiclass", num_classes=5, weights="quadratic").to(device)
    all_val_preds, all_val_labels = [], []

    with torch.no_grad():
        for val_images, val_labels in tqdm(val_loader, desc="Validation"):
            val_images, val_labels = val_images.to(device), val_labels.to(device)
            val_outputs = model(val_images)
            val_running_loss += criterion(val_outputs, val_labels).item()
            _, val_preds = torch.max(val_outputs, 1)
            val_acc.update(val_preds, val_labels)
            val_kappa.update(val_preds, val_labels)
            all_val_preds.extend(val_preds.cpu().numpy())
            all_val_labels.extend(val_labels.cpu().numpy())

    avg_val_loss      = val_running_loss / len(val_loader)
    current_val_acc   = val_acc.compute().item()
    current_val_kappa = val_kappa.compute().item()

    print(
        f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
        f"Val Acc: {current_val_acc:.4f} | Val Kappa: {current_val_kappa:.4f}"
    )
    wandb.log({
        "epoch":      epoch,
        "train_loss": avg_train_loss,
        "val_loss":   avg_val_loss,
        "val_acc":    current_val_acc,
        "val_kappa":  current_val_kappa,
    })

    # Confusion matrix
    cm = confusion_matrix(all_val_labels, all_val_preds)
    print(f"\nConfusion matrix (true rows * pred cols):\n{cm}\n")

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix - Epoch {epoch}")
    wandb.log({"conf_matrix": wandb.Image(fig)}, step=epoch)
    plt.close(fig)

    # Early stopping on val kappa + save best
    if current_val_kappa > best_val_kappa:
        best_val_kappa = current_val_kappa
        patience_left  = PATIENCE
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "val_kappa": best_val_kappa,
        }, CKPT_PATH)
        wandb.run.summary["best_val_kappa"] = best_val_kappa
        wandb.run.summary["best_epoch"]     = epoch
        print(f"** Saved new BEST checkpoint -> {CKPT_PATH} (Val Kappa={best_val_kappa:.4f}) **")
    else:
        patience_left -= 1
        print(f"No improvement. Early-stopping patience left: {patience_left}")
        if patience_left <= 0:
            print("Early stopping triggered.")
            break

wandb.finish()


# --------------------------------------------------------------------
# Final evaluation on val set
# --------------------------------------------------------------------

# Load best checkpoint for final evaluation
ckpt = torch.load(CKPT_PATH, map_location=device)
model.load_state_dict(ckpt["model_state"])
model.eval()
print(f"\nLoaded best checkpoint (epoch {ckpt['epoch']}, val kappa {ckpt['val_kappa']:.4f})")

acc       = tm.Accuracy(task="multiclass", num_classes=5).to(device)
precision = tm.Precision(task="multiclass", num_classes=5).to(device)
recall    = tm.Recall(task="multiclass", num_classes=5).to(device)
kappa     = tm.CohenKappa(task="multiclass", num_classes=5, weights="quadratic").to(device)

acc_cls       = tm.Accuracy(task="multiclass", num_classes=5, average="none").to(device)
precision_cls = tm.Precision(task="multiclass", num_classes=5, average="none").to(device)
recall_cls    = tm.Recall(task="multiclass", num_classes=5, average="none").to(device)

all_preds, all_labels = [], []

with torch.no_grad():
    for images, labels in tqdm(val_loader, desc="Final Evaluation"):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        acc.update(preds, labels);       precision.update(preds, labels)
        recall.update(preds, labels);    kappa.update(preds, labels)
        acc_cls.update(preds, labels);   precision_cls.update(preds, labels)
        recall_cls.update(preds, labels)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

print(f"\n{'='*50}")
print(f"QWK: {kappa.compute().item():.4f}")
print(f"Accuracy: {acc.compute().item():.4f}")
print(f"{'='*50}")

per_class_acc       = acc_cls.compute()
per_class_precision = precision_cls.compute()
per_class_recall    = recall_cls.compute()

print("\nPer-class metrics:")
for i in range(5):
    print(
        f"  Class {i}: "
        f"Acc={per_class_acc[i]:.3f}  "
        f"Precision={per_class_precision[i]:.3f}  "
        f"Recall={per_class_recall[i]:.3f}"
    )

# Confusion matrix
cm = confusion_matrix(all_labels, all_preds)
print(f"\nConfusion matrix (true rows * pred cols):\n{cm}\n")

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=range(5), yticklabels=range(5))
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title(f"Final Evaluation | QWK={kappa.compute().item():.4f}")
plt.tight_layout()
plt.savefig("confusion_matrix_final.png", dpi=150)
plt.show()
print("Confusion matrix saved to confusion_matrix_final.png")
