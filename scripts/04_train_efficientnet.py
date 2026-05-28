#!/usr/bin/env python3
"""
Script 04: Train BRS-Fused EfficientNet-B3 for Wound Infection Classification
Paper: Biofilm-Aware Deep Learning for Chronic Wound Infection Detection
Author: Bipul Bhattarai, Sulav Dahal, Naina Maharjan
        University of South Dakota

Architecture (novel contribution):
  EfficientNet-B3 backbone (ImageNet pretrained)
       ↓
  Global Average Pooling → 1536-dim image features
       +
  Biofilm Risk Score (BRS scalar, 1-dim)
       ↓
  Fusion layer: concat → FC(1537→512) → ReLU → Dropout
       ↓
  Classification head: FC(512→3)
       ↓
  Softmax → {Low, Medium, High} infection risk

Why BRS fusion matters:
  - All prior wound papers use image features only
  - BRS encodes expert clinical knowledge (Erythema, Exudate, Edema, Healing)
  - Fusion of visual + clinical biofilm signal is the paper's novelty
"""

import pathlib
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
import timm
from PIL import Image
from collections import Counter
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, roc_auc_score
)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
PROCESSED = pathlib.Path("data/processed")
MODELS    = pathlib.Path("models")
FIG_DIR   = pathlib.Path("figures")
MODELS.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────
IMG_SIZE      = 224
BATCH_SIZE    = 32
NUM_WORKERS   = 0
NUM_EPOCHS    = 50
LR            = 1e-4
WEIGHT_DECAY  = 1e-4
PATIENCE      = 10        # early stopping patience
BACKBONE      = "efficientnet_b3"
NUM_CLASSES   = 3
LABEL_NAMES   = ["Low", "Medium", "High"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
SEED          = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

device = "mps" if torch.backends.mps.is_available() else \
         "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 60)
print("Script 04: BRS-Fused EfficientNet-B3 Training")
print("=" * 60)
print(f"\n  Backbone : {BACKBONE}")
print(f"  Device   : {device}")
print(f"  Epochs   : {NUM_EPOCHS} (early stop patience={PATIENCE})")
print(f"  LR       : {LR}")
print(f"  Batch    : {BATCH_SIZE}")

# ════════════════════════════════════════════════════════════════════════════
# Dataset + DataLoader (copy from Script 03 — self-contained)
# ════════════════════════════════════════════════════════════════════════════
df = pd.read_csv(PROCESSED / "surgwound_with_brs.csv")

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.2),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2,
                           saturation=0.1, hue=0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])
val_test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

class WoundDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df        = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        try:
            img = Image.open(pathlib.Path(row["image_path"])).convert("RGB")
        except Exception:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (128, 128, 128))
        if self.transform:
            img = self.transform(img)
        brs   = torch.tensor([float(row["biofilm_risk_score"])],
                             dtype=torch.float32)
        label = torch.tensor(int(row["infection_label"]), dtype=torch.long)
        return img, brs, label

df_train = df[df["split"] == "train"].reset_index(drop=True)
df_val   = df[df["split"] == "validation"].reset_index(drop=True)
df_test  = df[df["split"] == "test"].reset_index(drop=True)

# Weighted sampler
train_labels  = df_train["infection_label"].values
class_counts  = Counter(train_labels)
class_weights = {c: len(train_labels) / (NUM_CLASSES * n)
                 for c, n in class_counts.items()}
sample_weights = torch.tensor(
    [class_weights[l] for l in train_labels], dtype=torch.float)
sampler = WeightedRandomSampler(sample_weights, len(sample_weights),
                                replacement=True)

train_loader = DataLoader(WoundDataset(df_train, train_transform),
                          batch_size=BATCH_SIZE, sampler=sampler,
                          num_workers=NUM_WORKERS)
val_loader   = DataLoader(WoundDataset(df_val, val_test_transform),
                          batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS)
test_loader  = DataLoader(WoundDataset(df_test, val_test_transform),
                          batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS)

print(f"\n✅ Data: Train={len(df_train)} Val={len(df_val)} "
      f"Test={len(df_test)}")

# ════════════════════════════════════════════════════════════════════════════
# Model: BRS-Fused EfficientNet-B3
# ════════════════════════════════════════════════════════════════════════════
class BRSFusedEfficientNet(nn.Module):
    """
    EfficientNet-B3 with Biofilm Risk Score (BRS) fusion.

    Novel contribution: BRS scalar is concatenated with image features
    before the classification head, allowing the model to leverage
    clinical biofilm knowledge alongside visual features.
    """
    def __init__(self, backbone_name="efficientnet_b3",
                 num_classes=3, dropout=0.4):
        super().__init__()

        # Load pretrained EfficientNet-B3 (ImageNet)
        self.backbone = timm.create_model(
            backbone_name, pretrained=True, num_classes=0
        )
        feat_dim = self.backbone.num_features  # 1536 for B3

        # BRS fusion: image features (1536) + BRS (1) → 1537
        self.fusion = nn.Sequential(
            nn.Linear(feat_dim + 1, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        # Classification head
        self.classifier = nn.Linear(512, num_classes)

        print(f"\n  Model architecture:")
        print(f"    Backbone   : {backbone_name} (pretrained ImageNet)")
        print(f"    Image feat : {feat_dim}-dim")
        print(f"    BRS input  : 1-dim scalar")
        print(f"    Fusion     : {feat_dim+1} → 512 → {num_classes}")
        total = sum(p.numel() for p in self.parameters())
        train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"    Parameters : {total:,} total | {train:,} trainable")

    def forward(self, image, brs):
        # Extract image features
        img_feat = self.backbone(image)          # [B, 1536]
        # Concatenate BRS score
        fused    = torch.cat([img_feat, brs], dim=1)  # [B, 1537]
        # Fusion + classification
        out      = self.fusion(fused)            # [B, 512]
        logits   = self.classifier(out)          # [B, 3]
        return logits

model = BRSFusedEfficientNet(BACKBONE, NUM_CLASSES).to(device)

# ════════════════════════════════════════════════════════════════════════════
# Loss, Optimizer, Scheduler
# ════════════════════════════════════════════════════════════════════════════
# Inverse class frequency weights for loss
loss_weights = torch.tensor(
    [class_weights[i] for i in range(NUM_CLASSES)],
    dtype=torch.float
).to(device)
criterion  = nn.CrossEntropyLoss(weight=loss_weights)
optimizer  = optim.AdamW(model.parameters(), lr=LR,
                         weight_decay=WEIGHT_DECAY)
scheduler  = optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=NUM_EPOCHS, eta_min=1e-6
)

print(f"\n  Loss       : CrossEntropyLoss (class-weighted)")
print(f"  Optimizer  : AdamW lr={LR} wd={WEIGHT_DECAY}")
print(f"  Scheduler  : CosineAnnealingLR")

# ════════════════════════════════════════════════════════════════════════════
# Training + Validation Loop
# ════════════════════════════════════════════════════════════════════════════
def run_epoch(loader, model, criterion, optimizer=None, device="mps"):
    """Run one epoch. If optimizer provided → training, else → eval."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss, all_preds, all_labels = 0.0, [], []
    ctx = torch.enable_grad() if is_train else torch.no_grad()

    with ctx:
        for imgs, brs, labels in loader:
            imgs   = imgs.to(device)
            brs    = brs.to(device)
            labels = labels.to(device)

            logits = model(imgs, brs)
            loss   = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(labels)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    f1 = f1_score(all_labels, all_preds, average="weighted",
                  zero_division=0)
    return avg_loss, f1, all_preds, all_labels

print(f"\n{'─'*60}")
print(f"{'Epoch':>5} {'Train Loss':>10} {'Train F1':>9} "
      f"{'Val Loss':>9} {'Val F1':>8} {'LR':>8}")
print(f"{'─'*60}")

history = {"train_loss":[], "train_f1":[], "val_loss":[], "val_f1":[]}
best_val_f1   = 0.0
best_epoch    = 0
patience_cnt  = 0
best_ckpt     = MODELS / "best_model.pt"

for epoch in range(1, NUM_EPOCHS + 1):
    t0 = time.time()

    tr_loss, tr_f1, _, _ = run_epoch(
        train_loader, model, criterion, optimizer, device)
    vl_loss, vl_f1, _, _ = run_epoch(
        val_loader, model, criterion, None, device)
    scheduler.step()

    history["train_loss"].append(tr_loss)
    history["train_f1"].append(tr_f1)
    history["val_loss"].append(vl_loss)
    history["val_f1"].append(vl_f1)

    elapsed = time.time() - t0
    lr_now  = scheduler.get_last_lr()[0]

    print(f"{epoch:>5} {tr_loss:>10.4f} {tr_f1:>9.4f} "
          f"{vl_loss:>9.4f} {vl_f1:>8.4f} {lr_now:>8.6f}  "
          f"({elapsed:.0f}s)")

    # Save best model
    if vl_f1 > best_val_f1:
        best_val_f1  = vl_f1
        best_epoch   = epoch
        patience_cnt = 0
        torch.save({
            "epoch"      : epoch,
            "model_state": model.state_dict(),
            "optimizer"  : optimizer.state_dict(),
            "val_f1"     : vl_f1,
            "val_loss"   : vl_loss,
        }, best_ckpt)
        print(f"       ✅ Best model saved (val F1={vl_f1:.4f})")
    else:
        patience_cnt += 1
        if patience_cnt >= PATIENCE:
            print(f"\n  Early stopping at epoch {epoch} "
                  f"(no improvement for {PATIENCE} epochs)")
            break

print(f"{'─'*60}")
print(f"  Best val F1 = {best_val_f1:.4f} at epoch {best_epoch}")

# ════════════════════════════════════════════════════════════════════════════
# Test Evaluation with Best Model
# ════════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("Test Set Evaluation (Best Model)")
print(f"{'='*60}")

ckpt = torch.load(best_ckpt, map_location=device, weights_only=True)
model.load_state_dict(ckpt["model_state"])

_, _, test_preds, test_labels = run_epoch(
    test_loader, model, criterion, None, device)
report = classification_report(
    test_labels, test_preds,
    target_names=LABEL_NAMES, zero_division=0
)
print(f"\n{report}")

# Macro and weighted metrics
macro_f1  = f1_score(test_labels, test_preds,
                     average="macro", zero_division=0)
weighted_f1 = f1_score(test_labels, test_preds,
                       average="weighted", zero_division=0)
print(f"  Macro F1    : {macro_f1:.4f}")
print(f"  Weighted F1 : {weighted_f1:.4f}")

# ════════════════════════════════════════════════════════════════════════════
# Figures
# ════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle(
    f"BRS-Fused EfficientNet-B3 — Wound Infection Classification\n"
    f"Best Val F1={best_val_f1:.4f} | Test Weighted F1={weighted_f1:.4f}",
    fontsize=13, fontweight="bold"
)

# Panel A: Training curves
ax = axes[0]
epochs_x = range(1, len(history["train_loss"]) + 1)
ax.plot(epochs_x, history["train_loss"], "b-", label="Train Loss")
ax.plot(epochs_x, history["val_loss"],   "r-", label="Val Loss")
ax.axvline(best_epoch, color="green", linestyle="--",
           alpha=0.7, label=f"Best epoch ({best_epoch})")
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.set_title("A. Training & Validation Loss")
ax.legend()
ax.grid(alpha=0.3)

# Panel B: F1 curves
ax = axes[1]
ax.plot(epochs_x, history["train_f1"], "b-", label="Train F1")
ax.plot(epochs_x, history["val_f1"],   "r-", label="Val F1")
ax.axvline(best_epoch, color="green", linestyle="--",
           alpha=0.7, label=f"Best epoch ({best_epoch})")
ax.set_xlabel("Epoch")
ax.set_ylabel("Weighted F1")
ax.set_title("B. Training & Validation F1")
ax.legend()
ax.grid(alpha=0.3)

# Panel C: Confusion matrix
ax = axes[2]
cm = confusion_matrix(test_labels, test_preds)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=LABEL_NAMES,
            yticklabels=LABEL_NAMES, ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("C. Confusion Matrix (Test Set)")

plt.tight_layout()
fig_path = FIG_DIR / "Fig_training_results.png"
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"\n  ✅ Training figure: {fig_path}")

# Save results JSON
results = {
    "backbone"    : BACKBONE,
    "best_epoch"  : best_epoch,
    "best_val_f1" : round(best_val_f1, 4),
    "test_macro_f1"   : round(macro_f1, 4),
    "test_weighted_f1": round(weighted_f1, 4),
    "n_train"    : len(df_train),
    "n_val"      : len(df_val),
    "n_test"     : len(df_test),
    "img_size"   : IMG_SIZE,
    "epochs_run" : len(history["train_loss"]),
}
with open(PROCESSED / "training_results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"  ✅ Results JSON: {PROCESSED}/training_results.json")

print(f"\n{'='*60}")
print("KEY RESULTS")
print(f"{'='*60}")
print(f"  Best Val F1     : {best_val_f1:.4f} (epoch {best_epoch})")
print(f"  Test Macro F1   : {macro_f1:.4f}")
print(f"  Test Weighted F1: {weighted_f1:.4f}")
print(f"\n✅ Next: python3 scripts/05_shap_explain.py")
