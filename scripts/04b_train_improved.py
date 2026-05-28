#!/usr/bin/env python3
"""
Script 04b: Improved Training — Focal Loss + Two-Stage + Binary & 3-Class
Paper: Biofilm-Aware Deep Learning for Chronic Wound Infection Detection
Author: Bipul Bhattarai, Sulav Dahal, Naina Maharjan
        University of South Dakota

Improvements over Script 04:
  1. Focal Loss — focuses on hard/rare examples (High, Medium classes)
  2. Two-stage training — freeze backbone for 10 epochs, then unfreeze
  3. Reports BOTH binary (Low vs Elevated) and 3-class results
  4. Comparison table vs Script 04 baseline
"""

import pathlib
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
import timm
from PIL import Image
from collections import Counter
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, roc_auc_score, accuracy_score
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
IMG_SIZE        = 224
BATCH_SIZE      = 32
NUM_WORKERS     = 0
NUM_EPOCHS      = 60
LR_HEAD         = 3e-4      # Stage 1: head only
LR_FINETUNE     = 5e-5      # Stage 2: full model
WEIGHT_DECAY    = 1e-4
PATIENCE        = 12
FREEZE_EPOCHS   = 10        # epochs to freeze backbone
FOCAL_GAMMA     = 2.0       # Focal Loss gamma
BACKBONE        = "efficientnet_b3"
IMAGENET_MEAN   = [0.485, 0.456, 0.406]
IMAGENET_STD    = [0.229, 0.224, 0.225]
SEED            = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

device = "mps" if torch.backends.mps.is_available() else \
         "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 60)
print("Script 04b: Improved BRS-Fused EfficientNet-B3")
print("=" * 60)
print(f"\n  Device         : {device}")
print(f"  Focal Loss γ   : {FOCAL_GAMMA}")
print(f"  Freeze epochs  : {FREEZE_EPOCHS}")
print(f"  LR (head)      : {LR_HEAD}")
print(f"  LR (finetune)  : {LR_FINETUNE}")
print(f"  Max epochs     : {NUM_EPOCHS}")

# ════════════════════════════════════════════════════════════════════════════
# Focal Loss
# ════════════════════════════════════════════════════════════════════════════
class FocalLoss(nn.Module):
    """
    Focal Loss for class imbalance.
    Down-weights easy examples (Low risk) and focuses
    training on hard/rare examples (High, Medium risk).
    Reference: Lin et al., 2017 (RetinaNet)
    """
    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha     = alpha      # class weights tensor
        self.gamma     = gamma      # focusing parameter
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(
            inputs, targets, weight=self.alpha, reduction="none"
        )
        pt      = torch.exp(-ce_loss)          # probability of correct class
        focal   = (1 - pt) ** self.gamma * ce_loss

        if self.reduction == "mean":
            return focal.mean()
        return focal.sum()

# ════════════════════════════════════════════════════════════════════════════
# Dataset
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
    def __init__(self, dataframe, transform=None, task="3class"):
        self.df        = dataframe.reset_index(drop=True)
        self.transform = transform
        self.task      = task

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        try:
            img = Image.open(
                pathlib.Path(row["image_path"])
            ).convert("RGB")
        except Exception:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (128, 128, 128))
        if self.transform:
            img = self.transform(img)
        brs   = torch.tensor(
            [float(row["biofilm_risk_score"])], dtype=torch.float32)
        col   = "infection_binary" \
                if self.task == "binary" else "infection_label"
        label = torch.tensor(int(row[col]), dtype=torch.long)
        return img, brs, label

df_train = df[df["split"] == "train"].reset_index(drop=True)
df_val   = df[df["split"] == "validation"].reset_index(drop=True)
df_test  = df[df["split"] == "test"].reset_index(drop=True)

# ════════════════════════════════════════════════════════════════════════════
# Model
# ════════════════════════════════════════════════════════════════════════════
class BRSFusedEfficientNet(nn.Module):
    def __init__(self, backbone_name="efficientnet_b3",
                 num_classes=3, dropout=0.4):
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name, pretrained=True, num_classes=0)
        feat_dim = self.backbone.num_features
        self.fusion = nn.Sequential(
            nn.Linear(feat_dim + 1, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, image, brs):
        img_feat = self.backbone(image)
        fused    = torch.cat([img_feat, brs], dim=1)
        out      = self.fusion(fused)
        return self.classifier(out)

# ════════════════════════════════════════════════════════════════════════════
# Training function
# ════════════════════════════════════════════════════════════════════════════
def run_epoch(loader, model, criterion,
              optimizer=None, device="mps"):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []
    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for imgs, brs, labels in loader:
            imgs, brs, labels = (imgs.to(device),
                                 brs.to(device),
                                 labels.to(device))
            logits = model(imgs, brs)
            loss   = criterion(logits, labels)
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            all_preds.extend(logits.argmax(1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    avg_loss = total_loss / len(loader.dataset)
    f1 = f1_score(all_labels, all_preds,
                  average="weighted", zero_division=0)
    return avg_loss, f1, all_preds, all_labels

# ════════════════════════════════════════════════════════════════════════════
# Train helper — runs full training for a given task
# ════════════════════════════════════════════════════════════════════════════
def train_task(task, num_classes, label_names, ckpt_name):
    print(f"\n{'='*60}")
    print(f"TASK: {task.upper()} | Classes: {label_names}")
    print(f"{'='*60}")

    # DataLoaders
    train_labels = df_train[
        "infection_binary" if task=="binary" else "infection_label"
    ].values
    class_counts  = Counter(train_labels)
    class_weights = {
        c: len(train_labels) / (num_classes * n)
        for c, n in class_counts.items()
    }
    sample_weights = torch.tensor(
        [class_weights[l] for l in train_labels], dtype=torch.float)
    sampler = WeightedRandomSampler(
        sample_weights, len(sample_weights), replacement=True)

    train_loader = DataLoader(
        WoundDataset(df_train, train_transform, task),
        batch_size=BATCH_SIZE, sampler=sampler,
        num_workers=NUM_WORKERS)
    val_loader = DataLoader(
        WoundDataset(df_val, val_test_transform, task),
        batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS)
    test_loader = DataLoader(
        WoundDataset(df_test, val_test_transform, task),
        batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS)

    print(f"\n  Train={len(df_train)} Val={len(df_val)} "
          f"Test={len(df_test)}")
    print(f"  Class dist (train): {dict(class_counts)}")
    print(f"  Class weights     : "
          f"{ {k: round(v,3) for k,v in class_weights.items()} }")

    # Model
    model = BRSFusedEfficientNet(
        BACKBONE, num_classes).to(device)

    # Loss + optimizer
    alpha = torch.tensor(
        [class_weights[i] for i in range(num_classes)],
        dtype=torch.float).to(device)
    criterion = FocalLoss(alpha=alpha, gamma=FOCAL_GAMMA)

    # Stage 1: freeze backbone
    for p in model.backbone.parameters():
        p.requires_grad = False
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)

    print(f"\n  Stage 1: backbone FROZEN for {FREEZE_EPOCHS} epochs")

    # Training loop
    best_val_f1  = 0.0
    best_epoch   = 0
    patience_cnt = 0
    history      = {"train_loss":[], "train_f1":[],
                    "val_loss":[], "val_f1":[]}
    ckpt_path    = MODELS / ckpt_name

    print(f"\n{'─'*60}")
    print(f"{'Ep':>4} {'TrLoss':>8} {'TrF1':>7} "
          f"{'VlLoss':>8} {'VlF1':>7} {'Stage':>8}")
    print(f"{'─'*60}")

    for epoch in range(1, NUM_EPOCHS + 1):

        # Stage 2: unfreeze backbone at FREEZE_EPOCHS
        if epoch == FREEZE_EPOCHS + 1:
            print(f"\n  Stage 2: backbone UNFROZEN — fine-tuning LR={LR_FINETUNE}")
            for p in model.backbone.parameters():
                p.requires_grad = True
            optimizer = optim.AdamW(
                model.parameters(),
                lr=LR_FINETUNE,
                weight_decay=WEIGHT_DECAY)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=NUM_EPOCHS - FREEZE_EPOCHS,
                eta_min=1e-6)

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

        stage = "frozen" if epoch <= FREEZE_EPOCHS else "tuning"
        elapsed = time.time() - t0
        marker  = ""

        if vl_f1 > best_val_f1:
            best_val_f1  = vl_f1
            best_epoch   = epoch
            patience_cnt = 0
            torch.save({
                "epoch"      : epoch,
                "model_state": model.state_dict(),
                "val_f1"     : vl_f1,
            }, ckpt_path)
            marker = " ✅"

        else:
            patience_cnt += 1

        print(f"{epoch:>4} {tr_loss:>8.4f} {tr_f1:>7.4f} "
              f"{vl_loss:>8.4f} {vl_f1:>7.4f} {stage:>8} "
              f"({elapsed:.0f}s){marker}")

        if patience_cnt >= PATIENCE:
            print(f"\n  Early stopping at epoch {epoch}")
            break

    print(f"{'─'*60}")
    print(f"  Best val F1 = {best_val_f1:.4f} at epoch {best_epoch}")

    # Test evaluation
    print(f"\n  Loading best model for test evaluation...")
    ckpt = torch.load(ckpt_path, map_location=device,
                      weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    _, _, test_preds, test_labels = run_epoch(
        test_loader, model, criterion, None, device)

    report = classification_report(
        test_labels, test_preds,
        target_names=label_names, zero_division=0)
    print(f"\n{report}")

    macro_f1    = f1_score(test_labels, test_preds,
                           average="macro", zero_division=0)
    weighted_f1 = f1_score(test_labels, test_preds,
                           average="weighted", zero_division=0)
    accuracy    = accuracy_score(test_labels, test_preds)

    print(f"  Macro F1    : {macro_f1:.4f}")
    print(f"  Weighted F1 : {weighted_f1:.4f}")
    print(f"  Accuracy    : {accuracy:.4f}")

    # Figures
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    title = (f"BRS-Fused EfficientNet-B3 [{task}] — "
             f"Focal Loss + Two-Stage Training\n"
             f"Val F1={best_val_f1:.4f} | "
             f"Test Weighted F1={weighted_f1:.4f}")
    fig.suptitle(title, fontsize=12, fontweight="bold")

    # Loss curve
    ep_x = range(1, len(history["train_loss"]) + 1)
    ax   = axes[0]
    ax.plot(ep_x, history["train_loss"], "b-", label="Train")
    ax.plot(ep_x, history["val_loss"],   "r-", label="Val")
    ax.axvline(FREEZE_EPOCHS, color="orange", linestyle="--",
               alpha=0.7, label="Unfreeze")
    ax.axvline(best_epoch, color="green", linestyle="--",
               alpha=0.7, label=f"Best (ep {best_epoch})")
    ax.set_title("A. Loss Curves")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Focal Loss")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # F1 curve
    ax = axes[1]
    ax.plot(ep_x, history["train_f1"], "b-", label="Train F1")
    ax.plot(ep_x, history["val_f1"],   "r-", label="Val F1")
    ax.axvline(FREEZE_EPOCHS, color="orange", linestyle="--",
               alpha=0.7, label="Unfreeze")
    ax.axvline(best_epoch, color="green", linestyle="--",
               alpha=0.7, label=f"Best (ep {best_epoch})")
    ax.set_title("B. F1 Curves")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weighted F1")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Confusion matrix
    ax = axes[2]
    cm = confusion_matrix(test_labels, test_preds)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=label_names,
                yticklabels=label_names, ax=ax)
    ax.set_title("C. Confusion Matrix (Test)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    plt.tight_layout()
    fig_path = FIG_DIR / f"Fig_improved_{task}.png"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\n  ✅ Figure: {fig_path}")

    return {
        "task"        : task,
        "best_epoch"  : best_epoch,
        "best_val_f1" : round(best_val_f1, 4),
        "test_macro_f1"   : round(macro_f1, 4),
        "test_weighted_f1": round(weighted_f1, 4),
        "test_accuracy"   : round(accuracy, 4),
    }, history

# ════════════════════════════════════════════════════════════════════════════
# Run both tasks
# ════════════════════════════════════════════════════════════════════════════
all_results = {}

# Task 1: Binary (Low vs Elevated)
res_bin, hist_bin = train_task(
    task        = "binary",
    num_classes = 2,
    label_names = ["Low", "Elevated"],
    ckpt_name   = "best_model_binary.pt",
)
all_results["binary"] = res_bin

# Task 2: 3-class (Low / Medium / High)
res_3cl, hist_3cl = train_task(
    task        = "3class",
    num_classes = 3,
    label_names = ["Low", "Medium", "High"],
    ckpt_name   = "best_model_3class.pt",
)
all_results["3class"] = res_3cl

# ════════════════════════════════════════════════════════════════════════════
# Comparison Table vs Baseline (Script 04)
# ════════════════════════════════════════════════════════════════════════════
baseline = {
    "task"             : "3class",
    "best_val_f1"      : 0.8017,
    "test_macro_f1"    : 0.5329,
    "test_weighted_f1" : 0.7718,
    "test_accuracy"    : 0.7299,
}

print(f"\n{'='*60}")
print("COMPARISON: Baseline vs Improved")
print(f"{'='*60}")
print(f"\n  {'Metric':<25} {'Baseline':>10} {'Binary':>10} {'3-Class':>10}")
print(f"  {'-'*55}")
metrics = [
    ("Val F1 (best)",      "best_val_f1"),
    ("Test Weighted F1",   "test_weighted_f1"),
    ("Test Macro F1",      "test_macro_f1"),
    ("Test Accuracy",      "test_accuracy"),
]
for name, key in metrics:
    b  = baseline.get(key, 0)
    bn = res_bin.get(key, 0)
    t  = res_3cl.get(key, 0)
    print(f"  {name:<25} {b:>10.4f} {bn:>10.4f} {t:>10.4f}")

# Save all results
all_results["baseline_04"] = baseline
with open(PROCESSED / "training_results_improved.json", "w") as f:
    json.dump(all_results, f, indent=2)

print(f"\n  ✅ Results saved: {PROCESSED}/training_results_improved.json")
print(f"\n{'='*60}")
print("KEY RESULTS SUMMARY")
print(f"{'='*60}")
print(f"  Binary  — Weighted F1 : {res_bin['test_weighted_f1']:.4f}")
print(f"  3-Class — Weighted F1 : {res_3cl['test_weighted_f1']:.4f}")
print(f"  Baseline (Script 04)  : 0.7718")
print(f"\n✅ Next: python3 scripts/05_shap_explain.py")
