#!/usr/bin/env python3
"""
Script 04d: Domain-Adaptive Pre-training + Fine-tuning
Paper: Biofilm-Aware Deep Learning for Chronic Wound Infection Detection
Author: Bipul Bhattarai, Sulav Dahal, Naina Maharjan
        University of South Dakota

Two-phase approach:
  Phase 1 — Domain Pre-training (wound image classification)
    Train EfficientNet-B3 on 4,766 unlabeled wound images
    from AZH + FUSeg + Medetec using wound TYPE as proxy label
    This teaches the backbone wound-specific visual features
    before fine-tuning on infection labels.

  Phase 2 — BRS-Fused Fine-tuning
    Load pre-trained backbone weights
    Add BRS fusion head
    Fine-tune on SurgWound 686 images with infection labels
    Use Focal Loss + two-stage training

Expected improvement: +3-8% F1 over ImageNet-only initialization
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
    f1_score, accuracy_score, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
PROCESSED = pathlib.Path("data/processed")
MODELS    = pathlib.Path("models")
FIG_DIR   = pathlib.Path("figures")
RAW       = pathlib.Path("data/raw")
MODELS.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────
IMG_SIZE       = 224
BATCH_SIZE     = 32
NUM_WORKERS    = 0
BACKBONE       = "efficientnet_b3"
IMAGENET_MEAN  = [0.485, 0.456, 0.406]
IMAGENET_STD   = [0.229, 0.224, 0.225]

# Phase 1 config
P1_EPOCHS      = 30
P1_LR          = 1e-3
P1_PATIENCE    = 7

# Phase 2 config
P2_EPOCHS      = 60
P2_LR_HEAD     = 3e-4
P2_LR_FINETUNE = 5e-5
P2_FREEZE_EPS  = 10
P2_PATIENCE    = 12
FOCAL_GAMMA    = 2.0

NUM_CLASSES    = 2
LABEL_NAMES    = ["Low", "Elevated"]
SEED           = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

device = "mps" if torch.backends.mps.is_available() else \
         "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 60)
print("Script 04d: Domain Pre-training + BRS-Fused Fine-tuning")
print("=" * 60)
print(f"\n  Device  : {device}")
print(f"  Backbone: {BACKBONE}")
print(f"  Phase 1 : {P1_EPOCHS} epochs on wound pre-training data")
print(f"  Phase 2 : {P2_EPOCHS} epochs on SurgWound + BRS")

# ── Shared transforms ─────────────────────────────────────────────────────────
pretrain_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=20),
    transforms.ColorJitter(brightness=0.3, contrast=0.3,
                           saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])
finetune_transform = transforms.Compose([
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
val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# ════════════════════════════════════════════════════════════════════════════
# PHASE 1 DATASET — Wound type classification for domain pre-training
# ════════════════════════════════════════════════════════════════════════════
class PretrainDataset(Dataset):
    """
    Combines AZH + FUSeg + Medetec images.
    Uses source dataset as proxy label for domain learning.
    Labels: 0=AZH, 1=FUSeg, 2=Medetec
    Goal: teach backbone wound-specific visual features.
    """
    def __init__(self, image_paths, labels, transform=None):
        self.paths     = image_paths
        self.labels    = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.paths[idx]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (128, 128, 128))
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(self.labels[idx], dtype=torch.long)

def collect_images(folder, label, extensions=(".jpg",".jpeg",".png")):
    """Recursively collect all images from folder."""
    paths = []
    for ext in extensions:
        paths.extend(pathlib.Path(folder).rglob(f"*{ext}"))
        paths.extend(pathlib.Path(folder).rglob(f"*{ext.upper()}"))
    return [(str(p), label) for p in paths if p.is_file()]

print("\n[Phase 1] Collecting pre-training images...")

all_samples = []

# AZH
azh_dir = RAW / "azh" / "extracted"
if azh_dir.exists():
    azh = collect_images(azh_dir, label=0)
    all_samples.extend(azh)
    print(f"  AZH    : {len(azh):5d} images")
else:
    print(f"  AZH    : ❌ not found at {azh_dir}")

# FUSeg
fuseg_dir = RAW / "fuseg" / "repo" / "data" / "Foot Ulcer Segmentation Challenge"
if fuseg_dir.exists():
    fuseg = collect_images(fuseg_dir, label=1)
    all_samples.extend(fuseg)
    print(f"  FUSeg  : {len(fuseg):5d} images")
else:
    print(f"  FUSeg  : ❌ not found at {fuseg_dir}")

# Medetec
medetec_dir = RAW / "fuseg" / "repo" / "data" / "Medetec_foot_ulcer_224"
if medetec_dir.exists():
    med = collect_images(medetec_dir, label=2)
    all_samples.extend(med)
    print(f"  Medetec: {len(med):5d} images")
else:
    print(f"  Medetec: ❌ not found at {medetec_dir}")

# Also try cloned Medetec repo
medetec_repo = RAW / "medetec" / "repo" / "data"
if medetec_repo.exists():
    med2 = collect_images(medetec_repo, label=2)
    # Remove duplicates by filename
    existing = {pathlib.Path(p).name for p, _ in all_samples}
    med2 = [(p, l) for p, l in med2
            if pathlib.Path(p).name not in existing]
    all_samples.extend(med2)
    print(f"  Medetec2:{len(med2):5d} images (from cloned repo)")

print(f"\n  Total pre-training images: {len(all_samples)}")

if len(all_samples) < 100:
    print("  ❌ Too few pre-training images — check paths above")
    raise SystemExit(1)

# Shuffle + split 90/10
np.random.shuffle(all_samples)
split_idx      = int(len(all_samples) * 0.9)
train_samples  = all_samples[:split_idx]
val_samples    = all_samples[split_idx:]

train_paths_p1 = [s[0] for s in train_samples]
train_lbls_p1  = [s[1] for s in train_samples]
val_paths_p1   = [s[0] for s in val_samples]
val_lbls_p1    = [s[1] for s in val_samples]

n_pretrain_classes = len(set(train_lbls_p1))
print(f"  Train: {len(train_paths_p1)} | Val: {len(val_paths_p1)}")
print(f"  Classes: {n_pretrain_classes} (0=AZH, 1=FUSeg, 2=Medetec)")

pretrain_loader = DataLoader(
    PretrainDataset(train_paths_p1, train_lbls_p1, pretrain_transform),
    batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
preval_loader = DataLoader(
    PretrainDataset(val_paths_p1, val_lbls_p1, val_transform),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

# ── Phase 1 model ─────────────────────────────────────────────────────────────
print(f"\n  Building Phase 1 model ({BACKBONE})...")
pretrain_model = timm.create_model(
    BACKBONE, pretrained=True,
    num_classes=n_pretrain_classes
).to(device)

total = sum(p.numel() for p in pretrain_model.parameters())
print(f"  Parameters: {total:,}")

p1_criterion = nn.CrossEntropyLoss()
p1_optimizer = optim.AdamW(pretrain_model.parameters(),
                           lr=P1_LR, weight_decay=1e-4)
p1_scheduler = optim.lr_scheduler.CosineAnnealingLR(
    p1_optimizer, T_max=P1_EPOCHS, eta_min=1e-6)

# ── Phase 1 training ──────────────────────────────────────────────────────────
print(f"\n{'─'*60}")
print(f"PHASE 1: Domain Pre-training on {len(all_samples)} wound images")
print(f"{'─'*60}")
print(f"{'Ep':>4} {'TrLoss':>8} {'TrAcc':>7} "
      f"{'VlLoss':>8} {'VlAcc':>7}")
print(f"{'─'*60}")

p1_ckpt      = MODELS / "pretrained_backbone.pt"
best_val_acc = 0.0
p1_patience  = 0
p1_history   = {"tr_loss":[], "tr_acc":[], "vl_loss":[], "vl_acc":[]}

for epoch in range(1, P1_EPOCHS + 1):
    t0 = time.time()

    # Train
    pretrain_model.train()
    tr_loss, tr_correct, tr_total = 0.0, 0, 0
    for imgs, labels in pretrain_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits = pretrain_model(imgs)
        loss   = p1_criterion(logits, labels)
        p1_optimizer.zero_grad()
        loss.backward()
        p1_optimizer.step()
        tr_loss    += loss.item() * len(labels)
        tr_correct += (logits.argmax(1) == labels).sum().item()
        tr_total   += len(labels)
    p1_scheduler.step()

    # Val
    pretrain_model.eval()
    vl_loss, vl_correct, vl_total = 0.0, 0, 0
    with torch.no_grad():
        for imgs, labels in preval_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            logits = pretrain_model(imgs)
            loss   = p1_criterion(logits, labels)
            vl_loss    += loss.item() * len(labels)
            vl_correct += (logits.argmax(1) == labels).sum().item()
            vl_total   += len(labels)

    tr_loss_avg = tr_loss / tr_total
    tr_acc      = tr_correct / tr_total
    vl_loss_avg = vl_loss / vl_total
    vl_acc      = vl_correct / vl_total
    elapsed     = time.time() - t0

    p1_history["tr_loss"].append(tr_loss_avg)
    p1_history["tr_acc"].append(tr_acc)
    p1_history["vl_loss"].append(vl_loss_avg)
    p1_history["vl_acc"].append(vl_acc)

    marker = ""
    if vl_acc > best_val_acc:
        best_val_acc = vl_acc
        p1_patience  = 0
        # Save backbone weights only
        torch.save(pretrain_model.state_dict(), p1_ckpt)
        marker = " ✅"
    else:
        p1_patience += 1

    print(f"{epoch:>4} {tr_loss_avg:>8.4f} {tr_acc:>7.4f} "
          f"{vl_loss_avg:>8.4f} {vl_acc:>7.4f} "
          f"({elapsed:.0f}s){marker}")

    if p1_patience >= P1_PATIENCE:
        print(f"  Early stopping at epoch {epoch}")
        break

print(f"{'─'*60}")
print(f"  Best Phase 1 val accuracy: {best_val_acc:.4f}")
print(f"  ✅ Backbone saved: {p1_ckpt}")

# ════════════════════════════════════════════════════════════════════════════
# PHASE 2 — BRS-Fused Fine-tuning on SurgWound
# ════════════════════════════════════════════════════════════════════════════
print(f"\n{'─'*60}")
print("PHASE 2: BRS-Fused Fine-tuning on SurgWound")
print(f"{'─'*60}")

# Load SurgWound data
df       = pd.read_csv(PROCESSED / "surgwound_with_brs.csv")
df_train = df[df["split"] == "train"].reset_index(drop=True)
df_val   = df[df["split"] == "validation"].reset_index(drop=True)
df_test  = df[df["split"] == "test"].reset_index(drop=True)

print(f"  Train={len(df_train)} Val={len(df_val)} Test={len(df_test)}")

class WoundDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.tf = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        try:
            img = Image.open(
                pathlib.Path(row["image_path"])
            ).convert("RGB")
        except Exception:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (128,128,128))
        if self.tf:
            img = self.tf(img)
        brs   = torch.tensor([float(row["biofilm_risk_score"])],
                             dtype=torch.float32)
        label = torch.tensor(int(row["infection_binary"]),
                             dtype=torch.long)
        return img, brs, label

# Weighted sampler
train_labels  = df_train["infection_binary"].values
class_counts  = Counter(train_labels)
class_weights = {c: len(train_labels) / (NUM_CLASSES * n)
                 for c, n in class_counts.items()}
sample_weights = torch.tensor(
    [class_weights[l] for l in train_labels], dtype=torch.float)
sampler = WeightedRandomSampler(
    sample_weights, len(sample_weights), replacement=True)

train_loader = DataLoader(
    WoundDataset(df_train, finetune_transform),
    batch_size=BATCH_SIZE, sampler=sampler, num_workers=NUM_WORKERS)
val_loader   = DataLoader(
    WoundDataset(df_val, val_transform),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
test_loader  = DataLoader(
    WoundDataset(df_test, val_transform),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

# ── Phase 2 model — load pre-trained backbone ─────────────────────────────────
class BRSFusedModel(nn.Module):
    def __init__(self, backbone_name, num_classes, dropout=0.4):
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name, pretrained=False, num_classes=0)
        feat_dim      = self.backbone.num_features
        self.fusion   = nn.Sequential(
            nn.Linear(feat_dim + 1, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, image, brs):
        feat   = self.backbone(image)
        fused  = torch.cat([feat, brs], dim=1)
        return self.classifier(self.fusion(fused))

model_p2 = BRSFusedModel(BACKBONE, NUM_CLASSES).to(device)

# Load pre-trained backbone weights (excluding classification head)
print(f"\n  Loading pre-trained backbone from {p1_ckpt}...")
p1_state = torch.load(p1_ckpt, map_location=device, weights_only=True)

# Filter to backbone weights only (exclude classifier head from Phase 1)
backbone_state = {
    k.replace("backbone.", ""): v
    for k, v in p1_state.items()
    if not k.startswith("classifier") and not k.startswith("head")
}
# Load with strict=False to allow partial loading
missing, unexpected = model_p2.backbone.load_state_dict(
    backbone_state, strict=False)
print(f"  ✅ Backbone loaded | "
      f"missing={len(missing)} unexpected={len(unexpected)}")

# ── Focal Loss ────────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce  = F.cross_entropy(inputs, targets,
                              weight=self.alpha, reduction="none")
        pt  = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()

alpha     = torch.tensor(
    [class_weights[i] for i in range(NUM_CLASSES)],
    dtype=torch.float).to(device)
criterion = FocalLoss(alpha=alpha, gamma=FOCAL_GAMMA)

def run_epoch(loader, model, criterion, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []
    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for imgs, brs, labels in loader:
            imgs, brs, labels = (imgs.to(device), brs.to(device),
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

# ── Two-stage fine-tuning ─────────────────────────────────────────────────────
# Stage 1: freeze backbone
for p in model_p2.backbone.parameters():
    p.requires_grad = False
optimizer = optim.AdamW(
    filter(lambda p: p.requires_grad, model_p2.parameters()),
    lr=P2_LR_HEAD, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=P2_EPOCHS, eta_min=1e-6)

best_val_f1  = 0.0
best_epoch   = 0
patience_cnt = 0
p2_ckpt      = MODELS / "pretrained_brs_fused.pt"
p2_history   = {"tr_loss":[], "tr_f1":[], "vl_loss":[], "vl_f1":[]}

print(f"\n  Stage 1: backbone frozen for {P2_FREEZE_EPS} epochs")
print(f"\n{'─'*60}")
print(f"{'Ep':>4} {'TrLoss':>8} {'TrF1':>7} "
      f"{'VlLoss':>8} {'VlF1':>7} {'Stage':>8}")
print(f"{'─'*60}")

for epoch in range(1, P2_EPOCHS + 1):
    if epoch == P2_FREEZE_EPS + 1:
        print(f"  --- Stage 2: backbone unfrozen LR={P2_LR_FINETUNE} ---")
        for p in model_p2.backbone.parameters():
            p.requires_grad = True
        optimizer = optim.AdamW(
            model_p2.parameters(), lr=P2_LR_FINETUNE, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=P2_EPOCHS - P2_FREEZE_EPS, eta_min=1e-6)

    t0 = time.time()
    tr_loss, tr_f1, _, _ = run_epoch(
        train_loader, model_p2, criterion, optimizer)
    vl_loss, vl_f1, _, _ = run_epoch(
        val_loader, model_p2, criterion, None)
    scheduler.step()

    p2_history["tr_loss"].append(tr_loss)
    p2_history["tr_f1"].append(tr_f1)
    p2_history["vl_loss"].append(vl_loss)
    p2_history["vl_f1"].append(vl_f1)

    stage  = "frozen" if epoch <= P2_FREEZE_EPS else "tuning"
    marker = ""
    if vl_f1 > best_val_f1:
        best_val_f1, best_epoch = vl_f1, epoch
        patience_cnt = 0
        torch.save({"model_state": model_p2.state_dict(),
                    "val_f1": vl_f1, "epoch": epoch}, p2_ckpt)
        marker = " ✅"
    else:
        patience_cnt += 1

    elapsed = time.time() - t0
    print(f"{epoch:>4} {tr_loss:>8.4f} {tr_f1:>7.4f} "
          f"{vl_loss:>8.4f} {vl_f1:>7.4f} {stage:>8} "
          f"({elapsed:.0f}s){marker}")

    if patience_cnt >= P2_PATIENCE:
        print(f"  Early stopping at epoch {epoch}")
        break

print(f"{'─'*60}")
print(f"  Best val F1: {best_val_f1:.4f} at epoch {best_epoch}")

# ── Test evaluation ───────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("Test Evaluation — Pre-trained BRS-Fused Model")
print(f"{'='*60}")

ckpt = torch.load(p2_ckpt, map_location=device, weights_only=True)
model_p2.load_state_dict(ckpt["model_state"])
_, _, test_preds, test_labels = run_epoch(
    test_loader, model_p2, criterion, None)

report = classification_report(
    test_labels, test_preds,
    target_names=LABEL_NAMES, zero_division=0)
print(f"\n{report}")

weighted_f1 = f1_score(test_labels, test_preds,
                       average="weighted", zero_division=0)
macro_f1    = f1_score(test_labels, test_preds,
                       average="macro", zero_division=0)
accuracy    = accuracy_score(test_labels, test_preds)

elev_report = classification_report(
    test_labels, test_preds,
    target_names=LABEL_NAMES, output_dict=True, zero_division=0)
elev_recall = elev_report.get("Elevated", {}).get("recall", 0.0)

# ── Comparison table ──────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("COMPARISON: ImageNet-Init vs Domain Pre-trained")
print(f"{'='*60}")
print(f"\n  {'Variant':<35} {'WtF1':>8} {'MacF1':>8} "
      f"{'Acc':>8} {'ElevRec':>10}")
print(f"  {'-'*72}")

# Previous results from 04b
prev = [
    ("A: Image-Only (ImageNet)",    0.8024, 0.6540, 0.7810, 0.60),
    ("B: BRS-Only (LogReg)",        0.8340, 0.7290, 0.8102, 0.00),
    ("C: BRS-Fused (ImageNet)",     0.7842, 0.6534, 0.7518, 0.75),
    ("D: BRS-Fused (Pre-trained) ★",
     weighted_f1, macro_f1, accuracy, elev_recall),
]
for name, wf, mf, ac, er in prev:
    marker = " ←" if name.startswith("D") else ""
    print(f"  {name:<35} {wf:>8.4f} {mf:>8.4f} "
          f"{ac:>8.4f} {er:>10.4f}{marker}")

# ── Training curve figure ─────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle(
    f"Domain Pre-training + BRS-Fused Fine-tuning\n"
    f"Test Weighted F1={weighted_f1:.4f} | "
    f"Elevated Recall={elev_recall:.4f}",
    fontsize=13, fontweight="bold"
)

# Phase 1 loss
ax = axes[0, 0]
ep1 = range(1, len(p1_history["tr_loss"]) + 1)
ax.plot(ep1, p1_history["tr_loss"], "b-", label="Train")
ax.plot(ep1, p1_history["vl_loss"], "r-", label="Val")
ax.set_title("Phase 1: Domain Pre-training Loss")
ax.set_xlabel("Epoch")
ax.set_ylabel("CrossEntropy Loss")
ax.legend()
ax.grid(alpha=0.3)

# Phase 1 accuracy
ax = axes[0, 1]
ax.plot(ep1, p1_history["tr_acc"], "b-", label="Train Acc")
ax.plot(ep1, p1_history["vl_acc"], "r-", label="Val Acc")
ax.set_title(f"Phase 1: Wound Source Classification\n"
             f"(Best Val Acc={best_val_acc:.4f})")
ax.set_xlabel("Epoch")
ax.set_ylabel("Accuracy")
ax.legend()
ax.grid(alpha=0.3)

# Phase 2 F1
ax = axes[1, 0]
ep2 = range(1, len(p2_history["tr_f1"]) + 1)
ax.plot(ep2, p2_history["tr_f1"], "b-", label="Train F1")
ax.plot(ep2, p2_history["vl_f1"], "r-", label="Val F1")
ax.axvline(P2_FREEZE_EPS, color="orange", linestyle="--",
           alpha=0.7, label="Unfreeze")
ax.axvline(best_epoch, color="green", linestyle="--",
           alpha=0.7, label=f"Best (ep {best_epoch})")
ax.set_title(f"Phase 2: Fine-tuning F1\n"
             f"(Best Val F1={best_val_f1:.4f})")
ax.set_xlabel("Epoch")
ax.set_ylabel("Weighted F1")
ax.legend()
ax.grid(alpha=0.3)

# Comparison bar chart
ax = axes[1, 1]
variants   = ["A\nImage-Only", "B\nBRS-Only", "C\nBRS-Fused\n(ImageNet)",
              "D\nBRS-Fused\n(Pre-trained)"]
wf1_vals   = [r[1] for r in prev]
colors     = ["#3498db", "#e67e22", "#9b59b6", "#e74c3c"]
bars       = ax.bar(variants, wf1_vals, color=colors, alpha=0.85,
                    edgecolor="black")
ax.set_ylabel("Test Weighted F1")
ax.set_title("Comparison: All Variants")
ax.set_ylim(0.6, 1.0)
ax.grid(axis="y", alpha=0.3)
for bar, val in zip(bars, wf1_vals):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.005,
            f"{val:.4f}", ha="center", fontsize=9, fontweight="bold")

plt.tight_layout()
fig_path = FIG_DIR / "Fig_pretrain_finetune.png"
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"\n  ✅ Figure: {fig_path}")

# Save results
results = {
    "phase1_best_val_acc"  : round(best_val_acc, 4),
    "phase2_best_val_f1"   : round(best_val_f1, 4),
    "phase2_best_epoch"    : best_epoch,
    "test_weighted_f1"     : round(weighted_f1, 4),
    "test_macro_f1"        : round(macro_f1, 4),
    "test_accuracy"        : round(accuracy, 4),
    "test_elevated_recall" : round(elev_recall, 4),
    "pretrain_images"      : len(all_samples),
    "finetune_images"      : len(df_train),
}
with open(PROCESSED / "pretrain_results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"  ✅ Results: {PROCESSED}/pretrain_results.json")

print(f"\n{'='*60}")
print("KEY RESULTS")
print(f"{'='*60}")
print(f"  Phase 1 best val accuracy : {best_val_acc:.4f}")
print(f"  Phase 2 best val F1       : {best_val_f1:.4f}")
print(f"  Test Weighted F1          : {weighted_f1:.4f}")
print(f"  Test Macro F1             : {macro_f1:.4f}")
print(f"  Test Elevated Recall      : {elev_recall:.4f}")
delta = weighted_f1 - 0.7842
print(f"\n  vs ImageNet-only BRS-Fused: {delta:+.4f}")
if delta > 0:
    print(f"  ✅ Pre-training HELPED")
else:
    print(f"  ⚠️  Pre-training did not help — discuss in paper")
print(f"\n✅ Next: python3 scripts/05_shap_explain.py")
