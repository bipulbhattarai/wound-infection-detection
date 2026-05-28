#!/usr/bin/env python3
"""
Script 04c: Ablation Study — Image-Only vs BRS-Fused EfficientNet-B3
Paper: Biofilm-Aware Deep Learning for Chronic Wound Infection Detection
Author: Bipul Bhattarai, Sulav Dahal, Naina Maharjan
        University of South Dakota

Purpose:
  Proves the Biofilm Risk Score (BRS) contributes to classification.
  Compares three variants:
    A. Image-Only  : EfficientNet-B3 with no BRS (baseline ablation)
    B. BRS-Only    : Logistic regression on BRS alone (clinical baseline)
    C. BRS-Fused   : EfficientNet-B3 + BRS (our proposed method)

  If C > A → the BRS helps beyond what images alone can achieve
  If C > B → the image features help beyond clinical score alone
  This is Table 2 in the paper.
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
    classification_report, f1_score,
    accuracy_score, roc_auc_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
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
NUM_EPOCHS    = 60
LR_HEAD       = 3e-4
LR_FINETUNE   = 5e-5
WEIGHT_DECAY  = 1e-4
PATIENCE      = 12
FREEZE_EPOCHS = 10
FOCAL_GAMMA   = 2.0
BACKBONE      = "efficientnet_b3"
TASK          = "binary"        # binary is primary result
NUM_CLASSES   = 2
LABEL_NAMES   = ["Low", "Elevated"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
SEED          = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

device = "mps" if torch.backends.mps.is_available() else \
         "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 60)
print("Script 04c: Ablation Study")
print("Image-Only vs BRS-Only vs BRS-Fused")
print("=" * 60)
print(f"\n  Task    : {TASK} ({LABEL_NAMES})")
print(f"  Device  : {device}")
print(f"  Backbone: {BACKBONE}")

# ════════════════════════════════════════════════════════════════════════════
# Load data
# ════════════════════════════════════════════════════════════════════════════
df       = pd.read_csv(PROCESSED / "surgwound_with_brs.csv")
df_train = df[df["split"] == "train"].reset_index(drop=True)
df_val   = df[df["split"] == "validation"].reset_index(drop=True)
df_test  = df[df["split"] == "test"].reset_index(drop=True)
print(f"\n✅ Data: Train={len(df_train)} Val={len(df_val)} "
      f"Test={len(df_test)}")

# ════════════════════════════════════════════════════════════════════════════
# Shared components
# ════════════════════════════════════════════════════════════════════════════
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce    = F.cross_entropy(inputs, targets,
                                weight=self.alpha, reduction="none")
        pt    = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()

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

# ── Dataset: use_brs flag controls whether BRS is passed ─────────────────────
class WoundDataset(Dataset):
    def __init__(self, dataframe, transform=None, use_brs=True):
        self.df      = dataframe.reset_index(drop=True)
        self.tf      = transform
        self.use_brs = use_brs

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

        brs = torch.tensor(
            [float(row["biofilm_risk_score"]) if self.use_brs else 0.0],
            dtype=torch.float32
        )
        label = torch.tensor(int(row["infection_binary"]), dtype=torch.long)
        return img, brs, label

# Weighted sampler (same for all variants)
train_labels  = df_train["infection_binary"].values
class_counts  = Counter(train_labels)
class_weights = {c: len(train_labels) / (NUM_CLASSES * n)
                 for c, n in class_counts.items()}
sample_weights = torch.tensor(
    [class_weights[l] for l in train_labels], dtype=torch.float)
sampler = WeightedRandomSampler(
    sample_weights, len(sample_weights), replacement=True)

def make_loaders(use_brs=True):
    return (
        DataLoader(WoundDataset(df_train, train_transform, use_brs),
                   batch_size=BATCH_SIZE, sampler=sampler,
                   num_workers=NUM_WORKERS),
        DataLoader(WoundDataset(df_val, val_test_transform, use_brs),
                   batch_size=BATCH_SIZE, shuffle=False,
                   num_workers=NUM_WORKERS),
        DataLoader(WoundDataset(df_test, val_test_transform, use_brs),
                   batch_size=BATCH_SIZE, shuffle=False,
                   num_workers=NUM_WORKERS),
    )

# ════════════════════════════════════════════════════════════════════════════
# Models
# ════════════════════════════════════════════════════════════════════════════
class ImageOnlyModel(nn.Module):
    """
    Variant A: Standard EfficientNet-B3 with NO BRS input.
    This is the ablation baseline — proves BRS adds value.
    """
    def __init__(self, backbone_name, num_classes, dropout=0.4):
        super().__init__()
        self.backbone   = timm.create_model(
            backbone_name, pretrained=True, num_classes=0)
        feat_dim        = self.backbone.num_features
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, image, brs):     # brs ignored
        return self.classifier(self.backbone(image))

class BRSFusedModel(nn.Module):
    """
    Variant C: EfficientNet-B3 + BRS fusion (proposed method).
    BRS is concatenated with image features before classification.
    """
    def __init__(self, backbone_name, num_classes, dropout=0.4):
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name, pretrained=True, num_classes=0)
        feat_dim      = self.backbone.num_features
        self.fusion   = nn.Sequential(
            nn.Linear(feat_dim + 1, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, image, brs):
        img_feat = self.backbone(image)
        fused    = torch.cat([img_feat, brs], dim=1)
        return self.classifier(self.fusion(fused))

# ════════════════════════════════════════════════════════════════════════════
# Training function (shared)
# ════════════════════════════════════════════════════════════════════════════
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

def train_variant(name, model, train_loader, val_loader,
                  test_loader, ckpt_name):
    """Full two-stage training for one variant."""
    print(f"\n{'─'*60}")
    print(f"  Training: {name}")
    print(f"{'─'*60}")

    alpha = torch.tensor(
        [class_weights[i] for i in range(NUM_CLASSES)],
        dtype=torch.float).to(device)
    criterion = FocalLoss(alpha=alpha, gamma=FOCAL_GAMMA)

    # Stage 1 — freeze backbone
    for p in model.backbone.parameters():
        p.requires_grad = False
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)

    best_val_f1, best_epoch = 0.0, 0
    patience_cnt = 0
    history = {"tr_loss":[], "tr_f1":[], "vl_loss":[], "vl_f1":[]}
    ckpt_path = MODELS / ckpt_name

    print(f"  {'Ep':>4} {'TrLoss':>8} {'TrF1':>7} "
          f"{'VlLoss':>8} {'VlF1':>7} {'Stage':>8}")

    for epoch in range(1, NUM_EPOCHS + 1):
        # Stage 2 transition
        if epoch == FREEZE_EPOCHS + 1:
            for p in model.backbone.parameters():
                p.requires_grad = True
            optimizer = optim.AdamW(
                model.parameters(), lr=LR_FINETUNE,
                weight_decay=WEIGHT_DECAY)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=NUM_EPOCHS - FREEZE_EPOCHS, eta_min=1e-6)
            print(f"  --- Stage 2: backbone unfrozen ---")

        t0 = time.time()
        tr_loss, tr_f1, _, _ = run_epoch(
            train_loader, model, criterion, optimizer)
        vl_loss, vl_f1, _, _ = run_epoch(
            val_loader, model, criterion, None)
        scheduler.step()

        history["tr_loss"].append(tr_loss)
        history["tr_f1"].append(tr_f1)
        history["vl_loss"].append(vl_loss)
        history["vl_f1"].append(vl_f1)

        stage  = "frozen" if epoch <= FREEZE_EPOCHS else "tuning"
        marker = ""
        if vl_f1 > best_val_f1:
            best_val_f1, best_epoch = vl_f1, epoch
            patience_cnt = 0
            torch.save({"model_state": model.state_dict(),
                        "val_f1": vl_f1}, ckpt_path)
            marker = " ✅"
        else:
            patience_cnt += 1

        elapsed = time.time() - t0
        print(f"  {epoch:>4} {tr_loss:>8.4f} {tr_f1:>7.4f} "
              f"{vl_loss:>8.4f} {vl_f1:>7.4f} {stage:>8} "
              f"({elapsed:.0f}s){marker}")

        if patience_cnt >= PATIENCE:
            print(f"  Early stopping at epoch {epoch}")
            break

    # Evaluate best model on test set
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    _, _, test_preds, test_labels = run_epoch(
        test_loader, model, criterion, None)

    metrics = compute_metrics(test_labels, test_preds, name)
    metrics["best_epoch"] = best_epoch
    metrics["best_val_f1"] = round(best_val_f1, 4)
    return metrics, history

def compute_metrics(labels, preds, name):
    report = classification_report(
        labels, preds, target_names=LABEL_NAMES, zero_division=0)
    print(f"\n  {name} — Test Results:")
    print(report)
    return {
        "name"         : name,
        "weighted_f1"  : round(f1_score(labels, preds,
                               average="weighted", zero_division=0), 4),
        "macro_f1"     : round(f1_score(labels, preds,
                               average="macro", zero_division=0), 4),
        "accuracy"     : round(accuracy_score(labels, preds), 4),
        "elevated_recall": round(
            classification_report(labels, preds,
                output_dict=True, zero_division=0)
            .get("Elevated", {}).get("recall", 0.0), 4),
    }

# ════════════════════════════════════════════════════════════════════════════
# Variant B: BRS-Only (Logistic Regression — no image)
# ════════════════════════════════════════════════════════════════════════════
print("\n[B] BRS-Only — Logistic Regression (clinical baseline)")
print("    No image features — only biofilm proxy scores")

brs_features = ["biofilm_risk_score", "exudate_score",
                "erythema_score", "edema_score",
                "healing_score", "closure_score", "location_score"]

X_train = df_train[brs_features].values
y_train = df_train["infection_binary"].values
X_test  = df_test[brs_features].values
y_test  = df_test["infection_binary"].values

scaler  = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

lr_model = LogisticRegression(
    class_weight="balanced", max_iter=1000, random_state=SEED)
lr_model.fit(X_train_s, y_train)
lr_preds = lr_model.predict(X_test_s)

metrics_B = compute_metrics(y_test.tolist(), lr_preds.tolist(),
                             "B: BRS-Only (LogReg)")
metrics_B["best_epoch"] = "N/A"
metrics_B["best_val_f1"] = "N/A"

# ════════════════════════════════════════════════════════════════════════════
# Variant A: Image-Only (no BRS)
# ════════════════════════════════════════════════════════════════════════════
print("\n[A] Image-Only EfficientNet-B3 (ablation baseline)")
train_A, val_A, test_A = make_loaders(use_brs=False)
model_A = ImageOnlyModel(BACKBONE, NUM_CLASSES).to(device)
metrics_A, history_A = train_variant(
    "A: Image-Only",
    model_A, train_A, val_A, test_A,
    "ablation_image_only.pt"
)

# ════════════════════════════════════════════════════════════════════════════
# Variant C: BRS-Fused (proposed method)
# Use best model from Script 04b if it exists, else retrain
# ════════════════════════════════════════════════════════════════════════════
best_binary_ckpt = MODELS / "best_model_binary.pt"
if best_binary_ckpt.exists():
    print(f"\n[C] BRS-Fused — Loading from Script 04b checkpoint")
    train_C, val_C, test_C = make_loaders(use_brs=True)
    model_C = BRSFusedModel(BACKBONE, NUM_CLASSES).to(device)
    ckpt    = torch.load(best_binary_ckpt, map_location=device,
                         weights_only=True)
    model_C.load_state_dict(ckpt["model_state"])

    alpha = torch.tensor(
        [class_weights[i] for i in range(NUM_CLASSES)],
        dtype=torch.float).to(device)
    criterion_C = FocalLoss(alpha=alpha, gamma=FOCAL_GAMMA)
    _, _, test_preds_C, test_labels_C = run_epoch(
        test_C, model_C, criterion_C, None)
    metrics_C = compute_metrics(
        test_labels_C, test_preds_C, "C: BRS-Fused (proposed)")
    metrics_C["best_epoch"] = ckpt.get("epoch", "04b")
    metrics_C["best_val_f1"] = round(float(ckpt.get("val_f1", 0)), 4)
    history_C = None   # already saved in 04b figures
else:
    print("\n[C] BRS-Fused — Training from scratch")
    train_C, val_C, test_C = make_loaders(use_brs=True)
    model_C = BRSFusedModel(BACKBONE, NUM_CLASSES).to(device)
    metrics_C, history_C = train_variant(
        "C: BRS-Fused (proposed)",
        model_C, train_C, val_C, test_C,
        "ablation_brs_fused.pt"
    )

# ════════════════════════════════════════════════════════════════════════════
# Ablation Table
# ════════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("ABLATION STUDY RESULTS — Binary Classification")
print("(Low Risk vs Elevated Risk)")
print(f"{'='*60}")

headers = ["Variant", "Weighted F1", "Macro F1",
           "Accuracy", "Elevated Recall"]
rows = [
    ["A: Image-Only",
     metrics_A["weighted_f1"], metrics_A["macro_f1"],
     metrics_A["accuracy"],    metrics_A["elevated_recall"]],
    ["B: BRS-Only (LogReg)",
     metrics_B["weighted_f1"], metrics_B["macro_f1"],
     metrics_B["accuracy"],    metrics_B["elevated_recall"]],
    ["C: BRS-Fused (ours)",
     metrics_C["weighted_f1"], metrics_C["macro_f1"],
     metrics_C["accuracy"],    metrics_C["elevated_recall"]],
]

print(f"\n  {'Variant':<25} {'WtF1':>8} {'MacF1':>8} "
      f"{'Acc':>8} {'ElevRec':>10}")
print(f"  {'-'*62}")
for row in rows:
    is_best = row[0].startswith("C")
    marker  = " ←" if is_best else ""
    print(f"  {row[0]:<25} {row[1]:>8.4f} {row[2]:>8.4f} "
          f"{row[3]:>8.4f} {row[4]:>10.4f}{marker}")

# Improvement over image-only
delta_wf1 = metrics_C["weighted_f1"] - metrics_A["weighted_f1"]
delta_mac  = metrics_C["macro_f1"]    - metrics_A["macro_f1"]
delta_rec  = metrics_C["elevated_recall"] - metrics_A["elevated_recall"]
print(f"\n  BRS-Fused vs Image-Only improvement:")
print(f"    Weighted F1     : {delta_wf1:+.4f}")
print(f"    Macro F1        : {delta_mac:+.4f}")
print(f"    Elevated Recall : {delta_rec:+.4f}")

# ════════════════════════════════════════════════════════════════════════════
# Figure: Ablation comparison bar chart
# ════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle(
    "Ablation Study: Image-Only vs BRS-Only vs BRS-Fused\n"
    "Binary Classification (Low vs Elevated Infection Risk)",
    fontsize=13, fontweight="bold"
)

variant_names  = ["A: Image\nOnly", "B: BRS\nOnly", "C: BRS\nFused\n(Ours)"]
colors         = ["#3498db", "#e67e22", "#e74c3c"]
wf1_vals       = [metrics_A["weighted_f1"],
                  metrics_B["weighted_f1"],
                  metrics_C["weighted_f1"]]
mac_vals       = [metrics_A["macro_f1"],
                  metrics_B["macro_f1"],
                  metrics_C["macro_f1"]]
rec_vals       = [metrics_A["elevated_recall"],
                  metrics_B["elevated_recall"],
                  metrics_C["elevated_recall"]]
acc_vals       = [metrics_A["accuracy"],
                  metrics_B["accuracy"],
                  metrics_C["accuracy"]]

x = np.arange(len(variant_names))
w = 0.2

# Panel A: All metrics grouped
ax = axes[0]
ax.bar(x - 1.5*w, wf1_vals, w, label="Weighted F1", color="#2ecc71", alpha=0.85)
ax.bar(x - 0.5*w, mac_vals, w, label="Macro F1",    color="#3498db", alpha=0.85)
ax.bar(x + 0.5*w, acc_vals, w, label="Accuracy",    color="#9b59b6", alpha=0.85)
ax.bar(x + 1.5*w, rec_vals, w, label="Elevated Recall", color="#e74c3c", alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(variant_names, fontsize=10)
ax.set_ylabel("Score")
ax.set_title("A. All Metrics by Variant")
ax.set_ylim(0, 1.0)
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
for i, (wf, mf, ac, rc) in enumerate(
        zip(wf1_vals, mac_vals, acc_vals, rec_vals)):
    ax.text(i - 1.5*w, wf + 0.01, f"{wf:.3f}",
            ha="center", va="bottom", fontsize=7)
    ax.text(i - 0.5*w, mf + 0.01, f"{mf:.3f}",
            ha="center", va="bottom", fontsize=7)
    ax.text(i + 0.5*w, ac + 0.01, f"{ac:.3f}",
            ha="center", va="bottom", fontsize=7)
    ax.text(i + 1.5*w, rc + 0.01, f"{rc:.3f}",
            ha="center", va="bottom", fontsize=7)

# Panel B: Elevated Recall focus (most clinically important)
ax = axes[1]
bars = ax.bar(variant_names, rec_vals,
              color=colors, alpha=0.85, edgecolor="black")
ax.set_ylabel("Elevated Risk Recall")
ax.set_title("B. Elevated Risk Recall\n"
             "(Clinically Critical — % High-Risk Wounds Caught)")
ax.set_ylim(0, 1.0)
ax.grid(axis="y", alpha=0.3)
for bar, val in zip(bars, rec_vals):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.02,
            f"{val:.3f}", ha="center", fontsize=12, fontweight="bold")
# Add arrow showing improvement
if metrics_C["elevated_recall"] > metrics_A["elevated_recall"]:
    ax.annotate(
        f"+{delta_rec:.3f}\nvs Image-Only",
        xy=(2, metrics_C["elevated_recall"]),
        xytext=(1.5, metrics_C["elevated_recall"] + 0.1),
        arrowprops=dict(arrowstyle="->", color="green"),
        color="green", fontsize=10, fontweight="bold"
    )

plt.tight_layout()
fig_path = FIG_DIR / "Fig_ablation_study.png"
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"\n  ✅ Figure: {fig_path}")

# ════════════════════════════════════════════════════════════════════════════
# Save ablation results
# ════════════════════════════════════════════════════════════════════════════
ablation_results = {
    "task"         : "binary",
    "label_names"  : LABEL_NAMES,
    "n_test"       : len(df_test),
    "variants"     : {
        "A_image_only" : metrics_A,
        "B_brs_only"   : metrics_B,
        "C_brs_fused"  : metrics_C,
    },
    "improvement_C_vs_A": {
        "weighted_f1"     : round(delta_wf1, 4),
        "macro_f1"        : round(delta_mac, 4),
        "elevated_recall" : round(delta_rec, 4),
    }
}
with open(PROCESSED / "ablation_results.json", "w") as f:
    json.dump(ablation_results, f, indent=2)
print(f"  ✅ Results: {PROCESSED}/ablation_results.json")

print(f"\n{'='*60}")
print("KEY ABLATION FINDINGS")
print(f"{'='*60}")
print(f"  A. Image-Only    : WtF1={metrics_A['weighted_f1']:.4f} | "
      f"ElevRecall={metrics_A['elevated_recall']:.4f}")
print(f"  B. BRS-Only      : WtF1={metrics_B['weighted_f1']:.4f} | "
      f"ElevRecall={metrics_B['elevated_recall']:.4f}")
print(f"  C. BRS-Fused ★   : WtF1={metrics_C['weighted_f1']:.4f} | "
      f"ElevRecall={metrics_C['elevated_recall']:.4f}")
print(f"\n  BRS-Fused improvement over Image-Only:")
print(f"    Weighted F1     : {delta_wf1:+.4f}")
print(f"    Elevated Recall : {delta_rec:+.4f}")

if delta_wf1 > 0 and delta_rec > 0:
    print(f"\n  ✅ BRS fusion helps — both metrics improve")
elif delta_wf1 > 0:
    print(f"\n  ✅ BRS fusion improves weighted F1")
else:
    print(f"\n  ⚠️  BRS fusion marginal — check discussion")

print(f"\n✅ Next: python3 scripts/05_shap_explain.py")
