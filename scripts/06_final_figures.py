#!/usr/bin/env python3
"""
Script 06: Generate All Publication-Ready Figures
Paper: Biofilm-Aware Deep Learning for Chronic Wound Infection Detection
Author: Bipul Bhattarai, Sulav Dahal, Naina Maharjan
        University of South Dakota

Generates:
  Fig 1: Dataset overview + BRS distribution
  Fig 2: BRS validation (correlation + boxplots)
  Fig 3: Model comparison (ablation table as figure)
  Fig 4: SHAP feature importance
  Fig 5: Training curves (best model)
  Fig 6: Confusion matrix + per-class metrics
"""

import pathlib
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm
from PIL import Image
from collections import Counter
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, accuracy_score, roc_curve, auc
)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

# ── Style ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family"  : "DejaVu Sans",
    "font.size"    : 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi"   : 150,
})
COLORS = {
    "Low"     : "#2ecc71",
    "Medium"  : "#f39c12",
    "High"    : "#e74c3c",
    "Elevated": "#e74c3c",
    "blue"    : "#3498db",
    "orange"  : "#e67e22",
    "purple"  : "#9b59b6",
    "red"     : "#e74c3c",
    "green"   : "#2ecc71",
    "grey"    : "#95a5a6",
}

# ── Paths ─────────────────────────────────────────────────────────────────────
PROCESSED = pathlib.Path("data/processed")
MODELS    = pathlib.Path("models")
FIG_DIR   = pathlib.Path("figures")
RAW       = pathlib.Path("data/raw/surgwound")
FIG_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE      = 224
BATCH_SIZE    = 32
BACKBONE      = "efficientnet_b3"
NUM_CLASSES   = 2
LABEL_NAMES   = ["Low", "Elevated"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
SEED          = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

device = "mps" if torch.backends.mps.is_available() else "cpu"

print("=" * 60)
print("Script 06: Publication-Ready Figures")
print("=" * 60)

# ── Load data ─────────────────────────────────────────────────────────────────
df      = pd.read_csv(PROCESSED / "surgwound_with_brs.csv")
df_test = df[df["split"] == "test"].reset_index(drop=True)
print(f"✅ Dataset: {len(df)} records")

# ── Load model ────────────────────────────────────────────────────────────────
class BRSFusedModel(nn.Module):
    def __init__(self, backbone_name, num_classes, dropout=0.4):
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name, pretrained=False, num_classes=0)
        feat_dim = self.backbone.num_features
        self.fusion = nn.Sequential(
            nn.Linear(feat_dim + 1, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, image, brs):
        feat  = self.backbone(image)
        fused = torch.cat([feat, brs], dim=1)
        return self.classifier(self.fusion(fused))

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

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

model = BRSFusedModel(BACKBONE, NUM_CLASSES).to(device)
ckpt  = torch.load(MODELS / "pretrained_brs_fused.pt",
                   map_location=device, weights_only=True)
model.load_state_dict(ckpt["model_state"])
model.eval()
print(f"✅ Model loaded")

test_loader = DataLoader(
    WoundDataset(df_test, val_transform),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# Run inference
all_preds, all_labels, all_probs = [], [], []
with torch.no_grad():
    for imgs, brs, labels in test_loader:
        imgs, brs = imgs.to(device), brs.to(device)
        logits    = model(imgs, brs)
        probs     = F.softmax(logits, dim=1)
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs[:, 1].cpu().numpy())

preds  = np.array(all_preds)
labels = np.array(all_labels)
probs  = np.array(all_probs)

print(f"✅ Inference done: {len(preds)} test samples")

# ════════════════════════════════════════════════════════════════════════════
# FIGURE 1: Dataset Overview
# ════════════════════════════════════════════════════════════════════════════
print("\n[1/6] Figure 1: Dataset Overview...")

fig1, axes = plt.subplots(1, 3, figsize=(16, 5))
fig1.suptitle(
    "SurgWound Dataset Overview — Infection Risk Distribution\n"
    "and Biofilm Risk Score (BRS) Analysis",
    fontsize=13, fontweight="bold"
)

# Panel A: Class distribution
ax = axes[0]
ir_counts = df["Infection Risk Assessment"].value_counts()
bar_colors = [COLORS["Low"], COLORS["Medium"], COLORS["High"]]
bars = ax.bar(["Low", "Medium", "High"],
              [ir_counts.get(k, 0) for k in ["Low","Medium","High"]],
              color=bar_colors, alpha=0.85, edgecolor="black")
ax.set_ylabel("Number of Images")
ax.set_title("A. Infection Risk Distribution\n(n=686 total)")
ax.grid(axis="y", alpha=0.3)
for bar, val in zip(bars,
        [ir_counts.get(k,0) for k in ["Low","Medium","High"]]):
    pct = val / len(df) * 100
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 5,
            f"{val}\n({pct:.1f}%)",
            ha="center", fontsize=10, fontweight="bold")

# Panel B: BRS distribution by infection risk
ax = axes[1]
for label, color in zip(["Low","Medium","High"],
                         [COLORS["Low"],COLORS["Medium"],COLORS["High"]]):
    sub = df[df["Infection Risk Assessment"] == label]
    sub["biofilm_risk_score"].hist(
        ax=ax, alpha=0.65, bins=20,
        label=f"{label} (n={len(sub)})", color=color)
ax.set_xlabel("Biofilm Risk Score (BRS)")
ax.set_ylabel("Count")
ax.set_title("B. BRS Distribution by\nInfection Risk Level")
ax.legend()
ax.set_xlim(0, 1)
ax.grid(alpha=0.3)

# Panel C: Split distribution
ax = axes[2]
split_data = df["split"].value_counts()
colors_split = [COLORS["blue"], COLORS["orange"], COLORS["purple"]]
wedges, texts, autotexts = ax.pie(
    [split_data.get("train",0),
     split_data.get("validation",0),
     split_data.get("test",0)],
    labels=[f"Train\n(n={split_data.get('train',0)})",
            f"Val\n(n={split_data.get('validation',0)})",
            f"Test\n(n={split_data.get('test',0)})"],
    colors=colors_split,
    autopct="%1.1f%%",
    startangle=90,
    pctdistance=0.75,
)
for text in autotexts:
    text.set_fontsize(10)
ax.set_title("C. Train/Val/Test Split")

plt.tight_layout()
p = FIG_DIR / "Fig1_dataset_overview.png"
plt.savefig(p, dpi=300, bbox_inches="tight")
plt.close()
print(f"  ✅ {p}")

# ════════════════════════════════════════════════════════════════════════════
# FIGURE 2: BRS Validation
# ════════════════════════════════════════════════════════════════════════════
print("[2/6] Figure 2: BRS Validation...")

corr, pval = stats.spearmanr(
    df["biofilm_risk_score"], df["infection_label"])

fig2, axes = plt.subplots(1, 3, figsize=(16, 5))
fig2.suptitle(
    f"Biofilm Risk Score (BRS) Validation\n"
    f"Spearman ρ={corr:.4f}, p={pval:.2e}",
    fontsize=13, fontweight="bold"
)

# Panel A: BRS boxplot by infection level
ax = axes[0]
order = ["Low", "Medium", "High"]
plot_data = [
    df[df["Infection Risk Assessment"]==l]["biofilm_risk_score"].values
    for l in order
]
bp = ax.boxplot(plot_data, tick_labels=order, patch_artist=True)
for patch, color in zip(bp["boxes"],
        [COLORS["Low"], COLORS["Medium"], COLORS["High"]]):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax.set_xlabel("Infection Risk Assessment")
ax.set_ylabel("Biofilm Risk Score (BRS)")
ax.set_title(f"A. BRS vs Infection Risk\n(ρ={corr:.4f})")
ax.grid(axis="y", alpha=0.3)

# Panel B: Feature weights
ax = axes[1]
feats  = ["Exudate\nType","Erythema","Edema",
          "Healing\nStatus","Urgency\nLevel★",
          "Closure\nMethod","Location"]
weights = [0.27, 0.22, 0.18, 0.13, 0.10, 0.05, 0.05]
fcolors = ["#e74c3c" if "Urgency" in f else "#3498db" for f in feats]
bars    = ax.bar(feats, weights, color=fcolors, alpha=0.85,
                 edgecolor="black")
ax.set_ylabel("Weight in BRS Formula")
ax.set_title("B. BRS Feature Weights\n(Literature-Derived)")
ax.set_ylim(0, 0.35)
ax.grid(axis="y", alpha=0.3)
for bar, w in zip(bars, weights):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.003,
            f"{w:.2f}", ha="center", fontsize=9)
patches = [
    mpatches.Patch(color="#e74c3c", label="Urgency (new)"),
    mpatches.Patch(color="#3498db", label="Existing features"),
]
ax.legend(handles=patches, fontsize=9)

# Panel C: Mean BRS per infection level (bar)
ax = axes[2]
means = [df[df["Infection Risk Assessment"]==l]["biofilm_risk_score"].mean()
         for l in order]
sems  = [df[df["Infection Risk Assessment"]==l]["biofilm_risk_score"].sem()
         for l in order]
bar_colors = [COLORS["Low"], COLORS["Medium"], COLORS["High"]]
bars = ax.bar(order, means, yerr=sems,
              color=bar_colors, alpha=0.85,
              edgecolor="black", capsize=5)
ax.set_xlabel("Infection Risk Assessment")
ax.set_ylabel("Mean BRS (± SEM)")
ax.set_title("C. Mean BRS per Risk Level\n(Error bars = SEM)")
ax.set_ylim(0, 0.9)
ax.grid(axis="y", alpha=0.3)
for bar, val in zip(bars, means):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.02,
            f"{val:.3f}", ha="center", fontsize=10,
            fontweight="bold")

plt.tight_layout()
p = FIG_DIR / "Fig2_brs_validation.png"
plt.savefig(p, dpi=300, bbox_inches="tight")
plt.close()
print(f"  ✅ {p}")

# ════════════════════════════════════════════════════════════════════════════
# FIGURE 3: Model Comparison (Ablation)
# ════════════════════════════════════════════════════════════════════════════
print("[3/6] Figure 3: Model Comparison...")

fig3, axes = plt.subplots(1, 2, figsize=(14, 6))
fig3.suptitle(
    "Ablation Study: Model Variants Comparison\n"
    "Binary Classification — Low vs Elevated Infection Risk",
    fontsize=13, fontweight="bold"
)

variants = [
    "A: Image-Only\n(ImageNet)",
    "B: BRS-Only\n(LogReg)",
    "C: BRS-Fused\n(ImageNet)",
    "D: BRS-Fused\n(Pre-trained)★",
]
wf1_vals = [0.8024, 0.8340, 0.7842, 0.8154]
mac_vals = [0.6540, 0.7290, 0.6534, 0.7011]
rec_vals = [0.6000, 0.0000, 0.7500, 0.8500]
var_colors = [COLORS["blue"], COLORS["orange"],
              COLORS["purple"], COLORS["red"]]

x = np.arange(len(variants))
w = 0.25

# Panel A: F1 scores
ax = axes[0]
b1 = ax.bar(x - w, wf1_vals, w, label="Weighted F1",
            color="#2ecc71", alpha=0.85)
b2 = ax.bar(x,     mac_vals, w, label="Macro F1",
            color="#3498db", alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(variants, fontsize=9)
ax.set_ylabel("F1 Score")
ax.set_title("A. F1 Scores by Variant")
ax.set_ylim(0.5, 1.0)
ax.legend()
ax.grid(axis="y", alpha=0.3)
for bars, vals in [(b1, wf1_vals), (b2, mac_vals)]:
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", fontsize=7.5)

# Panel B: Elevated recall (most clinical)
ax = axes[1]
bars = ax.bar(variants, rec_vals, color=var_colors,
              alpha=0.85, edgecolor="black")
ax.set_ylabel("Elevated Risk Recall")
ax.set_title("B. Elevated Risk Recall\n"
             "(% High-Risk Wounds Correctly Identified)")
ax.set_ylim(0, 1.1)
ax.grid(axis="y", alpha=0.3)
for bar, val in zip(bars, rec_vals):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.02,
            f"{val:.2f}" if val > 0 else "N/A",
            ha="center", fontsize=11, fontweight="bold")

# Highlight best
ax.annotate("Best\n+41% vs\nImage-Only",
            xy=(3, 0.85), xytext=(2.3, 0.95),
            arrowprops=dict(arrowstyle="->", color="green",
                            lw=2),
            color="green", fontsize=10, fontweight="bold")

plt.tight_layout()
p = FIG_DIR / "Fig3_model_comparison.png"
plt.savefig(p, dpi=300, bbox_inches="tight")
plt.close()
print(f"  ✅ {p}")

# ════════════════════════════════════════════════════════════════════════════
# FIGURE 4: SHAP Feature Importance
# ════════════════════════════════════════════════════════════════════════════
print("[4/6] Figure 4: SHAP Importance...")

shap_data = json.loads(
    (PROCESSED / "shap_results.json").read_text())
mean_abs  = shap_data["mean_abs_shap"]
feat_rank = shap_data["feature_ranking"]

labels_map = {
    "biofilm_risk_score" : "BRS Composite",
    "erythema_score"     : "Erythema",
    "edema_score"        : "Edema",
    "exudate_score"      : "Exudate Type",
    "healing_score"      : "Healing Status",
    "closure_score"      : "Closure Method",
    "location_score"     : "Wound Location",
}
feat_labels = [labels_map.get(f, f) for f in feat_rank]
feat_vals   = [mean_abs[f] for f in feat_rank]
bar_colors  = ["#e74c3c" if f == "biofilm_risk_score"
               else "#3498db" for f in feat_rank]

fig4, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(feat_labels[::-1], feat_vals[::-1],
               color=bar_colors[::-1], alpha=0.85,
               edgecolor="black")
ax.set_xlabel("Mean |SHAP value|")
ax.set_title(
    "SHAP Feature Importance — Clinical Biofilm Features\n"
    "Impact on Elevated Infection Risk Prediction",
    fontsize=13, fontweight="bold"
)
ax.grid(axis="x", alpha=0.3)
for bar, val in zip(bars, feat_vals[::-1]):
    ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height()/2,
            f"{val:.4f}", va="center", fontsize=10)

patches = [
    mpatches.Patch(color="#e74c3c", label="BRS composite score"),
    mpatches.Patch(color="#3498db", label="Individual BRS components"),
]
ax.legend(handles=patches)
ax.set_xlim(0, max(feat_vals) * 1.25)

plt.tight_layout()
p = FIG_DIR / "Fig4_shap_importance.png"
plt.savefig(p, dpi=300, bbox_inches="tight")
plt.close()
print(f"  ✅ {p}")

# ════════════════════════════════════════════════════════════════════════════
# FIGURE 5: Confusion Matrix + ROC
# ════════════════════════════════════════════════════════════════════════════
print("[5/6] Figure 5: Confusion Matrix + ROC...")

fig5, axes = plt.subplots(1, 2, figsize=(14, 6))
fig5.suptitle(
    "Test Set Performance — BRS-Fused EfficientNet-B3\n"
    "(Domain Pre-trained, Binary Classification)",
    fontsize=13, fontweight="bold"
)

# Panel A: Confusion matrix
ax = axes[0]
cm = confusion_matrix(labels, preds)
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES,
    ax=ax, annot_kws={"size": 14, "weight": "bold"},
    linewidths=0.5
)
ax.set_xlabel("Predicted Label", fontsize=12)
ax.set_ylabel("True Label", fontsize=12)
ax.set_title(
    f"A. Confusion Matrix\n"
    f"Accuracy={accuracy_score(labels,preds):.3f} | "
    f"F1={f1_score(labels,preds,average='weighted',zero_division=0):.3f}"
)

# Panel B: ROC curve
ax = axes[1]
fpr, tpr, _ = roc_curve(labels, probs)
roc_auc     = auc(fpr, tpr)
ax.plot(fpr, tpr, color=COLORS["red"], lw=2.5,
        label=f"BRS-Fused (AUC={roc_auc:.3f})")
ax.plot([0,1],[0,1], "k--", lw=1.2, alpha=0.5, label="Random")
ax.fill_between(fpr, tpr, alpha=0.1, color=COLORS["red"])
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title(f"B. ROC Curve\n"
             f"(AUC={roc_auc:.3f})")
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.05)

plt.tight_layout()
p = FIG_DIR / "Fig5_confusion_roc.png"
plt.savefig(p, dpi=300, bbox_inches="tight")
plt.close()
print(f"  ✅ {p}")

# ════════════════════════════════════════════════════════════════════════════
# FIGURE 6: Per-class metrics summary (paper Table figure)
# ════════════════════════════════════════════════════════════════════════════
print("[6/6] Figure 6: Per-class metrics...")

report = classification_report(
    labels, preds, target_names=LABEL_NAMES,
    output_dict=True, zero_division=0)

fig6, axes = plt.subplots(1, 3, figsize=(16, 5))
fig6.suptitle(
    "Per-Class Performance Summary\n"
    "BRS-Fused EfficientNet-B3 (Domain Pre-trained)",
    fontsize=13, fontweight="bold"
)

metric_names = ["precision", "recall", "f1-score"]
metric_labels = ["Precision", "Recall", "F1-Score"]
x = np.arange(len(LABEL_NAMES))
w = 0.25

for i, (metric, label) in enumerate(
        zip(metric_names, metric_labels)):
    ax = axes[i]
    vals = [report[cls][metric] for cls in LABEL_NAMES]
    bar_colors = [COLORS[cls] for cls in ["Low","Elevated"]]
    bars = ax.bar(LABEL_NAMES, vals,
                  color=bar_colors, alpha=0.85, edgecolor="black")
    ax.set_ylabel(label)
    ax.set_title(f"{chr(65+i)}. {label} by Class")
    ax.set_ylim(0, 1.15)
    ax.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.02,
                f"{val:.3f}", ha="center", fontsize=12,
                fontweight="bold")

    # Add support text
    for j, cls in enumerate(LABEL_NAMES):
        n = report[cls]["support"]
        axes[i].text(j, -0.08, f"n={int(n)}",
                     ha="center", fontsize=9, color="grey",
                     transform=axes[i].get_xaxis_transform())

plt.tight_layout()
p = FIG_DIR / "Fig6_per_class_metrics.png"
plt.savefig(p, dpi=300, bbox_inches="tight")
plt.close()
print(f"  ✅ {p}")

# ════════════════════════════════════════════════════════════════════════════
# Final summary
# ════════════════════════════════════════════════════════════════════════════
wf1    = f1_score(labels, preds, average="weighted", zero_division=0)
mf1    = f1_score(labels, preds, average="macro",    zero_division=0)
acc    = accuracy_score(labels, preds)
er     = report["Elevated"]["recall"]

print(f"\n{'='*60}")
print("ALL FIGURES GENERATED")
print(f"{'='*60}")
figures = [
    "Fig1_dataset_overview.png",
    "Fig2_brs_validation.png",
    "Fig3_model_comparison.png",
    "Fig4_shap_importance.png",
    "Fig5_confusion_roc.png",
    "Fig6_per_class_metrics.png",
]
for fig in figures:
    p = FIG_DIR / fig
    size = p.stat().st_size / 1024
    print(f"  ✅ {fig:40s} ({size:.0f} KB)")

print(f"\n{'='*60}")
print("FINAL PAPER METRICS")
print(f"{'='*60}")
print(f"  Weighted F1      : {wf1:.4f}")
print(f"  Macro F1         : {mf1:.4f}")
print(f"  Accuracy         : {acc:.4f}")
print(f"  AUC-ROC          : {roc_auc:.4f}")
print(f"  Elevated Recall  : {er:.4f}")
print(f"  BRS correlation  : ρ=0.5136 (p<10⁻⁴⁷)")
print(f"  SHAP top feature : BRS composite (0.3592)")
print(f"\n✅ Ready to write the paper!")
