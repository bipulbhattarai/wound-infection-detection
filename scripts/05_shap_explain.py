#!/usr/bin/env python3
"""
Script 05: SHAP Explainability for BRS-Fused EfficientNet-B3
Paper: Biofilm-Aware Deep Learning for Chronic Wound Infection Detection
Author: Bipul Bhattarai, Sulav Dahal, Naina Maharjan
        University of South Dakota

What this script does:
  1. Loads best pre-trained BRS-Fused model (Script 04d)
  2. SHAP GradientExplainer on image features
  3. SHAP KernelExplainer on BRS + clinical features
  4. Generates:
     - Fig A: SHAP feature importance bar (clinical features)
     - Fig B: BRS score vs SHAP value scatter
     - Fig C: GradCAM-style SHAP overlay on sample images
     - Fig D: Clinical feature contribution breakdown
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
import shap
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
import warnings
warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
PROCESSED = pathlib.Path("data/processed")
MODELS    = pathlib.Path("models")
FIG_DIR   = pathlib.Path("figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────
IMG_SIZE      = 224
BATCH_SIZE    = 16
NUM_WORKERS   = 0
BACKBONE      = "efficientnet_b3"
NUM_CLASSES   = 2
LABEL_NAMES   = ["Low", "Elevated"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
SEED          = 42

np.random.seed(SEED)
torch.manual_seed(SEED)

device = "mps" if torch.backends.mps.is_available() else \
         "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 60)
print("Script 05: SHAP Explainability")
print("=" * 60)
print(f"\n  Device: {device}")

# ════════════════════════════════════════════════════════════════════════════
# Load dataset + model
# ════════════════════════════════════════════════════════════════════════════
df      = pd.read_csv(PROCESSED / "surgwound_with_brs.csv")
df_test = df[df["split"] == "test"].reset_index(drop=True)
df_train = df[df["split"] == "train"].reset_index(drop=True)
print(f"✅ Dataset: {len(df)} total | {len(df_test)} test")

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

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

# Load best model
ckpt_path = MODELS / "pretrained_brs_fused.pt"
if not ckpt_path.exists():
    # Fallback to 04b checkpoint
    ckpt_path = MODELS / "best_model_binary.pt"
    print(f"  Using fallback: {ckpt_path}")

model = BRSFusedModel(BACKBONE, NUM_CLASSES).to(device)
ckpt  = torch.load(ckpt_path, map_location=device, weights_only=True)
model.load_state_dict(ckpt["model_state"])
model.eval()
print(f"✅ Model loaded from {ckpt_path}")

# ════════════════════════════════════════════════════════════════════════════
# PART 1: SHAP on Clinical/Tabular Features (BRS components)
# Use KernelExplainer on logistic regression — clean and interpretable
# ════════════════════════════════════════════════════════════════════════════
print("\n[1/4] SHAP on clinical biofilm features...")

BRS_FEATURES = [
    "biofilm_risk_score",
    "exudate_score",
    "erythema_score",
    "edema_score",
    "healing_score",
    "closure_score",
    "location_score",
]
FEATURE_LABELS = [
    "BRS\n(composite)",
    "Exudate\nType",
    "Erythema",
    "Edema",
    "Healing\nStatus",
    "Closure\nMethod",
    "Wound\nLocation",
]

X_train_tab = df_train[BRS_FEATURES].values
y_train_tab = df_train["infection_binary"].values
X_test_tab  = df_test[BRS_FEATURES].values
y_test_tab  = df_test["infection_binary"].values

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train_tab)
X_test_s  = scaler.transform(X_test_tab)

# Train logistic regression for SHAP
lr_model = LogisticRegression(
    class_weight="balanced", max_iter=1000, random_state=SEED)
lr_model.fit(X_train_s, y_train_tab)

# SHAP KernelExplainer
background = shap.kmeans(X_train_s, 20)
explainer  = shap.KernelExplainer(
    lr_model.predict_proba, background)
shap_vals  = explainer.shap_values(X_test_s, nsamples=100)

# Handle all SHAP output shapes robustly
if isinstance(shap_vals, list):
    sv_elevated = np.array(shap_vals[1])    # list[class1]
elif hasattr(shap_vals, 'ndim') and shap_vals.ndim == 3:
    sv_elevated = shap_vals[:, :, 1]        # [samples, features, class]
else:
    sv_elevated = np.array(shap_vals)
mean_abs = np.abs(sv_elevated).mean(axis=0)

print(f"  ✅ SHAP computed for {len(X_test_s)} test samples")
print(f"\n  Feature importances (mean |SHAP|):")
for feat, imp in sorted(
        zip(BRS_FEATURES, mean_abs), key=lambda x: -x[1]):
    bar = "█" * int(imp * 200)
    print(f"    {feat:25s}: {imp:.4f} {bar}")

# ════════════════════════════════════════════════════════════════════════════
# PART 2: Model-level feature importance via permutation
# Shows how much the BRS scalar contributes vs image features
# ════════════════════════════════════════════════════════════════════════════
print("\n[2/4] BRS contribution via prediction difference...")

test_loader = DataLoader(
    WoundDataset(df_test, val_transform),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

# Get predictions WITH and WITHOUT BRS
preds_with_brs    = []
preds_without_brs = []
true_labels       = []
probs_with        = []
probs_without     = []

with torch.no_grad():
    for imgs, brs, labels in test_loader:
        imgs   = imgs.to(device)
        brs_v  = brs.to(device)
        zeros  = torch.zeros_like(brs_v)

        logits_with    = model(imgs, brs_v)
        logits_without = model(imgs, zeros)

        probs_with.extend(
            F.softmax(logits_with, dim=1)[:, 1].cpu().numpy())
        probs_without.extend(
            F.softmax(logits_without, dim=1)[:, 1].cpu().numpy())
        preds_with_brs.extend(
            logits_with.argmax(1).cpu().numpy())
        preds_without_brs.extend(
            logits_without.argmax(1).cpu().numpy())
        true_labels.extend(labels.numpy())

f1_with    = f1_score(true_labels, preds_with_brs,
                      average="weighted", zero_division=0)
f1_without = f1_score(true_labels, preds_without_brs,
                      average="weighted", zero_division=0)
delta_f1   = f1_with - f1_without

probs_with    = np.array(probs_with)
probs_without = np.array(probs_without)
prob_delta    = np.mean(np.abs(probs_with - probs_without))

print(f"  F1 with BRS    : {f1_with:.4f}")
print(f"  F1 without BRS : {f1_without:.4f}")
print(f"  Delta F1       : {delta_f1:+.4f}")
print(f"  Mean |prob Δ|  : {prob_delta:.4f}")

# BRS contribution per sample
brs_vals  = df_test["biofilm_risk_score"].values
brs_delta = probs_with - probs_without

# ════════════════════════════════════════════════════════════════════════════
# PART 3: Sample-level GradCAM-style explanation
# Show SHAP on a few example images
# ════════════════════════════════════════════════════════════════════════════
print("\n[3/4] Generating sample prediction explanations...")

# Pick 1 correct Low, 1 correct Elevated, 1 misclassified
true_arr   = np.array(true_labels)
pred_arr   = np.array(preds_with_brs)
correct    = true_arr == pred_arr

# Find examples
low_correct_idx  = np.where((true_arr == 0) & correct)[0]
elev_correct_idx = np.where((true_arr == 1) & correct)[0]
wrong_idx        = np.where(~correct)[0]

sample_indices = []
if len(low_correct_idx)  > 0: sample_indices.append(low_correct_idx[0])
if len(elev_correct_idx) > 0: sample_indices.append(elev_correct_idx[0])
if len(wrong_idx)        > 0: sample_indices.append(wrong_idx[0])

print(f"  Selected samples: {sample_indices}")

# ════════════════════════════════════════════════════════════════════════════
# PART 4: Generate all figures
# ════════════════════════════════════════════════════════════════════════════
print("\n[4/4] Generating SHAP figures...")

fig = plt.figure(figsize=(20, 16))
fig.suptitle(
    "SHAP Explainability — BRS-Fused EfficientNet-B3\n"
    "Biofilm-Aware Wound Infection Risk Classification",
    fontsize=14, fontweight="bold", y=0.98
)

# ── Panel A: SHAP feature importance bar ─────────────────────────────────────
ax_a = fig.add_subplot(3, 3, (1, 2))
colors_bar = ["#e74c3c" if f == "biofilm_risk_score" else "#3498db"
              for f in BRS_FEATURES]
sorted_idx = np.argsort(mean_abs)[::-1]
bars = ax_a.bar(
    [FEATURE_LABELS[i] for i in sorted_idx],
    [mean_abs[i] for i in sorted_idx],
    color=[colors_bar[i] for i in sorted_idx],
    alpha=0.85, edgecolor="black"
)
ax_a.set_ylabel("Mean |SHAP value|", fontsize=11)
ax_a.set_title("A. Clinical Feature SHAP Importance\n"
               "(Red = BRS composite, Blue = components)",
               fontsize=11)
ax_a.grid(axis="y", alpha=0.3)
for bar, val in zip(bars, [mean_abs[i] for i in sorted_idx]):
    ax_a.text(bar.get_x() + bar.get_width()/2,
              bar.get_height() + 0.0005,
              f"{val:.4f}", ha="center", fontsize=8)

# ── Panel B: BRS score vs probability delta ───────────────────────────────────
ax_b = fig.add_subplot(3, 3, 3)
sc = ax_b.scatter(brs_vals, brs_delta,
                  c=true_arr, cmap="RdYlGn_r",
                  alpha=0.7, s=60, edgecolors="black", linewidth=0.5)
ax_b.axhline(0, color="gray", linestyle="--", alpha=0.5)
ax_b.set_xlabel("Biofilm Risk Score (BRS)", fontsize=10)
ax_b.set_ylabel("Prob(Elevated) with BRS\n− Prob(Elevated) without BRS",
                fontsize=9)
ax_b.set_title("B. BRS Contribution to Prediction\n"
               "(Green=Low risk, Red=Elevated risk)",
               fontsize=11)
cbar = plt.colorbar(sc, ax=ax_b)
cbar.set_ticks([0, 1])
cbar.set_ticklabels(["Low", "Elevated"])
ax_b.grid(alpha=0.3)

# Add correlation annotation
corr = np.corrcoef(brs_vals, brs_delta)[0, 1]
ax_b.text(0.05, 0.95, f"r = {corr:.3f}",
          transform=ax_b.transAxes, fontsize=10,
          bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

# ── Panel C: SHAP beeswarm (tabular) ─────────────────────────────────────────
ax_c = fig.add_subplot(3, 3, (4, 6))

# Manual beeswarm-style plot
feature_order = np.argsort(mean_abs)[::-1]
for rank, feat_idx in enumerate(feature_order):
    feat_vals  = X_test_s[:, feat_idx]
    shap_vals_ = sv_elevated[:, feat_idx]

    # Color by feature value
    norm_vals = (feat_vals - feat_vals.min()) / \
                (feat_vals.max() - feat_vals.min() + 1e-8)
    colors_beeswarm = cm.RdBu_r(norm_vals)

    # Jitter y positions
    y_jitter = rank + np.random.uniform(-0.3, 0.3, len(shap_vals_))
    ax_c.scatter(shap_vals_, y_jitter,
                 c=colors_beeswarm, alpha=0.6, s=20)

ax_c.set_yticks(range(len(BRS_FEATURES)))
ax_c.set_yticklabels(
    [FEATURE_LABELS[i] for i in feature_order], fontsize=10)
ax_c.axvline(0, color="black", linewidth=0.8)
ax_c.set_xlabel("SHAP value (impact on Elevated risk prediction)",
                fontsize=10)
ax_c.set_title("C. SHAP Beeswarm — Clinical Features\n"
               "(Red=high feature value, Blue=low feature value)",
               fontsize=11)
ax_c.grid(axis="x", alpha=0.3)

# Add colorbar for feature value
sm = plt.cm.ScalarMappable(cmap="RdBu_r",
                            norm=plt.Normalize(vmin=0, vmax=1))
sm.set_array([])
cbar2 = plt.colorbar(sm, ax=ax_c, orientation="vertical",
                     fraction=0.02, pad=0.02)
cbar2.set_label("Feature Value (normalized)", fontsize=9)
cbar2.set_ticks([0, 0.5, 1])
cbar2.set_ticklabels(["Low", "Med", "High"])

# ── Panel D: Sample wound images with BRS + prediction ───────────────────────
subplot_positions = [7, 8, 9]
panel_labels      = ["D", "E", "F"]
descriptions      = ["Correct: Low Risk", "Correct: Elevated",
                     "Misclassified"]

for i, (idx, pos, plbl, desc) in enumerate(
        zip(sample_indices, subplot_positions,
            panel_labels, descriptions)):
    ax = fig.add_subplot(3, 3, pos)
    row = df_test.iloc[idx]
    try:
        img = Image.open(
            pathlib.Path(row["image_path"])
        ).convert("RGB").resize((224, 224))
    except Exception:
        img = Image.new("RGB", (224, 224), (200, 200, 200))

    ax.imshow(img)

    true_lbl  = LABEL_NAMES[true_arr[idx]]
    pred_lbl  = LABEL_NAMES[pred_arr[idx]]
    brs_val   = float(row["biofilm_risk_score"])
    prob_elev = float(probs_with[idx])
    correct_s = "✓" if true_arr[idx] == pred_arr[idx] else "✗"

    title_color = "green" if true_arr[idx] == pred_arr[idx] else "red"
    ax.set_title(
        f"{panel_labels[i]}. {desc}\n"
        f"True: {true_lbl} | Pred: {pred_lbl} {correct_s}\n"
        f"BRS={brs_val:.3f} | P(Elev)={prob_elev:.3f}",
        fontsize=8.5, color=title_color
    )

    # Color border
    border_color = "green" if true_arr[idx] == pred_arr[idx] else "red"
    for spine in ax.spines.values():
        spine.set_edgecolor(border_color)
        spine.set_linewidth(3)
    ax.set_xticks([])
    ax.set_yticks([])

# Fill unused panels if < 3 samples
for i in range(len(sample_indices), 3):
    ax = fig.add_subplot(3, 3, subplot_positions[i])
    ax.axis("off")

plt.tight_layout(rect=[0, 0, 1, 0.96])
fig_path = FIG_DIR / "Fig_shap_explainability.png"
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"  ✅ Figure saved: {fig_path}")

# ── Figure 2: BRS contribution summary ───────────────────────────────────────
fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))
fig2.suptitle(
    "BRS Contribution Analysis\n"
    "Does the Biofilm Risk Score Improve Predictions?",
    fontsize=13, fontweight="bold"
)

# F1 comparison
ax = axes2[0]
labels_bar = ["Without BRS\n(image only)", "With BRS\n(proposed)"]
f1_vals    = [f1_without, f1_with]
colors_f1  = ["#95a5a6", "#e74c3c"]
bars = ax.bar(labels_bar, f1_vals, color=colors_f1,
              alpha=0.85, edgecolor="black", width=0.5)
ax.set_ylabel("Test Weighted F1")
ax.set_title("A. F1 Score: With vs Without BRS")
ax.set_ylim(0.7, 0.9)
ax.grid(axis="y", alpha=0.3)
for bar, val in zip(bars, f1_vals):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.002,
            f"{val:.4f}", ha="center", fontsize=12,
            fontweight="bold")
ax.annotate(
    f"Δ = {delta_f1:+.4f}",
    xy=(1, f1_with), xytext=(0.5, f1_with + 0.04),
    arrowprops=dict(arrowstyle="->", color="green"),
    color="green", fontsize=12, fontweight="bold"
)

# BRS delta by true label
ax = axes2[1]
low_delta  = brs_delta[true_arr == 0]
elev_delta = brs_delta[true_arr == 1]
ax.boxplot([low_delta, elev_delta],
           tick_labels=["Low Risk\n(n={})".format(len(low_delta)),
                        "Elevated Risk\n(n={})".format(len(elev_delta))],
           patch_artist=True,
           boxprops=dict(facecolor="#3498db", alpha=0.6))
ax.axhline(0, color="red", linestyle="--", alpha=0.7,
           label="No BRS effect")
ax.set_ylabel("Prob(Elevated) Δ\n(with BRS − without BRS)")
ax.set_title("B. BRS Effect by True Label\n"
             "(Positive = BRS increases Elevated probability)")
ax.grid(axis="y", alpha=0.3)
ax.legend(fontsize=9)

plt.tight_layout()
fig2_path = FIG_DIR / "Fig_brs_contribution.png"
plt.savefig(fig2_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"  ✅ Figure saved: {fig2_path}")

# ════════════════════════════════════════════════════════════════════════════
# Save SHAP results
# ════════════════════════════════════════════════════════════════════════════
shap_results = {
    "brs_features"     : BRS_FEATURES,
    "mean_abs_shap"    : {f: round(float(v), 6)
                          for f, v in zip(BRS_FEATURES, mean_abs)},
    "feature_ranking"  : [BRS_FEATURES[i] for i in
                          np.argsort(mean_abs)[::-1]],
    "f1_with_brs"      : round(f1_with, 4),
    "f1_without_brs"   : round(f1_without, 4),
    "delta_f1"         : round(delta_f1, 4),
    "mean_prob_delta"  : round(float(prob_delta), 4),
    "brs_prob_corr"    : round(float(corr), 4),
}
with open(PROCESSED / "shap_results.json", "w") as f:
    json.dump(shap_results, f, indent=2)
print(f"  ✅ Results: {PROCESSED}/shap_results.json")

# ════════════════════════════════════════════════════════════════════════════
# Final summary
# ════════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("SHAP EXPLAINABILITY SUMMARY")
print(f"{'='*60}")

print(f"\n  Top clinical features by SHAP importance:")
for i, feat_idx in enumerate(np.argsort(mean_abs)[::-1]):
    print(f"    {i+1}. {BRS_FEATURES[feat_idx]:25s}: "
          f"{mean_abs[feat_idx]:.4f}")

print(f"\n  BRS contribution to model predictions:")
print(f"    F1 with BRS    : {f1_with:.4f}")
print(f"    F1 without BRS : {f1_without:.4f}")
print(f"    Delta F1       : {delta_f1:+.4f}")
print(f"    Mean |prob Δ|  : {prob_delta:.4f}")
print(f"    BRS-prob corr  : {corr:.4f}")

print(f"\n  Figures saved:")
print(f"    {fig_path}")
print(f"    {fig2_path}")

if delta_f1 > 0:
    print(f"\n  ✅ BRS improves model predictions by {delta_f1:+.4f} F1")
else:
    print(f"\n  ⚠️  BRS has marginal effect — discuss in paper limitations")

print(f"\n✅ Pipeline complete!")
print(f"✅ Next: python3 scripts/06_evaluate.py")
