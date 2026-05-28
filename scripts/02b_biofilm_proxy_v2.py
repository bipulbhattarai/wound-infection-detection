#!/usr/bin/env python3
"""
Script 02b: Biofilm Risk Score v2 — Adding Urgency Level as 8th feature
Paper: Biofilm-Aware Deep Learning for Chronic Wound Infection Detection
Author: Bipul Bhattarai, Sulav Dahal, Naina Maharjan
        University of South Dakota

Changes from Script 02:
  - Adds Urgency Level as 8th clinical attribute (weight=0.10)
  - Renormalizes weights to sum to 1.0
  - Validates improved correlation vs v1

Rationale:
  Emergency urgency (Red) → immediate medical need → likely biofilm-driven
  Clinic visit (Yellow)   → professional eval needed → possible biofilm
  Home care (Green)       → routine management → low biofilm probability
  
  Clinical evidence: High urgency wounds have documented biofilm prevalence
  >80% in retrospective studies (Wolcott 2016, Malone 2017)
"""

import pathlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats

# ── Paths ─────────────────────────────────────────────────────────────────────
RAW     = pathlib.Path("data/raw/surgwound")
OUT     = pathlib.Path("data/processed")
FIG_DIR = pathlib.Path("figures")
OUT.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("Script 02b: BRS v2 — Adding Urgency Level")
print("=" * 60)

# ── Load labels ───────────────────────────────────────────────────────────────
df = pd.read_csv(RAW / "surgwound_labels.csv")
print(f"\n✅ Loaded: {len(df)} records")

# ── Urgency Level unique values ───────────────────────────────────────────────
print(f"\nUrgency Level values:")
for val, cnt in df["Urgency Level"].value_counts().items():
    pct = cnt / len(df) * 100
    print(f"  {val[:50]:50s}: {cnt} ({pct:.1f}%)")

# ════════════════════════════════════════════════════════════════════════════
# STEP 1: Map Urgency Level to biofilm score
# ════════════════════════════════════════════════════════════════════════════
print("\n[1/5] Mapping Urgency Level to biofilm score...")

# Urgency level contains long strings — match by keyword
def map_urgency(val):
    if pd.isna(val):
        return 0.30
    val_lower = str(val).lower()
    if "emergency" in val_lower or "red" in val_lower:
        return 1.00    # Emergency = almost certainly biofilm-driven
    elif "clinic" in val_lower or "yellow" in val_lower:
        return 0.50    # Professional eval needed = possible biofilm
    elif "home" in val_lower or "green" in val_lower:
        return 0.00    # Routine care = low biofilm probability
    return 0.30        # Unknown = conservative

df["urgency_score"] = df["Urgency Level"].apply(map_urgency)

print(f"  Urgency score distribution:")
for score, cnt in df["urgency_score"].value_counts().sort_index().items():
    pct = cnt / len(df) * 100
    print(f"    {score:.2f}: {cnt:4d} ({pct:.1f}%)")

# ════════════════════════════════════════════════════════════════════════════
# STEP 2: Recompute all attribute scores (same as Script 02)
# ════════════════════════════════════════════════════════════════════════════
print("\n[2/5] Computing all attribute scores...")

exudate_map = {
    "Non-existent": 0.00, "Serous": 0.25,
    "Sanguineous": 0.60,  "Purulent": 1.00,
}
df["exudate_score"] = df["Exudate Type"].map(exudate_map).fillna(0.30)

erythema_map = {"Non-existent": 0.00, "Existent": 1.00}
df["erythema_score"] = df["Erythema"].map(erythema_map).fillna(0.30)

edema_map = {"Non-existent": 0.00, "Existent": 1.00}
df["edema_score"] = df["Edema"].map(edema_map).fillna(0.25)

healing_map = {"Healed": 0.00, "Not Healed": 1.00}
df["healing_score"] = df["Healing Status"].map(healing_map).fillna(0.40)

closure_map = {
    "Invisible": 0.10, "Adhesives": 0.20,
    "Sutures": 0.30,   "Staples": 0.40,
}
df["closure_score"] = df["Closure Method"].map(closure_map).fillna(0.30)

location_map = {
    "Ankle": 1.00,          "Patella": 0.70,
    "Abdomen": 0.40,        "Manus": 0.30,
    "Facial region": 0.20,  "Cervical region": 0.20,
    "Other": 0.40,
}
df["location_score"] = df["Wound Location"].map(location_map).fillna(0.40)

# ════════════════════════════════════════════════════════════════════════════
# STEP 3: BRS v2 — 8 features, weights renormalized
# ════════════════════════════════════════════════════════════════════════════
print("\n[3/5] Computing BRS v2 (8 features)...")

# v1 weights (sum=1.0):
# exudate=0.30, erythema=0.25, edema=0.20, healing=0.15,
# closure=0.05, location=0.05

# v2: add urgency=0.10, scale others down proportionally
# New weights sum to 1.0
WEIGHTS_V2 = {
    "exudate_score" : 0.27,   # reduced from 0.30
    "erythema_score": 0.22,   # reduced from 0.25
    "edema_score"   : 0.18,   # reduced from 0.20
    "healing_score" : 0.13,   # reduced from 0.15
    "urgency_score" : 0.10,   # NEW
    "closure_score" : 0.05,   # unchanged
    "location_score": 0.05,   # unchanged
}
assert abs(sum(WEIGHTS_V2.values()) - 1.0) < 1e-9, "Weights must sum to 1.0"

WEIGHTS_V1 = {
    "exudate_score" : 0.30,
    "erythema_score": 0.25,
    "edema_score"   : 0.20,
    "healing_score" : 0.15,
    "closure_score" : 0.05,
    "location_score": 0.05,
}

df["biofilm_risk_score_v1"] = sum(
    df[col] * w for col, w in WEIGHTS_V1.items()
)
df["biofilm_risk_score"] = sum(
    df[col] * w for col, w in WEIGHTS_V2.items()
)

print(f"  BRS v1 stats: mean={df['biofilm_risk_score_v1'].mean():.4f} "
      f"std={df['biofilm_risk_score_v1'].std():.4f}")
print(f"  BRS v2 stats: mean={df['biofilm_risk_score'].mean():.4f} "
      f"std={df['biofilm_risk_score'].std():.4f}")

# ════════════════════════════════════════════════════════════════════════════
# STEP 4: Encode target + validate correlation
# ════════════════════════════════════════════════════════════════════════════
print("\n[4/5] Validating BRS v2 correlation...")

infection_map = {"Low": 0, "Medium": 1, "High": 2}
df["infection_label"]  = df["Infection Risk Assessment"].map(infection_map)
df["infection_binary"] = (df["infection_label"] > 0).astype(int)

# BRS category
def brs_cat(s):
    if s < 0.25: return "Low"
    elif s < 0.55: return "Moderate"
    return "High"

df["brs_category"] = df["biofilm_risk_score"].apply(brs_cat)

# Correlation comparison
corr_v1, p_v1 = stats.spearmanr(
    df["biofilm_risk_score_v1"], df["infection_label"])
corr_v2, p_v2 = stats.spearmanr(
    df["biofilm_risk_score"],    df["infection_label"])

print(f"\n  Spearman correlation vs Infection Risk:")
print(f"    BRS v1 (7 features): ρ={corr_v1:.4f} p={p_v1:.2e}")
print(f"    BRS v2 (8 features): ρ={corr_v2:.4f} p={p_v2:.2e}")
delta_corr = corr_v2 - corr_v1
print(f"    Improvement        : Δρ={delta_corr:+.4f}")

print(f"\n  Mean BRS v2 per infection risk level:")
for label in ["Low", "Medium", "High"]:
    sub  = df[df["Infection Risk Assessment"] == label]
    mean = sub["biofilm_risk_score"].mean()
    std  = sub["biofilm_risk_score"].std()
    n    = len(sub)
    bar  = "█" * int(mean * 20)
    print(f"    {label:8s} (n={n:3d}): "
          f"BRS={mean:.4f}±{std:.4f}  {bar}")

# ════════════════════════════════════════════════════════════════════════════
# STEP 5: Save updated dataset + figures
# ════════════════════════════════════════════════════════════════════════════
print("\n[5/5] Saving BRS v2 dataset...")

# Fix image paths
df["image_path"] = df["image_name"].apply(
    lambda x: str(pathlib.Path("data/raw/surgwound/images") / x)
)

# Save
out_path = OUT / "surgwound_with_brs.csv"
df.to_csv(out_path, index=False)
print(f"  ✅ Saved: {out_path}")
print(f"     Shape  : {df.shape}")
print(f"     Columns: {[c for c in df.columns if 'score' in c or 'label' in c or 'binary' in c]}")

# ── Comparison figure ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle(
    "BRS v2 — Adding Urgency Level as 8th Clinical Feature\n"
    f"ρ v1={corr_v1:.4f} → ρ v2={corr_v2:.4f} (Δ={delta_corr:+.4f})",
    fontsize=13, fontweight="bold"
)

COLORS = {"Low": "#2ecc71", "Medium": "#f39c12", "High": "#e74c3c"}

# Panel A: BRS v2 distribution
ax = axes[0]
for label in ["Low", "Medium", "High"]:
    sub = df[df["Infection Risk Assessment"] == label]
    sub["biofilm_risk_score"].hist(
        ax=ax, alpha=0.6, bins=20,
        label=f"{label} (n={len(sub)})",
        color=COLORS[label]
    )
ax.set_xlabel("Biofilm Risk Score v2")
ax.set_ylabel("Count")
ax.set_title("A. BRS v2 Distribution")
ax.legend()

# Panel B: v1 vs v2 boxplot comparison
ax = axes[1]
order = ["Low", "Medium", "High"]
for i, label in enumerate(order):
    sub = df[df["Infection Risk Assessment"] == label]
    v1  = sub["biofilm_risk_score_v1"].values
    v2  = sub["biofilm_risk_score"].values
    ax.boxplot(v1, positions=[i*3 + 0.7], widths=0.5,
               patch_artist=True,
               boxprops=dict(facecolor="#95a5a6", alpha=0.7))
    ax.boxplot(v2, positions=[i*3 + 1.3], widths=0.5,
               patch_artist=True,
               boxprops=dict(facecolor=COLORS[label], alpha=0.7))

ax.set_xticks([1, 4, 7])
ax.set_xticklabels(order)
ax.set_ylabel("BRS Score")
ax.set_title("B. BRS v1 vs v2 by Infection Risk\n"
             "(Grey=v1, Colored=v2)")
ax.grid(axis="y", alpha=0.3)

# Panel C: Feature weights comparison
ax = axes[2]
v2_feats = list(WEIGHTS_V2.keys())
v2_wts   = list(WEIGHTS_V2.values())
feat_labels_short = [
    "Exudate", "Erythema", "Edema",
    "Healing", "Urgency★", "Closure", "Location"
]
bar_colors = ["#e74c3c" if "urgency" in f else "#3498db"
              for f in v2_feats]
bars = ax.bar(feat_labels_short, v2_wts,
              color=bar_colors, alpha=0.85, edgecolor="black")
ax.set_ylabel("Weight in BRS Formula")
ax.set_title("C. BRS v2 Feature Weights\n"
             "(Red=new Urgency feature)")
ax.set_ylim(0, 0.35)
for bar, w in zip(bars, v2_wts):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.003,
            f"{w:.2f}", ha="center", fontsize=10)

patches = [
    mpatches.Patch(color="#e74c3c", label="New feature (Urgency Level)"),
    mpatches.Patch(color="#3498db", label="Existing features"),
]
ax.legend(handles=patches, fontsize=9)

plt.tight_layout()
fig_path = FIG_DIR / "Fig_BRS_v2_analysis.png"
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"  ✅ Figure: {fig_path}")

print(f"\n{'='*60}")
print("BRS v2 SUMMARY")
print(f"{'='*60}")
print(f"  Features     : 8 (added Urgency Level)")
print(f"  BRS v1 ρ     : {corr_v1:.4f} (p={p_v1:.2e})")
print(f"  BRS v2 ρ     : {corr_v2:.4f} (p={p_v2:.2e})")
print(f"  Improvement  : Δρ={delta_corr:+.4f}")
print(f"  Dataset saved: {out_path}")
print(f"\n  Weight table:")
for feat, w in WEIGHTS_V2.items():
    marker = " ← NEW" if feat == "urgency_score" else ""
    print(f"    {feat:20s}: {w:.2f}{marker}")
print(f"\n✅ Next: python3 scripts/04d_pretrain_finetune.py  (retrain)")
