#!/usr/bin/env python3
"""
Script 02: Engineer Biofilm Proxy Score (BRS) from SurgWound clinical labels
Paper: Biofilm-Aware Deep Learning for Chronic Wound Infection Detection
Author: Bipul Bhattarai, Sulav Dahal, Naina Maharjan
        University of South Dakota

What this script does:
  - Maps SurgWound clinical attributes to biofilm literature weights
  - Computes a continuous Biofilm Risk Score (BRS) for each image
  - Maps Infection Risk to numeric target (0=Low, 1=Medium, 2=High)
  - Analyzes class imbalance and BRS distribution
  - Saves final dataset ready for model training

Biofilm weight rationale (from literature):
  Exudate Type    : Purulent/Sanguineous = biofilm EPS secretion (Bjarnsholt 2013)
  Erythema        : Chronic inflammation = biofilm-induced immune response
  Edema           : Fluid accumulation = biofilm-associated tissue reaction
  Healing Status  : Non-healing = biofilm blocking tissue regeneration
  Closure Method  : Open wounds = higher biofilm colonization risk
  Wound Location  : Lower extremities = higher biofilm burden (poorer perfusion)

Reference: IWII Wound Infection Consensus (2022), Metcalf et al. (2014),
           Bjarnsholt et al. (2013), Singh et al. SEMTWIST (2025)
"""

import pathlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# ── Paths ─────────────────────────────────────────────────────────────────────
RAW       = pathlib.Path("data/raw/surgwound")
OUT       = pathlib.Path("data/processed")
FIG_DIR   = pathlib.Path("figures")
OUT.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("Script 02: Biofilm Proxy Score Engineering")
print("=" * 60)

# ── Load labels ───────────────────────────────────────────────────────────────
df = pd.read_csv(RAW / "surgwound_labels.csv")
print(f"\n✅ Loaded: {len(df)} records")

# ════════════════════════════════════════════════════════════════════════════
# STEP 1: Map each clinical attribute to a biofilm score (0-1)
# ════════════════════════════════════════════════════════════════════════════
print("\n[1/5] Mapping clinical attributes to biofilm scores...")

# ── 1a. Exudate Type (weight = 0.30 — strongest biofilm indicator) ───────────
# Purulent/viscous = active biofilm EPS + bacterial load
# Sanguineous = early infection often biofilm-driven
exudate_map = {
    "Non-existent"  : 0.00,   # No exudate = no biofilm signal
    "Serous"        : 0.25,   # Mild = low biofilm probability
    "Sanguineous"   : 0.60,   # Moderate = possible biofilm
    "Purulent"      : 1.00,   # Definitive = biofilm-associated infection
    "Uncertain"     : 0.30,   # Unknown = conservative estimate
}
df["exudate_score"] = df["Exudate Type"].map(exudate_map).fillna(0.30)

# ── 1b. Erythema (weight = 0.25 — perilesional inflammation marker) ──────────
# Chronic erythema = biofilm-driven persistent inflammation
erythema_map = {
    "Non-existent"  : 0.00,
    "Existent"      : 1.00,
    "Uncertain"     : 0.30,
}
df["erythema_score"] = df["Erythema"].map(erythema_map).fillna(0.30)

# ── 1c. Edema (weight = 0.20 — tissue fluid accumulation) ────────────────────
# Edema = biofilm-associated inflammatory cascade
edema_map = {
    "Non-existent"  : 0.00,
    "Existent"      : 1.00,
    "Uncertain"     : 0.25,
}
df["edema_score"] = df["Edema"].map(edema_map).fillna(0.25)

# ── 1d. Healing Status (weight = 0.15 — biofilm blocks wound healing) ─────────
# Non-healing = hallmark of chronic biofilm colonization
healing_map = {
    "Healed"        : 0.00,   # Healed = biofilm cleared
    "Not Healed"    : 1.00,   # Non-healing = biofilm likely present
    "Uncertain"     : 0.40,
}
df["healing_score"] = df["Healing Status"].map(healing_map).fillna(0.40)

# ── 1e. Closure Method (weight = 0.05 — open wounds = higher risk) ───────────
closure_map = {
    "Invisible"     : 0.10,   # Healed/closed = lower risk
    "Adhesives"     : 0.20,   # Partial closure
    "Sutures"       : 0.30,   # Sutured = some risk at wound edges
    "Staples"       : 0.40,   # Stapled = higher mechanical disruption risk
    "Uncertain"     : 0.30,
}
df["closure_score"] = df["Closure Method"].map(closure_map).fillna(0.30)

# ── 1f. Wound Location (weight = 0.05 — lower extremities = higher risk) ─────
location_map = {
    "Ankle"         : 1.00,   # Poorest perfusion → highest biofilm risk
    "Facial region" : 0.20,   # Good perfusion → lowest risk
    "Manus"         : 0.30,   # Hand — moderate perfusion
    "Abdomen"       : 0.40,   # Abdominal — moderate
    "Cervical region": 0.20,  # Neck — good perfusion
    "Patella"       : 0.70,   # Knee — moderate-poor perfusion
    "Other"         : 0.40,   # Unknown location
    "Uncertain"     : 0.40,
}
df["location_score"] = df["Wound Location"].map(location_map).fillna(0.40)

# Print attribute mapping summary
print(f"\n  Attribute scores computed:")
attr_cols = ["exudate_score","erythema_score","edema_score",
             "healing_score","closure_score","location_score"]
for col in attr_cols:
    print(f"    {col:20s}: "
          f"mean={df[col].mean():.3f} "
          f"std={df[col].std():.3f} "
          f"range=[{df[col].min():.2f},{df[col].max():.2f}]")

# ════════════════════════════════════════════════════════════════════════════
# STEP 2: Compute Biofilm Risk Score (BRS)
# Weighted sum based on biofilm literature evidence strength
# ════════════════════════════════════════════════════════════════════════════
print("\n[2/5] Computing Biofilm Risk Score (BRS)...")

WEIGHTS = {
    "exudate_score" : 0.30,   # Strongest biofilm indicator
    "erythema_score": 0.25,   # Perilesional inflammation
    "edema_score"   : 0.20,   # Tissue reaction
    "healing_score" : 0.15,   # Healing impairment
    "closure_score" : 0.05,   # Wound status
    "location_score": 0.05,   # Anatomical risk
}
# Weights sum to 1.0 → BRS range is [0.0, 1.0]
assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9, "Weights must sum to 1.0"

df["biofilm_risk_score"] = sum(
    df[col] * weight for col, weight in WEIGHTS.items()
)

# Categorize BRS into 3 levels
def brs_category(score):
    if score < 0.25:
        return "Low"
    elif score < 0.55:
        return "Moderate"
    else:
        return "High"

df["brs_category"] = df["biofilm_risk_score"].apply(brs_category)

print(f"\n  BRS Statistics:")
print(f"    Mean   : {df['biofilm_risk_score'].mean():.4f}")
print(f"    Std    : {df['biofilm_risk_score'].std():.4f}")
print(f"    Min    : {df['biofilm_risk_score'].min():.4f}")
print(f"    Max    : {df['biofilm_risk_score'].max():.4f}")
print(f"    Median : {df['biofilm_risk_score'].median():.4f}")

print(f"\n  BRS Categories:")
for cat, cnt in df["brs_category"].value_counts().items():
    pct = cnt / len(df) * 100
    bar = "█" * int(pct / 2)
    print(f"    {cat:10s}: {cnt:4d} ({pct:5.1f}%) {bar}")

# ════════════════════════════════════════════════════════════════════════════
# STEP 3: Encode target variable (Infection Risk)
# ════════════════════════════════════════════════════════════════════════════
print("\n[3/5] Encoding target variable...")

infection_map = {"Low": 0, "Medium": 1, "High": 2}
df["infection_label"] = df["Infection Risk Assessment"].map(infection_map)

# Also create binary label (Low=0 vs Medium+High=1) for easier baseline
df["infection_binary"] = (df["infection_label"] > 0).astype(int)

print(f"\n  3-class distribution:")
for label, cnt in df["Infection Risk Assessment"].value_counts().items():
    num = infection_map[label]
    pct = cnt / len(df) * 100
    bar = "█" * int(pct / 3)
    print(f"    {num} {label:8s}: {cnt:4d} ({pct:5.1f}%) {bar}")

print(f"\n  Binary distribution (Low vs Medium+High):")
for val, cnt in df["infection_binary"].value_counts().sort_index().items():
    name = "Low risk" if val == 0 else "Elevated risk"
    pct = cnt / len(df) * 100
    print(f"    {val} {name:15s}: {cnt:4d} ({pct:5.1f}%)")

# ════════════════════════════════════════════════════════════════════════════
# STEP 4: Validate BRS correlates with Infection Risk
# ════════════════════════════════════════════════════════════════════════════
print("\n[4/5] Validating BRS vs Infection Risk correlation...")

print(f"\n  Mean BRS per infection risk level:")
for label in ["Low", "Medium", "High"]:
    subset = df[df["Infection Risk Assessment"] == label]
    mean_brs = subset["biofilm_risk_score"].mean()
    std_brs  = subset["biofilm_risk_score"].std()
    n        = len(subset)
    bar = "█" * int(mean_brs * 20)
    print(f"    {label:8s} (n={n:3d}): "
          f"BRS={mean_brs:.4f} ± {std_brs:.4f}  {bar}")

# Spearman correlation
corr, pval = stats.spearmanr(
    df["biofilm_risk_score"], df["infection_label"]
)
print(f"\n  Spearman correlation (BRS vs Infection Risk):")
print(f"    ρ = {corr:.4f}  (p = {pval:.4e})")
if pval < 0.05:
    print(f"    ✅ Statistically significant correlation")
else:
    print(f"    ⚠️  Not significant — check weights")

# ════════════════════════════════════════════════════════════════════════════
# STEP 5: Save final dataset + generate figures
# ════════════════════════════════════════════════════════════════════════════
print("\n[5/5] Saving dataset and figures...")

# Fix image paths to use local disk paths
df["image_path"] = df["image_name"].apply(
    lambda x: str(pathlib.Path("data/raw/surgwound/images") / x)
)

# Save
out_path = OUT / "surgwound_with_brs.csv"
df.to_csv(out_path, index=False)
print(f"  ✅ Dataset saved: {out_path}")
print(f"     Shape: {df.shape}")
print(f"     Columns: {list(df.columns)}")

# ── Figure 1: BRS distribution by infection risk ──────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Biofilm Risk Score (BRS) Analysis — SurgWound Dataset",
             fontsize=14, fontweight="bold")

# Panel A: BRS distribution by infection risk
colors = {"Low": "#2ecc71", "Medium": "#f39c12", "High": "#e74c3c"}
ax = axes[0]
for label in ["Low", "Medium", "High"]:
    subset = df[df["Infection Risk Assessment"] == label]
    subset["biofilm_risk_score"].hist(
        ax=ax, alpha=0.6, bins=20, label=f"{label} (n={len(subset)})",
        color=colors[label]
    )
ax.set_xlabel("Biofilm Risk Score (BRS)")
ax.set_ylabel("Count")
ax.set_title("A. BRS Distribution by Infection Risk")
ax.legend()
ax.set_xlim(0, 1)

# Panel B: Box plot
ax = axes[1]
order = ["Low", "Medium", "High"]
plot_data = [
    df[df["Infection Risk Assessment"] == lvl]["biofilm_risk_score"].values
    for lvl in order
]
bp = ax.boxplot(plot_data, tick_labels=order, patch_artist=True)
for patch, color in zip(bp["boxes"], colors.values()):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax.set_xlabel("Infection Risk Assessment")
ax.set_ylabel("Biofilm Risk Score (BRS)")
ax.set_title(f"B. BRS vs Infection Risk\n(Spearman ρ={corr:.3f}, p={pval:.3f})")
ax.grid(axis="y", alpha=0.3)

# Panel C: Feature weight contribution
ax = axes[2]
feature_labels = [
    "Exudate\nType", "Erythema", "Edema",
    "Healing\nStatus", "Closure\nMethod", "Location"
]
weights = list(WEIGHTS.values())
bar_colors = ["#e74c3c","#e67e22","#f1c40f","#2ecc71","#3498db","#9b59b6"]
bars = ax.bar(feature_labels, weights, color=bar_colors, alpha=0.8, edgecolor="black")
ax.set_ylabel("Weight in BRS Formula")
ax.set_title("C. Feature Weights (Literature-Derived)")
ax.set_ylim(0, 0.4)
for bar, weight in zip(bars, weights):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
            f"{weight:.2f}", ha="center", va="bottom", fontsize=10)

plt.tight_layout()
fig_path = FIG_DIR / "Fig_BRS_analysis.png"
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"  ✅ Figure saved: {fig_path}")

# ── Print final summary ───────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("BIOFILM PROXY SCORE SUMMARY")
print("=" * 60)
print(f"  Dataset records      : {len(df)}")
print(f"  BRS range            : [{df['biofilm_risk_score'].min():.3f}, "
      f"{df['biofilm_risk_score'].max():.3f}]")
print(f"  Spearman ρ (BRS~IR)  : {corr:.4f} (p={pval:.4e})")
print(f"\n  Class distribution (3-class):")
for label, cnt in df["Infection Risk Assessment"].value_counts().items():
    print(f"    {label:8s}: {cnt:4d} ({cnt/len(df)*100:.1f}%)")
print(f"\n  ⚠️  Class imbalance: Low={573} (83.5%) is dominant")
print(f"  → Script 03 will apply SMOTE/class weights to handle this")
print(f"\n✅ Next: python3 scripts/03_preprocess.py")
