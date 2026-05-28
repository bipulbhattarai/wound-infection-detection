#!/usr/bin/env python3
"""
Script 03: Preprocess SurgWound images + build PyTorch DataLoaders
Paper: Biofilm-Aware Deep Learning for Chronic Wound Infection Detection
Author: Bipul Bhattarai, Sulav Dahal, Naina Maharjan
        University of South Dakota

What this script does:
  1. Loads surgwound_with_brs.csv (from Script 02)
  2. Respects original SurgWound train/validation/test splits
  3. Defines image transforms (resize, augment, normalize)
  4. Builds PyTorch Dataset returning (image, brs_score, label)
  5. Handles class imbalance via WeightedRandomSampler
  6. Verifies one full batch loads correctly on MPS
  7. Saves split stats + DataLoader config for paper reporting
"""

import pathlib
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import Counter

# ── Paths ─────────────────────────────────────────────────────────────────────
PROCESSED = pathlib.Path("data/processed")
FIG_DIR   = pathlib.Path("figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────
IMG_SIZE       = 224
BATCH_SIZE     = 32
NUM_WORKERS    = 0           # 0 = safer on Mac MPS
IMAGENET_MEAN  = [0.485, 0.456, 0.406]
IMAGENET_STD   = [0.229, 0.224, 0.225]
LABEL_NAMES    = {0: "Low", 1: "Medium", 2: "High"}
COLORS         = {0: "#2ecc71", 1: "#f39c12", 2: "#e74c3c"}

print("=" * 60)
print("Script 03: Preprocessing + DataLoader Setup")
print("=" * 60)

# ── Load dataset ──────────────────────────────────────────────────────────────
csv_path = PROCESSED / "surgwound_with_brs.csv"
if not csv_path.exists():
    print("❌ surgwound_with_brs.csv not found — run Script 02 first")
    raise SystemExit(1)

df = pd.read_csv(csv_path)
print(f"\n✅ Loaded: {len(df)} records, {len(df.columns)} columns")

# ════════════════════════════════════════════════════════════════════════════
# STEP 1: Verify splits
# ════════════════════════════════════════════════════════════════════════════
print("\n[1/6] Verifying train/val/test splits...")

split_counts = df["split"].value_counts()
for split, cnt in split_counts.items():
    pct = cnt / len(df) * 100
    print(f"  {split:12s}: {cnt:4d} ({pct:.1f}%)")

print(f"\n  Infection Risk per split:")
for split in ["train", "validation", "test"]:
    sub  = df[df["split"] == split]
    dist = sub["Infection Risk Assessment"].value_counts().to_dict()
    print(f"  {split:12s}: {dist}")

df_train = df[df["split"] == "train"].reset_index(drop=True)
df_val   = df[df["split"] == "validation"].reset_index(drop=True)
df_test  = df[df["split"] == "test"].reset_index(drop=True)
print(f"\n  ✅ Train={len(df_train)} | Val={len(df_val)} | Test={len(df_test)}")

# ════════════════════════════════════════════════════════════════════════════
# STEP 2: Image transforms
# ════════════════════════════════════════════════════════════════════════════
print("\n[2/6] Defining image transforms...")

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.2),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(
        brightness=0.2, contrast=0.2,
        saturation=0.1, hue=0.05
    ),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

val_test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

print(f"  ✅ Train   : resize→{IMG_SIZE+32} → crop→{IMG_SIZE} → "
      f"flip, rotate±15°, color jitter, normalize")
print(f"  ✅ Val/Test: resize→{IMG_SIZE} → normalize only")

# ════════════════════════════════════════════════════════════════════════════
# STEP 3: Custom PyTorch Dataset
# ════════════════════════════════════════════════════════════════════════════
print("\n[3/6] Building PyTorch Dataset...")

class WoundDataset(Dataset):
    """
    Returns (image_tensor, brs_score, label) for each wound image.

    image  : torch.Tensor [3, 224, 224]  normalized RGB image
    brs    : torch.Tensor [1]            biofilm risk score (0.0 – 1.0)
    label  : torch.Tensor []             0=Low, 1=Medium, 2=High
    """
    def __init__(self, dataframe, transform=None, task="3class"):
        self.df        = dataframe.reset_index(drop=True)
        self.transform = transform
        self.task      = task

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row      = self.df.iloc[idx]
        img_path = pathlib.Path(row["image_path"])

        # Load image — fallback to grey if missing
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"  ⚠️  Cannot open {img_path.name}: {e}")
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (128, 128, 128))

        if self.transform:
            img = self.transform(img)

        # Biofilm proxy score as auxiliary feature
        brs = torch.tensor(
            [float(row["biofilm_risk_score"])],
            dtype=torch.float32
        )

        # Target label
        col   = "infection_binary" if self.task == "binary" else "infection_label"
        label = torch.tensor(int(row[col]), dtype=torch.long)

        return img, brs, label

train_dataset = WoundDataset(df_train, train_transform,    "3class")
val_dataset   = WoundDataset(df_val,   val_test_transform, "3class")
test_dataset  = WoundDataset(df_test,  val_test_transform, "3class")

print(f"  ✅ Train={len(train_dataset)} Val={len(val_dataset)} "
      f"Test={len(test_dataset)}")

# Sanity check — open first sample
img0, brs0, lbl0 = train_dataset[0]
print(f"\n  Sample check:")
print(f"    image  : shape={img0.shape} dtype={img0.dtype} "
      f"range=[{img0.min():.3f}, {img0.max():.3f}]")
print(f"    brs    : {brs0.item():.4f}")
print(f"    label  : {lbl0.item()} ({LABEL_NAMES[lbl0.item()]})")

# ════════════════════════════════════════════════════════════════════════════
# STEP 4: WeightedRandomSampler for class imbalance
# ════════════════════════════════════════════════════════════════════════════
print("\n[4/6] Setting up WeightedRandomSampler...")

train_labels = df_train["infection_label"].values
class_counts = Counter(train_labels)
n_total      = len(train_labels)
n_classes    = 3

print(f"\n  Raw class counts: {dict(class_counts)}")

# Inverse frequency weights
class_weights = {
    cls: n_total / (n_classes * count)
    for cls, count in class_counts.items()
}
print(f"  Inverse-frequency weights:")
for cls, w in sorted(class_weights.items()):
    print(f"    {cls} ({LABEL_NAMES[cls]:6s}): {w:.4f}")

sample_weights = torch.tensor(
    [class_weights[lbl] for lbl in train_labels],
    dtype=torch.float
)
sampler = WeightedRandomSampler(
    weights     = sample_weights,
    num_samples = len(sample_weights),
    replacement = True,
)
print(f"  ✅ Sampler will oversample Medium and High classes")

# ════════════════════════════════════════════════════════════════════════════
# STEP 5: Build DataLoaders + batch test
# ════════════════════════════════════════════════════════════════════════════
print("\n[5/6] Building DataLoaders and testing one batch...")

train_loader = DataLoader(
    train_dataset,
    batch_size  = BATCH_SIZE,
    sampler     = sampler,
    num_workers = NUM_WORKERS,
    pin_memory  = False,
)
val_loader = DataLoader(
    val_dataset,
    batch_size  = BATCH_SIZE,
    shuffle     = False,
    num_workers = NUM_WORKERS,
    pin_memory  = False,
)
test_loader = DataLoader(
    test_dataset,
    batch_size  = BATCH_SIZE,
    shuffle     = False,
    num_workers = NUM_WORKERS,
    pin_memory  = False,
)

# Test one batch
imgs_b, brs_b, labels_b = next(iter(train_loader))
print(f"\n  One batch from train_loader:")
print(f"    images : {imgs_b.shape}   dtype={imgs_b.dtype}")
print(f"    brs    : {brs_b.shape}   dtype={brs_b.dtype}")
print(f"    labels : {labels_b.shape}  dtype={labels_b.dtype}")
print(f"    label distribution in batch: "
      f"{Counter(labels_b.numpy().tolist())}")

# Test MPS transfer
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"\n  Device: {device}")
try:
    imgs_b  = imgs_b.to(device)
    brs_b   = brs_b.to(device)
    labels_b = labels_b.to(device)
    print(f"  ✅ Batch transferred to {device} successfully")
except Exception as e:
    print(f"  ⚠️  Device transfer failed: {e}")

# ════════════════════════════════════════════════════════════════════════════
# STEP 6: Save stats + sample grid figure
# ════════════════════════════════════════════════════════════════════════════
print("\n[6/6] Saving stats and sample grid figure...")

# Save split statistics
stats = {
    "img_size"     : IMG_SIZE,
    "batch_size"   : BATCH_SIZE,
    "device"       : device,
    "n_train"      : len(df_train),
    "n_val"        : len(df_val),
    "n_test"       : len(df_test),
    "n_total"      : len(df),
    "class_weights": {str(k): round(v, 4)
                      for k, v in class_weights.items()},
    "train_class_dist": {
        LABEL_NAMES[int(k)]: int(v)
        for k, v in class_counts.items()
    },
    "brs_mean"     : round(float(df["biofilm_risk_score"].mean()), 4),
    "brs_std"      : round(float(df["biofilm_risk_score"].std()), 4),
}
with open(PROCESSED / "dataloader_config.json", "w") as f:
    json.dump(stats, f, indent=2)
print(f"  ✅ Config saved: {PROCESSED}/dataloader_config.json")

# Sample grid — show 9 images with BRS and label
fig, axes = plt.subplots(3, 3, figsize=(12, 12))
fig.suptitle(
    "SurgWound Sample Images with Biofilm Risk Score (BRS)\n"
    "and Infection Risk Label",
    fontsize=13, fontweight="bold"
)

# Pick 3 from each class
samples = []
for lbl in [0, 1, 2]:
    sub = df[df["infection_label"] == lbl].sample(
        min(3, (df["infection_label"] == lbl).sum()),
        random_state=42
    )
    samples.append(sub)
sample_df = pd.concat(samples).reset_index(drop=True)

for i, ax in enumerate(axes.flat):
    if i >= len(sample_df):
        ax.axis("off")
        continue
    row      = sample_df.iloc[i]
    img_path = pathlib.Path(row["image_path"])
    try:
        img = Image.open(img_path).convert("RGB")
        img = img.resize((224, 224))
    except Exception:
        img = Image.new("RGB", (224, 224), (200, 200, 200))

    ax.imshow(img)
    lbl   = int(row["infection_label"])
    brs   = float(row["biofilm_risk_score"])
    color = COLORS[lbl]
    ax.set_title(
        f"Infection: {LABEL_NAMES[lbl]}\nBRS: {brs:.3f}",
        fontsize=10, color=color, fontweight="bold"
    )
    # Colored border
    for spine in ax.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(3)
    ax.set_xticks([])
    ax.set_yticks([])

# Legend
patches = [
    mpatches.Patch(color=COLORS[0], label="Low infection risk"),
    mpatches.Patch(color=COLORS[1], label="Medium infection risk"),
    mpatches.Patch(color=COLORS[2], label="High infection risk"),
]
fig.legend(handles=patches, loc="lower center", ncol=3,
           fontsize=11, frameon=True, bbox_to_anchor=(0.5, 0.01))

plt.tight_layout(rect=[0, 0.05, 1, 1])
fig_path = FIG_DIR / "Fig_sample_grid.png"
plt.savefig(fig_path, dpi=200, bbox_inches="tight")
plt.close()
print(f"  ✅ Sample grid saved: {fig_path}")

# ── Final summary ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("PREPROCESSING SUMMARY")
print("=" * 60)
print(f"  Image size     : {IMG_SIZE}×{IMG_SIZE}")
print(f"  Batch size     : {BATCH_SIZE}")
print(f"  Device         : {device}")
print(f"  Train batches  : {len(train_loader)}")
print(f"  Val   batches  : {len(val_loader)}")
print(f"  Test  batches  : {len(test_loader)}")
print(f"\n  Class imbalance handled by WeightedRandomSampler:")
for cls, w in sorted(class_weights.items()):
    print(f"    {LABEL_NAMES[cls]:6s}: weight={w:.4f}")
print(f"\n✅ DataLoaders ready!")
print(f"✅ Next: python3 scripts/04_train_efficientnet.py")
