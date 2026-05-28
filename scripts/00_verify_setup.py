#!/usr/bin/env python3
"""
Script 00: Verify everything is ready before building the pipeline
Author: Bipul Bhattarai, University of South Dakota
Run this FIRST before any other script.
"""

import sys
import pathlib
import subprocess

print("=" * 60)
print("Pre-Flight Check — Wound Infection Pipeline")
print("=" * 60)

PASS = "✅"
FAIL = "❌"
WARN = "⚠️ "
results = []

# ── 1. Python packages ────────────────────────────────────────────────────────
print("\n[1/6] Python Packages")
packages = {
    "torch"         : "PyTorch (model training)",
    "torchvision"   : "TorchVision (image transforms)",
    "PIL"           : "Pillow (image I/O)",
    "pandas"        : "Pandas (data handling)",
    "numpy"         : "NumPy (arrays)",
    "sklearn"       : "Scikit-learn (metrics)",
    "matplotlib"    : "Matplotlib (plots)",
    "seaborn"       : "Seaborn (plots)",
    "shap"          : "SHAP (explainability)",
    "timm"          : "TIMM (pretrained models)",
    "cv2"           : "OpenCV (image processing)",
    "albumentations": "Albumentations (augmentation)",
    "tqdm"          : "TQDM (progress bars)",
    "datasets"      : "HuggingFace Datasets",
}

missing = []
for pkg, desc in packages.items():
    try:
        __import__(pkg)
        print(f"  {PASS} {desc}")
    except ImportError:
        print(f"  {FAIL} {desc}  ← pip install {pkg}")
        missing.append(pkg)

if missing:
    results.append((FAIL, f"Missing packages: {missing}"))
else:
    results.append((PASS, "All packages installed"))

# ── 2. MPS (Mac GPU) ──────────────────────────────────────────────────────────
print("\n[2/6] Apple Silicon GPU (MPS)")
try:
    import torch
    if torch.backends.mps.is_available():
        print(f"  {PASS} MPS available — Mac GPU will be used for training")
        print(f"  {PASS} PyTorch version: {torch.__version__}")
        results.append((PASS, "MPS GPU available"))
    else:
        print(f"  {WARN} MPS not available — will use CPU (slower)")
        results.append((WARN, "CPU only — training will be slow"))
except Exception as e:
    print(f"  {FAIL} Cannot check MPS: {e}")
    results.append((FAIL, "PyTorch check failed"))

# ── 3. SurgWound Images ───────────────────────────────────────────────────────
print("\n[3/6] SurgWound Images")
sw_img_dir = pathlib.Path("data/raw/surgwound/images")
if not sw_img_dir.exists():
    print(f"  {FAIL} Image directory not found: {sw_img_dir}")
    results.append((FAIL, "SurgWound images missing — run Script 01"))
else:
    imgs = list(sw_img_dir.glob("*.jpg")) + list(sw_img_dir.glob("*.png"))
    print(f"  {PASS} Found {len(imgs)} images in {sw_img_dir}")

    # Try opening 3 random images
    from PIL import Image
    import random
    sample = random.sample(imgs, min(3, len(imgs)))
    ok = 0
    for img_path in sample:
        try:
            img = Image.open(img_path)
            w, h = img.size
            print(f"  {PASS} {img_path.name}: {w}x{h} {img.mode}")
            ok += 1
        except Exception as e:
            print(f"  {FAIL} Cannot open {img_path.name}: {e}")

    if ok == len(sample):
        results.append((PASS, f"SurgWound: {len(imgs)} images readable"))
    else:
        results.append((WARN, "Some images cannot be opened"))

# ── 4. SurgWound Labels CSV ───────────────────────────────────────────────────
print("\n[4/6] SurgWound Labels CSV")
csv_path = pathlib.Path("data/raw/surgwound/surgwound_labels.csv")
if not csv_path.exists():
    print(f"  {FAIL} Labels CSV not found: {csv_path}")
    results.append((FAIL, "Labels CSV missing — run Script 01"))
else:
    import pandas as pd
    df = pd.read_csv(csv_path)
    print(f"  {PASS} CSV loaded: {len(df)} rows, {len(df.columns)} columns")
    print(f"  {PASS} Columns: {list(df.columns)}")

    # Check key columns
    required = ["Infection Risk Assessment",
                "Exudate Type", "Erythema", "Edema", "Healing Status"]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        print(f"  {FAIL} Missing columns: {missing_cols}")
        results.append((FAIL, f"Missing label columns: {missing_cols}"))
    else:
        print(f"  {PASS} All required label columns present")

    # Check image-label join
    sw_img_dir = pathlib.Path("data/raw/surgwound/images")
    imgs_on_disk = set(p.name for p in sw_img_dir.glob("*.jpg"))
    imgs_in_csv  = set(df["image_name"].values)
    matched = imgs_on_disk & imgs_in_csv
    print(f"  {PASS} Images on disk    : {len(imgs_on_disk)}")
    print(f"  {PASS} Images in CSV     : {len(imgs_in_csv)}")
    print(f"  {PASS} Matched (joinable): {len(matched)}")

    if len(matched) < 500:
        results.append((WARN,
            f"Only {len(matched)} images matched between CSV and disk"))
    else:
        results.append((PASS,
            f"CSV-image join: {len(matched)} records ready"))

    # Target column distribution
    print(f"\n  Target column (Infection Risk Assessment):")
    vc = df["Infection Risk Assessment"].value_counts()
    for label, cnt in vc.items():
        pct = cnt / len(df) * 100
        bar = "█" * int(pct / 3)
        print(f"    {label:10s}: {cnt:4d} ({pct:4.1f}%) {bar}")

# ── 5. FUSeg Dataset ──────────────────────────────────────────────────────────
print("\n[5/6] FUSeg Dataset (pre-training data)")
fuseg_dir = pathlib.Path("data/raw/fuseg")
if not fuseg_dir.exists():
    print(f"  {WARN} FUSeg not found — optional but useful")
    results.append((WARN, "FUSeg missing"))
else:
    imgs = list(fuseg_dir.rglob("*.jpg")) + list(fuseg_dir.rglob("*.png"))
    masks = list(fuseg_dir.rglob("*mask*")) + list(fuseg_dir.rglob("*ann*"))
    print(f"  {PASS} Images : {len(imgs)}")
    print(f"  {PASS} Masks  : {len(masks)}")
    results.append((PASS, f"FUSeg: {len(imgs)} images"))

# ── 6. Disk Space ─────────────────────────────────────────────────────────────
print("\n[6/6] Disk Space")
try:
    r = subprocess.run("df -h .", shell=True,
                       capture_output=True, text=True)
    lines = r.stdout.strip().split("\n")
    for line in lines:
        print(f"  {line}")
    # Parse available space
    parts = lines[1].split()
    avail = parts[3]
    print(f"  Available: {avail}")
    results.append((PASS, f"Disk space: {avail} available"))
except Exception as e:
    print(f"  {WARN} Cannot check disk space: {e}")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
all_pass = True
for status, msg in results:
    print(f"  {status} {msg}")
    if status == FAIL:
        all_pass = False

if all_pass:
    print(f"\n{PASS} All checks passed!")
    print("✅ Ready to run: python3 scripts/02_biofilm_proxy.py")
else:
    print(f"\n{FAIL} Fix issues above before continuing.")
    sys.exit(1)
