#!/usr/bin/env python3
"""
Script 01: Download and extract all wound infection datasets
Paper: Biofilm-Aware Deep Learning for Chronic Wound Infection Detection
Author: Bipul Bhattarai, Sulav Dahal, Naina Maharjan
        University of South Dakota

Usage:
  conda activate wound_ai
  python3 scripts/01_download_datasets.py
"""

import base64
import io
import json
import pathlib
import subprocess
import sys

# ── Install dependencies ──────────────────────────────────────────────────────
def install(pkg):
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", pkg,
         "--break-system-packages", "-q"]
    )

for pkg in ["datasets", "huggingface_hub", "Pillow", "pandas"]:
    try:
        __import__(pkg.replace("-", "_"))
    except ImportError:
        print(f"Installing {pkg}...")
        install(pkg)

from datasets import load_dataset
from PIL import Image
import pandas as pd

# ── Directory setup ───────────────────────────────────────────────────────────
BASE = pathlib.Path("data")
RAW  = BASE / "raw"
DIRS = {
    "surgwound" : RAW / "surgwound",
    "azh"       : RAW / "azh",
    "fuseg"     : RAW / "fuseg",
    "medetec"   : RAW / "medetec",
}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)

# ── Helpers ───────────────────────────────────────────────────────────────────
def count_images(path):
    p = pathlib.Path(path)
    if not p.exists():
        return 0
    return sum(1 for f in p.rglob("*")
               if f.suffix.lower() in [".jpg", ".jpeg", ".png"])

def git_clone(url, dest):
    dest = pathlib.Path(dest)
    if dest.exists():
        print(f"  Already exists — skipping: {dest.name}")
        return True
    r = subprocess.run(
        f"git clone --depth 1 {url} {dest}",
        shell=True, capture_output=True, text=True, timeout=300
    )
    if r.returncode == 0:
        print(f"  ✅ Cloned: {dest.name}")
        return True
    print(f"  ❌ Clone failed: {r.stderr[:150]}")
    return False

def decode_image(raw_img, img_name):
    """
    HuggingFace SurgWound stores images as base64 strings.
    This function handles both base64 strings and PIL Image objects.
    """
    if raw_img is None:
        return None

    # Case 1: Already a PIL Image
    if isinstance(raw_img, Image.Image):
        return raw_img

    # Case 2: Base64 string (most common in SurgWound)
    if isinstance(raw_img, str):
        try:
            # Strip data URI prefix if present
            if "," in raw_img:
                raw_img = raw_img.split(",", 1)[1]
            img_bytes = base64.b64decode(raw_img)
            return Image.open(io.BytesIO(img_bytes)).convert("RGB")
        except Exception as e:
            print(f"  ⚠️  base64 decode failed for {img_name}: {e}")
            return None

    # Case 3: numpy array
    try:
        import numpy as np
        if hasattr(raw_img, "__array_interface__"):
            return Image.fromarray(np.array(raw_img)).convert("RGB")
    except Exception:
        pass

    # Case 4: bytes
    if isinstance(raw_img, (bytes, bytearray)):
        try:
            return Image.open(io.BytesIO(raw_img)).convert("RGB")
        except Exception as e:
            print(f"  ⚠️  bytes decode failed for {img_name}: {e}")
            return None

    print(f"  ⚠️  Unknown image type: {type(raw_img)} for {img_name}")
    return None

print("=" * 60)
print("Wound Dataset Downloader v3")
print("Author: Bipul Bhattarai | USD 2025")
print("=" * 60)

# ════════════════════════════════════════════════════════════════════════════
# 1. SurgWound
# ════════════════════════════════════════════════════════════════════════════
print("\n[1/4] SurgWound — HuggingFace: taruntr/SurgWound")
print("      697 images | Infection Risk + Urgency Level as targets")

sw_dir   = DIRS["surgwound"]
img_dir  = sw_dir / "images"
csv_path = sw_dir / "surgwound_labels.csv"
img_dir.mkdir(exist_ok=True)

# Check if already done
n_existing = count_images(img_dir)
if csv_path.exists() and n_existing > 100:
    print(f"  Already downloaded — {n_existing} images + labels CSV")
    df_sw = pd.read_csv(csv_path)
else:
    print("  Loading from HuggingFace (2-5 min first time)...")
    try:
        ds = load_dataset("taruntr/SurgWound")
        print(f"  ✅ Loaded splits: {list(ds.keys())}")
    except Exception as e:
        print(f"  ❌ CRITICAL: Cannot load SurgWound dataset: {e}")
        print("  Check your internet connection and try again.")
        sys.exit(1)

    rows        = []
    saved_imgs  = set()
    failed_imgs = set()

    for split in ds.keys():
        print(f"  Processing split: {split} ({len(ds[split])} rows)...")
        for row in ds[split]:
            if row.get("task_type") != "multi_choice":
                continue

            img_name = row["image_name"]
            field    = row["field"]
            answer   = row["answer"]
            img_path = img_dir / img_name

            # Save image once per unique name
            if img_name not in saved_imgs and img_name not in failed_imgs:
                pil_img = decode_image(row.get("image"), img_name)
                if pil_img is not None:
                    try:
                        pil_img.save(img_path)
                        saved_imgs.add(img_name)
                    except Exception as e:
                        print(f"  ⚠️  Save failed {img_name}: {e}")
                        failed_imgs.add(img_name)
                else:
                    failed_imgs.add(img_name)

            rows.append({
                "image_name" : img_name,
                "image_path" : str(img_path),
                "split"      : split,
                "field"      : field,
                "answer"     : answer,
            })

    print(f"\n  Images saved : {len(saved_imgs)}")
    print(f"  Images failed: {len(failed_imgs)}")

    # ── Stop if no images saved ──────────────────────────────────────────────
    if len(saved_imgs) == 0:
        print("\n  ❌ CRITICAL: Zero images saved.")
        print("  Checking what the image field actually contains...")

        # Debug: show first image's type and content preview
        for split in ds.keys():
            for row in ds[split]:
                img = row.get("image")
                print(f"  image type   : {type(img)}")
                if isinstance(img, str):
                    print(f"  image[:100]  : {img[:100]}")
                    print(f"  image length : {len(img)}")
                elif img is not None:
                    print(f"  image repr   : {repr(img)[:200]}")
                break
            break

        print("\n  Please paste this debug output and we will fix the decoder.")
        sys.exit(1)

    # ── Pivot: one row per image ─────────────────────────────────────────────
    df_long = pd.DataFrame(rows)
    df_wide = df_long.pivot_table(
        index   = ["image_name", "image_path", "split"],
        columns = "field",
        values  = "answer",
        aggfunc = "first",
    ).reset_index()
    df_wide.columns.name = None
    df_wide.to_csv(csv_path, index=False)
    df_sw = df_wide

    print(f"  ✅ Labels CSV saved: {csv_path}")
    print(f"  ✅ Records: {len(df_wide)}")

# ── Print label distributions ─────────────────────────────────────────────────
if not df_sw.empty:
    print(f"\n  LABEL DISTRIBUTIONS:")
    print(f"  {'-'*55}")
    for col in df_sw.columns:
        if col in ["image_name", "image_path", "split"]:
            continue
        vc   = df_sw[col].value_counts()
        vals = " | ".join([f"{v}:{c}" for v, c in vc.head(4).items()])
        marker = "🎯" if "Infection" in col or "Urgency" in col else "  "
        print(f"  {marker} {col:35s} → {vals}")

# ════════════════════════════════════════════════════════════════════════════
# 2. AZH Wound Dataset
# ════════════════════════════════════════════════════════════════════════════
print("\n[2/4] AZH Wound — github.com/uwm-bigdata/wound-segmentation")
print("      730 images | venous, diabetic, pressure, surgical types")

azh_repo = DIRS["azh"] / "repo"
if not azh_repo.exists():
    ok = git_clone(
        "https://github.com/uwm-bigdata/wound-segmentation.git",
        azh_repo
    )
    if not ok:
        print("  ⚠️  AZH clone failed — continuing without AZH")

if azh_repo.exists():
    # Show full repo structure to find images
    print(f"  Repo structure:")
    for item in sorted(azh_repo.iterdir()):
        if item.is_dir():
            n = count_images(item)
            total = len(list(item.rglob("*")))
            print(f"    📁 {item.name}/ "
                  f"({total} total files, {n} images)")
        else:
            print(f"    📄 {item.name}")

    n_azh = count_images(azh_repo)
    print(f"\n  Total images found: {n_azh}")

    if n_azh == 0:
        print("  ℹ️  Images may be in a subdirectory or require"
              " separate download.")
        print("  Check: data/raw/azh/repo/ structure above")

    # Find label files
    labels = (list(azh_repo.rglob("*.csv")) +
              list(azh_repo.rglob("*.json")) +
              list(azh_repo.rglob("*.txt")))
    print(f"  Label files: {len(labels)}")
    for lf in labels[:5]:
        print(f"    {lf.relative_to(azh_repo)}")

# ════════════════════════════════════════════════════════════════════════════
# 3. FUSeg
# ════════════════════════════════════════════════════════════════════════════
print("\n[3/4] FUSeg — github.com/uwm-bigdata/Wound-Segmentation")
fuseg_repo = DIRS["fuseg"] / "repo"
if not fuseg_repo.exists():
    git_clone(
        "https://github.com/uwm-bigdata/Wound-Segmentation.git",
        fuseg_repo
    )

if fuseg_repo.exists():
    n_fuseg = count_images(fuseg_repo)
    print(f"  Images: {n_fuseg}")
    if n_fuseg > 0:
        print(f"  ✅ FUSeg ready")

# ════════════════════════════════════════════════════════════════════════════
# 4. Medetec — Manual
# ════════════════════════════════════════════════════════════════════════════
print("\n[4/4] Medetec — Manual download")
print("  URL  : https://www.medetec.co.uk/files/medetec-image-databases.html")
print("  Steps: Download wound zips → extract to data/raw/medetec/")
with open(DIRS["medetec"] / "instructions.txt", "w") as f:
    f.write("https://www.medetec.co.uk/files/medetec-image-databases.html\n")
    f.write("Extract to: data/raw/medetec/\n")

# ════════════════════════════════════════════════════════════════════════════
# Final Summary
# ════════════════════════════════════════════════════════════════════════════
sw_n  = count_images(img_dir)
azh_n = count_images(DIRS["azh"])
fu_n  = count_images(DIRS["fuseg"])
me_n  = count_images(DIRS["medetec"])

print("\n" + "=" * 60)
print("DOWNLOAD SUMMARY")
print("=" * 60)

def status(n): return "✅" if n > 50 else ("⚠️ " if n > 0 else "❌")

print(f"{status(sw_n)}  SurgWound  : {sw_n:4d} images")
print(f"{status(azh_n)}  AZH Wound  : {azh_n:4d} images")
print(f"{status(fu_n)}  FUSeg      : {fu_n:4d} images")
print(f"⏳  Medetec    : {me_n:4d} images (manual)")
print(f"\n   Total: {sw_n+azh_n+fu_n+me_n} images")

# Validate minimum requirement
if sw_n == 0:
    print("\n❌ STOP: SurgWound images missing.")
    print("   Labels CSV exists but images failed to save.")
    print("   Run script again — the debug output above will")
    print("   show us exactly what type the image field is.")
    sys.exit(1)
elif sw_n < 100:
    print(f"\n⚠️  WARNING: Only {sw_n} SurgWound images saved.")
    print("   Expected ~686. Some images may have failed.")
    print("   Check warnings above for failed image names.")
else:
    print(f"\n✅ SurgWound ready with {sw_n} images + labels")
    print("✅ Next: python3 scripts/02_explore_surgwound.py")
