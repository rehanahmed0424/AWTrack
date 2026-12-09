"""
Create Kaggle-compatible zip files with forward slashes.
Windows PowerShell Compress-Archive uses backslashes which Kaggle rejects.
This script creates all 3 zips correctly using Python's zipfile module.

Output: D:\mot_research\kaggle_uploads\
  - annotations.zip      (~50 MB)
  - MOT17_adverse.zip    (~large, may take 20-30 min)
  - MOT17_images.zip     (~large)

Run: python scripts\create_kaggle_zips.py
"""

import os
import zipfile
from pathlib import Path
from tqdm import tqdm

BASE      = r"D:\mot_research"
OUT_DIR   = r"D:\mot_research\kaggle_uploads"
os.makedirs(OUT_DIR, exist_ok=True)

def zip_folder(src_path, zip_path, arcname_prefix):
    """
    Zip a folder using forward slashes in all internal paths.
    arcname_prefix: the root folder name inside the zip.
    """
    src = Path(src_path)
    all_files = list(src.rglob("*"))
    files_only = [f for f in all_files if f.is_file()]

    print(f"\nZipping {src_path}")
    print(f"  → {zip_path}")
    print(f"  Files: {len(files_only):,}")

    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED,
                         allowZip64=True) as zf:
        for file in tqdm(files_only, desc="  Progress"):
            # Build archive name with FORWARD slashes — Kaggle requirement
            rel = file.relative_to(src.parent)
            arcname = arcname_prefix + "/" + str(rel).replace("\\", "/")
            # Remove double prefix if it crept in
            arcname = arcname.replace(arcname_prefix + "/" + arcname_prefix, arcname_prefix)
            zf.write(file, arcname)

    size_mb = os.path.getsize(zip_path) / 1e6
    print(f"  Done — {size_mb:.1f} MB")


# ── 1. Annotations (small, fast) ──────────────────────────────────────────────
print("=" * 60)
print("  1 / 3 — annotations.zip")
print("=" * 60)

ann_src = os.path.join(BASE, "MOT17", "annotations")
ann_zip = os.path.join(OUT_DIR, "annotations.zip")

with zipfile.ZipFile(ann_zip, 'w', zipfile.ZIP_DEFLATED) as zf:
    for f in Path(ann_src).rglob("*"):
        if f.is_file():
            rel = f.relative_to(Path(ann_src).parent)
            arcname = str(rel).replace("\\", "/")
            zf.write(f, arcname)

print(f"  Done — {os.path.getsize(ann_zip)/1e6:.1f} MB")


# ── 2. MOT17_adverse (large — ~26,580 jpg files) ──────────────────────────────
print("\n" + "=" * 60)
print("  2 / 3 — MOT17_adverse.zip  (this will take 20-40 min)")
print("=" * 60)

adv_src = os.path.join(BASE, "MOT17_adverse")
adv_zip = os.path.join(OUT_DIR, "MOT17_adverse.zip")

all_files = list(Path(adv_src).rglob("*"))
files_only = [f for f in all_files if f.is_file()]
print(f"  Files to zip: {len(files_only):,}")

with zipfile.ZipFile(adv_zip, 'w', zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
    for f in tqdm(files_only, desc="  Zipping"):
        rel = f.relative_to(Path(adv_src).parent)
        arcname = str(rel).replace("\\", "/")
        zf.write(f, arcname)

print(f"  Done — {os.path.getsize(adv_zip)/1e6:.1f} MB")


# ── 3. MOT17 images/train only (clean original frames) ────────────────────────
print("\n" + "=" * 60)
print("  3 / 3 — MOT17_images.zip  (train sequences only)")
print("=" * 60)

img_src = os.path.join(BASE, "MOT17", "images", "train")
img_zip = os.path.join(OUT_DIR, "MOT17_images.zip")

all_files = list(Path(img_src).rglob("*"))
files_only = [f for f in all_files if f.is_file()]
print(f"  Files to zip: {len(files_only):,}")

with zipfile.ZipFile(img_zip, 'w', zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
    for f in tqdm(files_only, desc="  Zipping"):
        # Store as images/train/... so path is consistent on Kaggle
        rel = f.relative_to(Path(img_src).parent.parent)
        arcname = str(rel).replace("\\", "/")
        zf.write(f, arcname)

print(f"  Done — {os.path.getsize(img_zip)/1e6:.1f} MB")


# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  ALL ZIPS COMPLETE")
print("=" * 60)
print(f"  Output folder: {OUT_DIR}")
for zname in ["annotations.zip", "MOT17_adverse.zip", "MOT17_images.zip"]:
    zpath = os.path.join(OUT_DIR, zname)
    if os.path.exists(zpath):
        print(f"  {zname}: {os.path.getsize(zpath)/1e6:.1f} MB")

print("""
  NEXT STEPS:
  1. Go to kaggle.com → Datasets → New Dataset
  2. Name: awtrack-mot17-data
  3. Upload all 3 zips from D:\\mot_research\\kaggle_uploads\\
  4. Visibility: Private
  5. Click Create
""")
