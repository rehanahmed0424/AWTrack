"""
AWTrack — Degradation Intensity Check
======================================
Quantifies how much an augmented condition differs from clean frames using:
  1. Mean intensity shift   -> overall brightness change
  2. Contrast (std) ratio   -> loss of contrast
  3. Edge density ratio     -> loss of fine detail/structure
  4. SSIM                   -> overall structural similarity (lower = more degraded)

Requirements: opencv-python, numpy, scikit-image, pandas, tqdm
    pip install opencv-python numpy scikit-image pandas tqdm
"""

import argparse
import os
import random
import sys

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm


def list_images(folder, exts=(".jpg", ".jpeg", ".png")):
    files = [f for f in os.listdir(folder) if f.lower().endswith(exts)]
    files.sort()
    return files


def edge_density(gray_img):
    edges = cv2.Canny(gray_img, 100, 200)
    return float(np.mean(edges > 0))


def compute_stats(clean_path, cond_path):
    clean = cv2.imread(clean_path)
    cond = cv2.imread(cond_path)
    if clean is None or cond is None:
        return None
    if clean.shape != cond.shape:
        cond = cv2.resize(cond, (clean.shape[1], clean.shape[0]))

    clean_gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
    cond_gray = cv2.cvtColor(cond, cv2.COLOR_BGR2GRAY)

    mean_clean, mean_cond = float(np.mean(clean_gray)), float(np.mean(cond_gray))
    std_clean, std_cond = float(np.std(clean_gray)), float(np.std(cond_gray))
    edge_clean, edge_cond = edge_density(clean_gray), edge_density(cond_gray)
    ssim_score = float(ssim(clean_gray, cond_gray))

    return {
        "mean_intensity_shift_pct": 100.0 * abs(mean_cond - mean_clean) / (mean_clean + 1e-6),
        "contrast_loss_pct": 100.0 * (std_clean - std_cond) / (std_clean + 1e-6),
        "edge_density_loss_pct": 100.0 * (edge_clean - edge_cond) / (edge_clean + 1e-6),
        "ssim": ssim_score,
    }


def main():
    parser = argparse.ArgumentParser(description="Quantify degradation intensity vs. clean frames")
    parser.add_argument("--clean_dir", required=True, help="Folder of clean frames")
    parser.add_argument("--cond_dir", required=True, help="Folder of augmented frames (same filenames as clean)")
    parser.add_argument("--cond_name", required=True, help="Label for this condition, e.g. rain")
    parser.add_argument("--n_samples", type=int, default=100, help="Number of frames to sample")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    clean_files = set(list_images(args.clean_dir))
    cond_files = set(list_images(args.cond_dir))
    common = sorted(clean_files & cond_files)

    if not common:
        print(f"[ERROR] No matching filenames found between:\n  {args.clean_dir}\n  {args.cond_dir}")
        sys.exit(1)

    sample = random.sample(common, min(args.n_samples, len(common)))

    rows = []
    for fname in tqdm(sample, desc=f"Analyzing {args.cond_name}"):
        stats = compute_stats(
            os.path.join(args.clean_dir, fname),
            os.path.join(args.cond_dir, fname),
        )
        if stats:
            stats["filename"] = fname
            rows.append(stats)

    if not rows:
        print("[ERROR] No frames could be read/compared.")
        sys.exit(1)

    df = pd.DataFrame(rows)
    summary = df[["mean_intensity_shift_pct", "contrast_loss_pct", "edge_density_loss_pct", "ssim"]].agg(
        ["mean", "std"]
    )

    print("\n" + "=" * 60)
    print(f"Degradation Summary — condition: {args.cond_name}  (n={len(rows)} frames)")
    print("=" * 60)
    print(summary.round(2).to_string())
    print("=" * 60)

    out_csv = f"degradation_stats_{args.cond_name}.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nPer-frame results saved to: {out_csv}")


if __name__ == "__main__":
    main()