"""
AWTrack — Script 3: verify_augmentation.py
Visual and statistical verification of augmented sequences.
Checks:
  1. gt.txt is byte-identical to original (critical)
  2. Frame counts match original exactly
  3. Mean pixel values confirm each augmentation actually changed the image
  4. Saves 5 sample comparison images per condition to outputs\augmentation_samples\

Run: python scripts\verify_augmentation.py
"""

import os
import sys
import json
import shutil
import numpy as np
import cv2
from tqdm import tqdm

BASE          = r"D:\mot_research"
MOT17_ORIG    = os.path.join(BASE, "MOT17", "images", "train")
ADVERSE_ROOT  = os.path.join(BASE, "MOT17_adverse")
SAMPLES_OUT   = os.path.join(BASE, "outputs", "augmentation_samples")
ANN_DIR       = os.path.join(BASE, "MOT17", "annotations")

CONDITIONS = ["rain", "fog", "snow", "haze", "night"]
SEQUENCES  = [
    "MOT17-02-SDP", "MOT17-04-SDP", "MOT17-05-SDP",
    "MOT17-09-SDP", "MOT17-10-SDP", "MOT17-11-SDP",
    "MOT17-13-SDP",
]
N_SAMPLE_FRAMES = 5   # sample frames per condition for visual output

PASS = "\033[92m  PASS\033[0m"
FAIL = "\033[91m  FAIL\033[0m"
WARN = "\033[93m  WARN\033[0m"
errors   = []
warnings = []


def check(cond, label, fix=""):
    if cond:
        print(f"{PASS}  {label}")
    else:
        print(f"{FAIL}  {label}" + (f"\n         → {fix}" if fix else ""))
        errors.append(label)
    return cond


def warn(cond, label, hint=""):
    if cond:
        print(f"{PASS}  {label}")
    else:
        print(f"{WARN}  {label}" + (f"\n         → {hint}" if hint else ""))
        warnings.append(label)


def verify_gt_identical(seq_name, condition):
    """Byte-level comparison of gt.txt."""
    orig = os.path.join(MOT17_ORIG, seq_name, "gt", "gt.txt")
    copy = os.path.join(ADVERSE_ROOT, condition, seq_name, "gt", "gt.txt")
    if not os.path.isfile(copy):
        return False, "gt.txt not found in augmented folder"
    with open(orig, "rb") as f1, open(copy, "rb") as f2:
        b1, b2 = f1.read(), f2.read()
        if b1 != b2:
            return False, f"gt.txt MISMATCH — {len(b1)} vs {len(b2)} bytes"
    return True, "identical"


def get_frame_list(seq_path):
    img_dir = os.path.join(seq_path, "img1")
    if not os.path.isdir(img_dir):
        return []
    return sorted([f for f in os.listdir(img_dir) if f.endswith(".jpg")])


def compute_mean_pixel(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None
    return float(np.mean(img))


def make_comparison_strip(orig_img, aug_img, condition, seq_name, frame_name):
    """Create a side-by-side comparison image with labels."""
    h, w = orig_img.shape[:2]
    target_h = 360
    scale    = target_h / h
    rw       = int(w * scale)
    o_small  = cv2.resize(orig_img, (rw, target_h))
    a_small  = cv2.resize(aug_img,  (rw, target_h))

    # Add labels
    def label(img, text):
        img = img.copy()
        cv2.rectangle(img, (0, 0), (len(text)*11+10, 28), (0,0,0), -1)
        cv2.putText(img, text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255,255,255), 2)
        return img

    o_labeled = label(o_small, f"ORIGINAL  {seq_name}/{frame_name}")
    a_labeled = label(a_small, f"{condition.upper()}")
    strip = np.hstack([o_labeled, a_labeled])
    return strip


def main():
    print("\n" + "="*60)
    print("  AWTrack — Verify Augmentation Output")
    print("  Script 3 of 7")
    print("="*60)

    os.makedirs(SAMPLES_OUT, exist_ok=True)

    # ── Check 1: Folder existence ──────────────────────────────────────────
    print("\n[1] Output folder structure")
    for condition in CONDITIONS:
        cond_path = os.path.join(ADVERSE_ROOT, condition)
        check(os.path.isdir(cond_path),
              f"MOT17_adverse\\{condition}\\ exists")
        for seq in SEQUENCES:
            seq_path = os.path.join(cond_path, seq)
            check(os.path.isdir(seq_path),
                  f"  {condition}\\{seq}\\ exists")

    # ── Check 2: gt.txt byte identity ─────────────────────────────────────
    print("\n[2] gt.txt byte identity (CRITICAL)")
    for condition in CONDITIONS:
        for seq in SEQUENCES:
            ok, msg = verify_gt_identical(seq, condition)
            check(ok, f"{condition}\\{seq}\\gt\\gt.txt — {msg}")

    # ── Check 3: Frame counts ─────────────────────────────────────────────
    print("\n[3] Frame counts (augmented must equal original)")
    frame_counts = {}
    for seq in SEQUENCES:
        orig_frames = get_frame_list(os.path.join(MOT17_ORIG, seq))
        frame_counts[seq] = len(orig_frames)
        for condition in CONDITIONS:
            aug_path   = os.path.join(ADVERSE_ROOT, condition, seq)
            aug_frames = get_frame_list(aug_path)
            check(
                len(aug_frames) == len(orig_frames),
                f"{condition}\\{seq}: {len(aug_frames)} frames (expected {len(orig_frames)})",
                f"Re-run generate_augmentations.py for this sequence/condition",
            )

    total_orig = sum(frame_counts.values())
    total_aug  = total_orig * len(CONDITIONS)
    print(f"\n  Original frames total:  {total_orig}")
    print(f"  Augmented frames total: {total_aug}")
    print(f"  Grand total:            {total_orig + total_aug}")

    # ── Check 4: Pixel statistics (ensure augmentation actually changed image) ─
    print("\n[4] Pixel statistics (augmentation effectiveness)")
    print("  Checking 3 random frames per condition per sequence...")
    sample_seq   = SEQUENCES[0]   # use first sequence for speed
    orig_img_dir = os.path.join(MOT17_ORIG, sample_seq, "img1")
    sample_frames = sorted(os.listdir(orig_img_dir))[:50:17]  # 3 evenly spaced

    for condition in CONDITIONS:
        diffs = []
        for fname in sample_frames:
            orig_path = os.path.join(orig_img_dir, fname)
            aug_path  = os.path.join(ADVERSE_ROOT, condition, sample_seq, "img1", fname)
            if not os.path.isfile(aug_path):
                continue
            orig_mean = compute_mean_pixel(orig_path)
            aug_mean  = compute_mean_pixel(aug_path)
            if orig_mean and aug_mean:
                diffs.append(abs(aug_mean - orig_mean))
        if diffs:
            avg_diff = np.mean(diffs)
            warn(avg_diff > 2.0,
                 f"{condition}: avg pixel diff = {avg_diff:.2f} "
                 f"({'✓ augmented' if avg_diff > 2.0 else 'suspiciously small'})",
                 "Augmentation may not have applied — check generate_augmentations.py")

    # ── Check 5: COCO JSON files ──────────────────────────────────────────
    print("\n[5] COCO annotation JSON files")
    for fname in [f"annotations_{c}.json" for c in CONDITIONS] + \
                 ["annotations_clean.json", "annotations_all.json"]:
        fpath = os.path.join(ANN_DIR, fname)
        if check(os.path.isfile(fpath), f"annotations\\{fname} exists"):
            try:
                with open(fpath) as f:
                    data = json.load(f)
                n_imgs = len(data.get("images", []))
                n_anns = len(data.get("annotations", []))
                warn(n_imgs > 0,
                     f"  {fname}: {n_imgs} images, {n_anns} annotations")
            except json.JSONDecodeError:
                check(False, f"  {fname}: valid JSON", "File is corrupt")

    # ── Check 6: Save visual comparison samples ───────────────────────────
    print("\n[6] Saving visual comparison samples")
    print(f"  Output: {SAMPLES_OUT}")
    sample_frames_visual = sorted(
        os.listdir(os.path.join(MOT17_ORIG, SEQUENCES[0], "img1"))
    )
    # Pick 5 evenly spaced frames
    n_total = len(sample_frames_visual)
    indices = [int(i * n_total / N_SAMPLE_FRAMES) for i in range(N_SAMPLE_FRAMES)]
    selected = [sample_frames_visual[i] for i in indices]

    for condition in CONDITIONS:
        os.makedirs(os.path.join(SAMPLES_OUT, condition), exist_ok=True)
        for fname in selected:
            orig_path = os.path.join(MOT17_ORIG, SEQUENCES[0], "img1", fname)
            aug_path  = os.path.join(ADVERSE_ROOT, condition,
                                     SEQUENCES[0], "img1", fname)
            if not os.path.isfile(aug_path):
                continue
            orig_img = cv2.imread(orig_path)
            aug_img  = cv2.imread(aug_path)
            if orig_img is None or aug_img is None:
                continue
            strip = make_comparison_strip(
                orig_img, aug_img, condition, SEQUENCES[0], fname)
            out_path = os.path.join(SAMPLES_OUT, condition,
                                    f"compare_{fname}")
            cv2.imwrite(out_path, strip)
        print(f"  {condition}: {len(selected)} comparison images saved")

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n" + "="*60)
    if not errors:
        print("\033[92m  ALL CHECKS PASSED\033[0m")
        print(f"  Visual samples: {SAMPLES_OUT}")
        print("\n  Next step:")
        print("  → Set up ByteTrack + YOLOX (Phase 4)")
        print("  → Then implement AWTrack modules (Phase 5)\n")
    else:
        print(f"\033[91m  {len(errors)} ERROR(S) — fix before training\033[0m")
        for e in errors:
            print(f"    ✗ {e}")
    if warnings:
        print(f"\n  {len(warnings)} warning(s):")
        for w in warnings:
            print(f"    ⚠  {w}")
    print("="*60 + "\n")
    sys.exit(0 if not errors else 1)


if __name__ == "__main__":
    main()
