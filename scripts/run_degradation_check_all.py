"""
AWTrack — Run Degradation Check Across Sequences/Conditions
Companion to degradation_check.py

FINAL full 5-condition check, larger sample size (40/sequence = 280/condition)
for a statistically sturdier, final calibration table to cite in the report.
Run this after regenerating snow + haze (Phase 1 of this pass) — rain, fog,
and night folders are unchanged from before and are included here only to
produce one complete final comparison table, not because they need re-fixing.
"""

import os
import random
import pandas as pd
from tqdm import tqdm

from degradation_check import compute_stats, list_images

# ── Config — matches generate_augmentations.py ────────────────────────────────

INPUT_ROOT  = r"D:\mot_research\MOT17\images\train"
OUTPUT_ROOT = r"D:\mot_research\MOT17_adverse"

WEATHER_TYPES = ["rain", "fog", "snow", "haze", "night"]   # full final check

SEQUENCES = [
    "MOT17-02-SDP",
    "MOT17-04-SDP",
    "MOT17-05-SDP",
    "MOT17-09-SDP",
    "MOT17-10-SDP",
    "MOT17-11-SDP",
    "MOT17-13-SDP",
]

N_SAMPLES_PER_SEQ = 40   # raised from 20 -> 40 (280 frames/condition total)
SEED = 42

# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    random.seed(SEED)
    all_condition_summaries = []

    for weather in WEATHER_TYPES:
        print(f"\n{'=' * 60}\nCondition: {weather.upper()}\n{'=' * 60}")
        condition_rows = []

        for seq in SEQUENCES:
            clean_dir = os.path.join(INPUT_ROOT, seq, "img1")
            cond_dir = os.path.join(OUTPUT_ROOT, weather, seq, "img1")

            if not os.path.isdir(clean_dir) or not os.path.isdir(cond_dir):
                print(f"  [SKIP] Missing folder for {seq} — checked:\n"
                      f"         {clean_dir}\n         {cond_dir}")
                continue

            clean_files = set(list_images(clean_dir))
            cond_files = set(list_images(cond_dir))
            common = sorted(clean_files & cond_files)

            if not common:
                print(f"  [SKIP] No matching filenames for {seq}")
                continue

            sample = random.sample(common, min(N_SAMPLES_PER_SEQ, len(common)))

            for fname in tqdm(sample, desc=f"  {seq}", leave=False):
                stats = compute_stats(
                    os.path.join(clean_dir, fname),
                    os.path.join(cond_dir, fname),
                )
                if stats:
                    stats["sequence"] = seq
                    stats["filename"] = fname
                    condition_rows.append(stats)

            print(f"  {seq}: {len(sample)} frames sampled")

        if not condition_rows:
            print(f"  [WARNING] No data collected for {weather} — check paths above.")
            continue

        df = pd.DataFrame(condition_rows)
        df.to_csv(f"degradation_stats_{weather}.csv", index=False)

        numeric_summary = df[
            ["mean_intensity_shift_pct", "contrast_loss_pct", "edge_density_loss_pct", "ssim"]
        ].mean()

        summary_record = {
            "condition": weather,
            "n_frames": len(df),
            **numeric_summary.to_dict(),
        }
        all_condition_summaries.append(summary_record)

        print(f"\n  --- {weather} summary (n={len(df)} frames across "
              f"{df['sequence'].nunique()} sequences) ---")
        print(numeric_summary.round(2).to_string())

    if not all_condition_summaries:
        print("\n[ERROR] No conditions produced any data. Check INPUT_ROOT/OUTPUT_ROOT paths.")
        return

    overall = pd.DataFrame(all_condition_summaries).set_index("condition")
    overall = overall[["n_frames", "mean_intensity_shift_pct", "contrast_loss_pct",
                        "edge_density_loss_pct", "ssim"]]

    print("\n" + "=" * 60)
    print("FINAL OVERALL COMPARISON — ALL 5 CONDITIONS (n=280/condition)")
    print("=" * 60)
    print(overall.round(2).to_string())
    print("=" * 60)

    overall.to_csv("degradation_summary_FINAL.csv")
    print("\nSaved: degradation_summary_FINAL.csv  <- cite this table in your report")
    print("\nTARGET RANGES:")
    print("  Rain / Fog / Snow / Haze : SSIM 0.82-0.88")
    print("  Night                    : SSIM 0.25-0.45 (expected lower — multiplicative")
    print("                             darkening mechanism is not directly comparable")
    print("                             to the veil/blur/streak mechanisms of the other four)")
    print("\nIf any condition falls outside its target range, adjust that condition's")
    print("parameters in generate_augmentations.py, regenerate ONLY that condition,")
    print("and re-run this check before proceeding to training.")


if __name__ == "__main__":
    main()