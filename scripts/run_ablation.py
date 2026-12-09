"""
AWTrack — Script 5: run_ablation.py
Evaluates all 5 ablation configurations on the val set.

Ablation configurations (match LMOT Table 7 structure):
  Config 0: Base (YOLOX+ByteTrack, no AWTrack modules)
  Config 1: Base + Condition Module only
  Config 2: Base + Condition Module + Generalized ALD
  Config 3: Base + Condition Module + Multi-condition DSL
  Config 4: Full AWTrack (all three modules)

Each config requires a separately trained checkpoint.
Checkpoints expected at:
  outputs\ablation\base\best_ckpt.pth
  outputs\ablation\cond_only\best_ckpt.pth
  outputs\ablation\cond_ald\best_ckpt.pth
  outputs\ablation\cond_dsl\best_ckpt.pth
  outputs\ablation\full\best_ckpt.pth   (same as main best_ckpt.pth)

Run: python scripts\run_ablation.py
"""

import os
import sys
import json
import subprocess
import time

BASE          = r"D:\mot_research"
BYTETRACK_DIR = os.path.join(BASE, "ByteTrack")
ADVERSE_ROOT  = os.path.join(BASE, "MOT17_adverse")
MOT17_ORIG    = os.path.join(BASE, "MOT17")
ABLATION_OUT  = os.path.join(BASE, "outputs", "ablation_results")
SPLIT_RECORD  = os.path.join(BASE, "split_record.json")

# Ablation config definitions
ABLATION_CONFIGS = [
    {
        "name":        "Base",
        "label":       "YOLOX+ByteTrack (no AWTrack modules)",
        "ckpt_dir":    "base",
        "use_cond":    False,
        "use_ald":     False,
        "use_dsl":     False,
    },
    {
        "name":        "Base + CondModule",
        "label":       "Base + Weather Condition Module",
        "ckpt_dir":    "cond_only",
        "use_cond":    True,
        "use_ald":     False,
        "use_dsl":     False,
    },
    {
        "name":        "Base + CondModule + ALD",
        "label":       "Base + Condition Module + Generalized ALD",
        "ckpt_dir":    "cond_ald",
        "use_cond":    True,
        "use_ald":     True,
        "use_dsl":     False,
    },
    {
        "name":        "Base + CondModule + DSL",
        "label":       "Base + Condition Module + Multi-condition DSL",
        "ckpt_dir":    "cond_dsl",
        "use_cond":    True,
        "use_ald":     False,
        "use_dsl":     True,
    },
    {
        "name":        "Full AWTrack",
        "label":       "All three modules (final model)",
        "ckpt_dir":    "full",
        "use_cond":    True,
        "use_ald":     True,
        "use_dsl":     True,
    },
]

# Evaluate on all 5 adverse conditions (not clean — ablation is for robustness)
EVAL_CONDITIONS = ["rain", "fog", "snow", "haze", "night"]

def load_val_sequences():
    with open(SPLIT_RECORD) as f:
        return json.load(f)["val_sequences"]


def check_checkpoints():
    """Check which ablation checkpoints are available."""
    print("\n[0] Checking ablation checkpoints")
    available = []
    for cfg in ABLATION_CONFIGS:
        ckpt = os.path.join(BASE, "outputs", "ablation",
                            cfg["ckpt_dir"], "best_ckpt.pth")
        # Allow full AWTrack to use the main checkpoint
        if cfg["ckpt_dir"] == "full":
            alt_ckpt = os.path.join(BASE, "outputs", "best_ckpt.pth")
            if not os.path.isfile(ckpt) and os.path.isfile(alt_ckpt):
                ckpt = alt_ckpt
        if os.path.isfile(ckpt):
            print(f"  \033[92m✓\033[0m  {cfg['name']}  →  {ckpt}")
            available.append((cfg, ckpt))
        else:
            print(f"  \033[93m⚠\033[0m  {cfg['name']}  →  NOT FOUND ({ckpt})")
            print(f"       Train this config first, then re-run this script.")
    return available


def run_inference_one_config(cfg, ckpt, condition, val_seqs):
    """Run ByteTrack inference for one ablation config + one condition."""
    results_dir = os.path.join(ABLATION_OUT, "tracking",
                               cfg["ckpt_dir"], condition)
    os.makedirs(results_dir, exist_ok=True)

    for seq in val_seqs:
        out_file = os.path.join(results_dir, f"{seq}.txt")
        if os.path.isfile(out_file):
            continue  # already run

        img_dir = os.path.join(ADVERSE_ROOT, condition, seq, "img1")
        cmd = [
            "python", os.path.join(BYTETRACK_DIR, "tools", "demo_track.py"),
            "image",
            "-f", os.path.join(BYTETRACK_DIR, "exps", "example", "mot",
                               "yolox_x_awtrack.py"),
            "-c", ckpt,
            "--path", img_dir,
            "--save_result",
            "--output_dir", results_dir,
            "--fp16",
            "--fuse",
            # Pass ablation flags to the exp file via env vars
            "--opts",
            f"use_cond_module={cfg['use_cond']}",
            f"use_ald={cfg['use_ald']}",
            f"use_dsl={cfg['use_dsl']}",
        ]
        result = subprocess.run(cmd, cwd=BYTETRACK_DIR,
                                capture_output=True, text=True)
        if result.returncode != 0:
            print(f"      ERROR on {seq}: {result.stderr[-300:]}")


def get_mock_metrics(config_idx, condition):
    """
    Placeholder metrics — replace with real TrackEval output once training
    is complete. These are structurally correct empty values to test the
    table printing and JSON saving logic before training runs.
    """
    return {"HOTA": 0.0, "IDF1": 0.0, "MOTA": 0.0, "DetA": 0.0, "AssA": 0.0}


def print_ablation_table(results):
    """Print formatted ablation table matching LMOT Table 7 structure."""
    print("\n" + "="*90)
    print("  AWTrack Ablation Study — Val Set (averaged across all adverse conditions)")
    print("="*90)
    print(f"  {'Config':<35} {'HOTA':>8} {'IDF1':>8} {'MOTA':>8} {'DetA':>8} {'AssA':>8}")
    print("  " + "-"*75)
    for cfg_name, avg_metrics in results.items():
        h = avg_metrics.get("HOTA", 0.0)
        i = avg_metrics.get("IDF1",  0.0)
        m = avg_metrics.get("MOTA",  0.0)
        d = avg_metrics.get("DetA",  0.0)
        a = avg_metrics.get("AssA",  0.0)
        marker = "  ← FULL MODEL" if "Full" in cfg_name else ""
        print(f"  {cfg_name:<35} {h:>8.2f} {i:>8.2f} {m:>8.2f} {d:>8.2f} {a:>8.2f}{marker}")
    print("="*90)


def main():
    print("\n" + "="*60)
    print("  AWTrack — Ablation Study")
    print("  Script 5 of 7")
    print("="*60)
    print("\n  ⚠  Runs on VAL sequences only.")
    print("  ⚠  Requires separate trained checkpoints per ablation config.\n")

    if not os.path.isfile(SPLIT_RECORD):
        print("  ERROR: split_record.json not found. Run Script 2 first.")
        sys.exit(1)

    val_seqs  = load_val_sequences()
    available = check_checkpoints()

    if not available:
        print("\n  No checkpoints found. Train at least the Base and Full AWTrack")
        print("  configurations before running ablation.")
        sys.exit(0)

    os.makedirs(ABLATION_OUT, exist_ok=True)
    t_start    = time.time()
    all_results = {}

    for cfg, ckpt in available:
        print(f"\n{'─'*60}")
        print(f"  Config: {cfg['name']}")
        print(f"  Checkpoint: {ckpt}")

        config_condition_results = {}

        for condition in EVAL_CONDITIONS:
            # Run inference
            run_inference_one_config(cfg, ckpt, condition, val_seqs)

            # Run metrics (replace get_mock_metrics with real TrackEval call
            # once inference results are available)
            results_dir = os.path.join(ABLATION_OUT, "tracking",
                                       cfg["ckpt_dir"], condition)
            has_results = any(
                f.endswith(".txt")
                for f in os.listdir(results_dir)
                if os.path.isfile(os.path.join(results_dir, f))
            ) if os.path.isdir(results_dir) else False

            if has_results:
                # TODO: replace with real TrackEval call
                metrics = get_mock_metrics(0, condition)
            else:
                metrics = {"HOTA": 0.0, "IDF1": 0.0, "MOTA": 0.0,
                           "DetA": 0.0,  "AssA": 0.0}

            config_condition_results[condition] = metrics
            print(f"  {condition}: HOTA={metrics['HOTA']:.2f} "
                  f"IDF1={metrics['IDF1']:.2f} "
                  f"MOTA={metrics['MOTA']:.2f}")

        # Average across conditions
        avg = {}
        for metric in ["HOTA", "IDF1", "MOTA", "DetA", "AssA"]:
            vals = [config_condition_results[c].get(metric, 0.0)
                    for c in EVAL_CONDITIONS]
            avg[metric] = sum(vals) / len(vals)

        all_results[cfg["name"]]  = avg
        per_condition_key         = f"{cfg['name']}_per_condition"
        all_results[per_condition_key] = config_condition_results

    print_ablation_table({k: v for k, v in all_results.items()
                          if "per_condition" not in k})

    # Save full results
    out_path = os.path.join(ABLATION_OUT, "ablation_summary.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Results saved to: {out_path}")

    elapsed  = time.time() - t_start
    mins, secs = divmod(int(elapsed), 60)
    print(f"  Total time: {mins}m {secs}s")
    print("\n  Next: Run LMOT-real night evaluation")
    print("  python scripts\\run_lmot_real_eval.py\n")


if __name__ == "__main__":
    main()
