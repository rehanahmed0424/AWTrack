"""
AWTrack — Script 4: run_evaluation.py
Runs HOTA/IDF1/MOTA evaluation on the val set (5 sequences) per condition.
Uses TrackEval for all metrics.

Expects:
  - Trained AWTrack checkpoint at D:\mot_research\outputs\best_ckpt.pth
  - ByteTrack inference already run, producing tracking results in
    D:\mot_research\outputs\tracking_results\{condition}\

Run AFTER training. Run on val sequences only.
Run: python scripts\run_evaluation.py
"""

import os
import sys
import json
import subprocess
import time

BASE           = r"D:\mot_research"
BYTETRACK_DIR  = os.path.join(BASE, "ByteTrack")
ADVERSE_ROOT   = os.path.join(BASE, "MOT17_adverse")
MOT17_ORIG     = os.path.join(BASE, "MOT17")
RESULTS_ROOT   = os.path.join(BASE, "outputs", "tracking_results")
EVAL_OUT       = os.path.join(BASE, "outputs", "eval_results")
SPLIT_RECORD   = os.path.join(BASE, "split_record.json")

CONDITIONS     = ["clean", "rain", "fog", "snow", "haze", "night"]

# Load val split
def load_val_sequences():
    if not os.path.isfile(SPLIT_RECORD):
        print("ERROR: split_record.json not found. Run Script 2 first.")
        sys.exit(1)
    with open(SPLIT_RECORD) as f:
        record = json.load(f)
    return record["val_sequences"]


def run_bytetrack_inference(condition, sequences, checkpoint):
    """
    Run ByteTrack inference on a set of sequences for one condition.
    Saves tracking results to outputs/tracking_results/{condition}/{seq}/
    """
    print(f"\n  Running ByteTrack inference for: {condition.upper()}")
    results_dir = os.path.join(RESULTS_ROOT, condition)
    os.makedirs(results_dir, exist_ok=True)

    for seq in sequences:
        if condition == "clean":
            img_dir = os.path.join(MOT17_ORIG, "images", "train", seq, "img1")
        else:
            img_dir = os.path.join(ADVERSE_ROOT, condition, seq, "img1")

        out_file = os.path.join(results_dir, f"{seq}.txt")
        if os.path.isfile(out_file):
            print(f"    {seq}: already exists — skipping (delete to re-run)")
            continue

        cmd = [
            "python", os.path.join(BYTETRACK_DIR, "tools", "demo_track.py"),
            "image",
            "-f", os.path.join(BYTETRACK_DIR, "exps", "example", "mot",
                               "yolox_x_awtrack.py"),
            "-c", checkpoint,
            "--path", img_dir,
            "--save_result",
            "--output_dir", results_dir,
            "--fp16",
            "--fuse",
        ]
        print(f"    {seq}: running inference...")
        result = subprocess.run(cmd, cwd=BYTETRACK_DIR, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"    ERROR: {result.stderr[-500:]}")
        else:
            print(f"    {seq}: done")


def run_trackeval(condition, sequences, gt_root):
    """
    Run TrackEval HOTA evaluation.
    Returns dict of {metric: value}.
    """
    import trackeval

    eval_config = {
        "USE_PARALLEL":      False,
        "NUM_PARALLEL_CORES": 4,
        "PRINT_RESULTS":     True,
        "PRINT_ONLY_COMBINED": False,
        "OUTPUT_SUMMARY":    True,
        "OUTPUT_DETAILED":   True,
        "PLOT_CURVES":       False,
        "OUTPUT_FOLDER":     os.path.join(EVAL_OUT, condition),
    }
    dataset_config = {
        "GT_FOLDER":      gt_root,
        "TRACKERS_FOLDER": os.path.join(RESULTS_ROOT, condition),
        "TRACKERS_TO_EVAL": ["awtrack"],
        "CLASSES_TO_EVAL": ["pedestrian"],
        "SEQ_INFO":        {s: None for s in sequences},
        "PRINT_CONFIG":    False,
    }
    metrics_config = {"METRICS": ["HOTA", "CLEAR", "Identity"]}

    evaluator  = trackeval.Evaluator(eval_config)
    dataset    = [trackeval.datasets.MotChallenge2DBox(dataset_config)]
    metrics    = [
        trackeval.metrics.HOTA(metrics_config),
        trackeval.metrics.CLEAR(metrics_config),
        trackeval.metrics.Identity(metrics_config),
    ]
    results, _ = evaluator.evaluate(dataset, metrics)
    return results


def print_results_table(all_results):
    """Print a formatted results table."""
    print("\n" + "="*80)
    print("  AWTrack Evaluation Results — Val Set")
    print("="*80)
    print(f"  {'Condition':<12} {'HOTA':>8} {'IDF1':>8} {'MOTA':>8} {'DetA':>8} {'AssA':>8}")
    print("  " + "-"*60)
    for cond, res in all_results.items():
        hota = res.get("HOTA",  0.0)
        idf1 = res.get("IDF1",  0.0)
        mota = res.get("MOTA",  0.0)
        deta = res.get("DetA",  0.0)
        assa = res.get("AssA",  0.0)
        print(f"  {cond:<12} {hota:>8.2f} {idf1:>8.2f} {mota:>8.2f} {deta:>8.2f} {assa:>8.2f}")
    print("="*80 + "\n")

    # Save to JSON
    out_path = os.path.join(EVAL_OUT, "summary_val.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"  Results saved to: {out_path}")


def main():
    print("\n" + "="*60)
    print("  AWTrack — Evaluation Script (Val Set)")
    print("  Script 4 of 7")
    print("="*60)
    print("\n  ⚠  This script evaluates on VAL sequences only.")
    print("  ⚠  Test sequences (MOT17-11, MOT17-13) are NOT touched here.\n")

    val_seqs = load_val_sequences()
    print(f"  Val sequences: {val_seqs}")

    # Find checkpoint
    ckpt_default = os.path.join(BASE, "outputs", "best_ckpt.pth")
    checkpoint   = ckpt_default if os.path.isfile(ckpt_default) else None

    if not checkpoint:
        print(f"\n  ERROR: Checkpoint not found at {ckpt_default}")
        print("  Complete training (Phase 6) before running evaluation.")
        sys.exit(1)

    os.makedirs(EVAL_OUT, exist_ok=True)

    all_results = {}
    t_start     = time.time()

    for condition in CONDITIONS:
        print(f"\n{'─'*60}")
        print(f"  Evaluating: {condition.upper()}")

        # Step 1: Run inference
        run_bytetrack_inference(condition, val_seqs, checkpoint)

        # Step 2: Run TrackEval metrics
        if condition == "clean":
            gt_root = os.path.join(MOT17_ORIG, "images", "train")
        else:
            gt_root = os.path.join(ADVERSE_ROOT, condition)

        try:
            results   = run_trackeval(condition, val_seqs, gt_root)
            # Extract summary metrics
            summary = {}
            for seq, seq_res in results.items():
                for metric_name, metric_vals in seq_res.items():
                    if hasattr(metric_vals, "items"):
                        for k, v in metric_vals.items():
                            if k in ["HOTA", "IDF1", "MOTA", "DetA", "AssA"]:
                                summary[k] = summary.get(k, [])
                                summary[k].append(float(v))

            # Average across sequences
            avg = {k: float(sum(v)/len(v)) for k, v in summary.items() if v}
            all_results[condition] = avg
            print(f"  {condition}: HOTA={avg.get('HOTA',0):.2f}  "
                  f"IDF1={avg.get('IDF1',0):.2f}  "
                  f"MOTA={avg.get('MOTA',0):.2f}")
        except Exception as e:
            print(f"  WARNING: TrackEval failed for {condition}: {e}")
            all_results[condition] = {"error": str(e)}

    elapsed = time.time() - t_start
    mins, secs = divmod(int(elapsed), 60)
    print_results_table(all_results)
    print(f"  Total time: {mins}m {secs}s")
    print("\n  Next: Run ablation study")
    print("  python scripts\\run_ablation.py\n")


if __name__ == "__main__":
    main()
