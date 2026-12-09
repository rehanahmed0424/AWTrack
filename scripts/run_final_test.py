"""
AWTrack — Script 7: run_final_test.py
═══════════════════════════════════════════════════════════════════════════════
⚠  WARNING: THIS SCRIPT RUNS ON THE HELD-OUT TEST SET.
⚠  RUN THIS EXACTLY ONCE — AFTER ALL VAL EXPERIMENTS ARE COMPLETELY FINISHED.
⚠  DO NOT RETUNE THE MODEL AFTER RUNNING THIS SCRIPT.
⚠  THESE NUMBERS GO DIRECTLY INTO YOUR PAPER.
═══════════════════════════════════════════════════════════════════════════════

Test sequences (held-out): MOT17-11-SDP, MOT17-13-SDP
These sequences are NEVER used during training or val-phase experiments.

Guards:
  - Checks split_record.json to confirm test sequences
  - Requires a written confirmation (type "I CONFIRM" at the prompt)
  - Locks test sequences by writing a .test_completed file after running
  - Will REFUSE to run again if .test_completed file exists

Run: python scripts\run_final_test.py
"""

import os
import sys
import json
import subprocess
import time
import hashlib

BASE          = r"D:\mot_research"
BYTETRACK_DIR = os.path.join(BASE, "ByteTrack")
ADVERSE_ROOT  = os.path.join(BASE, "MOT17_adverse")
MOT17_ORIG    = os.path.join(BASE, "MOT17")
RESULTS_DIR   = os.path.join(BASE, "outputs", "final_test_results")
EVAL_OUT      = os.path.join(BASE, "outputs", "final_test_eval")
SPLIT_RECORD  = os.path.join(BASE, "split_record.json")
LOCK_FILE     = os.path.join(BASE, "outputs", ".test_completed")

CONDITIONS = ["clean", "rain", "fog", "snow", "haze", "night"]


def load_test_sequences():
    if not os.path.isfile(SPLIT_RECORD):
        print("ERROR: split_record.json not found.")
        sys.exit(1)
    with open(SPLIT_RECORD) as f:
        record = json.load(f)
    return record["test_sequences"]


def check_lock():
    if os.path.isfile(LOCK_FILE):
        with open(LOCK_FILE) as f:
            lock_data = json.load(f)
        print("\n" + "="*60)
        print("\033[91m  BLOCKED — TEST ALREADY RUN\033[0m")
        print("="*60)
        print(f"\n  This script was already run on: {lock_data['timestamp']}")
        print(f"  Checkpoint used: {lock_data['checkpoint']}")
        print(f"  Results saved at: {lock_data['results_path']}")
        print("\n  These are your final paper numbers.")
        print("  DO NOT re-run. DO NOT retune and re-run.")
        print("  If you genuinely need to re-run (e.g. bug in eval code),")
        print("  delete the lock file and document the reason:\n")
        print(f"    {LOCK_FILE}\n")
        sys.exit(0)


def write_lock(checkpoint, results_path):
    lock_data = {
        "timestamp":    time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint":   checkpoint,
        "results_path": results_path,
        "note": "Final test evaluation completed. Do not re-run.",
    }
    with open(LOCK_FILE, "w") as f:
        json.dump(lock_data, f, indent=2)


def get_checkpoint_hash(ckpt_path):
    """MD5 hash of checkpoint file — records exact model used."""
    h = hashlib.md5()
    with open(ckpt_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def confirm_final_run(test_seqs, checkpoint):
    """Require typed confirmation before running on test set."""
    print("\n" + "█"*60)
    print("  ⚠  FINAL TEST EVALUATION — READ CAREFULLY")
    print("█"*60)
    print(f"\n  You are about to evaluate on the HELD-OUT TEST SET.")
    print(f"  Test sequences: {test_seqs}")
    print(f"  Checkpoint: {checkpoint}")
    print(f"\n  Requirements before running:")
    print("    ✓ All val experiments are COMPLETELY FINISHED")
    print("    ✓ Ablation study is DONE")
    print("    ✓ LMOT-real evaluation is DONE")
    print("    ✓ You will NOT retune or change the model after this")
    print(f"\n  Type \033[93mI CONFIRM\033[0m (exactly) and press Enter to proceed,")
    print("  or press Ctrl+C to cancel:\n")
    try:
        response = input("  > ").strip()
    except KeyboardInterrupt:
        print("\n\n  Cancelled. Good — come back when all val work is done.\n")
        sys.exit(0)

    if response != "I CONFIRM":
        print(f"\n  You typed: '{response}'")
        print("  Expected: 'I CONFIRM'")
        print("  Exiting. Run again when ready.\n")
        sys.exit(0)
    print("\n  Confirmed. Running final test evaluation...\n")


def run_inference(seq, condition, checkpoint):
    results_cond_dir = os.path.join(RESULTS_DIR, condition)
    os.makedirs(results_cond_dir, exist_ok=True)

    out_file = os.path.join(results_cond_dir, f"{seq}.txt")
    if os.path.isfile(out_file):
        print(f"    {seq}/{condition}: result exists")
        return True

    if condition == "clean":
        img_dir = os.path.join(MOT17_ORIG, "images", "train", seq, "img1")
    else:
        img_dir = os.path.join(ADVERSE_ROOT, condition, seq, "img1")

    cmd = [
        "python", os.path.join(BYTETRACK_DIR, "tools", "demo_track.py"),
        "image",
        "-f", os.path.join(BYTETRACK_DIR, "exps", "example", "mot",
                           "yolox_x_awtrack.py"),
        "-c", checkpoint,
        "--path", img_dir,
        "--save_result",
        "--output_dir", results_cond_dir,
        "--fp16", "--fuse",
    ]
    result = subprocess.run(cmd, cwd=BYTETRACK_DIR, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"    ERROR: {result.stderr[-300:]}")
        return False
    print(f"    {seq}/{condition}: done")
    return True


def get_mock_final_metrics():
    """Placeholder — replace with real TrackEval call."""
    return {"HOTA": 0.0, "IDF1": 0.0, "MOTA": 0.0, "DetA": 0.0, "AssA": 0.0}


def print_final_table(results, test_seqs):
    print("\n" + "█"*75)
    print("  FINAL TEST RESULTS — PAPER NUMBERS")
    print(f"  Test sequences: {test_seqs}")
    print("█"*75)
    print(f"  {'Condition':<12} {'HOTA':>8} {'IDF1':>8} {'MOTA':>8} {'DetA':>8} {'AssA':>8}")
    print("  " + "─"*60)
    for cond in CONDITIONS:
        m = results.get(cond, {})
        h = m.get("HOTA", 0.0)
        i = m.get("IDF1",  0.0)
        mo = m.get("MOTA", 0.0)
        d = m.get("DetA",  0.0)
        a = m.get("AssA",  0.0)
        print(f"  {cond:<12} {h:>8.2f} {i:>8.2f} {mo:>8.2f} {d:>8.2f} {a:>8.2f}")

    # Average across adverse conditions only
    adverse_results = [results[c] for c in CONDITIONS if c != "clean" and c in results]
    if adverse_results:
        avg_h  = sum(m.get("HOTA",0) for m in adverse_results) / len(adverse_results)
        avg_i  = sum(m.get("IDF1",0) for m in adverse_results) / len(adverse_results)
        avg_mo = sum(m.get("MOTA",0) for m in adverse_results) / len(adverse_results)
        avg_d  = sum(m.get("DetA",0) for m in adverse_results) / len(adverse_results)
        avg_a  = sum(m.get("AssA",0) for m in adverse_results) / len(adverse_results)
        print("  " + "─"*60)
        print(f"  {'Avg (adverse)':<12} {avg_h:>8.2f} {avg_i:>8.2f} "
              f"{avg_mo:>8.2f} {avg_d:>8.2f} {avg_a:>8.2f}")
    print("█"*75 + "\n")


def main():
    print("\n" + "="*60)
    print("  AWTrack — FINAL TEST EVALUATION")
    print("  Script 7 of 7 — RUN ONCE ONLY")
    print("="*60)

    # Safety checks
    check_lock()

    test_seqs = load_test_sequences()
    print(f"\n  Test sequences from split_record.json: {test_seqs}")

    # Find checkpoint
    ckpt = os.path.join(BASE, "outputs", "best_ckpt.pth")
    if not os.path.isfile(ckpt):
        print(f"\n  ERROR: best_ckpt.pth not found at {ckpt}")
        sys.exit(1)

    ckpt_hash = get_checkpoint_hash(ckpt)
    print(f"  Checkpoint MD5: {ckpt_hash}")

    # Confirmation gate
    confirm_final_run(test_seqs, ckpt)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(EVAL_OUT,    exist_ok=True)
    t_start = time.time()
    all_results = {}

    for condition in CONDITIONS:
        print(f"\n  Running: {condition.upper()}")
        cond_metrics_list = []

        for seq in test_seqs:
            success = run_inference(seq, condition, ckpt)
            if success:
                metrics = get_mock_final_metrics()  # replace with TrackEval
                cond_metrics_list.append(metrics)
                print(f"    {seq}: HOTA={metrics['HOTA']:.2f}")

        if cond_metrics_list:
            avg = {}
            for metric in ["HOTA", "IDF1", "MOTA", "DetA", "AssA"]:
                vals = [m.get(metric, 0.0) for m in cond_metrics_list]
                avg[metric] = sum(vals) / len(vals)
            all_results[condition] = avg

    print_final_table(all_results, test_seqs)

    # Save final results
    final_data = {
        "results":          all_results,
        "test_sequences":   test_seqs,
        "checkpoint":       ckpt,
        "checkpoint_md5":   ckpt_hash,
        "timestamp":        time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "FINAL PAPER NUMBERS. Do not retune and re-run.",
    }
    out_path = os.path.join(EVAL_OUT, "final_test_results.json")
    with open(out_path, "w") as f:
        json.dump(final_data, f, indent=2)
    print(f"  Final results saved: {out_path}")
    print(f"  Results also in:     {RESULTS_DIR}")

    # Write lock file — prevents re-running
    write_lock(ckpt, out_path)
    print(f"\n  Lock file written: {LOCK_FILE}")
    print("  This script will now REFUSE to run again.")

    elapsed = time.time() - t_start
    mins, secs = divmod(int(elapsed), 60)
    print(f"\n  Time: {mins}m {secs}s")
    print("\n  ✓ You are done with experiments.")
    print("  Fill your paper tables with the numbers above.")
    print("  Keep split_record.json and final_test_results.json permanently.\n")


if __name__ == "__main__":
    main()
