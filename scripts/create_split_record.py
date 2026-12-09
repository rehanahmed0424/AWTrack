"""
AWTrack — create_split_record.py
Creates split_record.json if it doesn't already exist.
Run this before any training or evaluation.

Val sequences  (5): used throughout all experiments and tuning
Test sequences (2): held out — evaluated ONCE at the very end

Run: python scripts\create_split_record.py
"""

import os
import json
import time

BASE         = r"D:\mot_research"
SPLIT_RECORD = os.path.join(BASE, "split_record.json")

VAL_SEQUENCES  = [
    "MOT17-02-SDP",
    "MOT17-04-SDP",
    "MOT17-05-SDP",
    "MOT17-09-SDP",
    "MOT17-10-SDP",
]
TEST_SEQUENCES = [
    "MOT17-11-SDP",
    "MOT17-13-SDP",
]

def main():
    print("\n" + "="*60)
    print("  AWTrack — Create Val/Test Split Record")
    print("="*60)

    if os.path.isfile(SPLIT_RECORD):
        with open(SPLIT_RECORD) as f:
            existing = json.load(f)
        print(f"\n  split_record.json already exists — keeping it.")
        print(f"  Val:  {existing['val_sequences']}")
        print(f"  Test: {existing['test_sequences']}")
        print(f"  Created: {existing.get('created', 'unknown')}")
        print("\n  Nothing changed. KEEP THIS FILE PERMANENTLY.\n")
        return

    record = {
        "val_sequences":  VAL_SEQUENCES,
        "test_sequences": TEST_SEQUENCES,
        "note": (
            "KEEP PERMANENTLY. "
            "Val sequences used for all tuning. "
            "Test sequences evaluated ONCE at the very end only."
        ),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    with open(SPLIT_RECORD, "w") as f:
        json.dump(record, f, indent=2)

    print(f"\n  split_record.json created at: {SPLIT_RECORD}")
    print(f"\n  Val sequences  (use throughout):")
    for s in VAL_SEQUENCES:
        print(f"    {s}")
    print(f"\n  Test sequences (hold out — DO NOT TOUCH until all val done):")
    for s in TEST_SEQUENCES:
        print(f"    {s}")
    print("\n  KEEP THIS FILE PERMANENTLY.")
    print("  Your supervisor may ask for it to verify reproducibility.\n")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
