"""
SCRIPT 0 — check_folder_structure.py
Run this FIRST before anything else.
Checks your mot_research/ folder is correct.

HOW TO RUN:
    cd D:\mot_research
    conda activate mot_project
    python scripts\check_folder_structure.py
"""

import os

GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
RESET  = "\033[0m"

def ok(msg):   print(f"  {GREEN}✓{RESET}  {msg}")
def fail(msg): print(f"  {RED}✗{RESET}  {msg}")
def warn(msg): print(f"  {YELLOW}!{RESET}  {msg}")

MOT17_SEQS = [
    "MOT17-02-SDP","MOT17-04-SDP","MOT17-05-SDP",
    "MOT17-09-SDP","MOT17-10-SDP","MOT17-11-SDP","MOT17-13-SDP"
]
LMOT_SEQS = ["RLMOT-01","RLMOT-02","RLMOT-03","RLMOT-04","RLMOT-05","RLMOT-06"]

def count_jpgs(path):
    if not os.path.isdir(path): return 0
    return len([f for f in os.listdir(path) if f.endswith(".jpg")])

def check():
    print()
    print("="*60)
    print("  AWTrack — folder structure check")
    print(f"  Running from: {os.path.abspath('.')}")
    print("="*60)
    all_ok = True

    print("\nMOT17 training sequences:")
    total = 0
    for seq in MOT17_SEQS:
        img  = f"MOT17/images/train/{seq}/img1"
        gt   = f"MOT17/images/train/{seq}/gt/gt.txt"
        ini  = f"MOT17/images/train/{seq}/seqinfo.ini"
        n    = count_jpgs(img)
        total += n
        if n == 0:
            fail(f"{seq} — img1 folder empty or missing"); all_ok=False
        elif not os.path.isfile(gt):
            fail(f"{seq} — gt.txt MISSING"); all_ok=False
        else:
            ok(f"{seq}  {n} frames  gt.txt ✓  seqinfo {'✓' if os.path.isfile(ini) else '✗'}")
    print(f"\n  Total frames across 7 sequences: {total}")

    print("\nMOT17 annotations (COCO — already converted, no action needed):")
    for j in ["train_half.json","val_half.json","train.json"]:
        p = f"MOT17/annotations/{j}"
        if os.path.isfile(p):
            ok(f"{j}  ({os.path.getsize(p)//1024} KB)")
        else:
            warn(f"{j} — not found yet, needed before training")

    print("\nLMOT-real (evaluation only — no conversion needed):")
    for seq in LMOT_SEQS:
        p = f"LMOT-real/{seq}"
        if os.path.isdir(p):
            ok(f"{seq}")
        else:
            fail(f"{seq} — MISSING"); all_ok=False

    print("\nAugmented data (created by script 1):")
    for cond in ["rain","fog","snow","haze","night"]:
        p = f"MOT17_adverse/{cond}"
        if os.path.isdir(p):
            ok(f"MOT17_adverse/{cond}/ — {len(os.listdir(p))} sequences")
        else:
            warn(f"MOT17_adverse/{cond}/ — not yet generated (run script 1)")

    print("\nCOCO JSONs for augmented data (created by script 2):")
    for cond in ["rain","fog","snow","haze","night","all"]:
        p = f"MOT17/annotations/annotations_{cond}.json"
        if os.path.isfile(p):
            ok(f"annotations_{cond}.json")
        else:
            warn(f"annotations_{cond}.json — not yet created (run script 2)")

    print()
    print("="*60)
    if all_ok:
        print(f"  {GREEN}ALL GOOD — run scripts in order:{RESET}")
        print("  1. python scripts\\generate_augmentations.py")
        print("  2. python scripts\\convert_augmented_to_coco.py")
        print("  3. python scripts\\verify_augmentation.py")
    else:
        print(f"  {RED}ISSUES FOUND — fix items marked ✗ above.{RESET}")
        print(f"  Make sure you opened mot_research\\ in VS Code,")
        print(f"  not a subfolder. In terminal type:  cd D:\\mot_research")
    print("="*60)

if __name__ == "__main__":
    check()
