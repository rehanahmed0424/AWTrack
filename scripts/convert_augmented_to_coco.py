"""
AWTrack — Script 2: convert_augmented_to_coco.py
Creates COCO-format JSON annotation files for each augmented condition
and a combined annotations_all.json for joint training.

Output files written to D:\mot_research\MOT17\annotations\:
  annotations_rain.json
  annotations_fog.json
  annotations_snow.json
  annotations_haze.json
  annotations_night.json
  annotations_all.json    ← all conditions combined (used for joint training)

Run: python scripts\convert_augmented_to_coco.py
"""

import os
import sys
import json
import configparser
import time
from tqdm import tqdm

BASE          = r"D:\mot_research"
MOT17_ORIG    = os.path.join(BASE, "MOT17")
ADVERSE_ROOT  = os.path.join(BASE, "MOT17_adverse")
ANN_OUT       = os.path.join(MOT17_ORIG, "annotations")
SPLIT_RECORD  = os.path.join(BASE, "split_record.json")

CONDITIONS = ["rain", "fog", "snow", "haze", "night"]
SEQUENCES  = [
    "MOT17-02-SDP", "MOT17-04-SDP", "MOT17-05-SDP",
    "MOT17-09-SDP", "MOT17-10-SDP", "MOT17-11-SDP",
    "MOT17-13-SDP",
]

# Validation split (5 sequences) / Test split (2 held-out)
# These are stored in split_record.json and NEVER change after creation.
VAL_SEQUENCES  = ["MOT17-02-SDP", "MOT17-04-SDP", "MOT17-05-SDP",
                  "MOT17-09-SDP", "MOT17-10-SDP"]
TEST_SEQUENCES = ["MOT17-11-SDP", "MOT17-13-SDP"]

# COCO category mapping — MOT17 uses: pedestrian, rider, car, truck, bus,
# motorcycle, bicycle (following ByteTrack convention, category_id=1=person)
CATEGORY = [{"id": 1, "name": "pedestrian", "supercategory": "person"}]

# gt.txt visibility threshold — only include annotations with vis >= this
VIS_THRESH = 0.0   # include all (set to 0.3 to exclude heavily occluded)


def read_gt_txt(gt_path):
    """
    Parse MOT17 gt.txt format:
    frame_id, track_id, x, y, w, h, conf, class_id, visibility
    Returns list of dicts.
    """
    annotations = []
    with open(gt_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 9:
                continue
            frame_id  = int(parts[0])
            track_id  = int(parts[1])
            x         = float(parts[2])
            y         = float(parts[3])
            w         = float(parts[4])
            h         = float(parts[5])
            conf      = int(parts[6])      # 0=ignore, 1=active
            class_id  = int(parts[7])      # 1=pedestrian
            vis       = float(parts[8])

            # Skip ignored (conf=0) and non-pedestrian (class_id!=1) and low-vis
            if conf == 0:
                continue
            if class_id != 1:
                continue
            if vis < VIS_THRESH:
                continue

            annotations.append({
                "frame_id": frame_id,
                "track_id": track_id,
                "x": x, "y": y, "w": w, "h": h,
                "visibility": vis,
            })
    return annotations


def read_seqinfo(ini_path):
    cfg = configparser.ConfigParser()
    cfg.read(ini_path)
    return {
        "name":       cfg["Sequence"]["name"],
        "imDir":      cfg["Sequence"]["imDir"],
        "frameRate":  int(cfg["Sequence"]["frameRate"]),
        "seqLength":  int(cfg["Sequence"]["seqLength"]),
        "imWidth":    int(cfg["Sequence"]["imWidth"]),
        "imHeight":   int(cfg["Sequence"]["imHeight"]),
    }


def build_coco_json(condition, sequences):
    """
    Build a COCO JSON for one condition across specified sequences.
    Images are the augmented frames; annotations are copied from gt.txt.
    """
    coco = {
        "info":        {"description": f"AWTrack MOT17 {condition} augmentation",
                        "year": 2026, "version": "1.0"},
        "licenses":    [],
        "categories":  CATEGORY,
        "images":      [],
        "annotations": [],
    }

    image_id = 1
    ann_id   = 1

    for seq_name in tqdm(sequences, desc=f"  Building {condition}", ncols=80):
        if condition == "clean":
            seq_path = os.path.join(MOT17_ORIG, "images", "train", seq_name)
        else:
            seq_path = os.path.join(ADVERSE_ROOT, condition, seq_name)

        ini_path = os.path.join(seq_path, "seqinfo.ini")
        gt_path  = os.path.join(seq_path, "gt", "gt.txt")
        img_dir  = os.path.join(seq_path, "img1")

        if not os.path.isdir(seq_path):
            print(f"  WARNING: {seq_path} not found — skipping")
            continue

        seq_info = read_seqinfo(ini_path)
        gt_anns  = read_gt_txt(gt_path)

        # Index annotations by frame
        frame_to_anns = {}
        for ann in gt_anns:
            frame_to_anns.setdefault(ann["frame_id"], []).append(ann)

        # Add images + annotations for each frame
        frames = sorted([f for f in os.listdir(img_dir) if f.endswith(".jpg")])
        for fname in frames:
            frame_id = int(os.path.splitext(fname)[0])  # e.g. 000001 → 1

            # Image entry
            img_entry = {
                "id":        image_id,
                "file_name": os.path.join(condition, seq_name, "img1", fname)
                             if condition != "clean"
                             else os.path.join("train", seq_name, "img1", fname),
                "height":    seq_info["imHeight"],
                "width":     seq_info["imWidth"],
                "frame_id":  frame_id,
                "seq_name":  seq_name,
                "condition": condition,
            }
            coco["images"].append(img_entry)

            # Annotation entries for this frame
            for ann in frame_to_anns.get(frame_id, []):
                x, y, w, h = ann["x"], ann["y"], ann["w"], ann["h"]
                area = w * h
                if area <= 0:
                    continue
                ann_entry = {
                    "id":          ann_id,
                    "image_id":    image_id,
                    "category_id": 1,
                    "bbox":        [x, y, w, h],
                    "area":        area,
                    "iscrowd":     0,
                    "track_id":    ann["track_id"],
                    "visibility":  ann["visibility"],
                    "seq_name":    seq_name,
                    "condition":   condition,
                }
                coco["annotations"].append(ann_entry)
                ann_id += 1

            image_id += 1

    return coco


def save_split_record():
    """Save the val/test split to split_record.json permanently."""
    if os.path.isfile(SPLIT_RECORD):
        print(f"  split_record.json already exists — keeping existing split")
        return
    record = {
        "val_sequences":  VAL_SEQUENCES,
        "test_sequences": TEST_SEQUENCES,
        "note": "KEEP PERMANENTLY. Test sequences evaluated ONCE at end only.",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(SPLIT_RECORD, "w") as f:
        json.dump(record, f, indent=2)
    print(f"  Saved split_record.json to {SPLIT_RECORD}")
    print(f"  Val:  {VAL_SEQUENCES}")
    print(f"  Test: {TEST_SEQUENCES}  ← DO NOT TOUCH UNTIL ALL VAL EXPERIMENTS DONE")


def main():
    print("\n" + "="*60)
    print("  AWTrack — Convert Augmented Sequences to COCO Format")
    print("  Script 2 of 7")
    print("="*60)

    # Check adverse folder exists
    if not os.path.isdir(ADVERSE_ROOT):
        print(f"\n  ERROR: {ADVERSE_ROOT} not found.")
        print("  Run Script 1 (generate_augmentations.py) first.")
        sys.exit(1)

    os.makedirs(ANN_OUT, exist_ok=True)
    t_start = time.time()

    # ── Save split record ──────────────────────────────────────────────────
    print("\n[0] Saving val/test split record")
    save_split_record()

    # ── Build per-condition JSONs ──────────────────────────────────────────
    all_images      = []
    all_annotations = []
    ann_id_offset   = 0
    img_id_offset   = 0

    for condition in CONDITIONS:
        print(f"\n[{CONDITIONS.index(condition)+1}] Processing condition: {condition.upper()}")

        # Check folder
        cond_path = os.path.join(ADVERSE_ROOT, condition)
        if not os.path.isdir(cond_path):
            print(f"  WARNING: {cond_path} not found — skipping")
            continue

        coco = build_coco_json(condition, SEQUENCES)

        out_path = os.path.join(ANN_OUT, f"annotations_{condition}.json")
        with open(out_path, "w") as f:
            json.dump(coco, f)

        n_imgs = len(coco["images"])
        n_anns = len(coco["annotations"])
        size_mb = os.path.getsize(out_path) / (1024*1024)
        print(f"  → {out_path}")
        print(f"     Images: {n_imgs}  Annotations: {n_anns}  Size: {size_mb:.1f} MB")

        # Collect for combined JSON (renumber IDs to avoid collisions)
        for img in coco["images"]:
            img_copy = dict(img)
            img_copy["id"] += img_id_offset
            all_images.append(img_copy)
        for ann in coco["annotations"]:
            ann_copy = dict(ann)
            ann_copy["id"]       += ann_id_offset
            ann_copy["image_id"] += img_id_offset
            all_annotations.append(ann_copy)

        img_id_offset += n_imgs
        ann_id_offset += n_anns

    # ── Also build clean condition JSON ───────────────────────────────────
    print(f"\n[{len(CONDITIONS)+1}] Processing condition: CLEAN (original MOT17)")
    coco_clean = build_coco_json("clean", SEQUENCES)
    out_clean = os.path.join(ANN_OUT, "annotations_clean.json")
    with open(out_clean, "w") as f:
        json.dump(coco_clean, f)
    print(f"  → {out_clean}")
    print(f"     Images: {len(coco_clean['images'])}  Annotations: {len(coco_clean['annotations'])}")

    # Add clean to combined
    for img in coco_clean["images"]:
        img_copy = dict(img)
        img_copy["id"] += img_id_offset
        all_images.append(img_copy)
    for ann in coco_clean["annotations"]:
        ann_copy = dict(ann)
        ann_copy["id"]       += ann_id_offset
        ann_copy["image_id"] += img_id_offset
        all_annotations.append(ann_copy)

    # ── Build combined annotations_all.json ───────────────────────────────
    print(f"\n[{len(CONDITIONS)+2}] Building annotations_all.json (all conditions)")
    coco_all = {
        "info":        {"description": "AWTrack MOT17 all conditions combined",
                        "year": 2026},
        "licenses":    [],
        "categories":  CATEGORY,
        "images":      all_images,
        "annotations": all_annotations,
    }
    out_all = os.path.join(ANN_OUT, "annotations_all.json")
    with open(out_all, "w") as f:
        json.dump(coco_all, f)
    size_mb = os.path.getsize(out_all) / (1024*1024)
    print(f"  → {out_all}")
    print(f"     Total images: {len(all_images)}  Total annotations: {len(all_annotations)}")
    print(f"     Size: {size_mb:.1f} MB")

    # ── Summary ───────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    mins, secs = divmod(int(elapsed), 60)
    print("\n" + "="*60)
    print(f"  CONVERSION COMPLETE — {mins}m {secs}s")
    print(f"  Files written to: {ANN_OUT}")
    print("  Files created:")
    for fname in [f"annotations_{c}.json" for c in CONDITIONS] + \
                 ["annotations_clean.json", "annotations_all.json"]:
        fpath = os.path.join(ANN_OUT, fname)
        if os.path.isfile(fpath):
            print(f"    ✓ {fname}")
    print("\n  Next step:")
    print("  python scripts\\verify_augmentation.py\n")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
