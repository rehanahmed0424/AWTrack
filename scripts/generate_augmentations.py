"""
AWTrack — Generate Adverse Weather Augmentations
Script 1 of 7  |  v9

Changes from v8 (v8 full 5-condition re-check results: rain 0.82, fog 0.83,
snow 0.82 all confirmed in range; haze came back at 0.91 — weaker than v7's
0.90, which was itself weaker than pre-v7's 0.89. Root cause: v7 and v8 both
raised t_far, but transmission (and structure loss) scales with t_far, so
raising it *weakens* haze. Both prior passes moved the wrong direction):
  - Haze: t_far lowered 0.32-0.52 -> 0.20-0.34 (reversed direction; kept
          above v5's original 0.15-0.35 floor to avoid reintroducing the
          near-white-foreground bug on bright sequences)
          atmosphere raised slightly 0.78-0.85 -> 0.80-0.88 (kept moderate)
          Target: SSIM ~0.84-0.87 (was 0.91)

Changes from v7 (haze came back at 0.90, still above the 0.88 ceiling):
  - Haze (superseded by v9 above): atmosphere lowered 0.78-0.88 -> 0.78-0.85,
          t_far raised 0.32-0.48 -> 0.32-0.52. Did not work — wrong direction.

Changes from FINAL v6 (rain/snow re-check results: rain SSIM 0.82 confirmed
good; snow SSIM 0.79, slightly past target floor, and edge_density_loss_pct
now positive/fixed):
  - Snow: veil_strength lowered 0.20-0.35 -> 0.18-0.30 (was slightly too
          strong post-fix; dial back toward mid-range, matching fog's severity
          rather than exceeding it)
          blur_sigma lowered 1.0-2.0 -> 0.8-1.6
          Target: SSIM ~0.83-0.86 (was 0.79)
          Confirmed at 0.82 in the v7 full check — no further change needed.
  - Haze (v7 change, superseded by v9): atmosphere lowered
          0.82-0.90 -> 0.78-0.88, t_far raised 0.28-0.45 -> 0.32-0.48.

Changes from FINAL v5 (still in effect, confirmed working):
  - Rain: num_drops 700-1200 -> 900-1500, drop length 8-18 -> 10-22,
          darkening 0.75 -> 0.68, rain_layer blend 0.25 -> 0.32
          Confirmed: SSIM 0.82, in target range. No further change.

Unchanged, confirmed correct via quantitative degradation check:
  - Fog   : SSIM 0.83
  - Snow  : SSIM 0.82
  - Night : SSIM 0.32 (severe, as expected for multiplicative darkening)

Final target ranges for all 5 conditions: SSIM 0.82-0.88 (rain/snow/fog/haze),
SSIM 0.25-0.45 (night, expected lower due to multiplicative darkening
mechanism — not comparable 1:1 with the other four).

Set TEST_MODE = True  → 10 frames/seq (~2 min)
Set TEST_MODE = False → full run for WEATHER_TYPES below
"""

import os
import cv2
import shutil
import random
import numpy as np
from tqdm import tqdm
from scipy.ndimage import gaussian_filter

# ── Config ─────────────────────────────────────────────────────────────────────

INPUT_ROOT  = r"D:\mot_research\MOT17\images\train"
OUTPUT_ROOT = r"D:\mot_research\MOT17_adverse"

# NOTE: v8 pass — haze only. Full 5-condition check confirmed rain (0.82),
# fog (0.83), snow (0.82), and night (0.32) all in range; only haze (0.90)
# is still out of range. Do not re-run the other four, it would waste time
# for no benefit.
# WEATHER_TYPES = ["rain", "fog", "snow", "haze", "night"]
WEATHER_TYPES = ["haze"]

SEQUENCES = [
    "MOT17-02-SDP",
    "MOT17-04-SDP",
    "MOT17-05-SDP",
    "MOT17-09-SDP",
    "MOT17-10-SDP",
    "MOT17-11-SDP",
    "MOT17-13-SDP",
]

TEST_MODE   = False
TEST_FRAMES = 10

TOTAL_FRAMES_FULL = 5316
TOTAL_EXPECTED    = TOTAL_FRAMES_FULL * len(WEATHER_TYPES)

# ── Helpers ────────────────────────────────────────────────────────────────────

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def copy_annotations(src_seq, dst_seq):
    gt_src      = os.path.join(src_seq, "gt")
    seqinfo_src = os.path.join(src_seq, "seqinfo.ini")
    gt_dst      = os.path.join(dst_seq, "gt")
    if os.path.exists(gt_src):
        shutil.copytree(gt_src, gt_dst, dirs_exist_ok=True)
    if os.path.exists(seqinfo_src):
        shutil.copy(seqinfo_src, dst_seq)

# ── Rain (FIXED v6, CONFIRMED — SSIM 0.82, no change this pass) ────────────────

def apply_rain(image):
    h, w = image.shape[:2]
    rain_layer = np.zeros((h, w), dtype=np.uint8)
    num_drops = random.randint(900, 1500)          # v6 fix, confirmed good
    for _ in range(num_drops):
        x      = random.randint(0, w - 1)
        y      = random.randint(0, h - 1)
        length = random.randint(10, 22)            # v6 fix, confirmed good
        x2     = int(x + length * 0.3)
        y2     = int(y + length)
        cv2.line(rain_layer, (x, y), (x2, y2), 255, 1)
    rain_layer = cv2.GaussianBlur(rain_layer, (3, 3), 0)
    rain_layer = cv2.cvtColor(rain_layer, cv2.COLOR_GRAY2BGR)
    darkened   = (image * 0.68).astype(np.uint8)   # v6 fix, confirmed good
    return cv2.addWeighted(darkened, 1.0, rain_layer, 0.32, 0)  # v6 fix, confirmed good

# ── Fog (unchanged, confirmed good) ─────────────────────────────────────────────

def apply_fog(image):
    img  = image.astype(np.float32) / 255.0
    h, w = img.shape[:2]
    fog  = np.random.normal(loc=0.8, scale=0.08, size=(h, w))
    fog  = gaussian_filter(fog, sigma=random.uniform(2.5, 4.5))
    fog  = np.clip(fog, 0, 1)
    fog  = np.stack([fog] * 3, axis=-1)
    alpha = random.uniform(0.35, 0.55)
    foggy = np.clip(img * (1 - alpha) + fog * alpha, 0, 1)
    return (foggy * 255).astype(np.uint8)

# ── Snow (FIXED v7) ──────────────────────────────────────────────────────────────

def apply_snow(image):
    """
    v6 fixed the core bug: previous version only added bright specks without
    reducing background visibility (edge_density_loss_pct was NEGATIVE).
    v6 fix: veil_strength 0.06-0.14 -> 0.20-0.35 + Gaussian blur sigma 1.0-2.0.
    Result: SSIM 0.79 — functionally correct (edge-loss now positive) but
    slightly past the 0.82-0.88 target floor, i.e. slightly stronger than
    intended relative to fog (SSIM 0.83).

    v7 (this version): dial back slightly for cleaner mid-range calibration,
    matching fog's severity rather than exceeding it.
      veil_strength : 0.20-0.35 -> 0.18-0.30
      blur_sigma     : 1.0-2.0  -> 0.8-1.6
    Target: SSIM ~0.83-0.86.

    Speck-generation logic (main + mid layers) unchanged.
    """
    h, w  = image.shape[:2]
    img_f = image.astype(np.float32) / 255.0

    veil_strength = random.uniform(0.18, 0.30)     # v7: was 0.20-0.35
    img_f = img_f * (1.0 - veil_strength) + veil_strength

    blur_sigma = random.uniform(0.8, 1.6)          # v7: was 1.0-2.0
    img_f = gaussian_filter(img_f, sigma=(blur_sigma, blur_sigma, 0))

    snow_layer = np.zeros((h, w), dtype=np.float32)

    # Main speck layer — small tight flakes (unchanged)
    n_main = random.randint(500, 900)
    for _ in range(n_main):
        cx        = random.randint(0, w - 1)
        cy        = random.randint(0, h - 1)
        sigma     = random.uniform(0.3, 1.5)
        intensity = random.uniform(0.25, 0.65)
        size = max(3, int(sigma * 5))
        if size % 2 == 0:
            size += 1
        half = size // 2
        k    = cv2.getGaussianKernel(size, sigma)
        blob = (k @ k.T) / (k @ k.T).max() * intensity
        y1 = max(0, cy - half);  y2 = min(h, cy + half + 1)
        x1 = max(0, cx - half);  x2 = min(w, cx + half + 1)
        by1 = y1-(cy-half); bx1 = x1-(cx-half)
        by2 = by1+(y2-y1);  bx2 = bx1+(x2-x1)
        snow_layer[y1:y2, x1:x2] = np.maximum(
            snow_layer[y1:y2, x1:x2], blob[by1:by2, bx1:bx2])

    # Mid-range flakes — capped sigma 2.2, low intensity (unchanged)
    n_mid = random.randint(60, 120)
    for _ in range(n_mid):
        cx        = random.randint(0, w - 1)
        cy        = random.randint(0, h - 1)
        sigma     = random.uniform(1.5, 2.2)
        intensity = random.uniform(0.20, 0.45)
        size = max(3, int(sigma * 5))
        if size % 2 == 0:
            size += 1
        half = size // 2
        k    = cv2.getGaussianKernel(size, sigma)
        blob = (k @ k.T) / (k @ k.T).max() * intensity
        y1 = max(0, cy - half);  y2 = min(h, cy + half + 1)
        x1 = max(0, cx - half);  x2 = min(w, cx + half + 1)
        by1 = y1-(cy-half); bx1 = x1-(cx-half)
        by2 = by1+(y2-y1);  bx2 = bx1+(x2-x1)
        snow_layer[y1:y2, x1:x2] = np.maximum(
            snow_layer[y1:y2, x1:x2], blob[by1:by2, bx1:bx2])

    snow_3ch = np.stack([snow_layer] * 3, axis=-1)
    return (np.clip(img_f + snow_3ch, 0, 1) * 255).astype(np.uint8)

# ── Haze (v9 — v7/v8 moved t_far the wrong direction, reversed this pass) ──────

def apply_haze(image):
    """
    v5 fixed near-white foreground on bright sequences (t_far 0.15-0.35 ->
    0.28-0.45, atmosphere 0.88-0.96 -> 0.82-0.90).

    v7 and v8 both raised t_far further (0.28-0.45 -> 0.32-0.48 -> 0.32-0.52),
    following a troubleshooting note that assumed raising t_far would
    strengthen the haze. It didn't — SSIM went 0.89 -> 0.90 -> 0.91, i.e.
    weaker each time, exactly opposite of the target.

    Root cause: in `hazy = img*T + atmosphere*(1-T)`, T ranges down to
    t_far at the bottom of the frame. Structure/variance scales with T,
    so a HIGHER t_far means LESS transmission loss, i.e. weaker haze.
    v7/v8 were moving the wrong direction.

    v9 (this version): reverses direction — lowers t_far to strengthen the
    haze, while keeping it above v5's original 0.15-0.35 floor to avoid
    reintroducing the near-white-foreground bug on bright sequences
    (MOT17-05, MOT17-11).
      t_far      : 0.32-0.52 -> 0.20-0.34   (lowered — reversed direction)
      atmosphere : 0.78-0.85 -> 0.80-0.88   (kept moderate, avoid near-white)
    Target: SSIM ~0.84-0.87 (was 0.91).
    """
    img  = image.astype(np.float32) / 255.0
    h, w = img.shape[:2]

    t_far = random.uniform(0.20, 0.34)             # v9: was 0.32-0.52, reversed
    transmission = np.linspace(1.0, t_far, h)
    transmission = np.tile(transmission[:, None], (1, w))

    noise = np.random.normal(0, 0.04, (h, w))
    transmission = np.clip(transmission + noise, 0.05, 1.0)
    transmission = gaussian_filter(transmission, sigma=18)
    transmission = np.stack([transmission] * 3, axis=-1)

    atmosphere = np.ones_like(img) * random.uniform(0.80, 0.88)  # v9: was 0.78-0.85

    hazy = np.clip(img * transmission + atmosphere * (1 - transmission), 0, 1)
    return (hazy * 255).astype(np.uint8)

# ── Night (unchanged, confirmed good) ───────────────────────────────────────────

def apply_night(image):
    img         = image.astype(np.float32) / 255.0
    dark_factor = random.uniform(0.20, 0.35)
    night       = img * dark_factor
    noise       = np.random.normal(0, 0.03, img.shape)
    night       = np.clip(night + noise, 0, 1)
    return (night * 255).astype(np.uint8)

# ── Dispatcher ─────────────────────────────────────────────────────────────────

AUGMENTATIONS = {
    "rain":  apply_rain,
    "fog":   apply_fog,
    "snow":  apply_snow,
    "haze":  apply_haze,
    "night": apply_night,
}

# ── Per-sequence processor ─────────────────────────────────────────────────────

def process_sequence(seq_name, weather):
    src_seq = os.path.join(INPUT_ROOT, seq_name)
    src_img = os.path.join(src_seq, "img1")
    dst_seq = os.path.join(OUTPUT_ROOT, weather, seq_name)
    dst_img = os.path.join(dst_seq, "img1")

    ensure_dir(dst_img)
    copy_annotations(src_seq, dst_seq)

    images = sorted([
        f for f in os.listdir(src_img)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    if TEST_MODE:
        images = images[:TEST_FRAMES]

    augment_fn = AUGMENTATIONS[weather]

    for img_name in tqdm(images, desc=f"  {seq_name}/{weather}", leave=False):
        src_path = os.path.join(src_img, img_name)
        dst_path = os.path.join(dst_img, img_name)
        if os.path.exists(dst_path):
            continue
        image = cv2.imread(src_path)
        if image is None:
            continue
        aug = augment_fn(image)
        cv2.imwrite(dst_path, aug)

    return len(images)

# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    print("=" * 62)
    print("  AWTrack — Adverse Weather Augmentations  [v9]")
    print("  (Haze-only v9 pass — rain/fog/snow/night unchanged)")
    print("=" * 62)

    if TEST_MODE:
        total_test = TEST_FRAMES * len(SEQUENCES) * len(WEATHER_TYPES)
        print(f"  MODE     : *** TEST *** ({TEST_FRAMES} frames/seq)")
        print(f"  Expected : {total_test} frames")
    else:
        print(f"  MODE     : FULL RUN")
        print(f"  Conditions: {WEATHER_TYPES}")
        print(f"  Expected : {TOTAL_EXPECTED:,} frames")

    print(f"  Output   : {OUTPUT_ROOT}")
    print("-" * 62)

    grand_total = 0

    for weather in WEATHER_TYPES:
        print(f"\n{'─' * 62}")
        print(f"  Condition: {weather.upper()}")
        print(f"{'─' * 62}")

        condition_total = 0
        for seq in SEQUENCES:
            n = process_sequence(seq, weather)
            condition_total += n
            print(f"  {seq}: {n} frames ✓")

        grand_total += condition_total
        print(f"  → {weather}: {condition_total} frames processed")

    print("\n" + "=" * 62)

    if TEST_MODE:
        print(f"  TEST complete. Frames written: {grand_total}")
    else:
        print(f"  FULL RUN complete.")
        print(f"  Total : {grand_total:,}  (expected {TOTAL_EXPECTED:,})")
        if grand_total == TOTAL_EXPECTED:
            print(f"  ✓ Snow/Haze tightening regeneration complete.")
            print(f"\n  Next: run the FULL 5-condition degradation check (Phase 2) before training.")
        else:
            print(f"  ⚠  {abs(TOTAL_EXPECTED - grand_total)} frame mismatch.")
    print("=" * 62)