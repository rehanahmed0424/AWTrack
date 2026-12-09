"""
AWTrack — darknet_integration.py
Patches YOLOX/yolox/models/darknet.py in-place to call AWTrack modules
at the correct stage positions.

Run ONCE after cloning YOLOX:
    cd D:\mot_research
    conda activate mot_project
    python scripts\darknet_integration.py

This script:
  1. Backs up the original darknet.py to darknet.py.bak
  2. Inserts Module A (WeatherConditionModule) call after Stage 2
  3. Inserts Module B (GeneralizedALD) calls at Stages 2-5
  4. Adds optional DSL feature collection hooks

Safe to re-run — checks if already patched before modifying.
"""

import os
import shutil
import sys

YOLOX_ROOT   = r"D:\mot_research\YOLOX"
DARKNET_PATH = os.path.join(YOLOX_ROOT, "yolox", "models", "darknet.py")
BACKUP_PATH  = DARKNET_PATH + ".bak"


def check_already_patched(content):
    return "AWTrack" in content or "cond_module" in content


def patch_darknet(content):
    """
    Insert AWTrack module calls into CSPDarknet.forward().

    Target location in CSPDarknet.forward():
    The standard YOLOX CSPDarknet forward method iterates through
    self.dark2, self.dark3, self.dark4, self.dark5.

    We wrap each stage call to:
      1. After dark2: call WeatherConditionModule if it exists
      2. After dark2–dark5: call GeneralizedALD if it exists
      3. Collect feature maps for DSL if training
    """

    # ── Patch dark2 call ──────────────────────────────────────────────────
    # Original:
    old_dark2 = "        x = self.dark2(x)"
    # Patched:
    new_dark2 = '''        x = self.dark2(x)
        # AWTrack Module A — WeatherConditionModule
        _weather_logits, _weather_probs = None, None
        if hasattr(self, 'cond_module') and self.cond_module is not None:
            _weather_logits, _weather_probs = self.cond_module(x)
            self._weather_probs = _weather_probs  # store for ALD gating
        # AWTrack Module B — GeneralizedALD at Stage 2
        if hasattr(self, 'ald_modules') and self.ald_modules is not None:
            x = self.ald_modules['2'](x, getattr(self, '_weather_probs', None))
        # DSL: store stage 2 features
        self._stage_feats = getattr(self, '_stage_feats', {})
        self._stage_feats[2] = x'''

    if old_dark2 not in content:
        print("  WARNING: Could not find 'x = self.dark2(x)' in darknet.py")
        print("  Your YOLOX version may differ. Apply patch manually.")
        print("  See integration_notes below for the exact lines to add.")
        return content

    content = content.replace(old_dark2, new_dark2, 1)

    # ── Patch dark3 call ──────────────────────────────────────────────────
    old_dark3 = "        x = self.dark3(x)"
    new_dark3 = '''        x = self.dark3(x)
        # AWTrack Module B — GeneralizedALD at Stage 3
        if hasattr(self, 'ald_modules') and self.ald_modules is not None:
            x = self.ald_modules['3'](x, getattr(self, '_weather_probs', None))
        self._stage_feats[3] = x'''
    content = content.replace(old_dark3, new_dark3, 1)

    # ── Patch dark4 call ──────────────────────────────────────────────────
    old_dark4 = "        x = self.dark4(x)"
    new_dark4 = '''        x = self.dark4(x)
        # AWTrack Module B — GeneralizedALD at Stage 4
        if hasattr(self, 'ald_modules') and self.ald_modules is not None:
            x = self.ald_modules['4'](x, getattr(self, '_weather_probs', None))
        self._stage_feats[4] = x'''
    content = content.replace(old_dark4, new_dark4, 1)

    # ── Patch dark5 call ──────────────────────────────────────────────────
    old_dark5 = "        x = self.dark5(x)"
    new_dark5 = '''        x = self.dark5(x)
        # AWTrack Module B — GeneralizedALD at Stage 5
        if hasattr(self, 'ald_modules') and self.ald_modules is not None:
            x = self.ald_modules['5'](x, getattr(self, '_weather_probs', None))
        self._stage_feats[5] = x'''
    content = content.replace(old_dark5, new_dark5, 1)

    return content


def main():
    print("\n" + "="*60)
    print("  AWTrack — darknet.py Integration Patcher")
    print("="*60)

    # Check file exists
    if not os.path.isfile(DARKNET_PATH):
        print(f"\n  ERROR: darknet.py not found at {DARKNET_PATH}")
        print("  Clone YOLOX first:")
        print("  git clone https://github.com/Megvii-BaseDetection/YOLOX.git")
        sys.exit(1)

    with open(DARKNET_PATH, "r", encoding="utf-8") as f:
        content = f.read()

    # Check if already patched
    if check_already_patched(content):
        print("\n  darknet.py is already patched (AWTrack markers found).")
        print("  Nothing to do.")
        sys.exit(0)

    # Create backup
    shutil.copy2(DARKNET_PATH, BACKUP_PATH)
    print(f"\n  Backup created: {BACKUP_PATH}")

    # Apply patch
    patched = patch_darknet(content)

    if patched == content:
        print("\n  WARNING: No changes were made.")
        print("  The expected target strings were not found in darknet.py.")
        print("  Your YOLOX version may use different stage variable names.")
        print("\n  Manual integration guide:")
        print_manual_guide()
        sys.exit(1)

    # Write patched file
    with open(DARKNET_PATH, "w", encoding="utf-8") as f:
        f.write(patched)

    print("\n  Patch applied successfully!")
    print(f"  Modified: {DARKNET_PATH}")
    print("\n  Changes made:")
    print("    ✓ Module A (WeatherConditionModule) called after Stage 2")
    print("    ✓ Module B (GeneralizedALD) called after Stages 2, 3, 4, 5")
    print("    ✓ Stage feature maps stored in self._stage_feats")
    print("\n  Next: verify the patch didn't break YOLOX")
    print("  cd D:\\mot_research\\YOLOX")
    print("  python -c \"from yolox.models import YOLOX; print('OK')\"")
    print()


def print_manual_guide():
    print("""
    ─────────────────────────────────────────────────────
    MANUAL INTEGRATION — What to add to darknet.py
    ─────────────────────────────────────────────────────
    In CSPDarknet.forward(), find each stage call and add:

    AFTER x = self.dark2(x):
        if hasattr(self, 'cond_module') and self.cond_module is not None:
            _, self._weather_probs = self.cond_module(x)
        if hasattr(self, 'ald_modules') and self.ald_modules is not None:
            x = self.ald_modules['2'](x, getattr(self, '_weather_probs', None))

    AFTER x = self.dark3(x):
        if hasattr(self, 'ald_modules') and self.ald_modules is not None:
            x = self.ald_modules['3'](x, getattr(self, '_weather_probs', None))

    AFTER x = self.dark4(x):
        if hasattr(self, 'ald_modules') and self.ald_modules is not None:
            x = self.ald_modules['4'](x, getattr(self, '_weather_probs', None))

    AFTER x = self.dark5(x):
        if hasattr(self, 'ald_modules') and self.ald_modules is not None:
            x = self.ald_modules['5'](x, getattr(self, '_weather_probs', None))
    ─────────────────────────────────────────────────────
    """)


if __name__ == "__main__":
    main()
