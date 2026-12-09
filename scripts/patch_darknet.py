#!/usr/bin/env python3
"""
patch_darknet.py  —  Cell 5f helper

Patches ByteTrack's darknet.py to call WeatherConditionModule and GeneralizedALD
inside CSPDarknet.forward(), and write _weather_logits, _weather_probs, _stage_feats
every forward pass.

Strategy (v2 — avoids the SyntaxError from v1):
  v1 used regex on the whole file and matched `x = self.darkN(...)` patterns that
  also appear inside __init__ as part of nn.Sequential(*self.make_group_layer(...))
  argument lists, corrupting those lines.

  v2 locates the forward() method boundary first, then operates only on that slice.
  The __init__ is never touched.

Run as Cell 5f in the notebook. Must run every Kaggle session.
"""

DARKNET_PATH = '/kaggle/working/ByteTrack/yolox/models/darknet.py'
SENTINEL     = '_weather_probs'


def patch_darknet(path: str = DARKNET_PATH) -> None:
    with open(path, 'r') as f:
        src = f.read()

    if SENTINEL in src:
        print("✅ Patch 5f: darknet.py already patched")
        return

    lines = src.splitlines(keepends=True)

    # ── Step 0: locate the CSPDarknet class boundary ───────────────────────────
    # CRITICAL: darknet.py contains TWO classes (Darknet and CSPDarknet) whose
    # forward() methods are textually IDENTICAL (same variable names, same
    # dark2/dark3/dark4/dark5 calls). A search for "def forward" + "dark2/dark3
    # in next 30 lines" cannot tell them apart, and `class Darknet` appears
    # BEFORE `class CSPDarknet` in the file — so an unscoped search silently
    # matches the wrong (unused) class every time. We scope everything below
    # to start only after the real CSPDarknet class begins.
    class_marker = 'class CSPDarknet(nn.Module):'
    class_start = None
    for i, line in enumerate(lines):
        if class_marker in line:
            class_start = i
            break
    if class_start is None:
        raise RuntimeError(
            f"patch_darknet: could not find '{class_marker}' in darknet.py.\n"
            "The ByteTrack version you cloned may differ. Check darknet.py manually."
        )

    # ── Step 1: find CSPDarknet.forward(), searching ONLY from class_start on ──
    forward_start = None   # line index of `def forward(self, x):`
    for i in range(class_start, len(lines)):
        line = lines[i]
        if 'def forward(self, x):' in line:
            body = ''.join(lines[i:i+30])
            if 'dark2' in body and 'dark3' in body:
                forward_start = i
                break

    if forward_start is None:
        raise RuntimeError(
            "patch_darknet: could not locate CSPDarknet.forward().\n"
            "The ByteTrack version you cloned may differ. Check darknet.py manually."
        )

    # ── Step 2: find the end of forward() ─────────────────────────────────────
    # Scan forward from forward_start; the method ends when we see a line at the
    # same or lesser indentation that starts a new def/class, or EOF.
    method_indent = len(lines[forward_start]) - len(lines[forward_start].lstrip())

    forward_end = len(lines)  # default: end of file
    for i in range(forward_start + 1, len(lines)):
        stripped = lines[i].lstrip()
        if not stripped or stripped.startswith('#'):
            continue
        indent = len(lines[i]) - len(stripped)
        if indent <= method_indent and (stripped.startswith('def ') or stripped.startswith('class ')):
            forward_end = i
            break

    # Work with just the forward() slice as a string
    forward_lines = lines[forward_start:forward_end]
    forward_src   = ''.join(forward_lines)

    # ── Step 3: verify the expected stage call pattern exists ─────────────────
    for stage in ['dark2', 'dark3', 'dark4', 'dark5']:
        if f'self.{stage}(' not in forward_src:
            raise RuntimeError(
                f"patch_darknet: 'self.{stage}(' not found in forward().\n"
                "The forward() body may use a different pattern. Check darknet.py."
            )

    # ── Step 4: AWTrack insertion blocks ──────────────────────────────────────
    # Each block is inserted as a complete replacement for the line
    # `        x = self.darkN(x)` → keep that line, append the AWTrack block after.
    #
    # We work line-by-line inside forward_src to avoid any regex ambiguity.

    INDENT = '        '  # 8 spaces — standard ByteTrack method body indent

    after_dark2 = (
        f"{INDENT}# ── AWTrack: WeatherConditionModule + ALD stage 2 ────────────────\n"
        f"{INDENT}self._stage_feats = {{}}  # reset each forward pass\n"
        f"{INDENT}if hasattr(self, 'cond_module') and self.cond_module is not None:\n"
        f"{INDENT}    _logits, _probs = self.cond_module(x)\n"
        f"{INDENT}    self._weather_logits = _logits\n"
        f"{INDENT}    self._weather_probs  = _probs\n"
        f"{INDENT}else:\n"
        f"{INDENT}    self._weather_logits = None\n"
        f"{INDENT}    self._weather_probs  = None\n"
        f"{INDENT}    _probs = None\n"
        f"{INDENT}if hasattr(self, 'ald_modules') and self.ald_modules is not None and '2' in self.ald_modules:\n"
        f"{INDENT}    x = self.ald_modules['2'](x, _probs)\n"
        f"{INDENT}self._stage_feats[2] = x\n"
        f"{INDENT}# ─────────────────────────────────────────────────────────────────\n"
    )

    after_dark3 = (
        f"{INDENT}# ── AWTrack: ALD stage 3 ────────────────────────────────────────\n"
        f"{INDENT}if hasattr(self, 'ald_modules') and self.ald_modules is not None and '3' in self.ald_modules:\n"
        f"{INDENT}    x = self.ald_modules['3'](x, self._weather_probs)\n"
        f"{INDENT}self._stage_feats[3] = x\n"
        f"{INDENT}# ─────────────────────────────────────────────────────────────────\n"
    )

    after_dark4 = (
        f"{INDENT}# ── AWTrack: ALD stage 4 ────────────────────────────────────────\n"
        f"{INDENT}if hasattr(self, 'ald_modules') and self.ald_modules is not None and '4' in self.ald_modules:\n"
        f"{INDENT}    x = self.ald_modules['4'](x, self._weather_probs)\n"
        f"{INDENT}self._stage_feats[4] = x\n"
        f"{INDENT}# ─────────────────────────────────────────────────────────────────\n"
    )

    after_dark5 = (
        f"{INDENT}# ── AWTrack: ALD stage 5 ────────────────────────────────────────\n"
        f"{INDENT}if hasattr(self, 'ald_modules') and self.ald_modules is not None and '5' in self.ald_modules:\n"
        f"{INDENT}    x = self.ald_modules['5'](x, self._weather_probs)\n"
        f"{INDENT}self._stage_feats[5] = x\n"
        f"{INDENT}# ─────────────────────────────────────────────────────────────────\n"
    )

    insertions = {
        'dark2': after_dark2,
        'dark3': after_dark3,
        'dark4': after_dark4,
        'dark5': after_dark5,
    }

    # ── Step 5: insert line-by-line ────────────────────────────────────────────
    # For each darkN, find the FIRST line in forward() that contains
    # `self.darkN(` as a complete assignment `x = self.darkN(x)`.
    # We match stripped content to avoid indent confusion.

    new_forward_lines = []
    already_inserted  = set()

    for line in forward_lines:
        new_forward_lines.append(line)
        stripped = line.strip()
        for stage, block in insertions.items():
            if stage in already_inserted:
                continue
            # Match the assignment form: x = self.darkN(x) or x = self.darkN(x, ...)
            # Strip to avoid leading-space differences
            if stripped.startswith(f'x = self.{stage}(') or stripped.startswith(f'x=self.{stage}('):
                new_forward_lines.append(block)
                already_inserted.add(stage)
                break

    if len(already_inserted) != 4:
        missing = set(insertions) - already_inserted
        raise RuntimeError(
            f"patch_darknet: could not insert after stages {missing}.\n"
            "The forward() body may assign the result differently (e.g. 'outputs[x] = self.darkN(x)').\n"
            "Check darknet.py forward() and adjust the pattern."
        )

    # ── Step 6: also add state attribute init to CSPDarknet.__init__ ──────────
    # Anchor on `super().__init__()` instead of `self.dark5 = ...` — the latter
    # is a MULTI-LINE statement (nn.Sequential(...) spanning several lines), so
    # inserting after "the first newline following the text 'self.dark5'" lands
    # inside the open parenthesis and breaks syntax. super().__init__() is
    # always a clean single-line statement near the top of __init__, and it's
    # searched for only within the CSPDarknet-scoped region.

    init_block = (
        f"\n{INDENT}# AWTrack state — written by forward() when modules are attached\n"
        f"{INDENT}self._weather_logits = None\n"
        f"{INDENT}self._weather_probs  = None\n"
        f"{INDENT}self._stage_feats    = {{}}\n"
    )

    pre_forward = lines[:forward_start]
    pre_src     = ''.join(pre_forward)

    # CRITICAL: search only within the CSPDarknet-scoped region (class_start
    # onward) — never the full file prefix, which still contains all of the
    # unrelated `Darknet` class.
    class_prefix_len = len(''.join(lines[:class_start]))
    scoped_src = pre_src[class_prefix_len:]

    anchor_pos_scoped = scoped_src.find('super().__init__()')
    if anchor_pos_scoped == -1:
        raise RuntimeError(
            "patch_darknet: 'super().__init__()' not found in CSPDarknet's __init__.\n"
            "Cannot insert AWTrack state attribute initialisation."
        )
    anchor_pos = class_prefix_len + anchor_pos_scoped
    eol = pre_src.find('\n', anchor_pos)
    if eol == -1:
        eol = len(pre_src)
    pre_src = pre_src[:eol+1] + init_block + pre_src[eol+1:]
    print("✅ Patch 5f-1: AWTrack state attributes added to CSPDarknet.__init__ (scoped correctly, single-line anchor)")

    # ── Step 7: reassemble and write ──────────────────────────────────────────
    post_forward = lines[forward_end:]
    new_src = pre_src + ''.join(new_forward_lines) + ''.join(post_forward)

    with open(path, 'w') as f:
        f.write(new_src)

    # ── Step 8: syntax check ──────────────────────────────────────────────────
    import py_compile, tempfile, shutil
    tmp = path + '.syntaxcheck.py'
    shutil.copy(path, tmp)
    try:
        py_compile.compile(tmp, doraise=True)
    except py_compile.PyCompileError as e:
        # Restore original to avoid leaving a broken file
        with open(path, 'w') as f:
            f.write(src)
        import os
        os.remove(tmp)
        raise RuntimeError(
            f"patch_darknet: syntax check FAILED after patching.\n{e}\n"
            "Original darknet.py has been restored. Report this error."
        )
    import os
    os.remove(tmp)
    print("✅ Patch 5f-2: Syntax check passed")

    # ── Step 9: verify sentinels ──────────────────────────────────────────────
    with open(path) as f:
        verify = f.read()

    assert '_weather_probs'  in verify, "❌ sentinel _weather_probs missing after write"
    assert '_stage_feats[2]' in verify, "❌ sentinel _stage_feats[2] missing after write"
    assert '_stage_feats[5]' in verify, "❌ sentinel _stage_feats[5] missing after write"
    assert 'cond_module'     in verify, "❌ cond_module call missing after write"
    assert 'ald_modules'     in verify, "❌ ald_modules call missing after write"

    # CRITICAL: also verify the sentinels are specifically within CSPDarknet,
    # not merely present somewhere in the file (which is what let the wrong
    # class get silently patched before). Isolate the CSPDarknet class body
    # (from its class line to the next top-level 'class ' or EOF) and re-check
    # there.
    csp_idx = verify.find('class CSPDarknet(nn.Module):')
    assert csp_idx != -1, "❌ 'class CSPDarknet' not found for scoped verification"
    next_class_idx = verify.find('\nclass ', csp_idx + 1)
    csp_body = verify[csp_idx:] if next_class_idx == -1 else verify[csp_idx:next_class_idx]

    assert 'cond_module' in csp_body, (
        "❌ CRITICAL: cond_module found in file but NOT inside CSPDarknet class body.\n"
        "   The patch landed in the wrong class (likely `Darknet`). Do not train."
    )
    assert '_stage_feats[5]' in csp_body, (
        "❌ CRITICAL: _stage_feats[5] found in file but NOT inside CSPDarknet class body.\n"
        "   The patch landed in the wrong class (likely `Darknet`). Do not train."
    )
    print("✅ Patch 5f-4: Sentinels confirmed INSIDE CSPDarknet specifically (not the unused Darknet class)")

    print("✅ Patch 5f-3: All sentinels verified in patched darknet.py")
    for stage in ['dark2', 'dark3', 'dark4', 'dark5']:
        print(f"   Inserted after {stage} ✓")


if __name__ == '__main__':
    patch_darknet()
    print("\n🟢 Cell 5f COMPLETE — darknet.py executes WCM + ALD in forward()")
