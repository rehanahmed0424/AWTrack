"""
AWTrack — prepare_lmot_real.py
Prepares LMOT-real sequences for Kaggle upload.
- Renames img_real_ns_isp → img1
- Updates seqinfo.ini (img1, imExt=.png)
- Output: D:/mot_research/LMOT-real-prepared/
Run: python scripts/prepare_lmot_real.py
"""

import os, shutil

LMOT_ROOT = r'D:\mot_research\LMOT-real'
OUT_ROOT  = r'D:\mot_research\LMOT-real-prepared'

os.makedirs(OUT_ROOT, exist_ok=True)

seqs = sorted(os.listdir(LMOT_ROOT))
print(f'Found {len(seqs)} sequences: {seqs}\n')

for seq in seqs:
    src = os.path.join(LMOT_ROOT, seq)
    dst = os.path.join(OUT_ROOT, seq)

    if not os.path.isdir(src):
        continue

    print(f'Processing {seq}...')

    # ── GT ───────────────────────────────────────────────────────────────────
    os.makedirs(f'{dst}/gt', exist_ok=True)
    gt_src = f'{src}/gt/gt.txt'
    if os.path.exists(gt_src):
        shutil.copy2(gt_src, f'{dst}/gt/gt.txt')
        print(f'  ✅ gt.txt copied')
    else:
        print(f'  ⚠️ gt.txt not found at {gt_src}')

    # ── Images → img1/ ───────────────────────────────────────────────────────
    img_src = f'{src}/img_real_ns_isp'
    img_dst = f'{dst}/img1'
    if not os.path.exists(img_src):
        # Fallback: check for img1 already
        img_src = f'{src}/img1'
    if os.path.exists(img_src):
        if os.path.exists(img_dst):
            shutil.rmtree(img_dst)
        shutil.copytree(img_src, img_dst)
        n_imgs = len([f for f in os.listdir(img_dst)
                      if f.endswith('.png') or f.endswith('.jpg')])
        print(f'  ✅ {n_imgs} images copied to img1/')
    else:
        print(f'  ⚠️ image folder not found in {src}')

    # ── seqinfo.ini ──────────────────────────────────────────────────────────
    seqinfo_src = f'{src}/seqinfo.ini'
    if os.path.exists(seqinfo_src):
        with open(seqinfo_src, 'r') as f:
            info = f.read()
        info = info.replace('img_real_ns_isp', 'img1')
        info = info.replace('imExt=.jpg', 'imExt=.png')
        if 'imExt' not in info:
            info = info.rstrip() + '\nimExt=.png\n'
        with open(f'{dst}/seqinfo.ini', 'w') as f:
            f.write(info)
        print(f'  ✅ seqinfo.ini updated')
    else:
        # Create a minimal one
        n_imgs = len(os.listdir(f'{dst}/img1')) if os.path.exists(f'{dst}/img1') else 0
        with open(f'{dst}/seqinfo.ini', 'w') as f:
            f.write(f'[Sequence]\nname={seq}\nlength={n_imgs}\n'
                    f'imWidth=1920\nimHeight=1080\nimExt=.png\nimDir=img1\n')
        print(f'  ✅ seqinfo.ini created (minimal)')

    print(f'  Done: {seq}')

print(f'\n✅ All sequences prepared.')
print(f'Upload this folder to Kaggle as dataset "lmot-real":')
print(f'  {OUT_ROOT}')
print(f'\nKaggle dataset name: lmot-real')
print(f'Add to notebook settings → Add data → lmot-real')