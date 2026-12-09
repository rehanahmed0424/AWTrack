"""
AWTrack — setup_environment.py
Checks all required packages are installed and prints install
commands for anything missing. Run this after creating the conda env.

Run: python scripts\setup_environment.py
"""

import sys
import subprocess

REQUIRED = [
    # (import_name, pip_name, min_version_str)
    ("torch",           "torch torchvision",                    "2.0"),
    ("cv2",             "opencv-python",                        "4.5"),
    ("albumentations",  "albumentations",                       "1.3"),
    ("numpy",           "numpy",                                "1.21"),
    ("tqdm",            "tqdm",                                 "4.60"),
    ("PIL",             "Pillow",                               "9.0"),
    ("wandb",           "wandb",                                "0.15"),
    ("trackeval",       "git+https://github.com/JonathonLuiten/TrackEval.git", None),
]

def check_package(import_name, pip_name, min_ver):
    try:
        mod = __import__(import_name)
        ver = getattr(mod, "__version__", "unknown")
        print(f"  \033[92m✓\033[0m  {import_name:<20}  version {ver}")
        return True
    except ImportError:
        print(f"  \033[91m✗\033[0m  {import_name:<20}  NOT INSTALLED")
        print(f"       → pip install {pip_name}")
        return False

def check_cuda():
    try:
        import torch
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory // (1024**3)
            print(f"  \033[92m✓\033[0m  CUDA available: {gpu} ({vram} GB VRAM)")
            if vram < 8:
                print(f"  \033[93m⚠\033[0m  VRAM < 8 GB — use batch size 2 and --fp16")
        else:
            print("  \033[93m⚠\033[0m  CUDA not available — training will use CPU (very slow)")
            print("       Consider Google Colab Pro or Vast.ai for training")
    except ImportError:
        pass

def check_git_repos():
    import os
    BASE = r"D:\mot_research"
    repos = [
        ("ByteTrack", "ByteTrack", "git clone https://github.com/ifzhang/ByteTrack.git"),
        ("YOLOX",     "YOLOX",     "git clone https://github.com/Megvii-BaseDetection/YOLOX.git"),
        ("IntoTheFog_MOT17", "IntoTheFog_MOT17",
         "git clone https://github.com/nadezola/IntoTheFog_MOT17.git"),
    ]
    print("\n[2] Git repositories")
    for name, folder, clone_cmd in repos:
        path = os.path.join(BASE, folder)
        if os.path.isdir(path):
            print(f"  \033[92m✓\033[0m  {name}")
        else:
            print(f"  \033[91m✗\033[0m  {name}  NOT FOUND")
            print(f"       → cd D:\\mot_research && {clone_cmd}")

def main():
    print("\n" + "="*60)
    print("  AWTrack — Environment Setup Check")
    print(f"  Python: {sys.version.split()[0]}")
    print("="*60)

    print("\n[1] Python packages")
    missing = []
    for import_name, pip_name, min_ver in REQUIRED:
        ok = check_package(import_name, pip_name, min_ver)
        if not ok:
            missing.append(pip_name)

    check_git_repos()

    print("\n[3] CUDA / GPU")
    check_cuda()

    print("\n" + "="*60)
    if missing:
        print(f"  {len(missing)} package(s) missing. Install with:")
        print(f"  pip install {' '.join(p for p in missing if 'git+' not in p)}")
        for p in missing:
            if 'git+' in p:
                print(f"  pip install {p}")
    else:
        print("  \033[92mAll packages installed.\033[0m")
        print("  Run Script 0 next:")
        print("  python scripts\\check_folder_structure.py")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
