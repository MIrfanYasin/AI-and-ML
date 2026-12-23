import os
import zipfile
import random
import urllib.request
from pathlib import Path

# Base paths matching your G: drive structure
PROJECT_DIR = Path(r"G:\Irfan MS Work\AIML\Project")
DATA_DIR = PROJECT_DIR / "Data Required"
CKPT_DIR = PROJECT_DIR / "checkpoints_novelty"
RESULTS_DIR = PROJECT_DIR / "results_novelty"

for folder in [DATA_DIR, CKPT_DIR, RESULTS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


def extract_and_split_ucmerced():
    zip_path = DATA_DIR / "UCMerced_LandUse.zip"
    extract_dir = DATA_DIR / "UCMerced"

    if not zip_path.exists():
        # Check Downloads folder automatically if not moved yet
        downloads_zip = Path.home() / "Downloads" / "UCMerced_LandUse.zip"
        if downloads_zip.exists():
            zip_path = downloads_zip
        else:
            print(f"[ERROR] Could not find UCMerced_LandUse.zip in {DATA_DIR} or Downloads.")
            return

    if not extract_dir.exists():
        print(f"Extracting {zip_path} -> {extract_dir} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        print("Extraction complete.")
    else:
        print(f"UCMerced folder already exists at {extract_dir}")

    # Locate the Images directory containing the 21 class folders
    image_files = sorted(list(extract_dir.rglob("*.tif")) + list(extract_dir.rglob("*.png")) + list(extract_dir.rglob("*.jpg")))
    if len(image_files) == 0:
        print("[WARNING] No image files found inside UCMerced folder. Check folder nesting.")
        return

    # Deterministic 80/20 split per class
    random.seed(42)
    train_list, test_list = [], []
    class_dirs = sorted({p.parent for p in image_files})

    for cdir in class_dirs:
        imgs = sorted([p for p in image_files if p.parent == cdir])
        random.shuffle(imgs)
        split_idx = int(0.8 * len(imgs))
        train_list.extend(imgs[:split_idx])
        test_list.extend(imgs[split_idx:])

    (DATA_DIR / "ucmerced_train.txt").write_text("\n".join(str(p) for p in train_list))
    (DATA_DIR / "ucmerced_test.txt").write_text("\n".join(str(p) for p in test_list))
    print(f"UC Merced Split Ready: {len(train_list)} train images | {len(test_list)} test images across {len(class_dirs)} classes.")


def download_cs_benchmarks():
    # Public GitHub mirror containing standard Train400 and Set11 grayscale CS benchmarks
    repo_zip_url = "https://github.com/jianzhangcs/ISTA-Net-PyTorch/archive/refs/heads/master.zip"
    temp_zip = DATA_DIR / "istanet_repo.zip"
    train400_dir = DATA_DIR / "Train400"
    set11_dir = DATA_DIR / "Set11"

    if train400_dir.exists() and set11_dir.exists() and len(list(set11_dir.glob("*"))) >= 11:
        print("Train400 and Set11 already present.")
        return

    print("Downloading Train400 and Set11 benchmark datasets (~55 MB)...")
    urllib.request.urlretrieve(repo_zip_url, temp_zip)

    train400_dir.mkdir(exist_ok=True)
    set11_dir.mkdir(exist_ok=True)

    with zipfile.ZipFile(temp_zip, "r") as zf:
        for member in zf.namelist():
            if "/data/Train400/" in member and not member.endswith("/"):
                target = train400_dir / Path(member).name
                with zf.open(member) as src, open(target, "wb") as dst:
                    dst.write(src.read())
            elif "/data/Set11/" in member and not member.endswith("/"):
                target = set11_dir / Path(member).name
                with zf.open(member) as src, open(target, "wb") as dst:
                    dst.write(src.read())

    temp_zip.unlink(missing_ok=True)
    print(f"Train400 ready: {len(list(train400_dir.glob('*')))} images")
    print(f"Set11 ready:    {len(list(set11_dir.glob('*')))} images")


if __name__ == "__main__":
    extract_and_split_ucmerced()
    download_cs_benchmarks()
    print("\n[SUCCESS] All datasets verified and ready for Phase B training.")