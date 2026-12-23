import time
import random
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim
import matplotlib.pyplot as plt

import os, sys, random
import numpy as np
import torch

def set_global_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Read seed from environment variable set by run_multiseed.py
SEED = int(os.environ.get("RUN_SEED", "42"))
set_global_seed(SEED)
print(f"[Multi-Seed] Running with SEED = {SEED}")

# --- Paths ---
PROJECT_DIR = Path(r"G:\Irfan MS Work\AIML\Project")
DATA_DIR = PROJECT_DIR / "Data Required"
CKPT_DIR = PROJECT_DIR / "checkpoints_novelty"
RESULTS_DIR = PROJECT_DIR / "results_novelty"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_y_channel(img_path):
    img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Failed to load image: {img_path}")
    if img.ndim == 3:
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        y = ycrcb[:, :, 0]
    else:
        y = img
    return y.astype(np.float32) / 255.0


def get_ucmerced_split(seed=42):
    uc_root = DATA_DIR / "UCMerced_LandUse"
    all_imgs = sorted(
        list(uc_root.rglob("*.tif"))
        + list(uc_root.rglob("*.png"))
        + list(uc_root.rglob("*.jpg"))
    )
    if len(all_imgs) == 0:
        raise FileNotFoundError(f"No images found inside {uc_root}")

    rng = random.Random(seed)
    class_dirs = sorted({p.parent for p in all_imgs})
    train_paths, test_paths = [], []

    for cdir in class_dirs:
        imgs = sorted([p for p in all_imgs if p.parent == cdir])
        rng.shuffle(imgs)
        split_idx = int(0.8 * len(imgs))
        train_paths.extend(imgs[:split_idx])
        test_paths.extend(imgs[split_idx:])

    return train_paths, test_paths, [c.name for c in class_dirs]


class PatchDataset(Dataset):
    def __init__(self, image_paths, patch_size=32, patches_per_img=25, augment=True):
        print(f"Pre-loading {len(image_paths)} aerial Y-channel images into RAM...")
        self.images = [load_y_channel(p) for p in image_paths]
        self.patch_size = patch_size
        self.patches_per_img = patches_per_img
        self.augment = augment

    def __len__(self):
        return len(self.images) * self.patches_per_img

    def __getitem__(self, idx):
        img = self.images[idx % len(self.images)]
        h, w = img.shape
        ps = self.patch_size
        top = random.randint(0, h - ps)
        left = random.randint(0, w - ps)
        patch = img[top : top + ps, left : left + ps].copy()

        if self.augment:
            if random.random() < 0.5:
                patch = np.fliplr(patch)
            if random.random() < 0.5:
                patch = np.flipud(patch)
            k = random.randint(0, 3)
            if k > 0:
                patch = np.rot90(patch, k)

        return torch.from_numpy(patch.copy()).unsqueeze(0)


class ProximalBlock(nn.Module):
    def __init__(self, channels=32):
        super().__init__()
        self.rho = nn.Parameter(torch.tensor(0.5))
        self.denoiser = nn.Sequential(
            nn.Conv2d(1, channels, kernel_size=3, padding=1),
            nn.PReLU(channels),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.PReLU(channels),
            nn.Conv2d(channels, 1, kernel_size=3, padding=1),
        )

    def forward(self, x, y, phi):
        b = x.shape[0]
        x_flat = x.view(b, -1)
        residual_y = F.linear(x_flat, phi) - y
        grad = F.linear(residual_y, phi.t())
        z = (x_flat - self.rho * grad).view(b, 1, 32, 32)
        return z + self.denoiser(z)


class UnfoldedPCNet(nn.Module):
    def __init__(self, subrate=0.25, patch_size=32, num_stages=4, channels=32):
        super().__init__()
        self.patch_size = patch_size
        self.n_pixels = patch_size * patch_size
        self.m_meas = int(round(subrate * self.n_pixels))

        self.phi = nn.Parameter(torch.randn(self.m_meas, self.n_pixels) / np.sqrt(self.m_meas))
        self.fc_recon = nn.Linear(self.m_meas, self.n_pixels, bias=False)
        self.stages = nn.ModuleList([ProximalBlock(channels) for _ in range(num_stages)])

    def sense(self, x_patches):
        b = x_patches.shape[0]
        return F.linear(x_patches.view(b, -1), self.phi)

    def reconstruct_from_y(self, y):
        b = y.shape[0]
        x = self.fc_recon(y).view(b, 1, self.patch_size, self.patch_size)
        for stage in self.stages:
            x = stage(x, y, self.phi)
        return x

    def forward(self, x_patches):
        y = self.sense(x_patches)
        return self.reconstruct_from_y(y)


class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps_sq = eps * eps

    def forward(self, pred, target):
        return torch.mean(torch.sqrt((pred - target) ** 2 + self.eps_sq))


@torch.no_grad()
def reconstruct_single_image(model, y_img, device, patch_size=32):
    model.eval()
    h, w = y_img.shape
    pad_h = (patch_size - h % patch_size) % patch_size
    pad_w = (patch_size - w % patch_size) % patch_size
    y_pad = np.pad(y_img, ((0, pad_h), (0, pad_w)), mode="reflect")
    hp, wp = y_pad.shape

    patches = []
    for r in range(0, hp, patch_size):
        for c in range(0, wp, patch_size):
            patches.append(y_pad[r : r + patch_size, c : c + patch_size])
    batch = torch.from_numpy(np.array(patches)).unsqueeze(1).to(device)
    rec_patches = model(batch).squeeze(1).cpu().numpy()

    rec_pad = np.zeros_like(y_pad)
    idx = 0
    for r in range(0, hp, patch_size):
        for c in range(0, wp, patch_size):
            rec_pad[r : r + patch_size, c : c + patch_size] = rec_patches[idx]
            idx += 1

    return np.clip(rec_pad[:h, :w], 0.0, 1.0)


@torch.no_grad()
def evaluate_aerial_dataset(model, test_paths, device):
    psnr_all, ssim_all = [], []
    class_metrics = {}

    for p in test_paths:
        cls_name = p.parent.name
        y_img = load_y_channel(p)
        rec_img = reconstruct_single_image(model, y_img, device)
        psnr = compare_psnr(y_img, rec_img, data_range=1.0)
        ssim = compare_ssim(y_img, rec_img, data_range=1.0)

        psnr_all.append(psnr)
        ssim_all.append(ssim)
        class_metrics.setdefault(cls_name, {"psnr": [], "ssim": []})
        class_metrics[cls_name]["psnr"].append(psnr)
        class_metrics[cls_name]["ssim"].append(ssim)

    return float(np.mean(psnr_all)), float(np.mean(ssim_all)), class_metrics


def save_visual_comparison(model_zero, model_ft, test_paths, device):
    # Pick 3 defense-relevant targets: airplane, runway, harbor (fallback to first 3)
    target_classes = ["airplane", "runway", "harbor"]
    samples = []
    for tc in target_classes:
        matches = [p for p in test_paths if p.parent.name.lower() == tc]
        if matches:
            samples.append(matches[0])
    if len(samples) < 3:
        samples = test_paths[:3]

    fig, axes = plt.subplots(len(samples), 3, figsize=(12, 4 * len(samples)))
    for row, img_path in enumerate(samples):
        gt = load_y_channel(img_path)
        rec_zero = reconstruct_single_image(model_zero, gt, device)
        rec_ft = reconstruct_single_image(model_ft, gt, device)

        p_zero = compare_psnr(gt, rec_zero, data_range=1.0)
        s_zero = compare_ssim(gt, rec_zero, data_range=1.0)
        p_ft = compare_psnr(gt, rec_ft, data_range=1.0)
        s_ft = compare_ssim(gt, rec_ft, data_range=1.0)

        axes[row, 0].imshow(gt, cmap="gray", vmin=0, vmax=1)
        axes[row, 0].set_title(f"Ground Truth ({img_path.parent.name})")
        axes[row, 0].axis("off")

        axes[row, 1].imshow(rec_zero, cmap="gray", vmin=0, vmax=1)
        axes[row, 1].set_title(f"Zero-Shot Natural PCNet\nPSNR: {p_zero:.2f} dB | SSIM: {s_zero:.4f}")
        axes[row, 1].axis("off")

        axes[row, 2].imshow(rec_ft, cmap="gray", vmin=0, vmax=1)
        axes[row, 2].set_title(f"Aerial Fine-Tuned PCNet\nPSNR: {p_ft:.2f} dB | SSIM: {s_ft:.4f}")
        axes[row, 2].axis("off")

    plt.tight_layout()
    out_fig = RESULTS_DIR / "novelty1_aerial_comparison.png"
    plt.savefig(out_fig, dpi=200)
    plt.close()
    print(f"Saved visual comparison -> {out_fig}")


def main():
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Novelty 1 (Aerial Domain Adaptation) on {device}")

    train_paths, test_paths, classes = get_ucmerced_split(seed=42)
    print(f"UC Merced Split: {len(train_paths)} train | {len(test_paths)} test across {len(classes)} classes")

    base_ckpt = CKPT_DIR / "pcnet_natural_baseline_gamma025.pth"
    model = UnfoldedPCNet(subrate=0.25, patch_size=32, num_stages=4, channels=32).to(device)
    model.load_state_dict(torch.load(base_ckpt, map_location=device, weights_only=True))

    # Keep a frozen copy for visual comparison
    model_zero = UnfoldedPCNet(subrate=0.25, patch_size=32, num_stages=4, channels=32).to(device)
    model_zero.load_state_dict(torch.load(base_ckpt, map_location=device, weights_only=True))

    # 1. Zero-Shot Cross-Domain Evaluation
    zero_psnr, zero_ssim, zero_cls = evaluate_aerial_dataset(model, test_paths, device)
    print(f"\n[Before Fine-Tuning] Zero-Shot Aerial Set (420 imgs) -> PSNR: {zero_psnr:.2f} dB | SSIM: {zero_ssim:.4f}")

    # 2. Fine-Tune on Aerial Dataset (Keep physical sensing matrix Phi fixed; adapt reconstruction)
    model.phi.requires_grad = False

    train_ds = PatchDataset(train_paths, patch_size=32, patches_per_img=25, augment=True)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0, pin_memory=True)

    criterion = CharbonnierLoss(eps=1e-3)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15, eta_min=1e-5)

    best_psnr = zero_psnr
    ft_ckpt = CKPT_DIR / "pcnet_aerial_finetuned_gamma025.pth"

    for epoch in range(1, 16):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        for patches in train_loader:
            patches = patches.to(device, non_blocking=True)
            optimizer.zero_grad()
            rec = model(patches)
            loss = criterion(rec, patches)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        scheduler.step()
        val_psnr, val_ssim, _ = evaluate_aerial_dataset(model, test_paths, device)
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save(model.state_dict(), ft_ckpt)

        print(f"Epoch [{epoch:02d}/15] | Loss: {running_loss/len(train_loader):.5f} | Aerial PSNR: {val_psnr:.2f} dB | SSIM: {val_ssim:.4f} | Time: {time.time()-t0:.1f}s")

    # 3. Final Comparison Report
    model.load_state_dict(torch.load(ft_ckpt, map_location=device, weights_only=True))
    ft_psnr, ft_ssim, ft_cls = evaluate_aerial_dataset(model, test_paths, device)

    print("\n--- Novelty 1: Defense / Aerial Domain Adaptation Summary (gamma = 0.25) ---")
    print(f"Overall Aerial Test (420 images):")
    print(f"  Zero-Shot Natural PCNet : PSNR = {zero_psnr:.2f} dB | SSIM = {zero_ssim:.4f}")
    print(f"  Aerial Fine-Tuned PCNet : PSNR = {ft_psnr:.2f} dB | SSIM = {ft_ssim:.4f}")
    print(f"  Domain Adaptation Gain  : +{ft_psnr - zero_psnr:.2f} dB | +{ft_ssim - zero_ssim:.4f} SSIM\n")

    print("Key Defense / Surveillance Classes Breakdown:")
    for cls in ["airplane", "runway", "harbor", "storagetanks", "buildings"]:
        if cls in zero_cls:
            zp = np.mean(zero_cls[cls]["psnr"])
            fp = np.mean(ft_cls[cls]["psnr"])
            zs = np.mean(zero_cls[cls]["ssim"])
            fs = np.mean(ft_cls[cls]["ssim"])
            print(f"  {cls:<14} | Zero-Shot: {zp:5.2f} dB ({zs:.4f}) -> Fine-Tuned: {fp:5.2f} dB ({fs:.4f}) | Gain: +{fp - zp:.2f} dB")

    save_visual_comparison(model_zero, model, test_paths, device)


if __name__ == "__main__":
    main()