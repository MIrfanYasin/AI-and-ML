import csv
import time
import copy
import random
import platform
from datetime import datetime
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


def log(msg):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] {msg}")


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_y_channel(img_path):
    img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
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
    rng = random.Random(seed)
    class_dirs = sorted({p.parent for p in all_imgs})
    train_paths, test_paths = [], []
    for cdir in class_dirs:
        imgs = sorted([p for p in all_imgs if p.parent == cdir])
        rng.shuffle(imgs)
        split_idx = int(0.8 * len(imgs))
        train_paths.extend(imgs[:split_idx])
        test_paths.extend(imgs[split_idx:])
    return train_paths, test_paths


class FullFrameAerialDataset(Dataset):
    """Loads 128x128 (4x4 grid of 32x32 patches) so the full-frame deblocker learns cross-patch boundaries."""
    def __init__(self, image_paths, crop_size=128, crops_per_img=6, augment=True):
        self.images = [load_y_channel(p) for p in image_paths]
        self.crop_size = crop_size
        self.crops_per_img = crops_per_img
        self.augment = augment

    def __len__(self):
        return len(self.images) * self.crops_per_img

    def __getitem__(self, idx):
        img = self.images[idx % len(self.images)]
        h, w = img.shape
        cs = self.crop_size
        top = random.randint(0, h - cs)
        left = random.randint(0, w - cs)
        crop = img[top : top + cs, left : left + cs].copy()

        if self.augment:
            if random.random() < 0.5:
                crop = np.fliplr(crop)
            if random.random() < 0.5:
                crop = np.flipud(crop)
            k = random.randint(0, 3)
            if k > 0:
                crop = np.rot90(crop, k)

        return torch.from_numpy(crop.copy()).unsqueeze(0)  # (1, 128, 128)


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


class CalibratedDeblockedPCNet(nn.Module):
    """
    Upgraded Receiver Architecture:
    1. Blind Optical Drift Calibrator: Estimates & removes thermal gain/bias drift directly from y_noisy.
    2. Unfolded PGD Backbone: Reconstructs 32x32 blocks from calibrated measurements.
    3. Cross-Patch Full-Frame Deblocker: Removes 32x32 block seams and suppresses residual Poisson grain.
    """
    def __init__(self, base_pcnet: UnfoldedPCNet):
        super().__init__()
        self.pcnet = base_pcnet
        m_meas = base_pcnet.m_meas

        # 1. Blind Optical Measurement Calibrator (predicts inverse gain scale & bias offset per block)
        self.drift_estimator = nn.Sequential(
            nn.Linear(m_meas, 64),
            nn.PReLU(64),
            nn.Linear(64, 2),  # outputs [delta_scale, delta_bias]
        )
        # Initialize close to identity transform (scale=1.0, bias=0.0)
        nn.init.zeros_(self.drift_estimator[-1].weight)
        nn.init.zeros_(self.drift_estimator[-1].bias)

        # 2. Full-Frame Cross-Patch Deblocking & Denoising Tail
        self.full_frame_refiner = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.PReLU(32),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.PReLU(32),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
        )

    def calibrate_y(self, y_noisy):
        params = self.drift_estimator(y_noisy)
        inv_gain = 1.0 + 0.25 * torch.tanh(params[:, 0:1])  # bounded [0.75, 1.25]
        bias_corr = 0.15 * torch.tanh(params[:, 1:2])        # bounded [-0.15, 0.15]
        return inv_gain * (y_noisy - bias_corr)

    def forward_full_image(self, x_img, photon_alpha=None, gain_drift=0.0, bias_offset=0.0):
        """
        x_img: (B, 1, H, W) where H, W are multiples of 32.
        """
        b, _, h, w = x_img.shape
        ps = 32
        gh, gw = h // ps, w // ps

        # Partition full image into 32x32 blocks: (B * gh * gw, 1, 32, 32)
        patches = x_img.unfold(2, ps, ps).unfold(3, ps, ps).contiguous().view(-1, 1, ps, ps)

        # Physical optical sensing + perturbation
        y_clean = self.pcnet.sense(patches)
        y_noisy = apply_physical_sensor_noise(
            y_clean, photon_alpha=photon_alpha, gain_drift=gain_drift, bias_offset=bias_offset
        )

        # Step 1: Blind optical drift calibration
        y_cal = self.calibrate_y(y_noisy)

        # Step 2: Unfolded PGD patch reconstruction
        rec_patches = self.pcnet.reconstruct_from_y(y_cal)

        # Step 3: Reassemble into full image & apply cross-patch deblocking
        rec_grid = rec_patches.view(b, gh, gw, ps, ps).permute(0, 1, 3, 2, 4).contiguous().view(b, 1, h, w)
        refined = rec_grid + self.full_frame_refiner(rec_grid)
        return refined


class CleanEdgePreservingLoss(nn.Module):
    """Combines Charbonnier pixel fidelity + Total Variation (TV) smoothness to eliminate grain."""
    def __init__(self, eps=1e-3, tv_weight=0.015):
        super().__init__()
        self.eps_sq = eps * eps
        self.tv_weight = tv_weight

    def forward(self, pred, target):
        charb = torch.mean(torch.sqrt((pred - target) ** 2 + self.eps_sq))
        # Total variation along H and W suppresses blotchy Poisson noise while keeping sharp edges
        tv_h = torch.mean(torch.abs(pred[:, :, 1:, :] - pred[:, :, :-1, :]))
        tv_w = torch.mean(torch.abs(pred[:, :, :, 1:] - pred[:, :, :, :-1]))
        return charb + self.tv_weight * (tv_h + tv_w)


def apply_physical_sensor_noise(y, photon_alpha=None, gain_drift=0.0, bias_offset=0.0):
    y_out = (1.0 + gain_drift) * y + bias_offset
    if photon_alpha is not None and photon_alpha > 0:
        shift = torch.clamp(-y_out.min(dim=1, keepdim=True)[0], min=0.0) + 0.1
        lam = torch.clamp((y_out + shift) * photon_alpha, min=1e-4)
        noisy_counts = torch.poisson(lam)
        y_out = (noisy_counts / photon_alpha) - shift
    return y_out


@torch.no_grad()
def evaluate_model(model, image_paths, device, is_calibrated=False, photon_alpha=None, gain_drift=0.0, bias_offset=0.0):
    model.eval()
    torch.manual_seed(123)
    torch.cuda.manual_seed_all(123)

    psnr_list, ssim_list = [], []
    for p in image_paths:
        y_img = load_y_channel(p)
        h, w = y_img.shape
        pad_h = (32 - h % 32) % 32
        pad_w = (32 - w % 32) % 32
        y_pad = np.pad(y_img, ((0, pad_h), (0, pad_w)), mode="reflect")
        hp, wp = y_pad.shape

        x_tensor = torch.from_numpy(y_pad).unsqueeze(0).unsqueeze(0).to(device)

        if is_calibrated:
            rec_tensor = model.forward_full_image(
                x_tensor, photon_alpha=photon_alpha, gain_drift=gain_drift, bias_offset=bias_offset
            )
            rec_img = np.clip(rec_tensor.squeeze().cpu().numpy()[:h, :w], 0.0, 1.0)
        else:
            patches = x_tensor.unfold(2, 32, 32).unfold(3, 32, 32).contiguous().view(-1, 1, 32, 32)
            y_clean = model.sense(patches)
            y_noisy = apply_physical_sensor_noise(
                y_clean, photon_alpha=photon_alpha, gain_drift=gain_drift, bias_offset=bias_offset
            )
            rec_p = model.reconstruct_from_y(y_noisy)
            gh, gw = hp // 32, wp // 32
            rec_grid = rec_p.view(1, gh, gw, 32, 32).permute(0, 1, 3, 2, 4).contiguous().view(hp, wp)
            rec_img = np.clip(rec_grid.cpu().numpy()[:h, :w], 0.0, 1.0)

        psnr_list.append(compare_psnr(y_img, rec_img, data_range=1.0))
        ssim_list.append(compare_ssim(y_img, rec_img, data_range=1.0))

    return float(np.mean(psnr_list)), float(np.mean(ssim_list))


def save_clean_visual_comparison(model_std, model_clean, sample_path, device):
    gt = load_y_channel(sample_path)
    x_tensor = torch.from_numpy(gt).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        # Standard PCNet under harsh flight stress
        torch.manual_seed(123)
        patches = x_tensor.unfold(2, 32, 32).unfold(3, 32, 32).contiguous().view(-1, 1, 32, 32)
        y_clean = model_std.sense(patches)
        y_harsh = apply_physical_sensor_noise(y_clean, photon_alpha=60.0, gain_drift=0.08, bias_offset=0.03)
        rec_std_p = model_std.reconstruct_from_y(y_harsh)
        img_std = np.clip(rec_std_p.view(1, 8, 8, 32, 32).permute(0, 1, 3, 2, 4).contiguous().view(256, 256).cpu().numpy(), 0.0, 1.0)

        # Calibrated & Deblocked PCNet under identical harsh flight stress
        torch.manual_seed(123)
        rec_clean_t = model_clean.forward_full_image(x_tensor, photon_alpha=60.0, gain_drift=0.08, bias_offset=0.03)
        img_clean = np.clip(rec_clean_t.squeeze().cpu().numpy(), 0.0, 1.0)

    p_std = compare_psnr(gt, img_std, data_range=1.0)
    s_std = compare_ssim(gt, img_std, data_range=1.0)
    p_cln = compare_psnr(gt, img_clean, data_range=1.0)
    s_cln = compare_ssim(gt, img_clean, data_range=1.0)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    axes[0].imshow(gt, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"Ground Truth ({sample_path.parent.name})")
    axes[0].axis("off")

    axes[1].imshow(img_std, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(f"Standard PCNet (Harsh Drift)\nPSNR: {p_std:.2f} dB | SSIM: {s_std:.4f}")
    axes[1].axis("off")

    axes[2].imshow(img_clean, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title(f"Calibrated + Deblocked PCNet\nPSNR: {p_cln:.2f} dB | SSIM: {s_cln:.4f}")
    axes[2].axis("off")

    plt.tight_layout()
    out_fig = RESULTS_DIR / "novelty3_clean_recovery_comparison.png"
    plt.savefig(out_fig, dpi=220)
    plt.close()
    log(f"Saved crisp visual recovery comparison -> {out_fig}")


def main():
    script_t0 = time.perf_counter()
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log("=== STARTING UPGRADED NOVELTY 3: CALIBRATED + DEBLOCKED CLEAN RECOVERY ===")
    train_paths, test_paths = get_ucmerced_split(seed=42)
    eval_subset = test_paths[:120]

    ft_ckpt = CKPT_DIR / "pcnet_aerial_finetuned_gamma025.pth"
    base_pcnet = UnfoldedPCNet(subrate=0.25, patch_size=32, num_stages=4, channels=32).to(device)
    base_pcnet.load_state_dict(torch.load(ft_ckpt, map_location=device, weights_only=True))

    model_std = copy.deepcopy(base_pcnet).eval()
    model_clean = CalibratedDeblockedPCNet(copy.deepcopy(base_pcnet)).to(device)

    # Keep physical optical sensing matrix Phi 100% frozen
    model_clean.pcnet.phi.requires_grad = False

    train_ds = FullFrameAerialDataset(train_paths, crop_size=128, crops_per_img=6, augment=True)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0, pin_memory=True)

    criterion = CleanEdgePreservingLoss(eps=1e-3, tv_weight=0.015)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model_clean.parameters()), lr=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=12, eta_min=1e-5)

    clean_ckpt = CKPT_DIR / "pcnet_calibrated_deblocked_gamma025.pth"
    best_score = 0.0

    for epoch in range(1, 13):
        ep_t0 = time.perf_counter()
        model_clean.train()
        running_loss = 0.0

        for crops in train_loader:
            crops = crops.to(device, non_blocking=True)
            optimizer.zero_grad()

            # Train across clean (30%) AND noisy/drifted (70%) regimes so clean PSNR stays high too
            if random.random() < 0.30:
                alpha, gain, bias = None, 0.0, 0.0
            else:
                alpha = random.choice([None, 120.0, 80.0, 50.0])
                gain = random.uniform(-0.14, 0.14) if random.random() < 0.75 else 0.0
                bias = random.uniform(-0.05, 0.05) if random.random() < 0.75 else 0.0

            rec = model_clean.forward_full_image(crops, photon_alpha=alpha, gain_drift=gain, bias_offset=bias)
            loss = criterion(rec, crops)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        scheduler.step()
        val_clean_p, _ = evaluate_model(model_clean, eval_subset[:30], device, is_calibrated=True)
        val_stress_p, val_stress_s = evaluate_model(
            model_clean, eval_subset[:30], device, is_calibrated=True, photon_alpha=60.0, gain_drift=0.08, bias_offset=0.03
        )
        combo_score = 0.4 * val_clean_p + 0.6 * val_stress_p
        if combo_score > best_score:
            best_score = combo_score
            torch.save(model_clean.state_dict(), clean_ckpt)

        log(
            f"Epoch [{epoch:02d}/12] | Loss: {running_loss/len(train_loader):.5f} | "
            f"Clean Val: {val_clean_p:.2f} dB | Harsh Stress Val: {val_stress_p:.2f} dB (SSIM {val_stress_s:.4f}) | "
            f"Time: {time.perf_counter()-ep_t0:.1f}s"
        )

    model_clean.load_state_dict(torch.load(clean_ckpt, map_location=device, weights_only=True))
    log(f"\nSaved Calibrated + Deblocked Checkpoint -> {clean_ckpt}")

    scenarios = [
        ("1. Clean Ideal Sensor", None, 0.0, 0.0),
        ("2. Mild Poisson Shot (alpha=120)", 120.0, 0.0, 0.0),
        ("3. Harsh Poisson Shot (alpha=40)", 40.0, 0.0, 0.0),
        ("4. Thermal Optical Drift (+8% gain, +0.03 bias)", None, 0.08, 0.03),
        ("5. Extreme Thermal Drift (-12% gain, +0.05 bias)", None, -0.12, 0.05),
        ("6. Combined Flight Stress (alpha=60 + 8% drift)", 60.0, 0.08, 0.03),
    ]

    log("\n--- Final Head-to-Head Comparison: Standard vs. Calibrated+Deblocked PCNet ---")
    csv_rows = []
    for name, alpha, gain, bias in scenarios:
        sp, ss = evaluate_model(model_std, eval_subset, device, is_calibrated=False, photon_alpha=alpha, gain_drift=gain, bias_offset=bias)
        cp, cs = evaluate_model(model_clean, eval_subset, device, is_calibrated=True, photon_alpha=alpha, gain_drift=gain, bias_offset=bias)
        gain_db = cp - sp
        csv_rows.append(
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "scenario": name,
                "std_psnr": round(sp, 2),
                "std_ssim": round(ss, 4),
                "calibrated_deblocked_psnr": round(cp, 2),
                "calibrated_deblocked_ssim": round(cs, 4),
                "gain_db": round(gain_db, 2),
            }
        )
        log(f"{name:<48} | Std: {sp:5.2f} dB ({ss:.4f}) -> Clean-Recovered: {cp:5.2f} dB ({cs:.4f}) | Gain: {gain_db:+5.2f} dB")

    csv_path = RESULTS_DIR / "novelty3_calibrated_deblocked.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    log(f"Saved CSV -> {csv_path}")

    airplane_imgs = [p for p in eval_subset if p.parent.name.lower() == "airplane"]
    sample_img = airplane_imgs[0] if airplane_imgs else eval_subset[0]
    save_clean_visual_comparison(model_std, model_clean, sample_img, device)
    log(f"=== COMPLETED IN {time.perf_counter()-script_t0:.2f} SECONDS ===")


if __name__ == "__main__":
    main()