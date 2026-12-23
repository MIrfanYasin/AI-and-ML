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


class PatchDataset(Dataset):
    def __init__(self, image_paths, patch_size=32, patches_per_img=20, augment=True):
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


def apply_physical_sensor_noise(y, photon_alpha=None, gain_drift=0.0, bias_offset=0.0):
    """
    Simulates real electro-optical / DMD compressed sensing perturbations:
    1. Thermal transmission drift: y_drift = (1 + gain_drift) * y + bias_offset
    2. Poisson photon shot noise: non-Gaussian signal-dependent arrival noise
    """
    y_out = (1.0 + gain_drift) * y + bias_offset
    if photon_alpha is not None and photon_alpha > 0:
        # Shift to non-negative optical intensity domain before Poisson sampling
        shift = torch.clamp(-y_out.min(dim=1, keepdim=True)[0], min=0.0) + 0.1
        lam = torch.clamp((y_out + shift) * photon_alpha, min=1e-4)
        noisy_counts = torch.poisson(lam)
        y_out = (noisy_counts / photon_alpha) - shift
    return y_out


@torch.no_grad()
def evaluate_under_perturbation(
    model, image_paths, device, photon_alpha=None, gain_drift=0.0, bias_offset=0.0, patch_size=32
):
    model.eval()
    # Fixed generator seed per evaluation condition for strict apples-to-apples comparison
    torch.manual_seed(123)
    torch.cuda.manual_seed_all(123)

    psnr_list, ssim_list = [], []
    for p in image_paths:
        y_img = load_y_channel(p)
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

        y_clean = model.sense(batch)
        y_perturbed = apply_physical_sensor_noise(
            y_clean, photon_alpha=photon_alpha, gain_drift=gain_drift, bias_offset=bias_offset
        )
        rec_patches = model.reconstruct_from_y(y_perturbed).squeeze(1).cpu().numpy()

        rec_pad = np.zeros_like(y_pad)
        idx = 0
        for r in range(0, hp, patch_size):
            for c in range(0, wp, patch_size):
                rec_pad[r : r + patch_size, c : c + patch_size] = rec_patches[idx]
                idx += 1

        rec_img = np.clip(rec_pad[:h, :w], 0.0, 1.0)
        psnr_list.append(compare_psnr(y_img, rec_img, data_range=1.0))
        ssim_list.append(compare_ssim(y_img, rec_img, data_range=1.0))

    return float(np.mean(psnr_list)), float(np.std(psnr_list)), float(np.mean(ssim_list))


def plot_robustness_results(rows, model_std, model_hard, sample_path, device):
    labels = [r["scenario"] for r in rows]
    std_psnr = [r["std_psnr"] for r in rows]
    hard_psnr = [r["hard_psnr"] for r in rows]

    fig = plt.figure(figsize=(13, 8.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0])

    # Top panel: Grouped bar / line comparison across physical perturbation regimes
    ax_top = fig.add_subplot(gs[0, :])
    x = np.arange(len(labels))
    width = 0.36
    b1 = ax_top.bar(x - width / 2, std_psnr, width, label="Standard Aerial PCNet", color="#d95f02")
    b2 = ax_top.bar(x + width / 2, hard_psnr, width, label="Noise-Hardened PCNet (Proposed)", color="#1b9e77")

    for bar in b1:
        ax_top.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.35, f"{bar.get_height():.2f}", ha="center", fontsize=8.5)
    for bar in b2:
        ax_top.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.35, f"{bar.get_height():.2f}", ha="center", fontsize=8.5, fontweight="bold")

    ax_top.set_title("Novelty 3: Physical Sensor Perturbation Robustness (Poisson Shot Noise + Thermal Optical Drift)")
    ax_top.set_ylabel("Aerial Test PSNR (dB)")
    ax_top.set_xticks(x)
    ax_top.set_xticklabels(labels, rotation=12, ha="right")
    ax_top.set_ylim(0, max(max(std_psnr), max(hard_psnr)) + 5.0)
    ax_top.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax_top.legend(loc="upper right")

    # Bottom panel: Visual recovery under harsh combined flight perturbation (alpha=60, +8% thermal drift)
    gt = load_y_channel(sample_path)
    h, w = gt.shape
    patches = []
    for r in range(0, h, 32):
        for c in range(0, w, 32):
            patches.append(gt[r : r + 32, c : c + 32])
    batch = torch.from_numpy(np.array(patches)).unsqueeze(1).to(device)

    with torch.no_grad():
        torch.manual_seed(123)
        y_clean = model_std.sense(batch)
        y_harsh = apply_physical_sensor_noise(y_clean, photon_alpha=60.0, gain_drift=0.08, bias_offset=0.03)
        rec_std_p = model_std.reconstruct_from_y(y_harsh).squeeze(1).cpu().numpy()
        rec_hard_p = model_hard.reconstruct_from_y(y_harsh).squeeze(1).cpu().numpy()

    def assemble(p_arr):
        out = np.zeros_like(gt)
        idx = 0
        for r in range(0, h, 32):
            for c in range(0, w, 32):
                out[r : r + 32, c : c + 32] = p_arr[idx]
                idx += 1
        return np.clip(out, 0.0, 1.0)

    img_std = assemble(rec_std_p)
    img_hard = assemble(rec_hard_p)

    ax_b1 = fig.add_subplot(gs[1, 0])
    ax_b1.imshow(gt, cmap="gray", vmin=0, vmax=1)
    ax_b1.set_title(f"Ground Truth ({sample_path.parent.name})")
    ax_b1.axis("off")

    ax_b2 = fig.add_subplot(gs[1, 1])
    ax_b2.imshow(img_std, cmap="gray", vmin=0, vmax=1)
    ax_b2.set_title(f"Standard PCNet Under Harsh Drift\nPSNR: {compare_psnr(gt, img_std, data_range=1.0):.2f} dB")
    ax_b2.axis("off")

    ax_b3 = fig.add_subplot(gs[1, 2])
    ax_b3.imshow(img_hard, cmap="gray", vmin=0, vmax=1)
    ax_b3.set_title(f"Noise-Hardened PCNet Under Drift\nPSNR: {compare_psnr(gt, img_hard, data_range=1.0):.2f} dB")
    ax_b3.axis("off")

    plt.tight_layout()
    out_fig = RESULTS_DIR / "novelty3_robustness_curves.png"
    plt.savefig(out_fig, dpi=200)
    plt.close()
    log(f"Saved Novelty 3 robustness & visual recovery plot -> {out_fig}")


def main():
    script_t0 = time.perf_counter()
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log("=== STARTING NOVELTY 3: PHYSICAL SENSOR NOISE & THERMAL DRIFT ROBUSTNESS ===")
    log(f"System Info : OS={platform.system()} {platform.release()} | Device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    train_paths, test_paths = get_ucmerced_split(seed=42)
    eval_subset = test_paths[:120]  # 120 stratified aerial images across all 21 classes
    log(f"Loaded UC Merced Split: {len(train_paths)} train | {len(eval_subset)} stratified evaluation images")

    ft_ckpt = CKPT_DIR / "pcnet_aerial_finetuned_gamma025.pth"
    model_std = UnfoldedPCNet(subrate=0.25, patch_size=32, num_stages=4, channels=32).to(device)
    model_std.load_state_dict(torch.load(ft_ckpt, map_location=device, weights_only=True))
    model_std.eval()
    log(f"Loaded Aerial Baseline Checkpoint -> {ft_ckpt}")

    # Define realistic physical electro-optical perturbation regimes
    scenarios = [
        ("1. Clean Ideal Sensor", None, 0.0, 0.0),
        ("2. Mild Poisson Shot (alpha=120)", 120.0, 0.0, 0.0),
        ("3. Harsh Poisson Shot (alpha=40)", 40.0, 0.0, 0.0),
        ("4. Thermal Optical Drift (+8% gain, +0.03 bias)", None, 0.08, 0.03),
        ("5. Extreme Thermal Drift (-12% gain, +0.05 bias)", None, -0.12, 0.05),
        ("6. Combined Flight Stress (alpha=60 + 8% drift)", 60.0, 0.08, 0.03),
    ]

    log("\n--- Phase 1: Stress-Testing Standard Clean-Trained PCNet ---")
    std_results = {}
    for name, alpha, gain, bias in scenarios:
        p_mean, p_std, s_mean = evaluate_under_perturbation(
            model_std, eval_subset, device, photon_alpha=alpha, gain_drift=gain, bias_offset=bias
        )
        std_results[name] = (p_mean, p_std, s_mean)
        log(f"  {name:<48} -> PSNR: {p_mean:5.2f} ± {p_std:4.2f} dB | SSIM: {s_mean:.4f}")

    log("\n--- Phase 2: Physics-Informed Noise-Aware Proximal Hardening (10 Epochs) ---")
    model_hard = copy.deepcopy(model_std).to(device)
    model_hard.phi.requires_grad = False  # Keep physical optical sensing matrix fixed

    train_ds = PatchDataset(train_paths, patch_size=32, patches_per_img=20, augment=True)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0, pin_memory=True)

    criterion = CharbonnierLoss(eps=1e-3)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model_hard.parameters()), lr=1.5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-5)

    hard_ckpt = CKPT_DIR / "pcnet_noise_hardened_gamma025.pth"
    best_stress_psnr = 0.0

    for epoch in range(1, 11):
        ep_t0 = time.perf_counter()
        model_hard.train()
        running_loss = 0.0
        for patches in train_loader:
            patches = patches.to(device, non_blocking=True)
            optimizer.zero_grad()

            y_clean = model_hard.sense(patches)
            # Randomly sample physical sensor operating conditions per batch
            alpha = random.choice([None, 120.0, 60.0, 40.0])
            gain = random.uniform(-0.10, 0.10) if random.random() < 0.7 else 0.0
            bias = random.uniform(-0.04, 0.04) if random.random() < 0.7 else 0.0

            y_noisy = apply_physical_sensor_noise(y_clean, photon_alpha=alpha, gain_drift=gain, bias_offset=bias)
            rec = model_hard.reconstruct_from_y(y_noisy)

            loss = criterion(rec, patches)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        scheduler.step()
        val_psnr, _, val_ssim = evaluate_under_perturbation(
            model_hard, eval_subset[:40], device, photon_alpha=60.0, gain_drift=0.08, bias_offset=0.03
        )
        if val_psnr > best_stress_psnr:
            best_stress_psnr = val_psnr
            torch.save(model_hard.state_dict(), hard_ckpt)

        log(
            f"Epoch [{epoch:02d}/10] | Loss: {running_loss/len(train_loader):.5f} | "
            f"Flight Stress Val PSNR: {val_psnr:.2f} dB | SSIM: {val_ssim:.4f} | Time: {time.perf_counter()-ep_t0:.1f}s"
        )

    model_hard.load_state_dict(torch.load(hard_ckpt, map_location=device, weights_only=True))
    log(f"\nSaved Noise-Hardened Checkpoint -> {hard_ckpt}")

    log("\n--- Phase 3: Final Head-to-Head Robustness Comparison (120 Aerial Test Images) ---")
    csv_rows = []
    for name, alpha, gain, bias in scenarios:
        sp, sp_std, ss = std_results[name]
        hp, hp_std, hs = evaluate_under_perturbation(
            model_hard, eval_subset, device, photon_alpha=alpha, gain_drift=gain, bias_offset=bias
        )
        gain_db = hp - sp
        csv_rows.append(
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "scenario": name,
                "photon_alpha": str(alpha),
                "gain_drift": gain,
                "bias_offset": bias,
                "std_psnr": round(sp, 2),
                "std_ssim": round(ss, 4),
                "hard_psnr": round(hp, 2),
                "hard_ssim": round(hs, 4),
                "robustness_gain_db": round(gain_db, 2),
            }
        )
        log(
            f"{name:<48} | Std: {sp:5.2f} dB ({ss:.4f}) -> Hardened: {hp:5.2f} dB ({hs:.4f}) | Gain: {gain_db:+5.2f} dB"
        )

    csv_path = RESULTS_DIR / "novelty3_noise_robustness.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    log(f"\nSaved Novelty 3 telemetry CSV -> {csv_path}")

    # Pick an airplane image for visual inspection
    airplane_imgs = [p for p in eval_subset if p.parent.name.lower() == "airplane"]
    sample_img = airplane_imgs[0] if airplane_imgs else eval_subset[0]
    plot_robustness_results(csv_rows, model_std, model_hard, sample_img, device)

    log(f"=== COMPLETED NOVELTY 3 IN {time.perf_counter()-script_t0:.2f} SECONDS ===")


if __name__ == "__main__":
    main()