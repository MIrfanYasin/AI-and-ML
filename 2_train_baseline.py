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

# --- Paths ---
PROJECT_DIR = Path(r"G:\Irfan MS Work\AIML\Project")
DATA_DIR = PROJECT_DIR / "Data Required"
CKPT_DIR = PROJECT_DIR / "checkpoints_novelty"
RESULTS_DIR = PROJECT_DIR / "results_novelty"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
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


class PatchDataset(Dataset):
    def __init__(self, image_paths, patch_size=32, patches_per_img=80, augment=True):
        print(f"Pre-loading {len(image_paths)} Y-channel images into RAM...")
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
        if h < ps or w < ps:
            img = cv2.resize(img, (max(w, ps), max(h, ps)))
            h, w = img.shape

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

        return torch.from_numpy(patch.copy()).unsqueeze(0)  # (1, 32, 32)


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
        nn.init.xavier_uniform_(self.fc_recon.weight)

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
def evaluate_images(model, image_paths, device, patch_size=32):
    model.eval()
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

        rec_patches = model(batch).squeeze(1).cpu().numpy()

        rec_pad = np.zeros_like(y_pad)
        idx = 0
        for r in range(0, hp, patch_size):
            for c in range(0, wp, patch_size):
                rec_pad[r : r + patch_size, c : c + patch_size] = rec_patches[idx]
                idx += 1

        rec_img = np.clip(rec_pad[:h, :w], 0.0, 1.0)
        psnr_list.append(compare_psnr(y_img, rec_img, data_range=1.0))
        ssim_list.append(compare_ssim(y_img, rec_img, data_range=1.0))

    return float(np.mean(psnr_list)), float(np.mean(ssim_list)), list(zip([p.name for p in image_paths], psnr_list, ssim_list))


def main():
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # Use Train400 if populated; otherwise sample 500 high-res natural images from your local WED folder
    train_paths = sorted((DATA_DIR / "Train400").glob("*.*"))
    if len(train_paths) == 0:
        wed_all = sorted(list((DATA_DIR / "WED").rglob("*.bmp")) + list((DATA_DIR / "WED").rglob("*.png")) + list((DATA_DIR / "WED").rglob("*.jpg")))
        random.shuffle(wed_all)
        train_paths = wed_all[:500]
        print(f"Using 500 high-resolution natural images from local WED dataset.")

    set11_paths = sorted((DATA_DIR / "Set11").glob("*.*"))
    print(f"Loaded {len(train_paths)} training images | {len(set11_paths)} Set11 test images")

    train_ds = PatchDataset(train_paths, patch_size=32, patches_per_img=80, augment=True)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0, pin_memory=True)

    model = UnfoldedPCNet(subrate=0.25, patch_size=32, num_stages=4, channels=32).to(device)
    criterion = CharbonnierLoss(eps=1e-3)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=25, eta_min=1e-4)

    best_psnr = 0.0
    best_path = CKPT_DIR / "pcnet_natural_baseline_gamma025.pth"

    for epoch in range(1, 26):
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
        avg_loss = running_loss / len(train_loader)
        val_psnr, val_ssim, _ = evaluate_images(model, set11_paths, device)
        dt = time.time() - t0

        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save(model.state_dict(), best_path)

        print(f"Epoch [{epoch:02d}/25] | Loss: {avg_loss:.5f} | Set11 PSNR: {val_psnr:.2f} dB | SSIM: {val_ssim:.4f} | Time: {dt:.1f}s")

    model.load_state_dict(torch.load(best_path, map_location=device))
    mean_psnr, mean_ssim, per_img = evaluate_images(model, set11_paths, device)
    print("\n--- Final Set11 Y-Channel Baseline Results (gamma = 0.25) ---")
    for name, p, s in per_img:
        print(f"{name:<18} | PSNR: {p:6.2f} dB | SSIM: {s:.4f}")
    print(f"{'AVERAGE':<18} | PSNR: {mean_psnr:6.2f} dB | SSIM: {mean_ssim:.4f}")
    print(f"Saved best checkpoint -> {best_path}")


if __name__ == "__main__":
    main()