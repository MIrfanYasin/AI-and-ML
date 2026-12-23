from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim
import matplotlib.pyplot as plt

PROJECT_DIR = Path(r"G:\Irfan MS Work\AIML\Project")
CKPT_DIR = PROJECT_DIR / "checkpoints_novelty"
OUTPUT_DIR = PROJECT_DIR / "results_novelty" / "custom_image_tests"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FOLDER = Path(r"C:\Users\Irfan Yasin\Downloads\Wallpapers\pexels-ranjeet-chauhan-485922-15301660.jpg")
MAX_IMAGES = 50
PATCH_CHUNK = 512  # Prevents Windows TDR timeout on 4K/6K wallpapers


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
    def __init__(self, base_pcnet: UnfoldedPCNet):
        super().__init__()
        self.pcnet = base_pcnet
        m_meas = base_pcnet.m_meas

        self.drift_estimator = nn.Sequential(
            nn.Linear(m_meas, 64),
            nn.PReLU(64),
            nn.Linear(64, 2),
        )
        self.full_frame_refiner = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.PReLU(32),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.PReLU(32),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
        )

    def calibrate_y(self, y_noisy):
        params = self.drift_estimator(y_noisy)
        inv_gain = 1.0 + 0.25 * torch.tanh(params[:, 0:1])
        bias_corr = 0.15 * torch.tanh(params[:, 1:2])
        return inv_gain * (y_noisy - bias_corr)


def apply_physical_sensor_noise(y, photon_alpha=None, gain_drift=0.0, bias_offset=0.0):
    y_out = (1.0 + gain_drift) * y + bias_offset
    if photon_alpha is not None and photon_alpha > 0:
        shift = torch.clamp(-y_out.min(dim=1, keepdim=True)[0], min=0.0) + 0.1
        lam = torch.clamp((y_out + shift) * photon_alpha, min=1e-4)
        noisy_counts = torch.poisson(lam)
        y_out = (noisy_counts / photon_alpha) - shift
    return y_out


def load_image_ycrcb(img_path):
    img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not read image: {img_path}")
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img.ndim == 3:
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        y = ycrcb[:, :, 0].astype(np.float32) / 255.0
        cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return y, cr, cb, rgb, True
    y = img.astype(np.float32) / 255.0
    return y, None, None, np.stack([y, y, y], axis=-1), False


def y_to_rgb(y_rec_float, cr, cb, is_color):
    if not is_color:
        return np.stack([y_rec_float, y_rec_float, y_rec_float], axis=-1)
    y_uint8 = np.clip(np.round(y_rec_float * 255.0), 0, 255).astype(np.uint8)
    ycrcb = np.stack([y_uint8, cr, cb], axis=-1)
    bgr = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def tiled_full_frame_refine(refiner, grid_tensor, tile_size=1024, overlap=32):
    """Runs full_frame_refiner in overlapping tiles so 4K/8K images never trigger GPU TDR timeout."""
    _, _, h, w = grid_tensor.shape
    if h <= tile_size and w <= tile_size:
        return grid_tensor + refiner(grid_tensor)

    out = torch.zeros_like(grid_tensor)
    weight = torch.zeros_like(grid_tensor)
    step = tile_size - overlap

    for y0 in range(0, h, step):
        for x0 in range(0, w, step):
            y1 = min(y0 + tile_size, h)
            x1 = min(x0 + tile_size, w)
            y0_adj = max(0, y1 - tile_size)
            x0_adj = max(0, x1 - tile_size)

            patch = grid_tensor[:, :, y0_adj:y1, x0_adj:x1]
            refined_patch = patch + refiner(patch)
            out[:, :, y0_adj:y1, x0_adj:x1] += refined_patch
            weight[:, :, y0_adj:y1, x0_adj:x1] += 1.0

    return out / weight


@torch.no_grad()
def run_inference_on_image(img_path, model_aerial, model_clean, device):
    y_img, cr, cb, rgb_gt, is_color = load_image_ycrcb(img_path)
    h, w = y_img.shape
    pad_h = (32 - h % 32) % 32
    pad_w = (32 - w % 32) % 32
    y_pad = np.pad(y_img, ((0, pad_h), (0, pad_w)), mode="reflect")
    hp, wp = y_pad.shape
    gh, gw = hp // 32, wp // 32

    # Keep full patch tensor on CPU and stream PATCH_CHUNK batches to GPU
    x_cpu = torch.from_numpy(y_pad).unsqueeze(0).unsqueeze(0)
    patches_cpu = x_cpu.unfold(2, 32, 32).unfold(3, 32, 32).contiguous().view(-1, 1, 32, 32)
    total_patches = patches_cpu.shape[0]

    clean_chunks, std_noisy_chunks, cal_chunks = [], [], []
    torch.manual_seed(123)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(123)

    for start in range(0, total_patches, PATCH_CHUNK):
        p_batch = patches_cpu[start : start + PATCH_CHUNK].to(device)

        # 1. Clean Sensor
        y_clean = model_aerial.sense(p_batch)
        rec_clean = model_aerial.reconstruct_from_y(y_clean)
        clean_chunks.append(rec_clean.cpu())

        # 2. Standard PCNet + Drift
        y_noisy = apply_physical_sensor_noise(y_clean, photon_alpha=60.0, gain_drift=0.08, bias_offset=0.03)
        rec_std_n = model_aerial.reconstruct_from_y(y_noisy)
        std_noisy_chunks.append(rec_std_n.cpu())

        # 3. Calibrated PCNet + Drift (patch stage)
        y_cal = model_clean.calibrate_y(y_noisy)
        rec_cal_p = model_clean.pcnet.reconstruct_from_y(y_cal)
        cal_chunks.append(rec_cal_p.cpu())

    y_clean_rec = np.clip(
        torch.cat(clean_chunks, dim=0).view(1, gh, gw, 32, 32).permute(0, 1, 3, 2, 4).contiguous().view(hp, wp).numpy()[:h, :w],
        0.0, 1.0,
    )
    y_std_noisy = np.clip(
        torch.cat(std_noisy_chunks, dim=0).view(1, gh, gw, 32, 32).permute(0, 1, 3, 2, 4).contiguous().view(hp, wp).numpy()[:h, :w],
        0.0, 1.0,
    )

    # Full-frame cross-patch deblocking (tiled safely for 4K/8K images)
    cal_grid = torch.cat(cal_chunks, dim=0).view(1, gh, gw, 32, 32).permute(0, 1, 3, 2, 4).contiguous().view(1, 1, hp, wp).to(device)
    refined_grid = tiled_full_frame_refine(model_clean.full_frame_refiner, cal_grid, tile_size=1024, overlap=32)
    y_cal_rec = np.clip(refined_grid.squeeze().cpu().numpy()[:h, :w], 0.0, 1.0)

    rgb_clean_rec = y_to_rgb(y_clean_rec, cr, cb, is_color)
    rgb_std_noisy = y_to_rgb(y_std_noisy, cr, cb, is_color)
    rgb_cal_rec = y_to_rgb(y_cal_rec, cr, cb, is_color)

    m_clean = (compare_psnr(y_img, y_clean_rec, data_range=1.0), compare_ssim(y_img, y_clean_rec, data_range=1.0))
    m_std_n = (compare_psnr(y_img, y_std_noisy, data_range=1.0), compare_ssim(y_img, y_std_noisy, data_range=1.0))
    m_cal_n = (compare_psnr(y_img, y_cal_rec, data_range=1.0), compare_ssim(y_img, y_cal_rec, data_range=1.0))

    standalone_path = OUTPUT_DIR / f"color_recovered_{img_path.stem}.png"
    cv2.imwrite(str(standalone_path), cv2.cvtColor((rgb_cal_rec * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR))

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.3))
    panels = [
        (rgb_gt, f"Original Ground Truth\n({img_path.name} | {w}x{h})"),
        (rgb_clean_rec, f"Ideal Sensor (gamma=0.25)\nPSNR: {m_clean[0]:.2f} dB | SSIM: {m_clean[1]:.4f}"),
        (rgb_std_noisy, f"Standard PCNet + Drift\nPSNR: {m_std_n[0]:.2f} dB | SSIM: {m_std_n[1]:.4f}"),
        (rgb_cal_rec, f"Calibrated+Deblocked + Drift\nPSNR: {m_cal_n[0]:.2f} dB | SSIM: {m_cal_n[1]:.4f}"),
    ]
    for ax, (im, title) in zip(axes, panels):
        ax.imshow(im)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    out_file = OUTPUT_DIR / f"test_{img_path.stem}.png"
    plt.savefig(out_file, dpi=180)
    plt.close()
    return m_clean, m_std_n, m_cal_n, out_file


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Full-Color Custom Image Test on: {device}")

    model_aerial = UnfoldedPCNet(subrate=0.25, patch_size=32, num_stages=4, channels=32).to(device)
    model_aerial.load_state_dict(
        torch.load(CKPT_DIR / "pcnet_aerial_finetuned_gamma025.pth", map_location=device, weights_only=True)
    )
    model_aerial.eval()

    base_pcnet = UnfoldedPCNet(subrate=0.25, patch_size=32, num_stages=4, channels=32)
    model_clean = CalibratedDeblockedPCNet(base_pcnet).to(device)
    model_clean.load_state_dict(
        torch.load(CKPT_DIR / "pcnet_calibrated_deblocked_gamma025.pth", map_location=device, weights_only=True)
    )
    model_clean.eval()

    valid_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    if INPUT_FOLDER.is_file():
        image_paths = [INPUT_FOLDER]
    else:
        image_paths = sorted([p for p in INPUT_FOLDER.rglob("*") if p.suffix.lower() in valid_exts])[:MAX_IMAGES]

    if not image_paths:
        print(f"[ERROR] No images found in {INPUT_FOLDER}")
        return

    print(f"Testing {len(image_paths)} image(s) from: {INPUT_FOLDER}\n")
    print(f"{'Image Name':<42} | {'Clean Sensor':<18} | {'Std + Drift':<18} | {'Calibrated + Drift':<18}")
    print("-" * 106)

    for p in image_paths:
        m_clean, m_std_n, m_cal_n, _ = run_inference_on_image(p, model_aerial, model_clean, device)
        print(
            f"{p.name:<42} | {m_clean[0]:5.2f} dB ({m_clean[1]:.3f}) | "
            f"{m_std_n[0]:5.2f} dB ({m_std_n[1]:.3f}) | {m_cal_n[0]:5.2f} dB ({m_cal_n[1]:.3f})"
        )

    print(f"\nAll full-color visual comparisons saved in -> {OUTPUT_DIR}")


if __name__ == "__main__":
    main()