from pathlib import Path
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim

PROJECT_DIR = Path(r"G:\Irfan MS Work\AIML\Project")
CKPT_DIR = PROJECT_DIR / "checkpoints_novelty"
OUTPUT_DIR = PROJECT_DIR / "results_novelty" / "video_tests"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Point this to any .mp4 or .avi surveillance video on your PC
INPUT_VIDEO = Path(r"G:\Irfan MS Work\AIML\Project\Search and Rescue - Thermal Imaging camera on the Mavic 3T Drone #dronefootage #drone #search.mp4")
MAX_FRAMES = 180        # Process first 90 frames (3 sec @ 30fps) for fast testing
PATCH_CHUNK = 512      # Safe for GTX 960 4GB VRAM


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
        return F.linear(x_patches.view(x_patches.shape[0], -1), self.phi)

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


def apply_physical_sensor_noise(y, photon_alpha=60.0, gain_drift=0.08, bias_offset=0.03):
    y_out = (1.0 + gain_drift) * y + bias_offset
    if photon_alpha is not None and photon_alpha > 0:
        shift = torch.clamp(-y_out.min(dim=1, keepdim=True)[0], min=0.0) + 0.1
        lam = torch.clamp((y_out + shift) * photon_alpha, min=1e-4)
        y_out = (torch.poisson(lam) / photon_alpha) - shift
    return y_out


@torch.no_grad()
def process_frame(bgr_frame, model_aerial, model_clean, device, frame_idx):
    ycrcb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2YCrCb)
    y_img = ycrcb[:, :, 0].astype(np.float32) / 255.0
    cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]

    h, w = y_img.shape
    pad_h = (32 - h % 32) % 32
    pad_w = (32 - w % 32) % 32
    y_pad = np.pad(y_img, ((0, pad_h), (0, pad_w)), mode="reflect")
    hp, wp = y_pad.shape
    gh, gw = hp // 32, wp // 32

    patches_cpu = torch.from_numpy(y_pad).unsqueeze(0).unsqueeze(0).unfold(2, 32, 32).unfold(3, 32, 32).contiguous().view(-1, 1, 32, 32)
    std_chunks, cal_chunks = [], []

    # Time-varying thermal drift across video frames
    drift_t = 0.06 + 0.03 * np.sin(frame_idx * 0.1)

    for start in range(0, patches_cpu.shape[0], PATCH_CHUNK):
        p_batch = patches_cpu[start : start + PATCH_CHUNK].to(device)
        y_clean = model_aerial.sense(p_batch)
        y_noisy = apply_physical_sensor_noise(y_clean, photon_alpha=60.0, gain_drift=drift_t, bias_offset=0.03)

        std_chunks.append(model_aerial.reconstruct_from_y(y_noisy).cpu())
        y_cal = model_clean.calibrate_y(y_noisy)
        cal_chunks.append(model_clean.pcnet.reconstruct_from_y(y_cal).cpu())

    y_std = np.clip(torch.cat(std_chunks, 0).view(1, gh, gw, 32, 32).permute(0, 1, 3, 2, 4).contiguous().view(hp, wp).numpy()[:h, :w], 0.0, 1.0)
    cal_grid = torch.cat(cal_chunks, 0).view(1, gh, gw, 32, 32).permute(0, 1, 3, 2, 4).contiguous().view(1, 1, hp, wp).to(device)
    y_cal = np.clip((cal_grid + model_clean.full_frame_refiner(cal_grid)).squeeze().cpu().numpy()[:h, :w], 0.0, 1.0)

    psnr_std = compare_psnr(y_img, y_std, data_range=1.0)
    psnr_cal = compare_psnr(y_img, y_cal, data_range=1.0)

    def to_bgr(y_f):
        y_u8 = np.clip(np.round(y_f * 255.0), 0, 255).astype(np.uint8)
        return cv2.cvtColor(np.stack([y_u8, cr, cb], axis=-1), cv2.COLOR_YCrCb2BGR)

    bgr_std = to_bgr(y_std)
    bgr_cal = to_bgr(y_cal)

    # Overlay live telemetry labels
    cv2.putText(bgr_frame, "Original Ground Truth", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
    cv2.putText(bgr_std, f"Std PCNet + Drift ({psnr_std:.2f} dB)", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
    cv2.putText(bgr_cal, f"Calibrated+Deblocked ({psnr_cal:.2f} dB)", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 220, 0), 2)

    combined = np.hstack([bgr_frame, bgr_std, bgr_cal])
    return combined, psnr_std, psnr_cal


def main():
    if not INPUT_VIDEO.exists():
        print(f"[ERROR] Video not found: {INPUT_VIDEO}\nSet INPUT_VIDEO to a valid .mp4/.avi file path.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_aerial = UnfoldedPCNet(subrate=0.25, patch_size=32, num_stages=4, channels=32).to(device).eval()
    model_aerial.load_state_dict(torch.load(CKPT_DIR / "pcnet_aerial_finetuned_gamma025.pth", map_location=device, weights_only=True))

    model_clean = CalibratedDeblockedPCNet(UnfoldedPCNet(subrate=0.25, patch_size=32, num_stages=4, channels=32)).to(device).eval()
    model_clean.load_state_dict(torch.load(CKPT_DIR / "pcnet_calibrated_deblocked_gamma025.pth", map_location=device, weights_only=True))

    cap = cv2.VideoCapture(str(INPUT_VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = OUTPUT_DIR / f"vcs_comparison_{INPUT_VIDEO.stem}.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w * 3, h))

    psnr_std_list, psnr_cal_list = [], []
    t0 = time.time()
    idx = 0

    while idx < MAX_FRAMES:
        ret, frame = cap.read()
        if not ret:
            break
        panel, p_std, p_cal = process_frame(frame, model_aerial, model_clean, device, idx)
        writer.write(panel)
        psnr_std_list.append(p_std)
        psnr_cal_list.append(p_cal)
        idx += 1
        if idx % 15 == 0:
            print(f"Processed {idx} frames | Avg Std: {np.mean(psnr_std_list):.2f} dB -> Calibrated: {np.mean(psnr_cal_list):.2f} dB")

    cap.release()
    writer.release()
    elapsed = time.time() - t0
    print(f"\nDone ({idx} frames in {elapsed:.1f}s | {idx/elapsed:.2f} FPS)")
    print(f"Video Avg PSNR: Std+Drift = {np.mean(psnr_std_list):.2f} dB -> Calibrated+Deblocked = {np.mean(psnr_cal_list):.2f} dB")
    print(f"Saved side-by-side comparison video -> {out_path}")


if __name__ == "__main__":
    main()