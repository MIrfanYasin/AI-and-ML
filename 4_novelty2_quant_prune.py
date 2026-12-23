import os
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
import torch.nn.utils.prune as prune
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


def load_y_channel(img_path):
    img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if img.ndim == 3:
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        y = ycrcb[:, :, 0]
    else:
        y = img
    return y.astype(np.float32) / 255.0


def get_aerial_test_subset(n_samples=100, seed=42):
    uc_root = DATA_DIR / "UCMerced_LandUse"
    all_imgs = sorted(
        list(uc_root.rglob("*.tif"))
        + list(uc_root.rglob("*.png"))
        + list(uc_root.rglob("*.jpg"))
    )
    rng = random.Random(seed)
    class_dirs = sorted({p.parent for p in all_imgs})
    test_paths = []
    for cdir in class_dirs:
        imgs = sorted([p for p in all_imgs if p.parent == cdir])
        rng.shuffle(imgs)
        split_idx = int(0.8 * len(imgs))
        test_paths.extend(imgs[split_idx:])
    return test_paths[:n_samples]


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


def apply_structured_pruning(model, amount=0.30):
    t0 = time.perf_counter()
    pruned_model = copy.deepcopy(model)
    pruned_layers = 0
    for stage in pruned_model.stages:
        conv1 = stage.denoiser[0]
        conv2 = stage.denoiser[2]
        prune.ln_structured(conv1, name="weight", amount=amount, n=1, dim=0)
        prune.ln_structured(conv2, name="weight", amount=amount, n=1, dim=0)
        prune.remove(conv1, "weight")
        prune.remove(conv2, "weight")
        pruned_layers += 2
    dt_ms = (time.perf_counter() - t0) * 1000.0
    log(f"Applied {int(amount*100)}% L1-structured channel pruning across {pruned_layers} Conv2d layers in {dt_ms:.2f} ms.")
    return pruned_model


def apply_int8_quantization(model, label="INT8"):
    t0 = time.perf_counter()
    q_model = copy.deepcopy(model).cpu().eval()
    q_model = torch.ao.quantization.quantize_dynamic(
        q_model, {nn.Linear}, dtype=torch.qint8
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    log(f"Applied {label} dynamic quantization (torch.qint8 on Linear layers) in {dt_ms:.2f} ms.")
    return q_model


def get_model_stats(model, temp_name="temp_size_check.pth"):
    tmp_path = CKPT_DIR / temp_name
    torch.save(model.state_dict(), tmp_path)
    size_kb = tmp_path.stat().st_size / 1024.0
    tmp_path.unlink(missing_ok=True)

    total_elements = 0
    nonzero_elements = 0
    for p in model.parameters():
        total_elements += int(p.numel())
        nonzero_elements += int(torch.count_nonzero(p).item())
    for m in model.modules():
        if hasattr(m, "weight") and callable(m.weight):
            w = m.weight()
            total_elements += int(w.numel())
            w_int = w.int_repr() if w.is_quantized else w
            nonzero_elements += int(torch.count_nonzero(w_int).item())

    sparsity_pct = 100.0 * (1.0 - (nonzero_elements / max(total_elements, 1)))
    return size_kb, total_elements, nonzero_elements, sparsity_pct


@torch.no_grad()
def benchmark_variant(model, image_paths, device, patch_size=32, dataset_name="Dataset"):
    t_eval_start = time.perf_counter()
    model.eval()
    psnr_list, ssim_list, latencies_ms = [], [], []

    # Warm-up passes so CPU cache / thread pool is steady
    dummy = torch.randn(16, 1, patch_size, patch_size, device=device)
    for _ in range(5):
        _ = model(dummy)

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

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        rec_patches = model(batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        rec_np = rec_patches.squeeze(1).cpu().numpy()
        rec_pad = np.zeros_like(y_pad)
        idx = 0
        for r in range(0, hp, patch_size):
            for c in range(0, wp, patch_size):
                rec_pad[r : r + patch_size, c : c + patch_size] = rec_np[idx]
                idx += 1

        rec_img = np.clip(rec_pad[:h, :w], 0.0, 1.0)
        psnr_list.append(compare_psnr(y_img, rec_img, data_range=1.0))
        ssim_list.append(compare_ssim(y_img, rec_img, data_range=1.0))

    elapsed_sec = time.perf_counter() - t_eval_start
    mean_lat = float(np.mean(latencies_ms))
    std_lat = float(np.std(latencies_ms))
    p95_lat = float(np.percentile(latencies_ms, 95))
    fps = 1000.0 / max(mean_lat, 1e-6)

    return {
        "psnr_mean": float(np.mean(psnr_list)),
        "psnr_std": float(np.std(psnr_list)),
        "ssim_mean": float(np.mean(ssim_list)),
        "ssim_std": float(np.std(ssim_list)),
        "lat_mean_ms": mean_lat,
        "lat_std_ms": std_lat,
        "lat_p95_ms": p95_lat,
        "fps": fps,
        "eval_time_s": elapsed_sec,
    }


def plot_swapc_pareto(results):
    names = [r["name"] for r in results]
    sizes = [r["size_kb"] for r in results]
    aerial_psnr = [r["aerial_psnr"] for r in results]
    cpu_lat = [r["cpu_lat_ms"] for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0))

    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    ax1.scatter(sizes, aerial_psnr, c=colors, s=150, zorder=5)
    for i, txt in enumerate(names):
        ax1.annotate(
            f"{txt}\n({sizes[i]:.0f} KB | {aerial_psnr[i]:.2f} dB)",
            (sizes[i], aerial_psnr[i]),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=8.5,
        )
    ax1.set_title("SWaP-C Memory Trade-Off: Aerial PSNR vs. Footprint")
    ax1.set_xlabel("Model Checkpoint Footprint (KB) [Lower = Better]")
    ax1.set_ylabel("Aerial Test PSNR (dB) [Higher = Better]")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.margins(0.24)

    bars = ax2.bar(names, cpu_lat, color=colors, width=0.5)
    ax2.set_title("Embedded CPU Inference Latency (ms / 256x256 Image)")
    ax2.set_ylabel("Mean Latency (ms) [Lower = Faster]")
    ax2.tick_params(axis="x", rotation=15)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.5)
    for bar, lat in zip(bars, cpu_lat):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.25,
            f"{lat:.2f} ms",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )

    plt.tight_layout()
    out_fig = RESULTS_DIR / "novelty2_swapc_pareto.png"
    plt.savefig(out_fig, dpi=200)
    plt.close()
    log(f"Saved SWaP-C Pareto trade-off chart -> {out_fig}")


def main():
    script_t0 = time.perf_counter()
    log("=== STARTING NOVELTY 2: SWaP-C HARDWARE EFFICIENCY BENCHMARK ===")
    log(f"System Info : OS={platform.system()} {platform.release()} | CPU={platform.processor()}")
    log(f"Runtime Env : Python={platform.python_version()} | PyTorch={torch.__version__} | QuantEngine={torch.backends.quantized.engine}")
    if torch.cuda.is_available():
        log(f"GPU Detected: {torch.cuda.get_device_name(0)} (Benchmarking INT8/Pruned on CPU for embedded edge target)")

    ft_ckpt = CKPT_DIR / "pcnet_aerial_finetuned_gamma025.pth"
    set11_paths = sorted((DATA_DIR / "Set11").glob("*.*"))
    aerial_paths = get_aerial_test_subset(n_samples=100, seed=42)
    log(f"Loaded Checkpoint : {ft_ckpt}")
    log(f"Evaluation Sets   : Set11 ({len(set11_paths)} images) & UC Merced Aerial Subset ({len(aerial_paths)} images)")

    base_fp32 = UnfoldedPCNet(subrate=0.25, patch_size=32, num_stages=4, channels=32)
    base_fp32.load_state_dict(torch.load(ft_ckpt, map_location="cpu", weights_only=True))
    base_fp32.eval()

    log("\n--- Building Compressed & Quantized Embedded Model Variants ---")
    mod_fp32 = copy.deepcopy(base_fp32)
    mod_int8 = apply_int8_quantization(base_fp32, label="INT8-Only")
    mod_pruned = apply_structured_pruning(base_fp32, amount=0.30)
    mod_hybrid = apply_int8_quantization(mod_pruned, label="Pruned30%+INT8")

    variants = [
        ("1. FP32 Baseline", mod_fp32, torch.device("cpu")),
        ("2. INT8 Quantized", mod_int8, torch.device("cpu")),
        ("3. Pruned 30% (FP32)", mod_pruned, torch.device("cpu")),
        ("4. Pruned 30% + INT8", mod_hybrid, torch.device("cpu")),
    ]

    log("\n--- Running Detailed Inference & SWaP-C Telemetry ---")
    summary_rows = []
    base_size_kb = None
    base_lat_ms = None

    for name, mod, dev in variants:
        log(f"Evaluating [{name}] ...")
        size_kb, total_el, nz_el, sparsity_pct = get_model_stats(mod)
        s11 = benchmark_variant(mod, set11_paths, dev, dataset_name="Set11")
        aer = benchmark_variant(mod, aerial_paths, dev, dataset_name="Aerial")

        if base_size_kb is None:
            base_size_kb = size_kb
            base_lat_ms = aer["lat_mean_ms"]

        size_ratio = base_size_kb / max(size_kb, 1e-6)
        speedup = base_lat_ms / max(aer["lat_mean_ms"], 1e-6)

        row = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "name": name,
            "size_kb": round(size_kb, 2),
            "compression_x": round(size_ratio, 2),
            "total_params": total_el,
            "nonzero_params": nz_el,
            "sparsity_pct": round(sparsity_pct, 2),
            "set11_psnr": round(s11["psnr_mean"], 2),
            "set11_ssim": round(s11["ssim_mean"], 4),
            "aerial_psnr": round(aer["psnr_mean"], 2),
            "aerial_psnr_std": round(aer["psnr_std"], 2),
            "aerial_ssim": round(aer["ssim_mean"], 4),
            "cpu_lat_ms": round(aer["lat_mean_ms"], 2),
            "cpu_lat_std_ms": round(aer["lat_std_ms"], 2),
            "cpu_lat_p95_ms": round(aer["lat_p95_ms"], 2),
            "throughput_fps": round(aer["fps"], 1),
            "speedup_x": round(speedup, 2),
            "eval_duration_s": round(s11["eval_time_s"] + aer["eval_time_s"], 2),
        }
        summary_rows.append(row)

        log(
            f"  -> Footprint: {size_kb:7.2f} KB ({size_ratio:.2f}x smaller) | "
            f"Non-Zero Params: {nz_el}/{total_el} (Sparsity: {sparsity_pct:.1f}%)"
        )
        log(
            f"  -> Latency  : {aer['lat_mean_ms']:.2f} ± {aer['lat_std_ms']:.2f} ms "
            f"(P95: {aer['lat_p95_ms']:.2f} ms | {aer['fps']:.1f} FPS | {speedup:.2f}x speedup)"
        )
        log(
            f"  -> Accuracy : Set11 = {s11['psnr_mean']:.2f} dB (SSIM {s11['ssim_mean']:.4f}) | "
            f"Aerial = {aer['psnr_mean']:.2f} ± {aer['psnr_std']:.2f} dB (SSIM {aer['ssim_mean']:.4f}) "
            f"[Eval took {row['eval_duration_s']:.2f}s]"
        )

    # Save CSV report with full timestamps and telemetry
    csv_path = RESULTS_DIR / "novelty2_swapc_benchmark.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    log(f"\nSaved complete telemetry CSV -> {csv_path}")

    # Save INT8 deployment checkpoint
    int8_ckpt = CKPT_DIR / "pcnet_aerial_int8_gamma025.pth"
    torch.save(mod_int8.state_dict(), int8_ckpt)
    log(f"Saved INT8 deployment checkpoint -> {int8_ckpt}")

    plot_swapc_pareto(summary_rows)

    total_sec = time.perf_counter() - script_t0
    log(f"=== COMPLETED NOVELTY 2 IN {total_sec:.2f} SECONDS ===")


if __name__ == "__main__":
    main()