# Hardware-Aware Deep Compressed Sensing for Aerial Surveillance

**CS877 Artificial Intelligence and Machine Learning — Project Deliverable 3**  
**Author:** Muhammad Irfan Yasin (Reg. No.: 623957)  
**Program:** MS Electrical Engineering  
**Affiliation:** School of Electrical Engineering and Computer Science (SEECS), National University of Sciences and Technology (NUST), Islamabad, Pakistan  
**Email:** mirfan.msee26seecs@seecs.edu.pk  
**Release Tag:** `d3-final`

---

## Overview

This repository contains the source code, multi-seed experiment logs, evaluation CSVs, figures, and final IEEE-formatted report extending **Practical Compact Deep Compressed Sensing (PCNet)** for resource-constrained embedded aerial surveillance at a subrate of **$\gamma = 0.25$**.

The framework addresses three practical deployment bottlenecks:
1. **Novelty 1 — $\Phi$-Frozen Aerial Domain Adaptation:** Locks the physical sensing matrix $\Phi$ to preserve optical hardware compatibility while fine-tuning the unfolded proximal denoiser stages on the 21-class **UC Merced Land Use** dataset across multiple random seeds (`0, 42, 123`).
2. **Novelty 2 — SWaP-C Symmetric INT8 Quantization:** Benchmarks post-training symmetric INT8 quantization of the linear initialization layer $W_{\text{init}}$ against uncalibrated structural channel pruning.
3. **Novelty 3 — Blind Affine Drift Calibration & Cross-Patch Deblocking:** Integrates a lightweight measurement-domain affine drift estimator ($\mathcal{C}_{\psi}$) and a full-frame residual deblocking refiner ($\mathcal{F}_{\omega}$) to handle Poisson photon shot noise, thermal gain/bias drift, and block-boundary seams.

---

## Key Empirical Results ($\gamma = 0.25$)

### Novelty 1: $\Phi$-Frozen Aerial Adaptation (UC Merced, 420 test images, Seeds `0, 42, 123`)
| Surveillance Class | Zero-Shot (dB / SSIM) | Fine-Tuned (dB / SSIM) | Gain |
| :--- | :---: | :---: | :---: |
| *airplane* | 34.53 / 0.9327 | **34.82 / 0.9355** | +0.29 dB |
| *runway* | 34.27 / 0.9151 | **34.62 / 0.9193** | +0.34 dB |
| *harbor* | 30.77 / 0.9478 | **31.29 / 0.9502** | **+0.53 dB** |
| *storagetanks* | 35.14 / 0.9387 | **35.29 / 0.9404** | +0.15 dB |
| *buildings* | 35.54 / 0.9677 | **36.06 / 0.9697** | **+0.52 dB** |
| **Overall (420 imgs)** | 33.82 / 0.9270 | **34.07 / 0.9293** | **+0.26 dB** |

### Novelty 2: SWaP-C Footprint vs. Reconstruction Quality
| Model Variant | Checkpoint Size (KB) | Compression | Aerial PSNR | CPU Latency |
| :--- | :---: | :---: | :---: | :---: |
| FP32 Baseline | 2,215.80 | 1.00× | 36.37 dB | 37.52 ms |
| **INT8 Quantized (Ours)** | **1,448.56** | **1.53×** | **36.37 dB** | 37.65 ms |
| Pruned 30% (FP32) | 2,215.80 | — | 25.12 dB | 36.13 ms |
| Pruned 30% + INT8 | 1,448.56 | — | 25.10 dB | 35.74 ms |

### Novelty 3: Sensor Noise & Thermal Drift Robustness (Seed `123`)
| Sensor Condition | Std. PCNet (dB / SSIM) | Ours ($\mathcal{C}_\psi + \mathcal{F}_\omega$) | Gain |
| :--- | :---: | :---: | :---: |
| Clean Ideal Sensor | 35.44 / 0.9293 | 33.56 / 0.8947 | -1.88 dB |
| Mild Poisson ($\alpha = 120$) | 21.88 / 0.4597 | **26.24 / 0.6516** | **+4.36 dB** |
| Harsh Poisson ($\alpha = 40$) | 17.27 / 0.2805 | **22.99 / 0.5013** | **+5.72 dB** |
| Thermal Drift (+8%, +0.03) | 26.37 / 0.9087 | 26.31 / 0.8879 | -0.06 dB |
| Extreme Drift (-12%, +0.05) | 23.02 / 0.8581 | **23.11 / 0.8628** | +0.09 dB |
| **Combined Flight Stress** | 18.20 / 0.3393 | **23.05 / 0.5755** | **+4.85 dB** |

---

## Repository Contents

* `CS877_623957_Irfan.tex` — Final two-column IEEE-formatted LaTeX report.
* `references.bib` — BibTeX bibliography file.
* `run_multiseed.py` — Multi-seed verification script (`0, 42, 123`).
* `5_novelty3_noise.py` — Blind affine drift calibration and deblocking evaluation script.
* `results_novelty/` — Experiment CSV summaries, logs, and INT8 weight exports (`fc_recon_weights_int8.csv`).
* `figures/` — Result plots and visual comparisons.

*(Large datasets such as `UCMerced_LandUse/` and binary `.pth` model checkpoints are excluded via `.gitignore`.)*

---

## Environment & Reproduction

* **Hardware:** Intel Core i5-12400F CPU, 16 GB RAM, NVIDIA GeForce GTX 960 GPU (4 GB VRAM)
* **Software:** Python 3, PyTorch

```bash
# Run multi-seed evaluation
python run_multiseed.py

# Run Novelty 3 noise & thermal drift calibration evaluation
python 5_novelty3_noise.py
