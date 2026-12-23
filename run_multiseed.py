import os
import subprocess
import numpy as np
import pandas as pd
import re
from pathlib import Path

SEEDS = [0, 42, 123]
PROJECT_DIR = Path(__file__).parent
OUT_DIR = PROJECT_DIR / "results_novelty" / "multiseed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SCRIPTS = [
    ("novelty1_aerial", "3_novelty1_aerial.py"),
    ("novelty3_noise",  "5_novelty3_noise.py"),
]

PSNR_PAT = re.compile(r"PSNR[:\s=]+([0-9]+\.[0-9]+)", re.IGNORECASE)
SSIM_PAT = re.compile(r"SSIM[:\s=]+([0-9]+\.[0-9]+)", re.IGNORECASE)

summary_rows = []

for label, script_name in SCRIPTS:
    script_path = PROJECT_DIR / script_name
    if not script_path.exists():
        print(f"[SKIP] {script_name} not found.")
        continue

    psnr_list, ssim_list = [], []
    print(f"\n{'='*60}\nRunning {label} ({script_name}) across seeds {SEEDS}\n{'='*60}")

    for seed in SEEDS:
        env = os.environ.copy()
        env["RUN_SEED"] = str(seed)
        log_file = OUT_DIR / f"{label}_seed{seed}.log"
        print(f"\n -> Seed {seed} ... (streaming live & saving to {log_file.name})\n")

        captured = []
        with open(log_file, "w", encoding="utf-8") as f:
            proc = subprocess.Popen(
                ["python", "-u", str(script_path)],
                cwd=str(PROJECT_DIR),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            for line in proc.stdout:
                print(line, end="")      # show live in PowerShell
                f.write(line)            # write live to log file
                captured.append(line)
            proc.wait()

        full_out = "".join(captured)
        if proc.returncode != 0:
            print(f"    [ERROR] Seed {seed} failed! Check {log_file}")
            continue

        psnrs = PSNR_PAT.findall(full_out)
        ssims = SSIM_PAT.findall(full_out)
        p_val = float(psnrs[-1]) if psnrs else np.nan
        s_val = float(ssims[-1]) if ssims else np.nan
        psnr_list.append(p_val)
        ssim_list.append(s_val)
        print(f"\n    Done! Captured -> PSNR: {p_val:.2f} dB | SSIM: {s_val:.4f}")

    psnr_arr = np.array([x for x in psnr_list if not np.isnan(x)])
    ssim_arr = np.array([x for x in ssim_list if not np.isnan(x)])

    summary_rows.append({
        "Experiment": label,
        "Seeds": str(SEEDS),
        "PSNR_Values": [round(float(x), 2) for x in psnr_arr],
        "PSNR_Mean": round(float(psnr_arr.mean()), 2) if len(psnr_arr) else np.nan,
        "PSNR_Std":  round(float(psnr_arr.std(ddof=1)), 2) if len(psnr_arr) > 1 else 0.0,
        "SSIM_Values": [round(float(x), 4) for x in ssim_arr],
        "SSIM_Mean": round(float(ssim_arr.mean()), 4) if len(ssim_arr) else np.nan,
        "SSIM_Std":  round(float(ssim_arr.std(ddof=1)), 4) if len(ssim_arr) > 1 else 0.0,
    })

df = pd.DataFrame(summary_rows)
csv_path = OUT_DIR / "multiseed_summary.csv"
df.to_csv(csv_path, index=False)

print(f"\n{'='*60}\nMULTI-SEED SUMMARY SAVED TO: {csv_path}\n{'='*60}")
for _, r in df.iterrows():
    print(
        f"{r['Experiment']:18s} | "
        f"PSNR: {r['PSNR_Mean']:.2f} ± {r['PSNR_Std']:.2f} dB | "
        f"SSIM: {r['SSIM_Mean']:.4f} ± {r['SSIM_Std']:.4f}"
    )