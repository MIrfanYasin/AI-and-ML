from pathlib import Path
import numpy as np
import torch

CKPT_PATH = Path(r"G:\Irfan MS Work\AIML\Project\checkpoints_novelty\pcnet_aerial_finetuned_gamma025.pth")

# Load the state_dict onto CPU so it doesn't disturb your GPU training
state_dict = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)

print(f"Inspecting: {CKPT_PATH.name}")
print(f"Total parameter tensors: {len(state_dict)}\n")
print(f"{'Layer Name':<38} | {'Shape':<18} | {'Dtype':<12} | {'Min':>8} | {'Max':>8} | {'Mean':>8}")
print("-" * 106)

for name, tensor in state_dict.items():
    # Handle both standard FP32 tensors and quantized INT8 tensors
    if isinstance(tensor, torch.Tensor):
        t_float = tensor.dequantize() if tensor.is_quantized else tensor.float()
        shape_str = str(tuple(tensor.shape))
        dtype_str = str(tensor.dtype).replace("torch.", "")
        print(
            f"{name:<38} | {shape_str:<18} | {dtype_str:<12} | "
            f"{t_float.min().item():8.4f} | {t_float.max().item():8.4f} | {t_float.mean().item():8.4f}"
        )
    else:
        print(f"{name:<38} | {'(packed/meta)':<18} | {type(tensor).__name__:<12} |      N/A |      N/A |      N/A")

# --- Print actual numbers from specific weights & biases ---
print("\n--- Sample Values: Stage 0 First Conv2d Bias ---")
print(state_dict["stages.0.denoiser.0.bias"].numpy())

print("\n--- Sample Values: Stage 0 First Conv2d Filter #0 (3x3 kernel) ---")
print(state_dict["stages.0.denoiser.0.weight"][0, 0].numpy())

print("\n--- Sample Values: Learned Step Size (rho) Across All 4 Stages ---")
for s in range(4):
    print(f"Stage {s} rho = {state_dict[f'stages.{s}.rho'].item():.6f}")
np.savetxt("phi_matrix.csv", state_dict["phi"].numpy(), delimiter=",", fmt="%.6f")
np.savetxt("fc_recon_weights.csv", state_dict["fc_recon.weight"].numpy(), delimiter=",", fmt="%.6f")
print("Exported phi_matrix.csv and fc_recon_weights.csv")