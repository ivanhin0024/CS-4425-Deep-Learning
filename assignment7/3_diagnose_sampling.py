# AI DISCLOSURE: This entire file was written by Claude Opus 5.5 (Anthropic)
# as an AI assistant for this assignment; reviewed and run by the student.
"""Diagnostic: effect of the starting timestep on reverse diffusion.

The scheduler has 10000 steps, but by t ~ 2000 a training image is already
~99% noise (sqrt(alpha_bar) = 0.12). This script starts the provided reverse
process from pure noise at several starting timesteps and compares the results.
"""
from pathlib import Path

import torch
from torchvision.utils import save_image

from models.cnn import SimpleCNN
from schedulers.simple_noise_scheduler import SimpleNoiseScheduler

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "out" / "diagnose"
CHECKPOINT_PATH = BASE_DIR / "data" / "simple_cnn_diffusion.pth"
START_STEPS = [1000, 1500, 2000, 2500, 3000, 5000, 9999]


def to_img(x):
    return ((x.cpu() + 1.0) / 2.0).clamp(0.0, 1.0)


def run(model, s, x, start_step):
    with torch.no_grad():
        for step in range(start_step, -1, -1):
            t = torch.full((x.size(0),), step, device=x.device, dtype=torch.long)
            x = s.sample_prev_step(x, t, model(x))
    return x


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
    model = SimpleCNN(hidden_channels=ckpt["hidden_channels"]).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])
    s = SimpleNoiseScheduler(ckpt["num_steps"], ckpt["beta_start"], ckpt["beta_end"], device)

    rows = []
    for start_step in START_STEPS:
        torch.manual_seed(0)
        x = run(model, s, torch.randn(9, 1, 28, 28, device=device), start_step)
        rows.append(x[:6])
        save_image(to_img(x), OUT_DIR / f"start_{start_step}_3x3.png", nrow=3)
        print(f"start t={start_step:5d}: min={x.min():7.3f} max={x.max():7.3f} "
              f"mean={x.mean():7.3f} std={x.std():6.3f}")
    # one row per starting timestep, 6 samples each
    save_image(to_img(torch.cat(rows)), OUT_DIR / "start_step_comparison.png", nrow=6)
    print("(real MNIST for reference: mean ~ -0.74, std ~ 0.62)")
    print(f"Saved diagnostic images to: {OUT_DIR}")


if __name__ == "__main__":
    main()
