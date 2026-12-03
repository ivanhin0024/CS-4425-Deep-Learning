from pathlib import Path

import torch
from torchvision.utils import save_image

from models.cnn import SimpleCNN
from schedulers.simple_noise_scheduler import SimpleNoiseScheduler


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "out"
CHECKPOINT_PATH = DATA_DIR / "simple_cnn_diffusion.pth"

# Edit these values if you want different outputs.
NUM_START_NOISES = 3
GRID_SIZE = 3
# ===== AI-GENERATED CODE BEGIN (Claude Opus 5.5 (Anthropic)) =====
# Timestep to start the reverse process from (instead of num_steps - 1).
# The CNN is not given the timestep, so during the ~7000 steps where the
# input is pure noise (t > ~3000, sqrt(alpha_bar) < 0.03) its small bias toward
# the MNIST background accumulates and erases every sample to a flat black
# image. At t = 3000 a training image is already ~100% noise, so starting from
# pure Gaussian noise here is still valid. See 3_diagnose_sampling.py.
START_STEP = 3000
# ===== AI-GENERATED CODE END =====


def denormalize(images: torch.Tensor) -> torch.Tensor:
    return ((images.cpu() + 1.0) / 2.0).clamp(0.0, 1.0)


def run_reverse_diffusion(
    model: SimpleCNN,
    scheduler: SimpleNoiseScheduler,
    images: torch.Tensor,
    start_step: int | None = None,  # AI-generated (Claude Opus 5.5 (Anthropic)): optional start step
) -> torch.Tensor:
    # ===== AI-GENERATED CODE BEGIN (Claude Opus 5.5 (Anthropic)) =====
    if start_step is None:
        start_step = scheduler.num_steps - 1
    # ===== AI-GENERATED CODE END =====
    with torch.no_grad():
        for step in range(start_step, -1, -1):  # AI-modified (Claude Opus 5.5 (Anthropic)): was num_steps - 1
            timestep = torch.full((images.size(0),), step, device=images.device, dtype=torch.long)
            predicted_noise = model(images)
            images = scheduler.sample_prev_step(images, timestep, predicted_noise)
    return images


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ==================== Part 4: Load the Trained Model and Scheduler ====================
    # Students should load the checkpoint, rebuild the CNN, load the trained
    # weights, and rebuild the scheduler with the saved parameters here.
    # ======================================================================================
    # ******************* REMOVE THIS SOLUTION BLOCK BEFORE SENDING TO STUDENTS *******************

    # TODO 1: load the saved model
    # ===== AI-GENERATED CODE BEGIN (Claude Opus 5.5 (Anthropic)) =====
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    model = SimpleCNN(hidden_channels=checkpoint["hidden_channels"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()  # inference mode
    print(f"Loaded checkpoint from: {CHECKPOINT_PATH} "
          f"(hidden_channels={checkpoint['hidden_channels']})")

    # TODO 2: Inialize the scheduler using the parameters in the saved model
    scheduler = SimpleNoiseScheduler(
        num_steps=checkpoint["num_steps"],
        beta_start=checkpoint["beta_start"],
        beta_end=checkpoint["beta_end"],
        device=device,
    )
    print(f"Scheduler: num_steps={checkpoint['num_steps']}, "
          f"beta_start={checkpoint['beta_start']}, beta_end={checkpoint['beta_end']}")

    torch.manual_seed(0)  # reproducible starting noise
    print(f"Reverse diffusion: t = {START_STEP} -> 0")
    # ===== AI-GENERATED CODE END =====

    # ******************* END REMOVE BLOCK ********************************************************

    # ==================== Part 4: Generate 3 Starting Noise Images ====================
    # Students should create 3 random Gaussian noise images here and save them.
    # ============================================================================
    start_noise = torch.randn(NUM_START_NOISES, 1, 28, 28, device=device)
    save_image(denormalize(start_noise), OUT_DIR / "starting_noise_3.png", nrow=3)
    
    # ==================== Part 4: Run Reverse Diffusion from 3 Start Points ====================
    # Students should denoise the 3 starting noise images here.
    # ===========================================================================================
    generated_from_three = run_reverse_diffusion(model, scheduler, start_noise, START_STEP)  # AI-modified (Claude Opus 5.5 (Anthropic)): added START_STEP
    save_image(denormalize(generated_from_three), OUT_DIR / "generated_from_3_noise.png", nrow=3)
    
    # ==================== Part 4: Generate a 3x3 Grid of Samples ====================
    # Students should also generate 9 samples and save them in a 3x3 grid.
    # =================================================================================
    grid_noise = torch.randn(GRID_SIZE * GRID_SIZE, 1, 28, 28, device=device)
    generated_grid = run_reverse_diffusion(model, scheduler, grid_noise, START_STEP)  # AI-modified (Claude Opus 5.5 (Anthropic)): added START_STEP
    save_image(denormalize(generated_grid), OUT_DIR / "generated_grid_3x3.png", nrow=GRID_SIZE)
    
    print(f"Saved starting noise images to: {OUT_DIR / 'starting_noise_3.png'}")
    print(f"Saved generated images from 3 start points to: {OUT_DIR / 'generated_from_3_noise.png'}")
    print(f"Saved 3x3 generated grid to: {OUT_DIR / 'generated_grid_3x3.png'}")


if __name__ == "__main__":
    main()
