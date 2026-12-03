import time  # AI-generated (Claude Opus 5.5 (Anthropic)): used to time each epoch
from pathlib import Path

import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from models.cnn import SimpleCNN
from schedulers.simple_noise_scheduler import SimpleNoiseScheduler


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "out"
CHECKPOINT_PATH = DATA_DIR / "simple_cnn_diffusion.pth"

# Edit these values if you want a faster or smaller training run.
# This script assumes MNIST has already been downloaded by 0_download_mnist.py.
# Students can inspect the first 3 images from `dataset` and test noise addition
# with `scheduler.add_noise(...)` before the main training loop if desired.
# NUM_STEPS: total number of diffusion steps in the scheduler.
# BETA_START and BETA_END: the scheduler linearly increases the noise level
# from BETA_START to BETA_END across NUM_STEPS steps.
BATCH_SIZE = 128
EPOCHS = 80
LEARNING_RATE = 1e-3
NUM_STEPS = 10000
BETA_START = 1e-4
BETA_END = 0.02
HIDDEN_CHANNELS = 256


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )

    # ==================== Part 1: Data Loading and Exploration ====================
    # Students should load the MNIST training dataset here.
    # Students should also inspect:
    # 1. len(dataset)
    # 2. dataset[0][0].shape
    # 3. the first 3 images, e.g. dataset[i][0] for i in range(3)
    # They may save the first 3 images with torchvision.utils.save_image(...)
    # or plot them with matplotlib and then place the results in README.md.
    # ============================================================================
    # ******************* REMOVE THIS SOLUTION BLOCK BEFORE SENDING TO STUDENTS *******************

    # TODO 1: add code to load the data that you have downloaded
    # ===== AI-GENERATED CODE BEGIN (Claude Opus 5.5 (Anthropic)) =====
    # MNIST was already downloaded by 0_download_mnist.py, so download=False here.
    dataset = torchvision.datasets.MNIST(
        root=DATA_DIR,
        train=True,
        download=False,
        transform=transform,
    )

    # --- Initial exploration ---
    print(f"Number of training samples: {len(dataset)}")
    print(f"Image shape: {dataset[0][0].shape}")
    print(f"Pixel range after normalization: [{dataset[0][0].min():.1f}, {dataset[0][0].max():.1f}]")

    # Collect the first 3 images (and their labels) from the training set.
    first_three_images = torch.stack([dataset[i][0] for i in range(3)]).to(device)
    first_three_labels = [dataset[i][1] for i in range(3)]
    print(f"Labels of the first 3 images: {first_three_labels}")

    # Images are in [-1, 1]; map back to [0, 1] before saving.
    torchvision.utils.save_image(
        (first_three_images + 1.0) / 2.0,
        OUT_DIR / "first_3_images.png",
        nrow=3,
    )
    print(f"Saved first 3 images to: {OUT_DIR / 'first_3_images.png'}")
    # ===== AI-GENERATED CODE END =====

    # ******************* END REMOVE BLOCK ********************************************************

    data_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # ==================== Part 2: Demonstrate Noise Adding ====================
    # Students should reuse the first 3 images from Part 1 in this section.
    # Suggested operations:
    # 1. sample Gaussian noise with torch.randn_like(...)
    # 2. choose timesteps with torch.tensor([...]) or similar
    # 3. call scheduler.add_noise(first_three_images, timesteps, noise)
    # 4. save or plot the noisy images and compare them with the clean images
    # =========================================================================
    # The scheduler controls how much noise is added at each diffusion step.
    # num_steps: total number of forward/reverse diffusion steps
    # beta_start: noise level at the beginning of the schedule
    # beta_end: noise level at the end of the schedule
    # ******************* REMOVE THIS SOLUTION BLOCK BEFORE SENDING TO STUDENTS *******************

    # TODO 2: use the NUM_STEPS, BETA_START, BETA_END, and device to initialize a schedular 
    #         using the given SimpleNoiseSchedular class
    # ===== AI-GENERATED CODE BEGIN (Claude Opus 5.5 (Anthropic)) =====
    scheduler = SimpleNoiseScheduler(
        num_steps=NUM_STEPS,
        beta_start=BETA_START,
        beta_end=BETA_END,
        device=device,
    )

    torch.manual_seed(0)  # makes the noise demo reproducible

    # (a) Add noise to the first 3 images, one timestep per image.
    demo_noise = torch.randn_like(first_three_images)
    demo_timesteps = torch.tensor([10, 50, 100], device=device)
    noisy_three = scheduler.add_noise(first_three_images, demo_timesteps, demo_noise)

    # Top row: originals, bottom row: noisy versions at t = 10, 50, 100.
    torchvision.utils.save_image(
        ((torch.cat([first_three_images, noisy_three]) + 1.0) / 2.0).clamp(0.0, 1.0),
        OUT_DIR / "noise_demo_t10_t50_t100.png",
        nrow=3,
    )
    print(f"Saved noise demo (t=10, 50, 100) to: {OUT_DIR / 'noise_demo_t10_t50_t100.png'}")

    # (b) Same 3 images across a wider range of timesteps, so the fade into
    #     pure noise is visible. Each row is one image; each column is one timestep.
    sweep_steps = [0, 100, 500, 1000, 2000, 5000, NUM_STEPS - 1]
    sweep_columns = []
    for t in sweep_steps:
        t_batch = torch.full((first_three_images.size(0),), t, device=device, dtype=torch.long)
        sweep_columns.append(scheduler.add_noise(first_three_images, t_batch, demo_noise))
        alpha_bar_t = scheduler.alpha_bars[t].item()
        print(f"t={t:5d}  signal scale sqrt(alpha_bar)={alpha_bar_t ** 0.5:.4f}  "
              f"noise scale sqrt(1-alpha_bar)={(1 - alpha_bar_t) ** 0.5:.4f}")
    sweep_grid = torch.stack(sweep_columns, dim=1).view(-1, 1, 28, 28)
    torchvision.utils.save_image(
        ((sweep_grid + 1.0) / 2.0).clamp(0.0, 1.0),
        OUT_DIR / "noise_sweep.png",
        nrow=len(sweep_steps),
    )
    print(f"Saved noise sweep to: {OUT_DIR / 'noise_sweep.png'}")
    # ===== AI-GENERATED CODE END =====

    # ******************* END REMOVE BLOCK ********************************************************

    # ==================== Part 3: Instantiate Model, Loss, Optimizer ====================
    # Students should understand how the model, optimizer, and loss function
    # are created before training starts.
    # ====================================================================================
    
    model = SimpleCNN(hidden_channels=HIDDEN_CHANNELS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    loss_history: list[float] = []

    # ==================== Part 3: Training Loop ====================
    # Students should follow the main diffusion training steps in this loop:
    # 1. sample noise
    # 2. sample timesteps
    # 3. add noise to clean images
    # 4. predict the noise with the CNN
    # 5. compute MSE loss
    # 6. backpropagate and update the model
    # ===============================================================
    # ******************* REMOVE THIS SOLUTION BLOCK BEFORE SENDING TO STUDENTS *******************
    
    # TODO 3: add your training code 
    # ===== AI-GENERATED CODE BEGIN (Claude Opus 5.5 (Anthropic)) =====
    print(f"Training for {EPOCHS} epochs on {len(dataset)} images "
          f"({len(data_loader)} batches per epoch)")
    model.train()
    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()
        running_loss = 0.0

        for clean_images, _ in data_loader:  # labels are not needed
            clean_images = clean_images.to(device)

            # 1. sample Gaussian noise with the same shape as the images
            noise = torch.randn_like(clean_images)

            # 2. sample a random timestep in [0, NUM_STEPS) for every image
            timesteps = torch.randint(
                0, scheduler.num_steps, (clean_images.size(0),), device=device, dtype=torch.long
            )

            # 3. forward diffusion: x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise
            noisy_images = scheduler.add_noise(clean_images, timesteps, noise)

            # 4. the CNN predicts the noise that was added
            predicted_noise = model(noisy_images)

            # 5. MSE between predicted noise and true noise
            loss = loss_fn(predicted_noise, noise)

            # 6. backpropagate and update the weights
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * clean_images.size(0)

        epoch_loss = running_loss / len(dataset)
        loss_history.append(epoch_loss)
        print(f"Epoch {epoch:3d}/{EPOCHS}  loss: {epoch_loss:.6f}  "
              f"({time.time() - epoch_start:.1f}s)")
    # ===== AI-GENERATED CODE END =====

    # ******************* END REMOVE BLOCK ********************************************************

    # ==================== Part 3: Save the Model Checkpoint ====================
    # Students must save the trained weights and the scheduler/model settings
    # needed later for inference:
    # - model_state_dict
    # - hidden_channels
    # - num_steps
    # - beta_start
    # - beta_end
    # ==========================================================================
    
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "num_steps": NUM_STEPS,
            "hidden_channels": HIDDEN_CHANNELS,
            "beta_start": BETA_START,
            "beta_end": BETA_END,
            "uses_timestep_conditioning": False,
        },
        CHECKPOINT_PATH,
    )
    
    with open(OUT_DIR / "loss_history.csv", "w", encoding="utf-8") as file_obj:
        file_obj.write("epoch,loss\n")
        for epoch, loss_value in enumerate(loss_history, start=1):
            file_obj.write(f"{epoch},{loss_value:.8f}\n")

    print(f"Saved checkpoint to: {CHECKPOINT_PATH}")
    print(f"Saved loss history to: {OUT_DIR / 'loss_history.csv'}")


if __name__ == "__main__":
    main()
