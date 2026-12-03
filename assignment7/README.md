# Assignment 7: Simple Diffusion Model on MNIST

A simple DDPM-style diffusion pipeline that generates handwritten MNIST digits. It downloads the data, adds Gaussian noise through the forward process, trains a CNN to predict that noise, and runs reverse diffusion to generate new images from random noise.

## Setup and How to Run

### 1. Install the required packages

Python 3.10+ is required. A CUDA GPU is strongly recommended: training took about 47 minutes on a GPU.

```bash
pip install -r requirements.txt
```

`requirements.txt` contains `torch`, `torchvision`, `numpy` and `matplotlib`. For GPU support, install the CUDA build of PyTorch from <https://pytorch.org/get-started/locally/>, for example:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### 2. Run the code (from the project folder, in this order)

```bash
python 0_download_mnist.py              # Part 1: download MNIST into data/
python 1_train_simple_diffusion.py      # Parts 1-3: explore data, noise demo, train the CNN (80 epochs)
python plot_loss.py                     # Part 5: plot out/loss_history.csv -> out/loss_curve.png
python 2_inference_simple_diffusion.py  # Part 4: generate images with reverse diffusion
python 3_diagnose_sampling.py           # (optional) compare reverse-diffusion starting steps
```

### Project structure

```
assignment7/
├── data/                              MNIST files and the trained checkpoint simple_cnn_diffusion.pth
├── models/cnn.py                      SimpleCNN noise predictor
├── schedulers/simple_noise_scheduler.py   linear-beta DDPM scheduler (provided)
├── 0_download_mnist.py                downloads MNIST (provided)
├── 1_train_simple_diffusion.py        data exploration, noise demo, training
├── 2_inference_simple_diffusion.py    reverse diffusion and sample generation
├── 3_diagnose_sampling.py             starting-step experiment for reverse diffusion
├── plot_loss.py                       training loss plot
├── requirements.txt
└── out/                               all generated figures, loss_history.csv
```

All output images are saved in `out/`.

---

## Part 1: Data Loading and Exploration

### Download and load the dataset

MNIST was downloaded into the `data/` folder with the provided script:

```bash
python 0_download_mnist.py
```

The training set is then loaded in `1_train_simple_diffusion.py` with `download=False`:

```python
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

dataset = torchvision.datasets.MNIST(
    root=DATA_DIR,
    train=True,
    download=False,
    transform=transform,
)
```

### Initial exploration

```python
print(len(dataset))           # number of samples
print(dataset[0][0].shape)    # shape of one image
first_three_images = torch.stack([dataset[i][0] for i in range(3)])
torchvision.utils.save_image((first_three_images + 1) / 2, OUT_DIR / "first_3_images.png", nrow=3)
```

Output:

```
Number of training samples: 60000
Image shape: torch.Size([1, 28, 28])
Pixel range after normalization: [-1.0, 1.0]
Labels of the first 3 images: [5, 0, 4]
```

| Property | Value |
|---|---|
| Training samples | 60,000 |
| Image shape | `[1, 28, 28]` (1 grayscale channel, 28 × 28 pixels) |
| Pixel range | `[-1, 1]` (after `Normalize((0.5,), (0.5,))`) |
| Labels of first 3 images | 5, 0, 4 |

### First 3 training images

![First 3 MNIST training images](out/first_3_images.png)

Each sample is a single-channel 28 × 28 grayscale image of a handwritten digit: a white stroke on a black background. The pixels are scaled to [-1, 1], which matches the range of the standard Gaussian noise that the diffusion process adds. That is why this normalization is used: clean images and noise sit on a comparable scale. The images are mapped back to [0, 1] before saving.

## Part 2: Demonstrate Noise Adding

### Create the noise scheduler

```python
from schedulers.simple_noise_scheduler import SimpleNoiseScheduler

scheduler = SimpleNoiseScheduler(
    num_steps=NUM_STEPS,     # 10000 total diffusion steps
    beta_start=BETA_START,   # 1e-4, noise level at the first step
    beta_end=BETA_END,       # 0.02, noise level at the last step
    device=device,
)
```

The scheduler raises β linearly from `beta_start` to `beta_end` over `num_steps` steps and precomputes ᾱ_t = ∏(1 − β_s). The forward process jumps straight to any timestep t in one step:

x_t = √ᾱ_t · x_0 + √(1 − ᾱ_t) · ε,  ε ~ N(0, I)

### Add noise to the first 3 images

```python
torch.manual_seed(0)
demo_noise = torch.randn_like(first_three_images)            # Gaussian noise
demo_timesteps = torch.tensor([10, 50, 100], device=device)  # one timestep per image
noisy_three = scheduler.add_noise(first_three_images, demo_timesteps, demo_noise)
```

**Top row:** original images. **Bottom row:** the same images after noise at t = 10, 50 and 100.

![Noise added at t = 10, 50, 100](out/noise_demo_t10_t50_t100.png)

With 10,000 steps, these early timesteps add only a little noise: at t = 100 the image keeps 99% of its signal. To show the whole forward process, the same 3 images were also noised with the same ε at a wider range of timesteps.

### Noise sweep across timesteps

Each row is one image. Each column is one timestep: **t = 0, 100, 500, 1000, 2000, 5000, 9999** (left to right).

![Noise sweep](out/noise_sweep.png)

| t | signal scale √ᾱ_t | noise scale √(1 − ᾱ_t) |
|---:|---:|---:|
| 0 | 0.9999 | 0.0100 |
| 10 | 0.9994 | 0.0348 |
| 50 | 0.9962 | 0.0872 |
| 100 | 0.9900 | 0.1412 |
| 500 | 0.8609 | 0.5087 |
| 1000 | 0.5778 | 0.8162 |
| 2000 | 0.1232 | 0.9924 |
| 5000 | 0.0000 | 1.0000 |
| 9999 | 0.0000 | 1.0000 |

### Observations

- At small t (≤ 100) the digits look almost unchanged; only faint speckle shows up in the background.
- Around t = 500–1000 the digit is still recognizable but heavily corrupted.
- By t ≈ 2000 the signal scale is only 0.12 and the digit is almost gone. From t ≈ 5000 on, the image is indistinguishable from pure Gaussian noise.
- So with this linear schedule and 10,000 steps, roughly the last half of the steps operate on what is already pure noise. The reverse process has to undo every step, starting from pure noise at t = 9999 and gradually rebuilding the digit.

## Part 3: Model Definition and Training

### CNN noise predictor (`models/cnn.py`)

```python
self.net = nn.Sequential(
    nn.Conv2d(1, hidden_channels, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.Conv2d(hidden_channels, 1, kernel_size=3, padding=1),
)
```

- **Input:** a noisy image `x_t` of shape `(batch_size, 1, 28, 28)`.
- **Output:** the predicted noise `ε̂`, with the same shape `(batch_size, 1, 28, 28)`. `padding=1` keeps the 28 × 28 size through every layer.
- The model does **not** receive the timestep `t`, so it has to estimate how noisy the image is from the image alone.

### Model, loss, optimizer and scheduler

| Setting | Value |
|---|---|
| Model | `SimpleCNN(hidden_channels=256)` |
| Loss | `nn.MSELoss()` between predicted and true noise |
| Optimizer | `torch.optim.Adam`, learning rate `1e-3` |
| Batch size | 128 (469 batches per epoch) |
| Epochs | 80 |
| Scheduler | `SimpleNoiseScheduler(num_steps=10000, beta_start=1e-4, beta_end=0.02)` |
| Device | CUDA GPU, about 35 s per epoch (about 47 min total) |

### Training loop

```python
for epoch in range(1, EPOCHS + 1):
    for clean_images, _ in data_loader:
        clean_images = clean_images.to(device)
        noise = torch.randn_like(clean_images)                               # 1. sample noise
        timesteps = torch.randint(0, scheduler.num_steps,
                                  (clean_images.size(0),), device=device)    # 2. sample timesteps
        noisy_images = scheduler.add_noise(clean_images, timesteps, noise)   # 3. forward diffusion
        predicted_noise = model(noisy_images)                                # 4. predict noise
        loss = loss_fn(predicted_noise, noise)                               # 5. MSE loss
        optimizer.zero_grad()
        loss.backward()                                                      # 6. backprop
        optimizer.step()
    print(f"Epoch {epoch}/{EPOCHS}  loss: {epoch_loss:.6f}")
```

After training, the checkpoint is saved to `data/simple_cnn_diffusion.pth`. It contains `model_state_dict`, `hidden_channels`, `num_steps`, `beta_start` and `beta_end`, so that inference can rebuild exactly the same model and scheduler.

### Training loss

![Training loss curve](out/loss_curve.png)

| Epoch | 1 | 2 | 5 | 10 | 20 | 40 | 80 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Loss | 0.0489 | 0.0265 | 0.0223 | 0.0201 | 0.0189 | 0.0182 | 0.0179 |

The lowest loss was **0.01735** at epoch 79. The loss falls sharply in the first few epochs and then flattens out at about 0.018 from roughly epoch 30 on.

The loss is low from the start because timesteps are sampled uniformly from [0, 10000). From Part 2, about half of those timesteps give an image that is almost pure noise (x_t ≈ ε), and there the noise is easy to predict. The remaining error comes mainly from small timesteps, where a little noise sits on top of a clear digit. There, the model can't tell exactly how much noise was added, because it is never given t. That missing timestep information is the main reason the loss levels off instead of approaching zero.

## Part 4: Inference and Reverse Diffusion

### Loading the trained model and scheduler

```python
checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
model = SimpleCNN(hidden_channels=checkpoint["hidden_channels"]).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

scheduler = SimpleNoiseScheduler(
    num_steps=checkpoint["num_steps"],
    beta_start=checkpoint["beta_start"],
    beta_end=checkpoint["beta_end"],
    device=device,
)
```

### Inference process

Generation runs the diffusion process backwards. It starts from pure Gaussian noise and removes a little noise at each step:

1. The CNN predicts the noise in the current image: ε̂ = model(x_t).
2. `scheduler.sample_prev_step` computes the DDPM posterior mean
   μ = (x_t − β_t / √(1 − ᾱ_t) · ε̂) / √α_t
   and adds a small amount of fresh Gaussian noise with the posterior variance, which gives x_{t−1}. No noise is added at the final step, t = 0.
3. After the last step, x_0 is the generated image. It is mapped from [-1, 1] back to [0, 1] and saved.

The model has no labels or class conditioning, so the digit that appears is decided only by the random starting noise.

**One change from the template:** the reverse process starts at **t = 3000** instead of t = 9999 (`START_STEP = 3000` in `2_inference_simple_diffusion.py`). Starting the full chain at t = 9999 produced completely black images. The investigation below explains why and shows how the starting step was chosen. At t = 3000 the signal scale √ᾱ_t is essentially 0, so a training image at that step is already pure noise, and starting from x ~ N(0, I) there is still a valid starting point.

### Initial 3 random noise images

![Starting noise](out/starting_noise_3.png)

### Generated images from those 3 noise images

![Generated from 3 noise images](out/generated_from_3_noise.png)

### Additional samples (3 × 3 grid)

![Generated 3x3 grid](out/generated_grid_3x3.png)

### Investigation: why the full 10,000-step chain gave black images

With the template's settings, running reverse diffusion from t = 9999 down to 0 gave images where every pixel was about −1 (black). `3_diagnose_sampling.py` was written to find out why.

**1. Tracking the pixel statistics during sampling** (9 samples, full chain):

| after t = | 9999 | 5000 | 3000 | 2000 | 1000 | 500 | 100 | 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mean | 0.000 | −1.120 | −1.134 | −1.125 | −1.093 | −1.050 | −1.009 | −1.005 |
| std | 1.000 | 0.707 | 0.697 | 0.680 | 0.589 | 0.411 | 0.124 | 0.007 |

The values do not blow up. Instead, the whole image has drifted to the background value (−1) by t = 5000, before any real denoising has happened. The remaining steps then just remove the leftover noise and leave a flat black image.

**2. Clipping the predicted clean image to [−1, 1]** at every step, a common DDPM trick, stopped the drift but did not produce digits. The samples stayed noise all the way down to t = 0.

**3. Changing the starting timestep.** Each row below starts the provided reverse process from fresh noise at a different step: **t = 1000, 1500, 2000, 2500, 3000, 5000, 9999** (top to bottom), with 6 samples per row.

![Effect of the starting timestep](out/diagnose/start_step_comparison.png)

| start t | 1000 | 1500 | 2000 | 2500 | 3000 | 5000 | 9999 |
|---|---:|---:|---:|---:|---:|---:|---:|
| final mean | −0.095 | −0.181 | −0.261 | −0.366 | −0.482 | −0.863 | −1.005 |
| final std | 0.461 | 0.497 | 0.538 | 0.554 | 0.568 | 0.407 | 0.007 |

(Real MNIST: mean ≈ −0.74, std ≈ 0.62.)

- **Late starts (1000–2000)** don't denoise enough, so the images stay mostly noise.
- **Starts around 2500–3000** give the clearest stroke structure, and their statistics are closest to real MNIST.
- **Early starts (5000, 9999)** collapse toward a black background.

That is why t = 3000 was chosen.

**Explanation.** The CNN is never given the timestep t, so it has to guess the noise level from the image alone. For t > ~3000 the input is pure noise, and a slight bias in the model toward the MNIST background, which covers about 80% of every training image, pushes each step a tiny bit darker. Over ~7,000 such steps the bias adds up and erases the sample before the steps that actually shape a digit begin. Starting at t = 3000 skips that pure-noise stretch.

### Qualitative evaluation

- The samples are **not recognizable digits**. They show digit-like features: bright, connected, curved strokes of roughly the right thickness on a darker background, and a few shapes resembling parts of a 7, 4 or 1.
- Strong **leftover noise** remains, especially in the background. The model predicts too little noise at low noise levels, because the same image could have come from many different t, so it never fully cleans the image.
- There is visible **variety**: different starting noise gives different stroke layouts, so the model is not collapsing to one output.
- Compared with the original MNIST images from Part 1, the samples lack clean edges, a uniform black background and a clear digit identity.

### Limitations and possible improvements

1. **Timestep conditioning.** This matters most. Feeding t into the network, for example with a sinusoidal embedding added to the feature maps, tells the model exactly how much noise to remove at each step. That should remove both the drift and the leftover noise.
2. **A larger architecture.** A U-Net with down- and up-sampling sees the whole 28 × 28 image. The three 3 × 3 convolutions here only see a 7 × 7 neighborhood per pixel, which is too small to model the overall shape of a digit.
3. **Fewer diffusion steps.** 1,000 steps is the standard DDPM setting. With 10,000 linear steps, more than half the steps are pure noise, which wastes training and sampling time.
4. **More training or a learning-rate schedule.** These would help less, since the loss had already flattened by about epoch 30.

## Part 5: Analysis and Interpretation

### 5.1 Results overview and whether the model learned to denoise

| | Image |
|---|---|
| Clean training images (Part 1) | ![clean](out/first_3_images.png) |
| Noisy images at t = 10, 50, 100 (Part 2, bottom row) | ![noisy](out/noise_demo_t10_t50_t100.png) |
| Starting noise for generation (Part 4) | ![start noise](out/starting_noise_3.png) |
| Generated from that noise (Part 4) | ![generated](out/generated_from_3_noise.png) |

The training loss is plotted in 5.2. The full noise sweep is in Part 2, and the 3 × 3 sample grid is in Part 4.

**Did the model learn the denoising task? Partially.**

- **The noise-prediction objective was learned.** The MSE loss fell from 0.049 to about 0.018. A model that always predicted zero noise would score about 1.0, the variance of ε, so the CNN removes most of the error. It clearly learned to separate noise from the image.
- **It does not generate realistic digits.** Reverse diffusion produces bright, connected, curved strokes of roughly digit-like thickness on a darker background, and a few shapes resemble parts of a 7, 4 or 1. But no sample is a clean, recognizable digit, and a lot of background noise remains.
- **The main reason is architectural.** The CNN never receives the timestep t, so for a given noisy image it has to guess how much noise is present. Its prediction ends up as an average over all noise levels: too weak at low noise, which leaves residual speckle, and slightly biased toward the background at high noise. Over the full 10,000-step chain, that bias erases every sample to black (see the investigation in Part 4). Starting the reverse process at t = 3000 avoids this, but cannot fix the averaging itself. In addition, three 3 × 3 convolutions give each output pixel only a 7 × 7 receptive field, which is too small to model the overall shape of a digit.

### 5.2 Training loss across epochs

![Training loss curve](out/loss_curve.png)

**How the loss changes:**

1. **Rapid drop (epochs 1–5):** the loss falls 54%, from 0.0489 to 0.0223. The model quickly learns the easy cases: at large t the input is almost pure noise, so "noise ≈ input" is close to correct, and that covers about half of all sampled timesteps.
2. **Slow improvement (epochs 5–30):** a further gradual decrease to about 0.018, as the model gets better at the harder cases with low and medium noise.
3. **Plateau (epochs 30–80):** the loss levels off at 0.0180 ± 0.0003 (mean ± std over epochs 31–80, range 0.0174–0.0186). The lowest value, 0.01735, came at epoch 79.

**Is training stable? Yes.** There are no spikes, no divergence and no NaNs. The loss went up from one epoch to the next 34 times out of 79, but the largest single increase was only 0.0005. That is normal noise from random batches and random timesteps, not instability. The plateau means the model has reached the limit of what this architecture can do without timestep information, so more epochs at the same learning rate would not help much. The loss is the training loss only, so this curve does not measure overfitting, but with 60,000 images and a small 3-layer CNN, overfitting is unlikely.

### 5.3 Comparing clean, noisy and generated images

- **Clean images** have sharp white strokes on a uniform black background (pixel mean ≈ −0.74 after normalization).
- **Noisy images** show the forward process destroying information in a fixed, predictable way. At t ≤ 100 the digits are almost untouched; at t = 500–1000 they are still visible but heavily corrupted; and from t ≈ 2000 on (√ᾱ_t = 0.12) the image is essentially Gaussian noise. Adding noise needs no learning: it is one closed-form step, x_t = √ᾱ_t·x_0 + √(1 − ᾱ_t)·ε.
- **Generated images** show the reverse process putting structure back. Starting from pure noise with no digit in it, step-by-step denoising produces strokes, curves and dark background regions, so the model has learned something about what MNIST looks like. The results lie between noise and digits: they look roughly like the forward process at t ≈ 300–500, with digit-like fragments under remaining noise.

**What this shows about diffusion:**

1. **The forward process is simple, but the reverse process is hard.** Destroying an image takes one formula; rebuilding it requires a learned model that is accurate at every noise level.
2. **Generation is the accumulation of many small denoising steps,** so small, consistent model errors add up. A bias that is negligible in one step erased the images completely over 10,000 steps. That's why the Part 4 experiment with starting steps changed the results so much.
3. **The model needs to know the noise level.** The same network gives very different quality depending on whether it can tell how noisy its input is. That's why practical diffusion models, such as the DDPM U-Net, feed the timestep embedding into every layer. Adding timestep conditioning and a U-Net backbone would be the natural next steps to turn these stroke fragments into clean, recognizable digits.

---

## AI Disclosure

This assignment was completed with help from an AI assistant: **Claude Opus 5.5**, a large language model developed by Anthropic, used through the Claude app. All code was run, and all results (training, loss values and generated images) were produced, on my own machine.

### What the AI did

- **Code:** wrote the code that fills in the assignment's TODO sections, plus a few additions, listed below. The provided framework (`0_download_mnist.py`, `schedulers/simple_noise_scheduler.py`, and the template structure of the other scripts) was not written by the AI.
- **Debugging:** when the provided 10,000-step reverse process produced black images, the AI suggested and wrote the diagnostic experiments (`3_diagnose_sampling.py`) and proposed the `START_STEP = 3000` change based on their results.
- **README:** drafted the text, tables and analysis in this README from the outputs of my runs, and made the loss-curve figure.

### AI-written code

In the code, every AI-written block is marked with `AI-GENERATED CODE BEGIN / END` comments, and modified single lines carry an `AI-modified` or `AI-generated` comment.

| File | AI-written part |
|---|---|
| `models/cnn.py` | the `self.net` CNN definition (TODO) |
| `1_train_simple_diffusion.py` | TODO 1 (data loading and exploration), TODO 2 (scheduler and noise demo), TODO 3 (training loop), and `import time` |
| `2_inference_simple_diffusion.py` | TODO 1–2 (checkpoint and scheduler loading); the `START_STEP` setting; the optional `start_step` argument to `run_reverse_diffusion` and the two calls that pass it |
| `3_diagnose_sampling.py` | entire file |
| `plot_loss.py` | entire file |
| `requirements.txt` | entire file |
