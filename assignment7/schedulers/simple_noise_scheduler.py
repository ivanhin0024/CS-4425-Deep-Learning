from __future__ import annotations

import torch


class SimpleNoiseScheduler:
    """A minimal DDPM-style linear noise scheduler.

    Parameters:
    - num_steps: total number of diffusion steps.
    - beta_start: noise level at the first step.
    - beta_end: noise level at the last step.
    - device: CPU or GPU device used to store the schedule tensors.
    """

    def __init__(
        self,
        num_steps: int = 200,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        device: str | torch.device = "cpu",
    ) -> None:
        self.num_steps = num_steps
        self.device = torch.device(device)
        self.betas = torch.linspace(beta_start, beta_end, num_steps, device=self.device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def add_noise(
        self,
        clean_images: torch.Tensor,
        timesteps: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(clean_images)

        timesteps = timesteps.long().view(-1)
        alpha_bar_t = self.alpha_bars[timesteps].view(-1, 1, 1, 1)
        return torch.sqrt(alpha_bar_t) * clean_images + torch.sqrt(1.0 - alpha_bar_t) * noise

    def sample_prev_step(
        self,
        noisy_images: torch.Tensor,
        timesteps: torch.Tensor,
        predicted_noise: torch.Tensor,
    ) -> torch.Tensor:
        timesteps = timesteps.long().view(-1)

        beta_t = self.betas[timesteps].view(-1, 1, 1, 1)
        alpha_t = self.alphas[timesteps].view(-1, 1, 1, 1)
        alpha_bar_t = self.alpha_bars[timesteps].view(-1, 1, 1, 1)

        mean = (noisy_images - (beta_t / torch.sqrt(1.0 - alpha_bar_t)) * predicted_noise) / torch.sqrt(alpha_t)

        alpha_bar_prev = torch.ones_like(timesteps, dtype=self.alpha_bars.dtype, device=noisy_images.device)
        nonzero_timesteps = timesteps > 0
        alpha_bar_prev[nonzero_timesteps] = self.alpha_bars[timesteps[nonzero_timesteps] - 1]
        alpha_bar_prev = alpha_bar_prev.view(-1, 1, 1, 1)

        posterior_variance = beta_t * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)
        posterior_variance = torch.clamp(posterior_variance, min=1e-20)

        noise = torch.randn_like(noisy_images)
        noise_mask = nonzero_timesteps.float().view(-1, 1, 1, 1)
        return mean + torch.sqrt(posterior_variance) * noise * noise_mask
