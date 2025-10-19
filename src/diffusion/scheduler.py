"""
Diffusion noise schedules for DDPM training and sampling.

Implements:
- Linear schedule (original DDPM)
- Cosine schedule (Improved DDPMs)
- Precomputed variance terms for efficient training
"""

import math
from typing import Optional

import torch
import torch.nn.functional as F


class NoiseSchedule:
    """Base class for noise schedules."""

    def __init__(self, num_timesteps: int = 1000):
        self.num_timesteps = num_timesteps
        self.register_buffer = {}

    def get_betas(self) -> torch.Tensor:
        """Get beta values for each timestep."""
        raise NotImplementedError

    def get_alpha_bars(self) -> torch.Tensor:
        """Get cumulative product of alpha values."""
        raise NotImplementedError


class LinearSchedule(NoiseSchedule):
    """Linear noise schedule from original DDPM."""

    def __init__(
        self,
        num_timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2
    ):
        super().__init__(num_timesteps)
        self.beta_start = beta_start
        self.beta_end = beta_end

        # Precompute schedule values
        self.betas = self.get_betas()
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

        # Precompute useful terms
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - self.alpha_bars)

        # Precompute posterior variance
        self.posterior_variance = self._compute_posterior_variance()

    def get_betas(self) -> torch.Tensor:
        """Linear beta schedule."""
        return torch.linspace(self.beta_start, self.beta_end, self.num_timesteps)

    def get_alpha_bars(self) -> torch.Tensor:
        """Cumulative product of alphas."""
        return self.alpha_bars

    def _compute_posterior_variance(self) -> torch.Tensor:
        """
        Compute posterior variance q(x_{t-1} | x_t, x_0).
        Formula: β̃_t = (1 - ᾱ_{t-1}) / (1 - ᾱ_t) * β_t
        """
        posterior_variance = torch.zeros_like(self.betas)

        # t=0 case (not used in practice, but for completeness)
        posterior_variance[0] = self.betas[0]

        # t>0 cases
        alpha_bars_t = self.alpha_bars
        alpha_bars_t_prev = F.pad(alpha_bars_t[:-1], (1, 0), value=1.0)

        posterior_variance[1:] = (
            (1 - alpha_bars_t_prev) / (1 - alpha_bars_t) * self.betas[1:]
        )

        return posterior_variance


class CosineSchedule(NoiseSchedule):
    """
    Cosine noise schedule from "Improved DDPMs".
    More stable training and better quality.
    """

    def __init__(
        self,
        num_timesteps: int = 1000,
        s: float = 0.008,
        beta_max: float = 0.999
    ):
        super().__init__(num_timesteps)
        self.s = s
        self.beta_max = beta_max

        # Precompute schedule values
        self.alpha_bars = self.get_alpha_bars()
        self.alphas = torch.cat([self.alpha_bars[:1], self.alpha_bars[1:] / self.alpha_bars[:-1]])
        self.betas = 1.0 - self.alphas

        # Clip betas to prevent numerical issues
        self.betas = torch.clamp(self.betas, max=beta_max)

        # Precompute useful terms
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - self.alpha_bars)

        # Precompute posterior variance
        self.posterior_variance = self._compute_posterior_variance()

    def get_alpha_bars(self) -> torch.Tensor:
        """
        Cosine schedule for ᾱ_t.
        Formula: ᾱ_t = cos²((π/2) * (t/T + s) / (1 + s)) / cos²((π/2) * s / (1 + s))
        """
        steps = torch.arange(self.num_timesteps + 1, dtype=torch.float32) / self.num_timesteps
        alpha_bar = torch.cos((steps + self.s) / (1 + self.s) * math.pi / 2) ** 2
        return alpha_bar / alpha_bar[0]

    def get_betas(self) -> torch.Tensor:
        """Get beta values from cosine schedule."""
        return self.betas

    def _compute_posterior_variance(self) -> torch.Tensor:
        """Compute posterior variance for cosine schedule."""
        posterior_variance = torch.zeros_like(self.betas)

        # t=0 case
        posterior_variance[0] = self.betas[0]

        # t>0 cases
        alpha_bars_t = self.alpha_bars
        alpha_bars_t_prev = F.pad(alpha_bars_t[:-1], (1, 0), value=1.0)

        posterior_variance[1:] = (
            (1 - alpha_bars_t_prev) / (1 - alpha_bars_t) * self.betas[1:]
        )

        return posterior_variance


class DiffusionScheduler:
    """
    Main scheduler class for diffusion training and sampling.

    Handles:
    - Forward diffusion (adding noise)
    - Reverse diffusion (sampling)
    - Computing loss weights
    """

    def __init__(
        self,
        schedule_type: str = "cosine",
        num_timesteps: int = 1000,
        device: Optional[torch.device] = None
    ):
        self.schedule_type = schedule_type
        self.num_timesteps = num_timesteps
        self.device = device or torch.device('cpu')

        # Create schedule
        if schedule_type == "linear":
            self.schedule = LinearSchedule(num_timesteps)
        elif schedule_type == "cosine":
            self.schedule = CosineSchedule(num_timesteps)
        else:
            raise ValueError(f"Unknown schedule type: {schedule_type}")

        # Move to device
        self._to_device()

    def _to_device(self):
        """Move all tensors to specified device."""
        for attr_name in dir(self.schedule):
            attr = getattr(self.schedule, attr_name)
            if isinstance(attr, torch.Tensor):
                setattr(self.schedule, attr_name, attr.to(self.device))

    def add_noise(
        self,
        x0: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward diffusion: q(x_t | x_0) = √ᾱ_t * x_0 + √(1 - ᾱ_t) * ε

        Args:
            x0: Original data [B, C, H, W]
            noise: Gaussian noise [B, C, H, W]
            timesteps: Timestep indices [B]

        Returns:
            Noisy data x_t [B, C, H, W]
        """
        # Ensure timesteps is on the correct device
        timesteps = timesteps.to(self.device)

        # Get schedule values for each timestep
        sqrt_alpha_bars = self.schedule.sqrt_alpha_bars[timesteps]
        sqrt_one_minus_alpha_bars = self.schedule.sqrt_one_minus_alpha_bars[timesteps]

        # Reshape for broadcasting
        sqrt_alpha_bars = sqrt_alpha_bars.view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_bars = sqrt_one_minus_alpha_bars.view(-1, 1, 1, 1)

        # Apply forward diffusion
        return sqrt_alpha_bars * x0 + sqrt_one_minus_alpha_bars * noise

    def get_loss_weights(self, timesteps: torch.Tensor) -> torch.Tensor:
        """
        Get loss weights for each timestep.
        Uses SNR weighting as in "Improved DDPMs".

        Args:
            timesteps: Timestep indices [B]

        Returns:
            Loss weights [B]
        """
        timesteps = timesteps.to(self.device)
        alpha_bars = self.schedule.alpha_bars[timesteps]
        snr = alpha_bars / (1 - alpha_bars)
        return snr / (1 + snr)

    def sample_posterior(
        self,
        x_t: torch.Tensor,
        x0_pred: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Sample from posterior q(x_{t-1} | x_t, x_0).

        Args:
            x_t: Noisy data at timestep t [B, C, H, W]
            x0_pred: Predicted x_0 [B, C, H, W]
            t: Current timestep [B]
            noise: Optional noise for t > 0

        Returns:
            Sample at timestep t-1 [B, C, H, W]
        """
        t = t.to(self.device)

        # Get schedule values
        alphas = self.schedule.alphas[t]
        alpha_bars = self.schedule.alpha_bars[t]
        posterior_variance = self.schedule.posterior_variance[t]

        # Get previous alpha_bar
        alpha_bars_prev = F.pad(self.schedule.alpha_bars[:-1], (1, 0), value=1.0)
        alpha_bars_prev = alpha_bars_prev[t]

        # Reshape for broadcasting
        alphas = alphas.view(-1, 1, 1, 1)
        alpha_bars = alpha_bars.view(-1, 1, 1, 1)
        alpha_bars_prev = alpha_bars_prev.view(-1, 1, 1, 1)
        posterior_variance = posterior_variance.view(-1, 1, 1, 1)

        # Compute mean
        mean = (
            (alphas.sqrt() * (1 - alpha_bars_prev) / (1 - alpha_bars)) * x_t +
            (alpha_bars_prev.sqrt() * (1 - alphas) / (1 - alpha_bars)) * x0_pred
        )

        # Add noise if t > 0
        if noise is None:
            noise = torch.randn_like(x_t)
            noise = noise * (t > 0).float().view(-1, 1, 1, 1)

        return mean + posterior_variance.sqrt() * noise

    def get_ddim_coefficients(
        self,
        t: torch.Tensor,
        t_prev: torch.Tensor,
        eta: float = 0.0
    ) -> tuple:
        """
        Get DDIM sampling coefficients.

        Args:
            t: Current timestep
            t_prev: Previous timestep
            eta: Stochasticity parameter (0 = deterministic)

        Returns:
            Tuple of (alpha_t, alpha_t_prev, sigma, c1, c2)
        """
        t = t.to(self.device)
        t_prev = t_prev.to(self.device)

        alpha_t = self.schedule.alpha_bars[t]
        alpha_t_prev = self.schedule.alpha_bars[t_prev]

        # DDIM sigma
        sigma = eta * torch.sqrt((1 - alpha_t_prev) / (1 - alpha_t) * (1 - alpha_t / alpha_t_prev))

        # Coefficients for x_0 and x_t directions
        c1 = torch.sqrt(alpha_t_prev - sigma ** 2)
        c2 = torch.sqrt(1 - alpha_t_prev - sigma ** 2)

        return alpha_t, alpha_t_prev, sigma, c1, c2


def test_scheduler():
    """Test the diffusion scheduler."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Test both schedules
    for schedule_type in ["linear", "cosine"]:
        print(f"\nTesting {schedule_type} schedule:")

        scheduler = DiffusionScheduler(schedule_type, num_timesteps=1000, device=device)

        # Test forward diffusion
        x0 = torch.randn(4, 3, 32, 32).to(device)
        noise = torch.randn_like(x0)
        timesteps = torch.randint(0, 1000, (4,)).to(device)

        x_t = scheduler.add_noise(x0, noise, timesteps)
        print(f"  Forward diffusion: {x0.shape} -> {x_t.shape}")

        # Test loss weights
        weights = scheduler.get_loss_weights(timesteps)
        print(f"  Loss weights shape: {weights.shape}, range: [{weights.min():.3f}, {weights.max():.3f}]")

        # Test posterior sampling
        x0_pred = torch.randn_like(x_t)
        noise_prev = torch.randn_like(x_t)
        x_prev = scheduler.sample_posterior(x_t, x0_pred, timesteps, noise_prev)
        print(f"  Posterior sampling: {x_t.shape} -> {x_prev.shape}")

        # Test DDIM coefficients
        t = torch.tensor([500]).to(device)
        t_prev = torch.tensor([400]).to(device)
        alpha_t, alpha_t_prev, sigma, c1, c2 = scheduler.get_ddim_coefficients(t, t_prev)
        print(f"  DDIM coefficients: α_t={alpha_t.item():.3f}, α_t_prev={alpha_t_prev.item():.3f}, σ={sigma.item():.3f}")

    print("\nScheduler test completed successfully!")


if __name__ == "__main__":
    test_scheduler()