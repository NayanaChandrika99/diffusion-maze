"""
DDPM (Denoising Diffusion Probistic Model) sampler.

Implements the original DDPM sampling algorithm:
1. Start from pure Gaussian noise
2. Iteratively denoise using learned noise predictor
3. Sample from posterior q(x_{t-1} | x_t, x_0_pred)
"""

from typing import Optional

import torch
import torch.nn as nn
from tqdm import tqdm

from .scheduler import DiffusionScheduler


class DDPMSampler:
    """
    DDPM sampler for generating maze solutions.

    Uses the reverse diffusion process to generate samples from noise.
    """

    def __init__(
        self,
        model: nn.Module,
        scheduler: DiffusionScheduler,
        device: Optional[torch.device] = None,
        progress_bar: bool = True
    ):
        """
        Initialize DDPM sampler.

        Args:
            model: U-Net model for noise prediction
            scheduler: Diffusion scheduler
            device: Device to run on
            progress_bar: Whether to show progress bar
        """
        self.model = model
        self.scheduler = scheduler
        self.device = device or torch.device('cpu')
        self.progress_bar = progress_bar

        # Move model to device
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def sample(
        self,
        shape: tuple,
        condition: Optional[torch.Tensor] = None,
        num_inference_steps: Optional[int] = None,
        guidance_scale: float = 0.0,
        clip_sample: Optional[float] = None
    ) -> torch.Tensor:
        """
        Generate samples using DDPM sampling.

        Args:
            shape: Output shape (B, C, H, W)
            condition: Conditioning information [B, 3, H, W] (walls, start, end)
            num_inference_steps: Number of denoising steps (None = full schedule)
            guidance_scale: Classifier-free guidance scale (0 = no guidance)
            clip_sample: Clip samples to [-clip_sample, clip_sample] (None = no clipping)

        Returns:
            Generated samples [B, C, H, W]
        """
        batch_size = shape[0]

        # Initialize from pure noise
        x = torch.randn(shape, device=self.device)

        # Determine timesteps
        if num_inference_steps is None:
            timesteps = torch.arange(self.scheduler.num_timesteps - 1, -1, -1, device=self.device)
        else:
            # Uniformly sample timesteps
            step_size = self.scheduler.num_timesteps // num_inference_steps
            timesteps = torch.arange(self.scheduler.num_timesteps - 1, -1, -step_size, device=self.device)
            timesteps = timesteps[:num_inference_steps]

        # Progress bar
        iterator = tqdm(timesteps) if self.progress_bar else timesteps

        for t in iterator:
            # Prepare batch
            batch_t = torch.full((batch_size,), t, device=self.device, dtype=torch.long)

            # Predict noise
            if guidance_scale > 0 and condition is not None:
                # Classifier-free guidance
                eps_cond = self._predict_noise(x, batch_t, condition)
                eps_uncond = self._predict_noise(x, batch_t, None)
                eps_pred = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
            else:
                # Standard prediction
                eps_pred = self._predict_noise(x, batch_t, condition)

            # Compute x_0 prediction
            alpha_bars = self.scheduler.schedule.alpha_bars[t]
            sqrt_alpha_bars = torch.sqrt(alpha_bars)
            sqrt_one_minus_alpha_bars = torch.sqrt(1 - alpha_bars)

            x0_pred = (x - sqrt_one_minus_alpha_bars * eps_pred) / sqrt_alpha_bars

            # Clip x_0 prediction if requested
            if clip_sample is not None:
                x0_pred = torch.clamp(x0_pred, -clip_sample, clip_sample)

            # Sample from posterior
            noise = torch.randn_like(x) if t > 0 else torch.zeros_like(x)
            x = self.scheduler.sample_posterior(x, x0_pred, batch_t, noise)

        return x

    def _predict_noise(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        condition: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """
        Predict noise for given timestep.

        Args:
            x_t: Noisy input [B, 1, H, W]
            t: Timestep [B]
            condition: Conditioning [B, 3, H, W] or None

        Returns:
            Predicted noise [B, 1, H, W]
        """
        if condition is None:
            # Unconditional generation (zero conditioning)
            condition = torch.zeros(
                x_t.shape[0], 3, x_t.shape[2], x_t.shape[3],
                device=self.device
            )

        # Concatenate noisy path with conditioning
        model_input = torch.cat([x_t, condition], dim=1)  # [B, 4, H, W]

        # Predict noise
        return self.model(model_input, t)

    def sample_maze_solution(
        self,
        walls: torch.Tensor,
        start_xy: tuple,
        end_xy: tuple,
        steps: Optional[int] = None,
        guidance_scale: float = 0.0,
        batch_size: int = 1
    ) -> torch.Tensor:
        """
        Sample a maze solution given walls, start, and end positions.

        Args:
            walls: Binary wall mask [B, 1, H, W] or [1, H, W]
            start_xy: Start position (x, y)
            end_xy: End position (x, y)
            steps: Number of denoising steps
            guidance_scale: CFG guidance scale
            batch_size: Number of samples to generate

        Returns:
            Generated path [B, 1, H, W] in [-1, 1]
        """
        device = self.device
        height, width = walls.shape[-2:]

        # Ensure walls has batch dimension
        if walls.dim() == 3:
            walls = walls.unsqueeze(0).expand(batch_size, -1, -1, -1)

        # Create start and end maps
        start_map = torch.zeros(batch_size, 1, height, width, device=device)
        end_map = torch.zeros(batch_size, 1, height, width, device=device)

        start_map[:, 0, start_xy[0], start_xy[1]] = 1.0
        end_map[:, 0, end_xy[0], end_xy[1]] = 1.0

        # Create conditioning
        condition = torch.cat([walls, start_map, end_map], dim=1)  # [B, 3, H, W]

        # Sample solution
        solution = self.sample(
            shape=(batch_size, 1, height, width),
            condition=condition,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            clip_sample=1.0
        )

        return solution


def test_ddpm_sampler():
    """Test DDPM sampler."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    from ..models.unet import UNet
    from .scheduler import DiffusionScheduler

    # Create model and scheduler
    model = UNet(
        in_channels=4,
        out_channels=1,
        model_dim=64,
        time_dim=64,
        num_levels=2
    ).to(device)

    scheduler = DiffusionScheduler("cosine", num_timesteps=100, device=device)

    # Create sampler
    sampler = DDPMSampler(model, scheduler, device, progress_bar=True)

    # Test unconditional sampling
    print("Testing unconditional sampling...")
    samples = sampler.sample(
        shape=(2, 1, 32, 32),
        num_inference_steps=20
    )
    print(f"Unconditional samples shape: {samples.shape}")
    print(f"Sample range: [{samples.min():.3f}, {samples.max():.3f}]")

    # Test conditional sampling
    print("\nTesting conditional sampling...")
    walls = torch.zeros(1, 1, 32, 32).to(device)
    start_xy, end_xy = (2, 2), (29, 29)

    solution = sampler.sample_maze_solution(
        walls=walls,
        start_xy=start_xy,
        end_xy=end_xy,
        steps=20,
        guidance_scale=2.0,
        batch_size=2
    )
    print(f"Conditional solution shape: {solution.shape}")
    print(f"Solution range: [{solution.min():.3f}, {solution.max():.3f}]")

    # Test classifier-free guidance
    print("\nTesting classifier-free guidance...")
    condition = torch.randn(2, 3, 32, 32).to(device)

    samples_no_cfg = sampler.sample(
        shape=(2, 1, 32, 32),
        condition=condition,
        guidance_scale=0.0,
        num_inference_steps=20
    )

    samples_cfg = sampler.sample(
        shape=(2, 1, 32, 32),
        condition=condition,
        guidance_scale=2.0,
        num_inference_steps=20
    )

    print(f"CFG effect range difference: {(samples_cfg - samples_no_cfg).abs().mean():.3f}")

    print("\nDDPM sampler test completed successfully!")


if __name__ == "__main__":
    test_ddpm_sampler()