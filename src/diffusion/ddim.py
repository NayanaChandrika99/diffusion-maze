"""
DDIM (Denoising Diffusion Implicit Models) sampler.

Implements fast sampling from DDPM models using deterministic or
stochastic sampling with fewer steps (20-50 instead of 1000).

Key advantages:
- 10-50x faster sampling
- Deterministic sampling (η=0) for reproducible results
- Compatible with pre-trained DDPM models
"""

from typing import Optional

import torch
import torch.nn as nn
from tqdm import tqdm

from .scheduler import DiffusionScheduler


class DDIMSampler:
    """
    DDIM sampler for fast generation of maze solutions.

    Uses non-Markovian sampling process to achieve high-quality
    samples with significantly fewer steps than DDPM.
    """

    def __init__(
        self,
        model: nn.Module,
        scheduler: DiffusionScheduler,
        device: Optional[torch.device] = None,
        progress_bar: bool = True
    ):
        """
        Initialize DDIM sampler.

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
        num_inference_steps: int = 50,
        eta: float = 0.0,
        guidance_scale: float = 0.0,
        clip_sample: Optional[float] = None,
        seed: Optional[int] = None
    ) -> torch.Tensor:
        """
        Generate samples using DDIM sampling.

        Args:
            shape: Output shape (B, C, H, W)
            condition: Conditioning information [B, 3, H, W] (walls, start, end)
            num_inference_steps: Number of denoising steps
            eta: Stochasticity parameter (0 = deterministic, 1 = DDPM)
            guidance_scale: Classifier-free guidance scale (0 = no guidance)
            clip_sample: Clip samples to [-clip_sample, clip_sample] (None = no clipping)
            seed: Random seed for reproducibility

        Returns:
            Generated samples [B, C, H, W]
        """
        if seed is not None:
            torch.manual_seed(seed)

        batch_size = shape[0]

        # Initialize from pure noise
        x = torch.randn(shape, device=self.device)

        # Generate DDIM timestep schedule
        timesteps = self._get_ddim_timesteps(num_inference_steps)

        # Progress bar
        iterator = tqdm(timesteps, desc="DDIM sampling") if self.progress_bar else timesteps

        for i, t in enumerate(iterator):
            # Current and previous timesteps
            t_prev = timesteps[i + 1] if i < len(timesteps) - 1 else 0

            # Prepare batch
            batch_t = torch.full((batch_size,), t, device=self.device, dtype=torch.long)
            batch_t_prev = torch.full((batch_size,), t_prev, device=self.device, dtype=torch.long)

            # Predict noise
            if guidance_scale > 0 and condition is not None:
                # Classifier-free guidance
                eps_cond = self._predict_noise(x, batch_t, condition)
                eps_uncond = self._predict_noise(x, batch_t, None)
                eps_pred = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
            else:
                # Standard prediction
                eps_pred = self._predict_noise(x, batch_t, condition)

            # DDIM update
            x = self._ddim_step(
                x, eps_pred, batch_t, batch_t_prev,
                eta=eta, clip_sample=clip_sample
            )

        return x

    def _get_ddim_timesteps(self, num_steps: int) -> torch.Tensor:
        """
        Generate DDIM timestep schedule.

        Args:
            num_steps: Number of inference steps

        Returns:
            Timestep tensor of shape [num_steps]
        """
        # Uniformly spaced timesteps from T-1 to 1
        step_size = self.scheduler.num_timesteps // num_steps
        timesteps = torch.arange(
            self.scheduler.num_timesteps - 1, 0, -step_size,
            device=self.device, dtype=torch.long
        )

        # Ensure we have exactly num_steps timesteps
        if len(timesteps) > num_steps:
            timesteps = timesteps[:num_steps]
        elif len(timesteps) < num_steps:
            # Pad with additional timesteps if needed
            additional = num_steps - len(timesteps)
            last_t = timesteps[-1] if len(timesteps) > 0 else self.scheduler.num_timesteps - 1
            extra_steps = torch.linspace(last_t, 1, additional + 2, device=self.device, dtype=torch.long)[1:-1]
            timesteps = torch.cat([timesteps, extra_steps])

        return timesteps

    def _ddim_step(
        self,
        x_t: torch.Tensor,
        eps_pred: torch.Tensor,
        t: torch.Tensor,
        t_prev: torch.Tensor,
        eta: float = 0.0,
        clip_sample: Optional[float] = None
    ) -> torch.Tensor:
        """
        Perform single DDIM denoising step.

        Args:
            x_t: Current noisy sample [B, C, H, W]
            eps_pred: Predicted noise [B, C, H, W]
            t: Current timestep [B]
            t_prev: Previous timestep [B]
            eta: Stochasticity parameter
            clip_sample: Clip x_0 prediction if specified

        Returns:
            Denoised sample at timestep t_prev [B, C, H, W]
        """
        # Get DDIM coefficients
        alpha_t, alpha_t_prev, sigma, c1, c2 = self.scheduler.get_ddim_coefficients(
            t, t_prev, eta
        )

        # Predict x_0
        sqrt_alpha_t = torch.sqrt(alpha_t).view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_t = torch.sqrt(1 - alpha_t).view(-1, 1, 1, 1)
        x0_pred = (x_t - sqrt_one_minus_alpha_t * eps_pred) / sqrt_alpha_t

        # Clip x_0 prediction if requested
        if clip_sample is not None:
            x0_pred = torch.clamp(x0_pred, -clip_sample, clip_sample)

        # Compute direction to x_t
        sqrt_alpha_t_prev = torch.sqrt(alpha_t_prev).view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_t_prev = torch.sqrt(1 - alpha_t_prev).view(-1, 1, 1, 1)
        direction = sqrt_one_minus_alpha_t_prev * eps_pred

        # Add noise if eta > 0
        if eta > 0:
            noise = torch.randn_like(x_t)
            sigma = sigma.view(-1, 1, 1, 1)
            noise = sigma * noise
        else:
            noise = 0

        # DDIM update
        x_prev = sqrt_alpha_t_prev * x0_pred + direction + noise

        return x_prev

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
        steps: int = 50,
        eta: float = 0.0,
        guidance_scale: float = 0.0,
        batch_size: int = 1,
        seed: Optional[int] = None
    ) -> torch.Tensor:
        """
        Sample a maze solution given walls, start, and end positions.

        Args:
            walls: Binary wall mask [B, 1, H, W] or [1, H, W]
            start_xy: Start position (x, y)
            end_xy: End position (x, y)
            steps: Number of DDIM steps
            eta: Stochasticity parameter (0 = deterministic)
            guidance_scale: CFG guidance scale
            batch_size: Number of samples to generate
            seed: Random seed for reproducibility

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
            eta=eta,
            guidance_scale=guidance_scale,
            clip_sample=1.0,
            seed=seed
        )

        return solution

    def interpolate(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        num_steps: int = 5,
        condition: Optional[torch.Tensor] = None,
        guidance_scale: float = 0.0
    ) -> torch.Tensor:
        """
        Interpolate between two samples in latent space.

        Args:
            x1: First sample [B, C, H, W]
            x2: Second sample [B, C, H, W]
            num_steps: Number of interpolation steps
            condition: Conditioning information
            guidance_scale: CFG guidance scale

        Returns:
            Interpolated samples [num_steps, B, C, H, W]
        """
        batch_size = x1.shape[0]
        device = x1.device

        # Encode both samples to latent space
        with torch.no_grad():
            # Use high timestep for encoding
            t_high = torch.full((batch_size,), self.scheduler.num_timesteps - 1, device=device)

            # Predict noise for both samples
            eps1 = self._predict_noise(x1, t_high, condition)
            eps2 = self._predict_noise(x2, t_high, condition)

            # Compute latent representations
            alpha_bar_high = self.scheduler.schedule.alpha_bars[-1]
            sqrt_alpha_bar = torch.sqrt(alpha_bar_high)
            sqrt_one_minus_alpha_bar = torch.sqrt(1 - alpha_bar_high)

            z1 = (x1 - sqrt_alpha_bar * eps1) / sqrt_one_minus_alpha_bar
            z2 = (x2 - sqrt_alpha_bar * eps2) / sqrt_one_minus_alpha_bar

        # Interpolate in latent space
        alphas = torch.linspace(0, 1, num_steps, device=device)
        interpolated = []

        for alpha in alphas:
            z_interp = (1 - alpha) * z1 + alpha * z2

            # Decode from latent space
            x_interp = self.decode_latent(z_interp, condition, guidance_scale)
            interpolated.append(x_interp)

        return torch.stack(interpolated, dim=0)

    def decode_latent(
        self,
        z: torch.Tensor,
        condition: Optional[torch.Tensor] = None,
        guidance_scale: float = 0.0,
        steps: int = 50
    ) -> torch.Tensor:
        """
        Decode from latent representation using DDIM.

        Args:
            z: Latent representation [B, C, H, W]
            condition: Conditioning information
            guidance_scale: CFG guidance scale
            steps: Number of decoding steps

        Returns:
            Decoded sample [B, C, H, W]
        """
        batch_size = z.shape[0]

        # Start from noisy version of latent
        alpha_bar_T = self.scheduler.schedule.alpha_bars[-1]
        sqrt_alpha_bar_T = torch.sqrt(alpha_bar_T)
        sqrt_one_minus_alpha_bar_T = torch.sqrt(1 - alpha_bar_T)

        x_T = sqrt_alpha_bar_T * z + sqrt_one_minus_alpha_bar_T * torch.randn_like(z)

        # Generate DDIM timestep schedule
        timesteps = self._get_ddim_timesteps(steps)

        for i, t in enumerate(timesteps):
            t_prev = timesteps[i + 1] if i < len(timesteps) - 1 else 0

            batch_t = torch.full((batch_size,), t, device=self.device, dtype=torch.long)
            batch_t_prev = torch.full((batch_size,), t_prev, device=self.device, dtype=torch.long)

            # Predict noise
            if guidance_scale > 0 and condition is not None:
                eps_cond = self._predict_noise(x_T, batch_t, condition)
                eps_uncond = self._predict_noise(x_T, batch_t, None)
                eps_pred = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
            else:
                eps_pred = self._predict_noise(x_T, batch_t, condition)

            # DDIM update
            x_T = self._ddim_step(x_T, eps_pred, batch_t, batch_t_prev, eta=0.0)

        return x_T


def test_ddim_sampler():
    """Test DDIM sampler."""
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
    sampler = DDIMSampler(model, scheduler, device, progress_bar=True)

    # Test fast sampling
    print("Testing DDIM fast sampling...")
    samples = sampler.sample(
        shape=(2, 1, 32, 32),
        num_inference_steps=10,
        eta=0.0  # Deterministic
    )
    print(f"DDIM samples shape: {samples.shape}")
    print(f"Sample range: [{samples.min():.3f}, {samples.max():.3f}]")

    # Test stochastic sampling
    print("\nTesting stochastic DDIM sampling...")
    samples_stochastic = sampler.sample(
        shape=(2, 1, 32, 32),
        num_inference_steps=10,
        eta=0.5  # Some stochasticity
    )
    print(f"Stochastic samples shape: {samples_stochastic.shape}")

    # Test maze solving
    print("\nTesting maze solving...")
    walls = torch.zeros(1, 1, 32, 32).to(device)
    start_xy, end_xy = (2, 2), (29, 29)

    solution = sampler.sample_maze_solution(
        walls=walls,
        start_xy=start_xy,
        end_xy=end_xy,
        steps=20,
        eta=0.0,
        guidance_scale=2.0,
        batch_size=1,
        seed=42
    )
    print(f"Maze solution shape: {solution.shape}")
    print(f"Solution range: [{solution.min():.3f}, {solution.max():.3f}]")

    # Test interpolation
    print("\nTesting interpolation...")
    x1 = torch.randn(1, 1, 32, 32, device=device)
    x2 = torch.randn(1, 1, 32, 32, device=device)

    interpolated = sampler.interpolate(x1, x2, num_steps=3)
    print(f"Interpolated samples shape: {interpolated.shape}")

    print("\nDDIM sampler test completed successfully!")


if __name__ == "__main__":
    test_ddim_sampler()