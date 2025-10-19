#!/usr/bin/env python3
"""
Minimal Maze Diffusion - Local Inference
Usage examples at bottom of this file.
"""

import math
import time
from typing import Optional

import numpy as np
from PIL import Image
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==== Utilities ====
def _safe_groups(C: int, target: int = 8) -> int:
    """
    Return a GroupNorm 'groups' value that divides C and is <= target.
    Falls back to 1 if nothing else fits.
    """
    if target <= 0:
        return 1
    if C % target == 0:
        return target
    for g in range(min(target, C), 1, -1):
        if C % g == 0:
            return g
    return 1


# ==== Time Embeddings ====
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, embedding_dim: int = 128):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half_dim = self.embedding_dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t.float()[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        return emb


class TimeMLP(nn.Module):
    def __init__(self, time_dim: int, out_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(time_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim)
        )
    def forward(self, time_emb: torch.Tensor) -> torch.Tensor:
        return self.mlp(time_emb)


# ==== Building Blocks ====
class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_dim: int, groups: int = 8):
        super().__init__()
        g = _safe_groups(out_channels, groups)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(g, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(g, out_channels)
        self.time_mlp = nn.Linear(time_dim, out_channels)
        self.residual_conv = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.norm1(h)
        h = F.silu(h)
        time_emb = self.time_mlp(time_emb)[:, :, None, None]
        h = h + time_emb
        h = self.conv2(h)
        h = self.norm2(h)
        h = F.silu(h)
        return h + self.residual_conv(x)


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        return self.conv(x)


# ==== U-Net ====
class UNet(nn.Module):
    def __init__(self, in_channels: int = 4, out_channels: int = 1,
                 model_dim: int = 128, time_dim: int = 128, num_levels: int = 3):
        super().__init__()
        self.model_dim = model_dim
        self.time_dim = time_dim
        self.num_levels = num_levels

        # Time embedding + input
        self.time_embedding = SinusoidalTimeEmbedding(time_dim)
        self.input_proj = nn.Conv2d(in_channels, model_dim, 3, padding=1)

        # Encoder
        self.encoder_blocks = nn.ModuleList()
        self.encoder_downsamples = nn.ModuleList()
        channels = [model_dim] + [model_dim * (2 ** i) for i in range(num_levels)]  # e.g. [128, 128, 256, 512]
        for i in range(num_levels):
            in_ch, out_ch = channels[i], channels[i + 1]
            self.encoder_blocks.append(ConvBlock(in_ch, out_ch, time_dim, groups=8))
            if i < num_levels - 1:
                self.encoder_downsamples.append(Downsample(out_ch))

        # Middle block
        self.middle_block = ConvBlock(channels[-1], channels[-1], time_dim, groups=8)

        # Decoder (fixed: concat skip → channels add; then reduce)
        self.decoder_blocks = nn.ModuleList()
        self.decoder_upsamples = nn.ModuleList()
        enc_out_ch = [channels[i + 1] for i in range(num_levels)]  # e.g. [128, 256, 512]
        prev_ch = channels[-1]  # middle output (e.g. 512)
        for i in range(num_levels):
            skip_ch = enc_out_ch[-(i + 1)]           # 512, 256, 128
            in_ch = prev_ch + skip_ch                # 1024, 512, 256
            out_ch = enc_out_ch[-(i + 2)] if i < num_levels - 1 else model_dim  # 256, 128, 128
            self.decoder_blocks.append(ConvBlock(in_ch, out_ch, time_dim, groups=8))
            if i < num_levels - 1:
                self.decoder_upsamples.append(Upsample(out_ch))
            prev_ch = out_ch

        # Output
        self.output_proj = nn.Conv2d(model_dim, out_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        time_emb = self.time_embedding(t)
        h = self.input_proj(x)

        # Encoder
        encoder_features = []
        for i, encoder_block in enumerate(self.encoder_blocks):
            h = encoder_block(h, time_emb)
            encoder_features.append(h)
            if i < len(self.encoder_downsamples):
                h = self.encoder_downsamples[i](h)

        # Middle
        h = self.middle_block(h, time_emb)

        # Decoder
        for i, decoder_block in enumerate(self.decoder_blocks):
            if i < len(encoder_features):
                skip = encoder_features[-(i + 1)]
                h = torch.cat([h, skip], dim=1)
            h = decoder_block(h, time_emb)
            if i < len(self.decoder_upsamples):
                h = self.decoder_upsamples[i](h)

        return self.output_proj(h)


# ==== Scheduler & Sampler ====
class CosineSchedule:
    def __init__(self, num_timesteps: int = 1000, s: float = 0.008):
        self.num_timesteps = num_timesteps
        self.s = s
        steps = torch.arange(num_timesteps + 1, dtype=torch.float32) / num_timesteps
        alpha_bar = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
        self.alpha_bars = alpha_bar / alpha_bar[0]  # [T+1]
        self.alphas = torch.cat([self.alpha_bars[:1], self.alpha_bars[1:] / self.alpha_bars[:-1]])  # [T+1]
        self.betas = 1.0 - self.alphas
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - self.alpha_bars)

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        sqrt_alpha_bars = self.sqrt_alpha_bars.to(x0.device)[timesteps]
        sqrt_one_minus_alpha_bars = self.sqrt_one_minus_alpha_bars.to(x0.device)[timesteps]
        return sqrt_alpha_bars.view(-1,1,1,1) * x0 + sqrt_one_minus_alpha_bars.view(-1,1,1,1) * noise


class DDIMSampler:
    def __init__(self, model: nn.Module, scheduler: CosineSchedule, device: torch.device):
        self.model = model
        self.scheduler = scheduler
        self.device = device
        self.model.eval()

    @torch.no_grad()
    def sample(self, shape: tuple, condition: Optional[torch.Tensor] = None,
               num_inference_steps: int = 50, guidance_scale: float = 0.0) -> torch.Tensor:
        batch_size = shape[0]
        x = torch.randn(shape, device=self.device)

        # Timestep schedule
        step_size = max(self.scheduler.num_timesteps // num_inference_steps, 1)
        timesteps = torch.arange(self.scheduler.num_timesteps - 1, 0, -step_size,
                                 device=self.device, dtype=torch.long)[:num_inference_steps]

        alpha_bars = self.scheduler.alpha_bars.to(self.device)

        for i, t in enumerate(timesteps):
            t_prev = timesteps[i + 1] if i < len(timesteps) - 1 else torch.tensor(0, device=self.device)
            batch_t = torch.full((batch_size,), t, device=self.device, dtype=torch.long)

            # Predict noise (classifier-free guidance)
            if guidance_scale > 0 and condition is not None:
                eps_cond = self._predict_noise(x, batch_t, condition)
                eps_uncond = self._predict_noise(x, batch_t, None)
                eps_pred = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
            else:
                eps_pred = self._predict_noise(x, batch_t, condition)

            # DDIM update
            alpha_t = alpha_bars[t]
            alpha_t_prev = alpha_bars[t_prev] if t_prev.item() > 0 else torch.tensor(1.0, device=self.device)

            sqrt_alpha_t = torch.sqrt(alpha_t)
            sqrt_alpha_t_prev = torch.sqrt(alpha_t_prev)
            sqrt_one_minus_alpha_t = torch.sqrt(1 - alpha_t)

            x0_pred = (x - sqrt_one_minus_alpha_t * eps_pred) / sqrt_alpha_t
            x_prev = sqrt_alpha_t_prev * x0_pred + torch.sqrt(1 - alpha_t_prev) * eps_pred
            x = x_prev

        return x

    def _predict_noise(self, x_t: torch.Tensor, t: torch.Tensor, condition: Optional[torch.Tensor]) -> torch.Tensor:
        if condition is None:
            condition = torch.zeros(x_t.shape[0], 3, x_t.shape[2], x_t.shape[3], device=self.device)
        model_input = torch.cat([x_t, condition], dim=1)
        return self.model(model_input, t)


# ==== High-level Solver ====
class MazeSolver:
    def __init__(self, model_path: str, device: str = 'cpu'):
        self.device = torch.device(device)
        self.model_path = Path(model_path)
        checkpoint = torch.load(self.model_path, map_location=self.device)

        # Extract config
        self.model_config = checkpoint['model_config']
        self.training_config = checkpoint['training_config']

        # Model
        self.model = UNet(**self.model_config).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        # Scheduler & Sampler
        self.scheduler = CosineSchedule(num_timesteps=self.training_config['num_timesteps'])
        self.sampler = DDIMSampler(self.model, self.scheduler, self.device)

        print(f"✅ MazeSolver loaded from {model_path}")
        print(f"   Device: {self.device}")
        print(f"   Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

    def solve_maze(self, walls: np.ndarray, start_xy: tuple, end_xy: tuple,
                   ddim_steps: int = 20, guidance_scale: float = 2.0) -> dict:
        H, W = walls.shape
        assert (H, W) == (32, 32), "This minimal solver expects 32x32 mazes."

        start_time = time.time()

        walls_tensor = torch.from_numpy(walls).float().unsqueeze(0).unsqueeze(0).to(self.device)
        start_map = torch.zeros(1, 1, H, W, device=self.device)
        end_map = torch.zeros(1, 1, H, W, device=self.device)
        start_map[0, 0, start_xy[0], start_xy[1]] = 1.0
        end_map[0, 0, end_xy[0], end_xy[1]] = 1.0

        condition = torch.cat([walls_tensor, start_map, end_map], dim=1)

        solution = self.sampler.sample(
            shape=(1, 1, H, W),
            condition=condition,
            num_inference_steps=ddim_steps,
            guidance_scale=guidance_scale
        )

        solution_np = solution[0, 0].detach().cpu().numpy()
        # Map to [0,1] via threshold; adjust if you trained with a different range
        solution_binary = ((solution_np + 1) / 2 > 0.5).astype(np.float32)

        solve_time = (time.time() - start_time) * 1000.0
        return {
            'solution': solution_binary,
            'solution_raw': solution_np,
            'solve_time_ms': solve_time,
            'ddim_steps': ddim_steps,
            'guidance_scale': guidance_scale
        }

    def solve_from_image(self, image_path: str, ddim_steps: int = 20,
                         guidance_scale: float = 2.0, output_path: str = None) -> dict:
        image = Image.open(image_path).convert('RGB')
        image_array = np.array(image)
        walls, start_xy, end_xy = self._parse_image(image_array)
        result = self.solve_maze(walls, start_xy, end_xy, ddim_steps, guidance_scale)
        if output_path:
            self._save_solution_image(result, image_array, output_path)
        result['walls'] = walls
        result['start_xy'] = start_xy
        result['end_xy'] = end_xy
        return result

    def _parse_image(self, image_array: np.ndarray):
        """Parse maze image to extract walls (black), start (green), end (red)."""
        BLACK = np.array([0, 0, 0])
        GREEN = np.array([0, 255, 0])
        RED = np.array([255, 0, 0])

        walls = np.all(image_array == BLACK[None, None, :], axis=2).astype(np.float32)

        start_mask = np.all(image_array == GREEN[None, None, :], axis=2)
        end_mask = np.all(image_array == RED[None, None, :], axis=2)

        if not np.any(start_mask):
            raise ValueError("Start (green) pixel not found.")
        if not np.any(end_mask):
            raise ValueError("End (red) pixel not found.")

        start_xy = tuple(np.argwhere(start_mask)[0])
        end_xy = tuple(np.argwhere(end_mask)[0])
        return walls, start_xy, end_xy

    def _save_solution_image(self, result: dict, original_image: np.ndarray, output_path: str):
        output = original_image.copy()
        solution_mask = result['solution'] > 0.5
        output[solution_mask] = [0, 0, 255]  # Blue path
        Image.fromarray(output).save(output_path)
        print(f"💾 Solution saved to {output_path}")


# ==== CLI usage example ====
if __name__ == "__main__":
    # Initialize solver
    device = "cuda" if torch.cuda.is_available() else "cpu"
    solver = MazeSolver("maze_model_ema.pt", device=device)

    # Example 1: Solve from image (expects 32x32 RGB with black walls, green start, red end)
    try:
        result = solver.solve_from_image(
            "maze.png",
            ddim_steps=25,
            guidance_scale=2.0,
            output_path="solution.png"
        )
        print(f"✅ Image solved in {result['solve_time_ms']:.1f} ms | path pixels: {int(result['solution'].sum())}")
    except FileNotFoundError:
        print("⚠️ maze.png not found, skipping image example")

    # Example 2: Programmatic maze generation and solve
    H = W = 32
    walls = np.zeros((H, W), dtype=np.float32)
    walls[0, :] = walls[-1, :] = 1
    walls[:, 0] = walls[:, -1] = 1
    result = solver.solve_maze(
        walls=walls,
        start_xy=(2, 2),
        end_xy=(29, 29),
        ddim_steps=25,
        guidance_scale=2.0
    )
    print(f"✅ Programmatic solve in {result['solve_time_ms']:.1f} ms | path pixels: {int(result['solution'].sum())}")
