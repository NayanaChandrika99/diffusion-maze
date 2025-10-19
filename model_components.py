#!/usr/bin/env python3
"""
Model Components for Maze Diffusion Solver
=========================================

Contains the core model classes needed for inference: UNet, CosineSchedule, DDIMSampler, and EMA.
These are extracted from the training notebook for standalone use.
"""

import torch
import torch.nn as nn
import math
import copy
from typing import Optional
import numpy as np


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal timestep embeddings for diffusion models."""

    def __init__(self, embedding_dim: int = 128, max_period: int = 10000, scale: float = 1.0):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.max_period = max_period
        self.scale = scale

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.view(-1).to(dtype=torch.float32) * self.scale
        half = self.embedding_dim // 2

        freqs = torch.exp(
            -math.log(self.max_period) * torch.arange(0, half, device=t.device, dtype=t.dtype) / max(half - 1, 1)
        )

        args = t[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)

        if emb.shape[1] < self.embedding_dim:
            pad = torch.zeros((emb.shape[0], 1), device=emb.device, dtype=emb.dtype)
            emb = torch.cat([emb, pad], dim=1)

        return emb.to(dtype=t.dtype)


def _safe_groups(C: int, target: int = 8) -> int:
    """Return a GroupNorm 'groups' value that divides C and is <= target."""
    if target <= 0:
        return 1
    if C % target == 0:
        return target
    for g in range(min(target, C), 1, -1):
        if C % g == 0:
            return g
    return 1


class ConvBlock(nn.Module):
    """Convolutional block with time embedding."""

    def __init__(self, in_channels: int, out_channels: int, time_dim: int, groups: int = 8, zero_init: bool = False):
        super().__init__()
        g = _safe_groups(out_channels, groups)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(g, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(g, out_channels)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, out_channels),
            nn.SiLU(),
        )
        self.residual_conv = (
            nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels
            else nn.Identity()
        )
        if zero_init:
            nn.init.zeros_(self.conv2.weight)

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.norm1(h)
        h = nn.functional.silu(h)
        t = self.time_mlp(time_emb)[:, :, None, None]
        h = h + t
        h = self.conv2(h)
        h = self.norm2(h)
        h = nn.functional.silu(h)
        return h + self.residual_conv(x)


class Downsample(nn.Module):
    """Downsample by factor of 2."""
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    """Upsample by factor of 2."""
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = nn.functional.interpolate(x, scale_factor=2, mode='nearest')
        return self.conv(x)


class UNet(nn.Module):
    """U-Net model for 7-channel maze diffusion."""

    def __init__(self, in_channels: int = 7, out_channels: int = 1,
                 model_dim: int = 128, time_dim: int = 128, num_levels: int = 3):
        super().__init__()
        self.model_dim = model_dim
        self.time_dim = time_dim
        self.num_levels = num_levels

        # Time embedding
        self.time_embedding = SinusoidalTimeEmbedding(time_dim)
        self.input_proj = nn.Conv2d(in_channels, model_dim, 3, padding=1)

        # Encoder
        self.encoder_blocks = nn.ModuleList()
        self.encoder_downsamples = nn.ModuleList()
        channels = [model_dim] + [model_dim * (2 ** i) for i in range(num_levels)]

        for i in range(num_levels):
            in_ch, out_ch = channels[i], channels[i + 1]
            self.encoder_blocks.append(ConvBlock(in_ch, out_ch, time_dim, groups=8))
            if i < num_levels - 1:
                self.encoder_downsamples.append(Downsample(out_ch))

        # Middle block
        self.middle_block = ConvBlock(channels[-1], channels[-1], time_dim, groups=8)

        # Decoder
        self.decoder_blocks = nn.ModuleList()
        self.decoder_upsamples = nn.ModuleList()

        enc_out_ch = [channels[i + 1] for i in range(num_levels)]

        prev_ch = channels[-1]
        for i in range(num_levels):
            skip_ch = enc_out_ch[-(i + 1)]
            in_ch = prev_ch + skip_ch
            out_ch = enc_out_ch[-(i + 2)] if i < num_levels - 1 else model_dim

            self.decoder_blocks.append(ConvBlock(in_ch, out_ch, time_dim, groups=8))
            if i < num_levels - 1:
                self.decoder_upsamples.append(Upsample(out_ch))
            prev_ch = out_ch

        # Output projection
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

        # Middle block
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


class CosineSchedule:
    """Cosine noise schedule for better training stability."""

    def __init__(self, num_timesteps: int = 1000, s: float = 0.008, device: torch.device = None):
        self.num_timesteps = num_timesteps
        self.s = s
        self.device = device or torch.device('cpu')
        steps = torch.arange(num_timesteps + 1, dtype=torch.float32) / num_timesteps
        alpha_bar = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2

        self.c0 = math.cos((s) / (1 + s) * math.pi / 2) ** 2

        self.alpha_bars = alpha_bar / alpha_bar[0]
        self.alphas = torch.cat([self.alpha_bars[:1],
                                 self.alpha_bars[1:] / self.alpha_bars[:-1]])
        self.betas = 1.0 - self.alphas

        # Move to device
        self.alpha_bars = self.alpha_bars.to(self.device)
        self.alphas = self.alphas.to(self.device)
        self.betas = self.betas.to(self.device)

        # Precompute useful terms
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - self.alpha_bars)

        # Posterior variance
        self.posterior_variance = self._compute_posterior_variance()

    def _compute_posterior_variance(self) -> torch.Tensor:
        posterior_variance = torch.zeros_like(self.betas)
        posterior_variance[0] = self.betas[0]
        alpha_bars_t = self.alpha_bars[1:]
        alpha_bars_t_prev = self.alpha_bars[:-1]
        posterior_variance[1:] = ((1 - alpha_bars_t_prev) / (1 - alpha_bars_t) * self.betas[1:])
        return posterior_variance

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        """Add noise to the original image at specified timesteps."""
        timesteps = timesteps.to(self.device)
        steps_normalized = timesteps.float() / self.num_timesteps
        s = self.s
        alpha_bar_t = torch.cos((steps_normalized + s) / (1 + s) * math.pi / 2) ** 2
        alpha_bar_t = alpha_bar_t / self.c0

        sqrt_alpha_bar_t = torch.sqrt(alpha_bar_t).view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_bar_t = torch.sqrt(1.0 - alpha_bar_t).view(-1, 1, 1, 1)
        return sqrt_alpha_bar_t * x0 + sqrt_one_minus_alpha_bar_t * noise

    def sample_posterior(self, x_t: torch.Tensor, x0_pred: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Sample from the posterior distribution."""
        t = t.to(self.device)
        if self.alphas.device != x_t.device:
            self.alphas = self.alphas.to(x_t.device)
            self.alpha_bars = self.alpha_bars.to(x_t.device)
            self.posterior_variance = self.posterior_variance.to(x_t.device)

        alphas = self.alphas[t]
        alpha_bars = self.alpha_bars[t]
        posterior_variance = self.posterior_variance[t]
        alpha_bars_prev = torch.nn.functional.pad(self.alpha_bars[:-1], (1, 0), value=1.0)
        alpha_bars_prev = alpha_bars_prev[t]

        alphas = alphas.view(-1, 1, 1, 1)
        alpha_bars = alpha_bars.view(-1, 1, 1, 1)
        alpha_bars_prev = alpha_bars_prev.view(-1, 1, 1, 1)
        posterior_variance = posterior_variance.view(-1, 1, 1, 1)

        mean = (
            (alphas.sqrt() * (1 - alpha_bars_prev) / (1 - alpha_bars)) * x_t +
            (alpha_bars_prev.sqrt() * (1 - alphas) / (1 - alpha_bars)) * x0_pred
        )
        if noise is None:
            noise = torch.randn_like(x_t, device=self.device)
            noise = noise * (t > 0).float().view(-1, 1, 1, 1)
        return mean + posterior_variance.sqrt() * noise


class DDIMSampler:
    """DDIM sampler for fast inference (ε-prediction)."""

    def __init__(self, model: nn.Module, scheduler: CosineSchedule, device: torch.device):
        self.model = model.eval()
        self.scheduler = scheduler
        self.device = device

    @torch.no_grad()
    def sample(self, shape: tuple, condition: Optional[torch.Tensor] = None,
               num_inference_steps: int = 50, guidance_scale: float = 0.0,
               step_callback=None, return_intermediates: bool = False):
        """Sample using DDIM with optional per-step callback and intermediates collection."""
        B, _, H, W = shape
        x = torch.randn(shape, device=self.device)
        intermediates = [] if return_intermediates else None

        step_size = max(self.scheduler.num_timesteps // num_inference_steps, 1)
        timesteps = torch.arange(self.scheduler.num_timesteps - 1, 0, -step_size,
                                 device=self.device, dtype=torch.long)[:num_inference_steps]

        for i, t in enumerate(timesteps):
            t_prev = timesteps[i + 1] if i < len(timesteps) - 1 else torch.tensor(0, device=self.device, dtype=torch.long)
            batch_t = torch.full((B,), int(t.item()), device=self.device, dtype=torch.long)

            # Predict noise
            if guidance_scale > 0.0 and condition is not None:
                eps_cond = self._predict_noise(x, batch_t, condition)
                eps_uncond = self._predict_noise(x, batch_t, condition=None)
                eps_pred = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
            else:
                eps_pred = self._predict_noise(x, batch_t, condition)

            # DDIM update
            alpha_t = self.scheduler.alpha_bars[t]
            alpha_t_prev = self.scheduler.alpha_bars[t_prev] if t_prev.item() > 0 else torch.tensor(1.0, device=self.device)

            sA = torch.sqrt(alpha_t).view(1,1,1,1)
            sAm1 = torch.sqrt(1 - alpha_t).view(1,1,1,1)
            sA_p = torch.sqrt(alpha_t_prev).view(1,1,1,1)
            sAm1_p = torch.sqrt(1 - alpha_t_prev).view(1,1,1,1)

            x0_pred = (x - sAm1 * eps_pred) / sA
            x0_pred = x0_pred.clamp_(-1, 1)

            x = sA_p * x0_pred + sAm1_p * eps_pred

            # Per-step callback and intermediates capture
            if step_callback is not None:
                try:
                    step_callback(i, int(t.item()), x.detach(), x0_pred.detach())
                except Exception:
                    pass
            if return_intermediates:
                intermediates.append({
                    "i": i,
                    "t": int(t.item()),
                    "x": x.detach().cpu(),
                    "x0": x0_pred.detach().cpu(),
                })

        return (x, intermediates) if return_intermediates else x

    def _predict_noise(self, x_t: torch.Tensor, t: torch.Tensor, condition: Optional[torch.Tensor]) -> torch.Tensor:
        B, _, H, W = x_t.shape
        if condition is None:
            condition = torch.zeros(B, 6, H, W, device=self.device, dtype=x_t.dtype)

        model_input = torch.cat([condition, x_t], dim=1)  # [B, 7, H, W]
        eps_pred = self.model(model_input, t)
        return eps_pred


class EMA:
    """Exponential Moving Average of model weights."""

    def __init__(self, model: nn.Module, decay: float = 0.9999, update_after_step: int = 0,
                 use_warmup: bool = True, inv_gamma: float = 1.0, power: float = 0.75,
                 device_for_ema: Optional[torch.device] = torch.device("cpu"), keep_fp32: bool = True):
        self.model = model
        self.decay_target = float(decay)
        self.update_after_step = int(update_after_step)
        self.use_warmup = bool(use_warmup)
        self.inv_gamma = float(inv_gamma)
        self.power = float(power)
        self.optimization_step = 0

        params = [p for p in model.parameters()]
        self.shadow_params = [p.detach().clone().to(torch.float32 if keep_fp32 else p.dtype) for p in params]
        if device_for_ema is not None:
            self.shadow_params = [p.to(device_for_ema) for p in self.shadow_params]

        self._stored_params = None
        self.keep_fp32 = keep_fp32
        self.device_for_ema = device_for_ema

        for p in self.shadow_params:
            p.requires_grad_(False)

    def _current_decay(self) -> float:
        step = max(0, self.optimization_step - self.update_after_step)
        if step <= 0:
            return 0.0
        if self.use_warmup:
            cur = 1.0 - (1.0 + step / self.inv_gamma) ** (-self.power)
        else:
            cur = (1.0 + step) / (10.0 + step)
        return max(0.0, min(cur, self.decay_target))

    @torch.no_grad()
    def step(self):
        self.optimization_step += 1
        decay = self._current_decay()
        one_minus = 1.0 - decay

        for s_param, param in zip(self.shadow_params, self.model.parameters()):
            if not param.requires_grad:
                s_param.copy_(param.detach().to(s_param.dtype).to(s_param.device))
                continue
            p = param.detach()
            if self.keep_fp32 and p.dtype != torch.float32:
                p = p.float()
            if self.device_for_ema is not None and p.device != s_param.device:
                p = p.to(s_param.device)
            s_param.sub_(one_minus * (s_param - p))

    @torch.no_grad()
    def copy_to_model(self):
        """Copy EMA weights into the live model."""
        for s_param, param in zip(self.shadow_params, self.model.parameters()):
            param.data.copy_(s_param.to(device=param.device, dtype=param.dtype))

    @torch.no_grad()
    def store(self):
        """Store current live weights so we can restore after eval with EMA."""
        self._stored_params = [p.detach().cpu().clone() for p in self.model.parameters()]

    @torch.no_grad()
    def restore(self):
        """Restore previously stored live weights."""
        if self._stored_params is None:
            return
        for buf, param in zip(self._stored_params, self.model.parameters()):
            param.data.copy_(buf.to(device=param.device, dtype=param.dtype))
        self._stored_params = None

    def state_dict(self) -> dict:
        return dict(
            decay_target=self.decay_target,
            update_after_step=self.update_after_step,
            use_warmup=self.use_warmup,
            inv_gamma=self.inv_gamma,
            power=self.power,
            optimization_step=self.optimization_step,
            shadow_params=self.shadow_params,
        )

    def load_state_dict(self, sd: dict):
        self.decay_target = sd["decay_target"]
        self.update_after_step = sd["update_after_step"]
        self.use_warmup = sd["use_warmup"]
        self.inv_gamma = sd["inv_gamma"]
        self.power = sd["power"]
        self.optimization_step = sd["optimization_step"]
        for dst, src in zip(self.shadow_params, sd["shadow_params"]):
            dst.copy_(src)
