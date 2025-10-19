#!/usr/bin/env python
# coding: utf-8

# # Maze Diffusion Solver - 7-Channel Training Notebook
# 
# Train a DDPM to solve 2D mazes using 7-channel format `[U,R,D,L,start,end,solution]` for superior training quality.
# 
# Objectives
# - Train diffusion model on high-quality 7-channel maze data
# - Achieve ≥95% validity rate with perfect connectivity
# - Fast DDIM sampling (<1s solve time)
# - Use pre-generated data to avoid thresholding issues
# 
# Architecture
# - **Model**: U-Net with 7-channel input and timestep embeddings
# - **Training**: DDPM with cosine schedule + EMA
# - **Inference**: DDIM fast sampling (20-50 steps)
# - **Data Format**: `[U,R,D,L,start,end,solution]` adjacency-based representation
# 
# Prerequisites
# - Pre-generated 7-channel maze data in `data/` folder
# - Local Jupyter Lab environment (not Colab)
# - CUDA GPU recommended for faster training

# ## 🛠️ Setup & Dependencies
# 
# Install required packages and set up the environment.

# In[1]:


# Install dependencies
get_ipython().system('pip install torch torchvision tqdm matplotlib pillow')
print("✅ Dependencies installed successfully!")


# In[2]:


# Check system and device setup
import torch
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple, List
import random
import copy
import math
import time
from dataclasses import dataclass

print(f"Python version: {sys.version}")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    device = torch.device('cuda')
else:
    print("⚠️ No GPU available. Training will be very slow!")
    device = torch.device('cpu')

print(f"🚀 Using device: {device}")


# In[4]:


# Setup local paths for Jupyter Lab
import os
from pathlib import Path

# Project structure
#PROJECT_DIR = Path.cwd().parent
DATA_DIR = Path("./maze_dataset")
OUTPUT_DIR = Path("./models")

# Create directories if they don't exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

#print(f"📁 Project directory: {PROJECT_DIR}")
print(f"📊 Data directory: {DATA_DIR}")
print(f"💾 Output directory: {OUTPUT_DIR}")

# Check if data directory exists
if not DATA_DIR.exists():
    print(f"⚠️ Data directory {DATA_DIR} does not exist!")
    print("Please generate 7-channel maze data first using the data generation notebook.")
else:
    print(f"✅ Data directory found: {DATA_DIR}")
    
    # List available data folders
    data_folders = [d for d in DATA_DIR.iterdir() if d.is_dir()]
    print(f"📂 Available data folders: {[f.name for f in data_folders]}")


# ## 🧠 Model Components
# 
# Define the U-Net model and diffusion components for 7-channel input.

# In[5]:


import math
import torch
import torch.nn as nn

class SinusoidalTimeEmbedding(nn.Module):
    """
    Create sinusoidal timestep embeddings like in DDPM/Diffusers.
    Args:
        embedding_dim: final dimension (even or odd is ok; we’ll pad if odd)
        max_period: controls the minimum frequency (Vaswani uses 10_000)
        scale: optional scale for timesteps (e.g., 1.0 if t in [0, T-1])
    """
    def __init__(self, embedding_dim: int = 128, max_period: int = 10000, scale: float = 1.0):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.max_period = max_period
        self.scale = scale

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: shape [B] or [B, 1] (ints or floats)
        t = t.view(-1).to(dtype=torch.float32) * self.scale  # [B]
        half = self.embedding_dim // 2

        # frequencies per Vaswani et al.
        # exp( -ln(max_period) * [0..half-1]/half )
        freqs = torch.exp(
            -math.log(self.max_period) * torch.arange(0, half, device=t.device, dtype=t.dtype) / max(half - 1, 1)
        )  # [half]

        args = t[:, None] * freqs[None, :]  # [B, half]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)  # [B, 2*half]

        # if embedding_dim is odd, pad one column
        if emb.shape[1] < self.embedding_dim:
            pad = torch.zeros((emb.shape[0], 1), device=emb.device, dtype=emb.dtype)
            emb = torch.cat([emb, pad], dim=1)

        # match model dtype (helps with AMP/bfloat16)
        return emb.to(dtype=t.dtype)


class TimeMLP(nn.Module):
    """Project time embedding to the width you’ll add into residual blocks."""
    def __init__(self, time_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(time_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, time_emb: torch.Tensor) -> torch.Tensor:
        return self.net(time_emb)


# In[6]:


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

class ConvBlock(torch.nn.Module):
    """Convolutional block with time embedding (SiLU on time; optional zero-init)."""
    def __init__(self, in_channels: int, out_channels: int, time_dim: int, groups: int = 8, zero_init: bool = False):
        super().__init__()
        g = _safe_groups(out_channels, groups)
        self.conv1 = torch.nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm1 = torch.nn.GroupNorm(g, out_channels)
        self.conv2 = torch.nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = torch.nn.GroupNorm(g, out_channels)
        self.time_mlp = torch.nn.Sequential(
            torch.nn.Linear(time_dim, out_channels),
            torch.nn.SiLU(),  # <-- activate time projection
        )
        self.residual_conv = (
            torch.nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels
            else torch.nn.Identity()
        )
        if zero_init:
            torch.nn.init.zeros_(self.conv2.weight)  # stabilizes residual learning

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.norm1(h)
        h = torch.nn.functional.silu(h)
        # time_emb expected shape [B, time_dim]
        t = self.time_mlp(time_emb)[:, :, None, None]  # [B,C,1,1]
        h = h + t
        h = self.conv2(h)
        h = self.norm2(h)
        h = torch.nn.functional.silu(h)
        return h + self.residual_conv(x)


class Downsample(torch.nn.Module):
    """Downsample by factor of 2."""
    def __init__(self, channels: int):
        super().__init__()
        self.conv = torch.nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)

class Upsample(torch.nn.Module):
    """Upsample by factor of 2."""
    def __init__(self, channels: int):
        super().__init__()
        self.conv = torch.nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nn.functional.interpolate(x, scale_factor=2, mode='nearest')
        return self.conv(x)

print("✅ U-Net building blocks defined!")


# In[7]:


class UNet(torch.nn.Module):
    """U-Net model for 7-channel maze diffusion."""

    def __init__(self, in_channels: int = 7, out_channels: int = 1,
                 model_dim: int = 128, time_dim: int = 128, num_levels: int = 3):
        super().__init__()
        self.model_dim = model_dim
        self.time_dim = time_dim
        self.num_levels = num_levels

        # Time embedding
        self.time_embedding = SinusoidalTimeEmbedding(time_dim)
        self.input_proj = torch.nn.Conv2d(in_channels, model_dim, 3, padding=1)

        # Encoder
        self.encoder_blocks = torch.nn.ModuleList()
        self.encoder_downsamples = torch.nn.ModuleList()
        channels = [model_dim] + [model_dim * (2 ** i) for i in range(num_levels)]

        for i in range(num_levels):
            in_ch, out_ch = channels[i], channels[i + 1]
            self.encoder_blocks.append(ConvBlock(in_ch, out_ch, time_dim, groups=8))
            if i < num_levels - 1:
                self.encoder_downsamples.append(Downsample(out_ch))

        # Middle block
        self.middle_block = ConvBlock(channels[-1], channels[-1], time_dim, groups=8)

        # Decoder (fixed)
        self.decoder_blocks = torch.nn.ModuleList()
        self.decoder_upsamples = torch.nn.ModuleList()

        # Save encoder output channels for skip connections
        enc_out_ch = [channels[i + 1] for i in range(num_levels)]

        prev_ch = channels[-1]  # output of the middle block
        for i in range(num_levels):
            skip_ch = enc_out_ch[-(i + 1)]  # 512, 256, 128
            in_ch = prev_ch + skip_ch       # 1024, 512, 256
            out_ch = enc_out_ch[-(i + 2)] if i < num_levels - 1 else model_dim  # 256, 128, 128

            self.decoder_blocks.append(ConvBlock(in_ch, out_ch, time_dim, groups=8))
            if i < num_levels - 1:
                self.decoder_upsamples.append(Upsample(out_ch))
            prev_ch = out_ch  # becomes 256 -> 128 -> 128

        # Output projection
        self.output_proj = torch.nn.Conv2d(model_dim, out_channels, 3, padding=1)

        # Print architecture info
        print(f"🏗️ U-Net Architecture:")
        print(f"  Input channels: {in_channels} (U,R,D,L,start,end,noisy_solution)")
        print(f"  Model dim: {model_dim}")
        print(f"  Encoder channels: {channels}")
        print(f"  Output channels: {out_channels} (solution)")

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

print("✅ U-Net model defined!")


# ## 📈 Diffusion Components
# 
# Define the noise schedule and DDIM sampler for fast inference.

# In[8]:


class CosineSchedule:
    """Cosine noise schedule for better training stability."""
    def __init__(self, num_timesteps: int = 1000, s: float = 0.008, device: torch.device = None):
        self.num_timesteps = num_timesteps
        self.s = s
        self.device = device or torch.device('cpu')
        steps = torch.arange(num_timesteps + 1, dtype=torch.float32) / num_timesteps
        alpha_bar = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
        
        # Save the constant used for normalization (closed-form for t=0)
        self.c0 = math.cos((s) / (1 + s) * math.pi / 2) ** 2

        self.alpha_bars = alpha_bar / alpha_bar[0]
        self.alphas = torch.cat([self.alpha_bars[:1], 
                                 self.alpha_bars[1:] / self.alpha_bars[:-1]])
        self.betas = 1.0 - self.alphas

        # Move to device
        self.alpha_bars = self.alpha_bars.to(self.device)
        self.alphas = self.alphas.to(self.device)
        self.betas = self.betas.to(self.device)

        # Precompute useful terms for sampling (not training)
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - self.alpha_bars)

        # Posterior variance
        self.posterior_variance = self._compute_posterior_variance()

    def _compute_posterior_variance(self) -> torch.Tensor:
        posterior_variance = torch.zeros_like(self.betas)
        posterior_variance[0] = self.betas[0]
        alpha_bars_t = self.alpha_bars[1:]      # Skip first element
        alpha_bars_t_prev = self.alpha_bars[:-1]
        posterior_variance[1:] = ((1 - alpha_bars_t_prev) / (1 - alpha_bars_t) * self.betas[1:])
        return posterior_variance

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        """
        Add noise to the original image at specified timesteps.
        Uses on-the-fly alpha_bar(t) with correct per-sample normalization.
        """
        timesteps = timesteps.to(self.device)
        steps_normalized = timesteps.float() / self.num_timesteps
        s = self.s
        alpha_bar_t = torch.cos((steps_normalized + s) / (1 + s) * math.pi / 2) ** 2
        alpha_bar_t = alpha_bar_t / self.c0  # normalize by constant (t=0), not a batch element

        sqrt_alpha_bar_t = torch.sqrt(alpha_bar_t).view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_bar_t = torch.sqrt(1.0 - alpha_bar_t).view(-1, 1, 1, 1)
        return sqrt_alpha_bar_t * x0 + sqrt_one_minus_alpha_bar_t * noise

    def sample_posterior(self, x_t: torch.Tensor, x0_pred: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Sample from the posterior distribution."""
        t = t.to(self.device)
        # Ensure scheduler tensors are on the same device as x_t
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

print("✅ Cosine schedule defined!")


# In[9]:


class DDIMSampler:
    """DDIM sampler for fast inference (ε-prediction)."""
    def __init__(self, model: torch.nn.Module, scheduler: CosineSchedule, device: torch.device):
        self.model = model.eval()
        self.scheduler = scheduler
        self.device = device

    @torch.no_grad()
    def sample(self, shape: tuple, condition: Optional[torch.Tensor] = None,
               num_inference_steps: int = 50, guidance_scale: float = 0.0) -> torch.Tensor:
        """
        shape: (B, 1, H, W) for the solution channel
        condition: (B, 6, H, W) or None (will use zeros for uncond branch)
        Returns x_0 in the model’s output range (typically [-1, 1]).
        """
        B, _, H, W = shape
        x = torch.randn(shape, device=self.device)

        # choose T steps (descending)
        step_size = max(self.scheduler.num_timesteps // num_inference_steps, 1)
        timesteps = torch.arange(self.scheduler.num_timesteps - 1, 0, -step_size,
                                 device=self.device, dtype=torch.long)[:num_inference_steps]

        for i, t in enumerate(timesteps):
            t_prev = timesteps[i + 1] if i < len(timesteps) - 1 else torch.tensor(0, device=self.device, dtype=torch.long)
            batch_t = torch.full((B,), int(t.item()), device=self.device, dtype=torch.long)

            # predict ε (noise)
            if guidance_scale > 0.0 and condition is not None:
                eps_cond   = self._predict_noise(x, batch_t, condition)           # conditioned
                eps_uncond = self._predict_noise(x, batch_t, condition=None)      # unconditional
                eps_pred = eps_uncond + guidance_scale * (eps_cond - eps_uncond)  # CFG
            else:
                eps_pred = self._predict_noise(x, batch_t, condition)

            # DDIM (η=0): compute x0 and update to t-1
            alpha_t      = self.scheduler.alpha_bars[t]             # scalar
            alpha_t_prev = self.scheduler.alpha_bars[t_prev] if t_prev.item() > 0 else torch.tensor(1.0, device=self.device)

            # reshape for broadcasting
            sA   = torch.sqrt(alpha_t).view(1,1,1,1)
            sAm1 = torch.sqrt(1 - alpha_t).view(1,1,1,1)
            sA_p = torch.sqrt(alpha_t_prev).view(1,1,1,1)
            sAm1_p = torch.sqrt(1 - alpha_t_prev).view(1,1,1,1)

            x0_pred = (x - sAm1 * eps_pred) / sA
            # (optional) clamp to model’s training range, e.g., [-1, 1]
            x0_pred = x0_pred.clamp_(-1, 1)

            x = sA_p * x0_pred + sAm1_p * eps_pred

        return x  # this is x_0 at the final step

    def _predict_noise(self, x_t: torch.Tensor, t: torch.Tensor, condition: Optional[torch.Tensor]) -> torch.Tensor:
        B, _, H, W = x_t.shape
        if condition is None:
            # unconditional branch -> zeros condition (must match how you trained CFG!)
            condition = torch.zeros(B, 6, H, W, device=self.device, dtype=x_t.dtype)

        # IMPORTANT: keep the same channel order used in training:
        # (U,R,D,L,start,end) then the noisy solution
        model_input = torch.cat([condition, x_t], dim=1)  # [B, 7, H, W]
        eps_pred = self.model(model_input, t)             # [B, 1, H, W]
        return eps_pred


# ## 📈 EMA Component
# 
# Exponential Moving Average for more stable sampling.

# In[10]:


import copy, torch
from typing import Iterable, Optional

class EMA:
    """Exponential Moving Average of model weights (with warmup & CPU storage)."""

    def __init__(
        self,
        model: torch.nn.Module,
        decay: float = 0.9999,
        update_after_step: int = 0,
        use_warmup: bool = True,
        inv_gamma: float = 1.0,    # warmup gamma
        power: float = 0.75,       # warmup power (good for <~200k steps)
        device_for_ema: Optional[torch.device] = torch.device("cpu"),
        keep_fp32: bool = True,
    ):
        self.model = model
        self.decay_target = float(decay)
        self.update_after_step = int(update_after_step)
        self.use_warmup = bool(use_warmup)
        self.inv_gamma = float(inv_gamma)
        self.power = float(power)
        self.optimization_step = 0

        # Shadow params (just tensors, not a whole model) to save memory.
        params = [p for p in model.parameters()]
        self.shadow_params = [p.detach().clone().to(torch.float32 if keep_fp32 else p.dtype) for p in params]
        if device_for_ema is not None:
            self.shadow_params = [p.to(device_for_ema) for p in self.shadow_params]

        # Temp store for swap-in eval
        self._stored_params = None
        self.keep_fp32 = keep_fp32
        self.device_for_ema = device_for_ema

        # Freeze the originals of the shadow copy notionally
        for p in self.shadow_params:
            p.requires_grad_(False)

    def _current_decay(self) -> float:
        # Step counted after optimizer.step()
        step = max(0, self.optimization_step - self.update_after_step)
        if step <= 0:
            return 0.0
        if self.use_warmup:
            # 1 - (1 + step/gamma)^(-power), then clamp to decay_target
            cur = 1.0 - (1.0 + step / self.inv_gamma) ** (-self.power)
        else:
            # simple increasing schedule that quickly approaches target
            cur = (1.0 + step) / (10.0 + step)
        return max(0.0, min(cur, self.decay_target))

    @torch.no_grad()
    def step(self):
        self.optimization_step += 1
        decay = self._current_decay()
        one_minus = 1.0 - decay

        for s_param, param in zip(self.shadow_params, self.model.parameters()):
            if not param.requires_grad:
                # Keep buffers/const params in sync
                s_param.copy_(param.detach().to(s_param.dtype).to(s_param.device))
                continue
            # Move param to EMA dtype/device on the fly if needed
            p = param.detach()
            if self.keep_fp32 and p.dtype != torch.float32:
                p = p.float()
            if self.device_for_ema is not None and p.device != s_param.device:
                p = p.to(s_param.device)
            # s = decay * s + (1 - decay) * p
            s_param.sub_(one_minus * (s_param - p))

    @torch.no_grad()
    def copy_to_model(self):
        """Copy EMA weights into the live model (for eval/export)."""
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
        # shadow_params is a list of tensors; copy into existing to preserve device/dtype
        for dst, src in zip(self.shadow_params, sd["shadow_params"]):
            dst.copy_(src)


# ## 🔄 Data Augmentation
# 
# Maze augmentation for rotation and mirror transformations to effectively increase dataset size.

# In[11]:


class MazeAugmentation:
    """Maze augmentation with rotation and mirror transformations.
    
    Applies 90°, 180°, 270° rotations and horizontal/vertical flips
    to both conditioning and target while preserving maze validity.
    Only augment training data, not validation data.
    """
    
    def __init__(self, rotation_prob: float = 0.5, mirror_prob: float = 0.5):
        self.rotation_prob = rotation_prob
        self.mirror_prob = mirror_prob
        
    def __call__(self, condition: torch.Tensor, target: torch.Tensor) -> tuple:
        """
        Apply random augmentation to maze data.
        
        Args:
            condition: [B, 6, H, W] - U,R,D,L,start,end channels
            target: [B, 1, H, W] - solution channel
            
        Returns:
            augmented_condition: [B, 6, H, W]
            augmented_target: [B, 1, H, W]
        """
        batch_size = condition.shape[0]
        augmented_condition = condition.clone()
        augmented_target = target.clone()
        
        for i in range(batch_size):
            # Apply random rotation
            if random.random() < self.rotation_prob:
                rotation = random.choice([1, 2, 3])  # 90°, 180°, 270°
                augmented_condition[i] = self._rotate_channels(augmented_condition[i], rotation)
                augmented_target[i] = torch.rot90(augmented_target[i], k=rotation, dims=[1, 2])
            
            # Apply random mirror
            if random.random() < self.mirror_prob:
                mirror_type = random.choice(['horizontal', 'vertical'])
                augmented_condition[i] = self._mirror_channels(augmented_condition[i], mirror_type)
                if mirror_type == 'horizontal':
                    augmented_target[i] = torch.flip(augmented_target[i], dims=[2])  # flip W
                else:
                    augmented_target[i] = torch.flip(augmented_target[i], dims=[1])  # flip H
                    
        return augmented_condition, augmented_target
    
    def _rotate_channels(self, channels: torch.Tensor, k: int) -> torch.Tensor:
        """Rotate all channels correctly by k*90°.
        
        For adjacency matrices, rotation changes the meaning of channels:
        - U (up) becomes: R -> D -> L -> U for 90° rotations
        """
        U, R, D, L, start, end = channels
        
        # Rotate each channel
        U_rot = torch.rot90(U, k=k, dims=[0, 1])
        R_rot = torch.rot90(R, k=k, dims=[0, 1])
        D_rot = torch.rot90(D, k=k, dims=[0, 1])
        L_rot = torch.rot90(L, k=k, dims=[0, 1])
        start_rot = torch.rot90(start, k=k, dims=[0, 1])
        end_rot = torch.rot90(end, k=k, dims=[0, 1])
        
        # Remap adjacency channels based on rotation
        if k % 4 == 1:  # 90° counter-clockwise (torch.rot90 k>0 is CCW)
            # U->L, R->U, D->R, L->D
            return torch.stack([R_rot, D_rot, L_rot, U_rot, start_rot, end_rot], dim=0)

        elif k % 4 == 2:  # 180°
            # U becomes D, R becomes L, D becomes U, L becomes R
            return torch.stack([D_rot, L_rot, U_rot, R_rot, start_rot, end_rot], dim=0)
        elif k % 4 == 3:  # 270° clockwise
            # U becomes R, R becomes D, D becomes L, L becomes U
            return torch.stack([L_rot, U_rot, R_rot, D_rot, start_rot, end_rot], dim=0)
        else:
            return torch.stack([U_rot, R_rot, D_rot, L_rot, start_rot, end_rot], dim=0)
    
    def _mirror_channels(self, channels: torch.Tensor, mirror_type: str) -> torch.Tensor:
        """Mirror channels correctly for adjacency matrices."""
        U, R, D, L, start, end = channels
        
        if mirror_type == 'horizontal':
            # Flip left-right: U and D stay same, R and L swap
            U_flip = torch.flip(U, dims=[1])  # flip W
            R_flip = torch.flip(L, dims=[1])  # R becomes flipped L
            D_flip = torch.flip(D, dims=[1])  # flip W
            L_flip = torch.flip(R, dims=[1])  # L becomes flipped R
            start_flip = torch.flip(start, dims=[1])
            end_flip = torch.flip(end, dims=[1])
        else:  # vertical
            # Flip up-down: L and R stay same, U and D swap
            U_flip = torch.flip(D, dims=[0])  # U becomes flipped D
            R_flip = torch.flip(R, dims=[0])  # flip H
            D_flip = torch.flip(U, dims=[0])  # D becomes flipped U
            L_flip = torch.flip(L, dims=[0])  # flip H
            start_flip = torch.flip(start, dims=[0])
            end_flip = torch.flip(end, dims=[0])
            
        return torch.stack([U_flip, R_flip, D_flip, L_flip, start_flip, end_flip], dim=0)

print("✅ MazeAugmentation class defined!")


# In[12]:


class EarlyStopping:
    """Early stopping based on validation loss."""
    
    def __init__(self, patience: int = 10, min_delta: float = 1e-6, restore_best_weights: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_loss = float('inf')
        self.wait_count = 0
        self.best_weights = None
        
    def __call__(self, val_loss: float, model: torch.nn.Module) -> bool:
        """
        Check if training should stop.
        
        Args:
            val_loss: Current validation loss
            model: Current model state
            
        Returns:
            should_stop: True if training should stop
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.wait_count = 0
            if self.restore_best_weights:
                self.best_weights = copy.deepcopy(model.state_dict())
            return False
        else:
            self.wait_count += 1
            return self.wait_count >= self.patience
    
    def restore_best(self, model: torch.nn.Module):
        """Restore best weights if available."""
        if self.best_weights is not None:
            model.load_state_dict(self.best_weights)

print("✅ EarlyStopping class defined!")


# ## 📦 Dataset Class
# PyTorch dataset for loading 7-channel maze data.

# In[13]:


class MazeDataset7CH(torch.utils.data.Dataset):
    """PyTorch dataset for 7-channel maze diffusion training.
    
    Expected format: [7, H, W] where channels are:
    0: U (up adjacency)
    1: R (right adjacency) 
    2: D (down adjacency)
    3: L (left adjacency)
    4: start (one-hot)
    5: end (one-hot)
    6: solution (binary mask)
    """
    
    def __init__(self, data_dir: Path, split: str = "train", target_range: str = "-1_1", seed: int = 13):
        self.data_dir = Path(data_dir)
        files = sorted(self.data_dir.glob("maze_*.npy"))
        if not files:
            raise FileNotFoundError(f"No maze_*.npy files in {self.data_dir}")

        # deterministic shuffle, then split
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(files))
        files = [files[i] for i in perm]

        n = len(files)
        n_train = int(0.8 * n)
        n_val   = int(0.9 * n)

        if split == "train":
            self.files = files[:n_train]
        elif split == "val":
            self.files = files[n_train:n_val]
        elif split == "test":
            self.files = files[n_val:]
        else:
            raise ValueError("split must be 'train', 'val', or 'test'")

        self.target_range = target_range
        print(f"📊 Loaded {len(self.files)} mazes for {split} split from {self.data_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict:
        arr = np.load(self.files[idx], allow_pickle=False).astype(np.float32)  # (7,H,W)
        if arr.ndim != 3 or arr.shape[0] != 7:
            raise ValueError(f"Invalid data shape: {arr.shape}. Expected (7, H, W)")
    
        # (Optional) clip to [0,1] in case of stray values
        arr = np.clip(arr, 0.0, 1.0)
    
        U, R, D, L, start, end, solution = arr
    
        # (Optional) quick sanity checks
        # start/end should be one-hot (or very close after float save/load)
        # if you saved exact 0/1, these are strict; otherwise relax epsilon
        if not (np.isclose(start.sum(), 1.0) and np.isclose(end.sum(), 1.0)):
            raise ValueError("Start/End are not one-hot.")
    
        # (Optional) adjacency reciprocity checks (lightweight)
        if not (np.all(U[1:] <= D[:-1]) and np.all(D[:-1] <= U[1:]) and
                np.all(L[:,1:] <= R[:,:-1]) and np.all(R[:,:-1] <= L[:,1:])):
            raise ValueError("Adjacency reciprocity failed (U/D or L/R).")
    
        condition = np.stack([U, R, D, L, start, end], axis=0)
        target = solution[None, ...]
        if self.target_range == "-1_1":
            target = target * 2.0 - 1.0
        elif self.target_range != "0_1":
            raise ValueError("target_range must be '-1_1' or '0_1'")
    
        return {
            "condition": torch.from_numpy(condition).float(),
            "target": torch.from_numpy(target).float(),
        }


print("✅ 7-Channel Dataset class defined!")


# In[14]:


# Check available data directories
if DATA_DIR.exists():
    data_subdirs = [d for d in DATA_DIR.iterdir() if d.is_dir()]
    print(f"📂 Available data directories: {[d.name for d in data_subdirs]}")
else:
    print(f"❌ Data directory {DATA_DIR} not found!")
    print("Please generate 7-channel maze data first.")

# Try to load training data (assuming it's in a subdirectory)
train_dir = None
val_dir = None

for subdir in data_subdirs:
    if 'train' in subdir.name.lower() or 'dfs' in subdir.name.lower():
        train_dir = subdir
        print(f"🎯 Using {subdir.name} for training data")
        break

if train_dir is None and data_subdirs:
    # Fallback to first available directory
    train_dir = data_subdirs[0]
    print(f"🎯 Using {train_dir.name} for training data")

if train_dir is not None:
    # Create dataset instances
    try:
        train_dataset = MazeDataset7CH(train_dir, split="train", target_range="-1_1")
        val_dataset = MazeDataset7CH(train_dir, split="val", target_range="-1_1")
        
        # Test a sample
        sample = train_dataset[0]
        print(f"✅ Sample loaded successfully:")
        print(f"   Condition shape: {sample['condition'].shape} (6, H, W)")
        print(f"   Target shape: {sample['target'].shape} (1, H, W)")
        print(f"   Condition range: [{sample['condition'].min():.3f}, {sample['condition'].max():.3f}]")
        print(f"   Target range: [{sample['target'].min():.3f}, {sample['target'].max():.3f}]")
        
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        print("Please check that your data directory contains 7-channel maze files.")
        train_dataset = None
        val_dataset = None
else:
    print("❌ No training data available!")
    train_dataset = None
    val_dataset = None


# ## 🎨 Data Visualization
# 
# Visualize sample mazes to understand the 7-channel format.

# In[15]:


import numpy as np
import numpy.ma as ma
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

def _to_np(x):
    # Accepts numpy array or torch tensor
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return x

def adj_to_pixel_grid(adj_URDL: np.ndarray) -> np.ndarray:
    """
    adj_URDL: [4, N, N] with channels [U, R, D, L] in {0,1}
    Returns a (2N+1, 2N+1) float image where 1=open corridor, 0=wall.
    """
    U, R, D, L = adj_URDL
    N = U.shape[0]
    img = np.zeros((2*N+1, 2*N+1), dtype=np.float32)  # start as all walls (0)

    for r in range(N):
        for c in range(N):
            rr, cc = 2*r + 1, 2*c + 1
            img[rr, cc] = 1.0
            if U[r, c]: img[rr-1, cc] = 1.0   # Up connector
            if R[r, c]: img[rr, cc+1] = 1.0   # Right connector
            if D[r, c]: img[rr+1, cc] = 1.0   # Down connector
            if L[r, c]: img[rr, cc-1] = 1.0   # Left connector
    return img

def reconstruct_ordered_path(sol_mask: np.ndarray,
                             U: np.ndarray, R: np.ndarray, D: np.ndarray, L: np.ndarray,
                             start_rc: tuple[int,int], end_rc: tuple[int,int]) -> list[tuple[int,int]]:
    """
    Turn a 1/0 solution mask (N,N) into an ordered node list using the saved adjacency.
    Only legal edges (per adjacency) are traversed, so we never cut through walls.
    """
    N = sol_mask.shape[0]
    path_set = {tuple(x) for x in np.argwhere(sol_mask == 1)}
    if not path_set:
        return []

    sr, sc = start_rc
    er, ec = end_rc
    cur = (sr, sc) if (sr, sc) in path_set else next(iter(path_set))
    ordered = [cur]
    visited = {cur}

    # neighbor deltas: U,R,D,L
    nbrs = [(-1,0,0),(0,1,1),(1,0,2),(0,-1,3)]

    while cur != (er, ec):
        r, c = cur
        candidates = []
        for dr, dc, d in nbrs:
            nr, nc = r + dr, c + dc
            if 0 <= nr < N and 0 <= nc < N and (nr, nc) in path_set and (nr, nc) not in visited:
                # check the corresponding open edge exists both ways
                if   d == 0 and U[r, c] and D[nr, nc]: candidates.append((nr, nc))
                elif d == 1 and R[r, c] and L[nr, nc]: candidates.append((nr, nc))
                elif d == 2 and D[r, c] and U[nr, nc]: candidates.append((nr, nc))
                elif d == 3 and L[r, c] and R[nr, nc]: candidates.append((nr, nc))

        if not candidates:  # mask might branch/noise; stop
            break

        nxt = candidates[0]
        ordered.append(nxt)
        visited.add(nxt)
        cur = nxt

        if len(ordered) > len(path_set) + 2:
            break

    return ordered

def path_to_pixel(ordered_path: list[tuple[int,int]], N: int) -> np.ndarray:
    """Rasterize ordered lattice path onto (2N+1, 2N+1): centers + single connector pixel between steps."""
    img = np.zeros((2*N+1, 2*N+1), dtype=np.float32)
    for (r, c) in ordered_path:
        img[2*r+1, 2*c+1] = 1.0
    for (r1, c1), (r2, c2) in zip(ordered_path[:-1], ordered_path[1:]):
        img[(2*r1+1 + 2*r2+1)//2, (2*c1+1 + 2*c2+1)//2] = 1.0
    return img

def visualize_7ch_maze(sample: dict, title: str = "7-Channel Maze Sample"):
    """
    sample: {'condition': [6,N,N], 'target': [1,N,N] (in [-1,1])}
    Draws proper walls (2N+1 grid) and overlays start/end/solution with masking.
    """
    condition = _to_np(sample['condition'])  # [6,N,N]
    target    = _to_np(sample['target'])     # [1,N,N] in [-1,1]
    U, R, D, L, start, end = condition
    sol_mask = ((target[0] + 1) / 2 >= 0.5).astype(np.float32)  # [N,N]
    N = U.shape[0]

    # Base maze raster from adjacency
    base = adj_to_pixel_grid(np.stack([U, R, D, L], axis=0))  # (2N+1, 2N+1)

    # Lattice endpoints (row,col) -> pixel centers
    (sr, sc) = np.argwhere(start == 1)[0]
    (er, ec) = np.argwhere(end   == 1)[0]

    # Reconstruct ordered path from mask using adjacency (no wall cutting)
    ordered = reconstruct_ordered_path(sol_mask, U, R, D, L, (sr, sc), (er, ec))
    sol_px  = path_to_pixel(ordered, N)

    # Start/End as pixel images
    s_px = np.zeros_like(base); s_px[2*sr+1, 2*sc+1] = 1.0
    e_px = np.zeros_like(base); e_px[2*er+1, 2*ec+1] = 1.0

    # Mask zeros for transparent overlays
    sol_m = ma.masked_where(sol_px == 0, sol_px)
    s_m   = ma.masked_where(s_px  == 0, s_px)
    e_m   = ma.masked_where(e_px  == 0, e_px)

    # Simple transparent colormaps: first color fully transparent
    blue_on_trans  = ListedColormap([(0,0,0,0), (0.1,0.35,0.9,1.0)])
    green_on_trans = ListedColormap([(0,0,0,0), (0.0,0.8,0.2,1.0)])
    red_on_trans   = ListedColormap([(0,0,0,0), (0.9,0.2,0.2,1.0)])

    fig, ax = plt.subplots(1, 4, figsize=(14, 4))
    # Walls
    ax[0].imshow(base, cmap="gray_r", vmin=0, vmax=1); ax[0].set_title("Walls"); ax[0].axis("off")
    # Start/End
    ax[1].imshow(np.zeros_like(base), cmap="gray")
    ax[1].imshow(s_m, cmap=green_on_trans, vmin=0, vmax=1)
    ax[1].imshow(e_m, cmap=red_on_trans,   vmin=0, vmax=1)
    ax[1].set_title("Start / End"); ax[1].axis("off")
    # Solution
    ax[2].imshow(np.zeros_like(base), cmap="gray")
    ax[2].imshow(sol_m, cmap=blue_on_trans, vmin=0, vmax=1)
    ax[2].set_title("Solution"); ax[2].axis("off")
    # Overlay
    ax[3].imshow(base, cmap="gray_r", vmin=0, vmax=1)
    ax[3].imshow(sol_m, cmap=blue_on_trans,  vmin=0, vmax=1)
    ax[3].imshow(s_m,   cmap=green_on_trans, vmin=0, vmax=1)
    ax[3].imshow(e_m,   cmap=red_on_trans,   vmin=0, vmax=1)
    ax[3].set_title("Overlay"); ax[3].axis("off")

    plt.suptitle(title); plt.tight_layout(); plt.show()


# ## 🏋️ Training Setup
# 
# Configure training parameters and initialize the model.

# In[16]:


@dataclass
class TrainingConfig:
    # Model
    model_dim: int = 128
    time_dim: int = 128
    num_levels: int = 3

    # Training
    batch_size: int = 32  # Increased from 16 for better stability
    learning_rate: float = 1e-4  # Reduced from 2e-4 for better convergence
    weight_decay: float = 1e-2
    epochs: int = 100  # Increased from 50 for better convergence

    # Diffusion
    num_timesteps: int = 1000

    # EMA
    ema_decay: float = 0.999

    # CFG (Classifier-Free Guidance)
    drop_cond_prob: float = 0.1
    guidance_scale: float = 3.0  # Increased from 2.0 for better conditioning

    # Early Stopping
    patience: int = 10  # Stop if no improvement for N epochs
    min_delta: float = 1e-6  # Minimum improvement threshold

    # Data Augmentation
    use_augmentation: bool = True
    rotation_prob: float = 0.5
    mirror_prob: float = 0.5

    # Logging
    log_every: int = 100
    save_every: int = 1000
    eval_every: int = 500

    # Hardware
    device: torch.device = None

# Initialize config
config = TrainingConfig(device=device)
print(f"🎯 Training config:")
print(f"  Batch size: {config.batch_size}")
print(f"  Learning rate: {config.learning_rate}")
print(f"  Epochs: {config.epochs}")
print(f"  Device: {config.device}")
print(f"  Guidance scale: {config.guidance_scale}")
print(f"  EMA decay: {config.ema_decay}")
print(f"  Early stopping patience: {config.patience}")
print(f"  Data augmentation: {config.use_augmentation}")


# In[17]:


# Initialize model (7-channel input)
if train_dataset is not None:
    model = UNet(
        in_channels=7,  # Changed from 4 to 7 for 7-channel input
        out_channels=1,
        model_dim=config.model_dim,
        time_dim=config.time_dim,
        num_levels=config.num_levels
    ).to(config.device)

    # Initialize scheduler
    scheduler = CosineSchedule(num_timesteps=config.num_timesteps, device=config.device)

    # Initialize EMA
    ema = EMA(model, decay=config.ema_decay, device_for_ema=config.device)

    # Initialize optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

    # Initialize DDIM sampler for evaluation
    ddim_sampler = DDIMSampler(model, scheduler, config.device)

    print(f"🧠 Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"📈 Scheduler: {config.num_timesteps} timesteps")
    print(f"🔄 EMA decay: {config.ema_decay}")
    print(f"📊 Optimizer: AdamW with lr={config.learning_rate}")
else:
    print("❌ Cannot initialize model - no training data available")
    model = None
    scheduler = None
    ema = None
    optimizer = None
    ddim_sampler = None


# In[18]:


# Create data loaders
if train_dataset is not None and model is not None:
    from torch.utils.data import DataLoader
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True if config.device.type == 'cuda' else False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True if config.device.type == 'cuda' else False
    )

    print(f"📊 Training batches: {len(train_loader)}")
    print(f"📊 Validation batches: {len(val_loader)}")
    print(f"📊 Training samples: {len(train_dataset)}")
    print(f"📊 Validation samples: {len(val_dataset)}")
else:
    print("❌ Cannot create data loaders - no model or data available")
    train_loader = None
    val_loader = None


# ## 🏋️ Training Functions
# 
# Define the training step and validation functions.

# In[24]:


def train_step(model, batch, scheduler, optimizer, ema, config, augmentation=None):
    """Single training step with optional augmentation."""
    model.train()

    # Get data
    condition = batch['condition'].to(config.device)  # [B, 6, H, W]
    target    = batch['target'].to(config.device)     # [B, 1, H, W] in [-1,1]

    # Optional augmentation
    if augmentation is not None and getattr(config, "use_augmentation", False):
        condition, target = augmentation(condition, target)

    # Sample timestep and noise
    B = target.shape[0]
    t = torch.randint(0, scheduler.num_timesteps, (B,), device=config.device)
    noise = torch.randn_like(target, device=config.device)

    # Forward diffusion x_t = sqrt(alpha_bar_t) * x0 + sqrt(1-alpha_bar_t) * noise
    x_t = scheduler.add_noise(target, noise, t)

    # Classifier-Free Guidance: per-sample drop of the 6-ch condition
    p = getattr(config, "drop_cond_prob", 0.0)
    if p > 0.0:
        drop = (torch.rand(B, 1, 1, 1, device=condition.device) < p).float()
        condition = condition * (1.0 - drop)  # zero where drop==1

    # IMPORTANT: channel order = [condition, x_t] -> 7 channels
    model_input = torch.cat([condition, x_t], dim=1)              # [B, 7, H, W]
    noise_pred  = model(model_input, t)                           # predict ε

    # ε-prediction objective (standard DDPM/DDIM)
    loss = torch.nn.functional.mse_loss(noise_pred, noise)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    # EMA update (call your chosen method here)
    ema.step()

    return loss.item()


@torch.no_grad()
def validate_model(model, scheduler, val_loader, config, num_samples=100):
    """Validate model performance (no augmentation)."""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    for i, batch in enumerate(val_loader):
        if i * config.batch_size >= num_samples:
            break

        condition = batch['condition'].to(config.device)  # [B, 6, H, W]
        target    = batch['target'].to(config.device)     # [B, 1, H, W]

        B = target.shape[0]
        t = torch.randint(0, scheduler.num_timesteps, (B,), device=config.device)
        noise = torch.randn_like(target, device=config.device)

        x_t = scheduler.add_noise(target, noise, t)
        model_input = torch.cat([condition, x_t], dim=1)  # condition first
        noise_pred  = model(model_input, t)

        loss = torch.nn.functional.mse_loss(noise_pred, noise, reduction='mean')
        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(1, num_batches)


def save_checkpoint(model, ema, optimizer, scheduler, step, loss, output_dir, is_best=False):
    """Save training checkpoint."""
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'ema_state_dict': ema.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'step': step,
        'loss': loss,
        'config': config.__dict__,
        'model_config': {
            'in_channels': 7,
            'out_channels': 1,
            'model_dim': config.model_dim,
            'time_dim': config.time_dim,
            'num_levels': config.num_levels
        }
    }

    checkpoint_path = output_dir / f"checkpoint_step_{step}.pt"
    torch.save(checkpoint, checkpoint_path)

    latest_path = output_dir / "latest.pt"
    torch.save(checkpoint, latest_path)

    if is_best:
        best_path = output_dir / "best.pt"
        torch.save(checkpoint, best_path)

    return checkpoint_path
print("✅ Enhanced training functions defined!")


# In[ ]:


# ---- Drop-in training cell ----
import torch, random, copy
import matplotlib.pyplot as plt
from pathlib import Path

# Assumes you already defined:
# - model, scheduler, optimizer, ema, config, OUTPUT_DIR
# - train_loader, val_loader, train_dataset, val_dataset
# - MazeAugmentation, EarlyStopping
# If you don't use AMP or grad clipping, just set config.use_amp=False, config.grad_clip=None.

def train_step(model, batch, scheduler, optimizer, ema, config, augmentation=None):
    """Single training step with optional augmentation (ε-prediction)."""
    model.train()

    # Data
    condition = batch['condition'].to(config.device)  # [B, 6, H, W]
    target    = batch['target'].to(config.device)     # [B, 1, H, W] in [-1,1]

    # Augmentation (if enabled)
    if augmentation is not None and getattr(config, "use_augmentation", False):
        condition, target = augmentation(condition, target)

    # Sample t, noise; diffuse target -> x_t
    B = target.shape[0]
    t = torch.randint(0, scheduler.num_timesteps, (B,), device=config.device)
    noise = torch.randn_like(target, device=config.device)
    x_t = scheduler.add_noise(target, noise, t)

    # Classifier-Free Guidance: per-sample drop of condition
    p = float(getattr(config, "drop_cond_prob", 0.0))
    if p > 0.0:
        drop = (torch.rand(B, 1, 1, 1, device=condition.device) < p).float()
        condition = condition * (1.0 - drop)

    # Channel order: [condition, x_t] -> 7 channels
    model_input = torch.cat([condition, x_t], dim=1)  # [B, 7, H, W]

    # Forward (with optional AMP)
    use_amp = bool(getattr(config, "use_amp", False))
    scaler = getattr(config, "_scaler", None)
    if use_amp and scaler is None:
        config._scaler = torch.cuda.amp.GradScaler()
        scaler = config._scaler

    if use_amp:
        with torch.cuda.amp.autocast():
            noise_pred = model(model_input, t)        # predict ε
            loss = torch.nn.functional.mse_loss(noise_pred, noise)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        grad_clip = getattr(config, "grad_clip", None)
        if grad_clip:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
    else:
        noise_pred = model(model_input, t)            # predict ε
        loss = torch.nn.functional.mse_loss(noise_pred, noise)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_clip = getattr(config, "grad_clip", None)
        if grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

    # EMA update
    ema.step()

    return float(loss.item())


@torch.no_grad()
def validate_model(model, scheduler, val_loader, config, num_samples=100):
    """Validation pass (no augmentation)."""
    model.eval()
    total_loss, num_batches = 0.0, 0

    for i, batch in enumerate(val_loader):
        if i * config.batch_size >= num_samples:
            break
        condition = batch['condition'].to(config.device)
        target    = batch['target'].to(config.device)

        B = target.shape[0]
        t = torch.randint(0, scheduler.num_timesteps, (B,), device=config.device)
        noise = torch.randn_like(target, device=config.device)
        x_t = scheduler.add_noise(target, noise, t)

        # Keep same channel order used in training
        model_input = torch.cat([condition, x_t], dim=1)
        noise_pred  = model(model_input, t)

        loss = torch.nn.functional.mse_loss(noise_pred, noise, reduction='mean')
        total_loss += float(loss.item())
        num_batches += 1

    return total_loss / max(1, num_batches)


# ---------- Training loop ----------
if train_loader is not None and model is not None:
    # Augmentation + Early stopping
    augmentation = MazeAugmentation(
        rotation_prob=getattr(config, "rotation_prob", 0.5),
        mirror_prob=getattr(config, "mirror_prob", 0.5)
    ) if getattr(config, "use_augmentation", False) else None

    early_stopping = EarlyStopping(
        patience=getattr(config, "patience", 10),
        min_delta=getattr(config, "min_delta", 1e-6),
        restore_best_weights=True
    )

    global_step = 0
    best_val_loss = float('inf')
    train_losses, val_losses = [], []

    print("🚀 Starting optimized training...")
    print(f"📊 Steps/epoch: {len(train_loader)} | Epochs: {config.epochs}")
    print(f"📊 Augmentation: {'On' if getattr(config, 'use_augmentation', False) else 'Off'}")
    print(f"📊 Early stopping: patience={early_stopping.patience}, min_delta={early_stopping.min_delta}")

    from tqdm import tqdm

    for epoch in range(config.epochs):
        print(f"\n📈 Epoch {epoch + 1}/{config.epochs}")
        model.train()
        epoch_loss, num_batches = 0.0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}")

        for batch in pbar:
            loss = train_step(model, batch, scheduler, optimizer, ema, config, augmentation)
            epoch_loss += loss
            num_batches += 1
            global_step += 1
            pbar.set_postfix({'loss': f'{loss:.6f}'})

            # Log
            if global_step % getattr(config, "log_every", 100) == 0:
                avg_loss = epoch_loss / max(1, num_batches)
                print(f"Step {global_step}: train_loss={loss:.6f}, avg_train_loss={avg_loss:.6f}")

            # Mid-epoch validation (optionally with EMA weights)
            if global_step % getattr(config, "eval_every", 500) == 0:
                # Evaluate with EMA weights using your current EMA class
                ema.store()
                ema.copy_to_model()
                val_loss = validate_model(model, scheduler, val_loader, config)
                ema.restore()

                train_losses.append(epoch_loss / max(1, num_batches))
                val_losses.append(val_loss)
                print(f"Validation loss: {val_loss:.6f}")

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    # Save best EMA model
                    ema.store()
                    ema.copy_to_model()
                    best_path = save_checkpoint(model, ema, optimizer, scheduler, global_step, val_loss, OUTPUT_DIR, is_best=True)
                    ema.restore()
                    
                    print(f"💾 New best (EMA) model saved: {best_path}")

            # Periodic checkpoint
            if global_step % getattr(config, "save_every", 2000) == 0:
                ckpt_path = save_checkpoint(model, ema, optimizer, scheduler, global_step, loss, OUTPUT_DIR)
                print(f"💾 Checkpoint saved: {ckpt_path}")

        # Epoch-end validation (with EMA)
        ema.store()
        ema.copy_to_model()
        val_loss = validate_model(model, scheduler, val_loader, config, num_samples=len(val_dataset))
        ema.restore()


        avg_epoch_loss = epoch_loss / max(1, num_batches)
        print(f"📊 Epoch {epoch + 1} done | train={avg_epoch_loss:.6f} | val={val_loss:.6f} | best={best_val_loss:.6f}")

        # Early stopping
        if early_stopping(val_loss, model):
            print(f"⏰ Early stopping triggered at epoch {epoch + 1}")
            break
        else:
            print(f"   Early stopping patience: {early_stopping.wait_count}/{early_stopping.patience}")

    # Restore best if early-stopped
    if early_stopping.wait_count >= early_stopping.patience and early_stopping.best_weights is not None:
        model.load_state_dict(early_stopping.best_weights)
        print("🔄 Restored best model weights")

    print("\n🎉 Training completed!")
    print(f"🏆 Best validation loss: {best_val_loss:.6f}")
    print(f"📈 Total training steps: {global_step}")

    # Final checkpoint (save current live weights + EMA state)
    final_path = save_checkpoint(model, ema, optimizer, scheduler, global_step, val_loss, OUTPUT_DIR)
    print(f"💾 Final checkpoint saved: {final_path}")

    # Curves
    if train_losses and val_losses:
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 2, 1)
        plt.plot(train_losses, label='Train')
        plt.plot(val_losses, label='Val')
        plt.xlabel('Eval steps'); plt.ylabel('Loss'); plt.title('Training Progress')
        plt.legend(); plt.grid(True)

        plt.subplot(1, 2, 2)
        plt.plot(val_losses, label='Val')
        plt.axhline(y=min(val_losses), color='r', linestyle='--', label=f'Best: {min(val_losses):.6f}')
        plt.xlabel('Eval steps'); plt.ylabel('Loss'); plt.title('Validation Progress')
        plt.legend(); plt.grid(True)
        plt.tight_layout(); plt.show()
else:
    print("❌ Cannot start training - no model or data available")


# In[ ]:





# In[ ]:




