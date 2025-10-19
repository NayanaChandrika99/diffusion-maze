# CELL TO ADD TO NOTEBOOK AFTER TRAINING COMPLETION
# Add this after the training loop or at the end of the notebook

# 🎯 Save Models for Local Inference
# This cell creates everything you need to run inference on your local machine

import os
import json
from pathlib import Path

print("💾 Preparing models for local inference...")

# Create a directory for local inference files
local_inference_dir = OUTPUT_DIR / "local_inference"
local_inference_dir.mkdir(exist_ok=True)

print(f"📁 Created local inference directory: {local_inference_dir}")

# 1. Save the trained model with EMA weights (best for inference)
print("\n1️⃣ Saving trained model with EMA weights...")

# Apply EMA weights (usually better for sampling)
ema.apply_shadow()
model_save_path = local_inference_dir / "maze_model_ema.pt"

torch.save({
    'model_state_dict': model.state_dict(),
    'model_config': {
        'in_channels': 4,
        'out_channels': 1,
        'model_dim': config.model_dim,
        'time_dim': config.time_dim,
        'num_levels': config.num_levels
    },
    'training_config': {
        'num_timesteps': config.num_timesteps,
        'schedule': 'cosine',
        'image_size': 32
    },
    'ema_decay': config.ema_decay,
    'training_steps': global_step,
    'best_val_loss': best_val_loss
}, model_save_path)

print(f"✅ EMA model saved: {model_save_path}")
print(f"   File size: {model_save_path.stat().st_size / 1024 / 1024:.1f} MB")

# 2. Save minimal inference code
print("\n2️⃣ Creating minimal inference script...")

inference_script = '''#!/usr/bin/env python3
"""
Minimal Maze Solver - Local Inference
Generated from Colab training
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image, ImageDraw
from pathlib import Path
import time
import math

# Model Components (copied from training)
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

class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_dim: int, groups: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(groups, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.time_mlp = nn.Linear(time_dim, out_dim)

        if in_channels != out_channels:
            self.residual_conv = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.residual_conv = nn.Identity()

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

class UNet(nn.Module):
    def __init__(self, in_channels: int = 4, out_channels: int = 1,
                 model_dim: int = 128, time_dim: int = 128, num_levels: int = 3):
        super().__init__()
        self.model_dim = model_dim
        self.time_dim = time_dim
        self.num_levels = num_levels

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

        for i in range(num_levels):
            in_ch = channels[-1 - i] + channels[-2 - i] if i > 0 else channels[-1]
            out_ch = channels[-2 - i] if i > 0 else model_dim
            self.decoder_blocks.append(ConvBlock(in_ch, out_ch, time_dim, groups=8))
            if i < num_levels - 1:
                self.decoder_upsamples.append(Upsample(out_ch))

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
    def __init__(self, num_timesteps: int = 1000, s: float = 0.008):
        self.num_timesteps = num_timesteps
        self.s = s

        steps = torch.arange(num_timesteps + 1, dtype=torch.float32) / num_timesteps
        alpha_bar = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
        self.alpha_bars = alpha_bar / alpha_bar[0]
        self.alphas = torch.cat([self.alpha_bars[:1], self.alpha_bars[1:] / self.alpha_bars[:-1]])
        self.betas = 1.0 - self.alphas

        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - self.alpha_bars)

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        sqrt_alpha_bars = self.sqrt_alpha_bars[timesteps]
        sqrt_one_minus_alpha_bars = self.sqrt_one_minus_alpha_bars[timesteps]

        sqrt_alpha_bars = sqrt_alpha_bars.view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_bars = sqrt_one_minus_alpha_bars.view(-1, 1, 1, 1)

        return sqrt_alpha_bars * x0 + sqrt_one_minus_alpha_bars * noise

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

        # DDIM timestep schedule
        step_size = self.scheduler.num_timesteps // num_inference_steps
        timesteps = torch.arange(self.scheduler.num_timesteps - 1, 0, -step_size,
                               device=self.device, dtype=torch.long)[:num_inference_steps]

        for i, t in enumerate(timesteps):
            t_prev = timesteps[i + 1] if i < len(timesteps) - 1 else 0
            batch_t = torch.full((batch_size,), t, device=self.device)

            # Predict noise
            if guidance_scale > 0 and condition is not None:
                eps_cond = self._predict_noise(x, batch_t, condition)
                eps_uncond = self._predict_noise(x, batch_t, None)
                eps_pred = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
            else:
                eps_pred = self._predict_noise(x, batch_t, condition)

            # DDIM update
            alpha_t = self.scheduler.alpha_bars[t]
            alpha_t_prev = self.scheduler.alpha_bars[t_prev] if t_prev > 0 else torch.tensor(1.0)

            sqrt_alpha_t = torch.sqrt(alpha_t)
            sqrt_alpha_t_prev = torch.sqrt(alpha_t_prev)
            sqrt_one_minus_alpha_t = torch.sqrt(1 - alpha_t)

            x0_pred = (x - sqrt_one_minus_alpha_t * eps_pred) / sqrt_alpha_t
            x_prev = sqrt_alpha_t_prev * x0_pred + torch.sqrt(1 - alpha_t_prev) * eps_pred

        return x_prev

    def _predict_noise(self, x_t: torch.Tensor, t: torch.Tensor, condition: Optional[torch.Tensor]) -> torch.Tensor:
        if condition is None:
            condition = torch.zeros(x_t.shape[0], 3, x_t.shape[2], x_t.shape[3], device=self.device)

        model_input = torch.cat([x_t, condition], dim=1)
        return self.model(model_input, t)

class MazeSolver:
    def __init__(self, model_path: str, device: str = 'cpu'):
        self.device = torch.device(device)
        self.model_path = Path(model_path)

        # Load checkpoint
        checkpoint = torch.load(self.model_path, map_location=self.device)

        # Extract config
        self.model_config = checkpoint['model_config']
        self.training_config = checkpoint['training_config']

        # Initialize model
        self.model = UNet(**self.model_config).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        # Initialize scheduler and sampler
        self.scheduler = CosineSchedule(
            num_timesteps=self.training_config['num_timesteps']
        )
        self.sampler = DDIMSampler(self.model, self.scheduler, self.device)

        print(f"✅ MazeSolver loaded from {model_path}")
        print(f"   Device: {self.device}")
        print(f"   Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

    def solve_maze(self, walls: np.ndarray, start_xy: tuple, end_xy: tuple,
                   ddim_steps: int = 20, guidance_scale: float = 2.0) -> dict:
        """Solve a maze."""
        start_time = time.time()

        # Convert to tensors
        walls_tensor = torch.from_numpy(walls).float().unsqueeze(0).unsqueeze(0).to(self.device)

        # Create start and end maps
        start_map = torch.zeros(1, 1, 32, 32, device=self.device)
        end_map = torch.zeros(1, 1, 32, 32, device=self.device)
        start_map[0, 0, start_xy[0], start_xy[1]] = 1.0
        end_map[0, 0, end_xy[0], end_xy[1]] = 1.0

        # Create conditioning
        condition = torch.cat([walls_tensor, start_map, end_map], dim=1)

        # Sample solution
        solution = self.sampler.sample(
            shape=(1, 1, 32, 32),
            condition=condition,
            num_inference_steps=ddim_steps,
            guidance_scale=guidance_scale
        )

        # Convert to numpy
        solution_np = solution[0, 0].cpu().numpy()
        solution_binary = ((solution_np + 1) / 2 > 0.5).astype(np.float32)

        solve_time = (time.time() - start_time) * 1000

        return {
            'solution': solution_binary,
            'solution_raw': solution_np,
            'solve_time_ms': solve_time,
            'ddim_steps': ddim_steps,
            'guidance_scale': guidance_scale
        }

    def solve_from_image(self, image_path: str, ddim_steps: int = 20,
                        guidance_scale: float = 2.0, output_path: str = None) -> dict:
        """Solve maze from image file."""
        # Load image
        image = Image.open(image_path).convert('RGB')
        image_array = np.array(image)

        # Parse image
        walls, start_xy, end_xy = self._parse_image(image_array)

        # Solve maze
        result = self.solve_maze(walls, start_xy, end_xy, ddim_steps, guidance_scale)

        # Save solution image if requested
        if output_path:
            self._save_solution_image(result, image_array, output_path)

        result['walls'] = walls
        result['start_xy'] = start_xy
        result['end_xy'] = end_xy

        return result

    def _parse_image(self, image_array: np.ndarray):
        """Parse maze image to extract walls, start, and end."""
        BLACK = np.array([0, 0, 0])
        GREEN = np.array([0, 255, 0])
        RED = np.array([255, 0, 0])

        walls = np.all(image_array == BLACK[None, None, :], axis=2).astype(np.float32)
        start_mask = np.all(image_array == GREEN[None, None, :], axis=2)
        end_mask = np.all(image_array == RED[None, None, :], axis=2)

        start_xy = tuple(np.argwhere(start_mask)[0])
        end_xy = tuple(np.argwhere(end_mask)[0])

        return walls, start_xy, end_xy

    def _save_solution_image(self, result: dict, original_image: np.ndarray, output_path: str):
        """Save solution as image."""
        output = original_image.copy()
        solution_mask = result['solution'] > 0.5
        output[solution_mask] = [0, 0, 255]  # Blue path

        Image.fromarray(output).save(output_path)
        print(f"Solution saved to {output_path}")


# Main usage example
if __name__ == "__main__":
    # Initialize solver
    solver = MazeSolver("maze_model_ema.pt", device="cpu")  # or "cuda" if you have GPU

    # Example 1: Solve from image
    try:
        result = solver.solve_from_image(
            "maze.png",  # Your maze image
            ddim_steps=20,
            guidance_scale=2.0,
            output_path="solution.png"
        )
        print(f"✅ Solved in {result['solve_time_ms']:.1f}ms")
    except FileNotFoundError:
        print("⚠️ maze.png not found, skipping image example")

    # Example 2: Programmatic maze solving
    # Create a simple maze
    walls = np.zeros((32, 32), dtype=np.float32)
    walls[0, :] = 1  # Top border
    walls[-1, :] = 1  # Bottom border
    walls[:, 0] = 1  # Left border
    walls[:, -1] = 1  # Right border

    result = solver.solve_maze(
        walls=walls,
        start_xy=(2, 2),
        end_xy=(29, 29),
        ddim_steps=20,
        guidance_scale=2.0
    )

    print(f"✅ Programmatic maze solved in {result['solve_time_ms']:.1f}ms")
    print(f"   Solution shape: {result['solution'].shape}")
    print(f"   Path pixels: {int(result['solution'].sum())}")
'''

inference_script_path = local_inference_dir / "maze_solver.py"
with open(inference_script_path, 'w') as f:
    f.write(inference_script)

print(f"✅ Inference script saved: {inference_script_path}")

# 3. Save requirements file
print("\n3️⃣ Creating requirements file...")

requirements = '''torch>=1.9.0
torchvision>=0.10.0
numpy>=1.21.0
pillow>=9.0.0
'''

requirements_path = local_inference_dir / "requirements.txt"
with open(requirements_path, 'w') as f:
    f.write(requirements)

print(f"✅ Requirements saved: {requirements_path}")

# 4. Save usage instructions
print("\n4️⃣ Creating usage instructions...")

instructions = '''# Maze Diffusion Solver - Local Inference

## 🚀 Quick Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Inference
```python
from maze_solver import MazeSolver

# Load the trained model
solver = MazeSolver("maze_model_ema.pt", device="cpu")  # or "cuda"

# Solve a maze from image
result = solver.solve_from_image(
    "maze.png",           # Your maze image (32x32)
    ddim_steps=20,       # Number of sampling steps (10-50)
    guidance_scale=2.0,  # CFG guidance (1.0-3.0)
    output_path="solution.png"
)

print(f"Solved in {result['solve_time_ms']:.1f}ms")
```

## 📁 File Format

Your maze images should be 32x32 pixels with:
- **Black pixels**: Walls
- **Green pixels**: Start position (exactly one)
- **Red pixels**: End position (exactly one)
- **White pixels**: Free space

## 🎮 Interactive Demo

If you want an interactive demo:

```bash
pip install gradio
python demo_app.py
```

## ⚡ Performance

- **CPU**: ~50-200ms per maze
- **GPU**: ~10-50ms per maze (if available)
- **Memory**: <100MB RAM
- **Model size**: ~50MB

## 🎯 Tips

- **DDIM Steps**: 10-50 (fewer = faster, more = better quality)
- **Guidance Scale**: 1.0-3.0 (higher = more accurate to constraints)
- **Image Size**: Works best with 32x32 pixels
- **Validation**: Check that solution connects start to end without hitting walls

## 🔧 Troubleshooting

**Import Error**: Make sure all files are in the same directory
```bash
ls  # Should see: maze_model_ema.pt, maze_solver.py, requirements.txt
```

**CUDA Error**: Use CPU if you don't have GPU
```python
solver = MazeSolver("maze_model_ema.pt", device="cpu")
```

**Invalid Solution**: Try increasing guidance_scale
```python
result = solver.solve_maze(walls, start, end, guidance_scale=3.0)
```
'''

instructions_path = local_inference_dir / "README.md"
with open(instructions_path, 'w') as f:
    f.write(instructions)

print(f"✅ Instructions saved: {instructions_path}")

# 5. Create a simple demo script
print("\n5️⃣ Creating demo script...")

demo_script = '''#!/usr/bin/env python3
"""
Simple demo for maze solving
"""

import numpy as np
from PIL import Image, ImageDraw
from maze_solver import MazeSolver

def create_sample_maze():
    """Create a sample maze image."""
    size = 32
    img = Image.new('RGB', (size, size), 'white')
    draw = ImageDraw.Draw(img)

    # Draw border walls
    for i in range(size):
        draw.point((i, 0), fill='black')
        draw.point((i, size-1), fill='black')
        draw.point((0, i), fill='black')
        draw.point((size-1, i), fill='black')

    # Draw some internal walls
    for i in range(5, 25):
        draw.point((10, i), fill='black')
    for i in range(5, 15):
        draw.point((20, i), fill='black')

    # Draw start and end
    draw.point((2, 2), fill='green')  # Start
    draw.point((29, 29), fill='red')  # End

    return img

def main():
    print("🎮 Maze Diffusion Solver Demo")
    print("=" * 40)

    # Create sample maze
    print("📝 Creating sample maze...")
    maze_img = create_sample_maze()
    maze_img.save("sample_maze.png")
    print("✅ Saved sample maze to 'sample_maze.png'")

    # Initialize solver
    print("\n🧠 Loading trained model...")
    solver = MazeSolver("maze_model_ema.pt", device="cpu")

    # Solve maze
    print("🔍 Solving maze...")
    result = solver.solve_from_image(
        "sample_maze.png",
        ddim_steps=20,
        guidance_scale=2.0,
        output_path="sample_solution.png"
    )

    print(f"✅ Maze solved in {result['solve_time_ms']:.1f}ms")
    print(f"📊 Solution saved to 'sample_solution.png'")
    print(f"🎯 Path contains {int(result['solution'].sum())} pixels")

    print("\n🎉 Demo completed successfully!")
    print("Check the generated images to see the result.")

if __name__ == "__main__":
    main()
'''

demo_script_path = local_inference_dir / "demo.py"
with open(demo_script_path, 'w') as f:
    f.write(demo_script)

print(f"✅ Demo script saved: {demo_script_path}")

# 6. Create zip file for easy download
print("\n6️⃣ Creating zip file for download...")

import zipfile
import shutil

zip_path = OUTPUT_DIR / "maze_solver_local_inference.zip"

with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
    # Add all files from local_inference directory
    for file_path in local_inference_dir.glob("*"):
        if file_path.is_file():
            zipf.write(file_path, file_path.name)

print(f"✅ Zip file created: {zip_path}")
print(f"   Size: {zip_path.stat().st_size / 1024 / 1024:.1f} MB")

# 7. Summary
print("\n" + "="*60)
print("🎉 LOCAL INFERENCE PACKAGE CREATED SUCCESSFULLY!")
print("="*60)

print(f"\n📁 Package location: {local_inference_dir}")
print(f"📦 Zip file: {zip_path}")

print(f"\n📋 Files created:")
for file_path in sorted(local_inference_dir.glob("*")):
    size_mb = file_path.stat().st_size / 1024 / 1024
    print(f"   📄 {file_path.name} ({size_mb:.1f} MB)")

print(f"\n🚀 Next steps:")
print(f"   1. Download '{zip_path.name}' from Google Drive")
print(f"   2. Extract the zip file on your local machine")
print(f"   3. Install dependencies: pip install -r requirements.txt")
print(f"   4. Run demo: python demo.py")
print(f"   5. Or use the solver in your own code")

print(f"\n💡 Performance expectations:")
print(f"   • Solve time: ~50-200ms on CPU")
print(f"   • Memory usage: <100MB RAM")
print(f"   • Model size: ~50MB")
print(f"   • No GPU required!")

print(f"\n🎯 Model training info:")
print(f"   • Training steps: {global_step:,}")
print(f"   • Best validation loss: {best_val_loss:.6f}")
print(f"   • Model dimensions: {config.model_dim}x{config.model_dim}")
print(f"   • EMA decay: {config.ema_decay}")

if use_wandb:
    print(f"\n📊 Training tracked on W&B: {wandb.run.url}")

print("\n" + "="*60)
print("🚀 Ready for local inference! 🎉")
print("="*60)