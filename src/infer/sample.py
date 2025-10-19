"""
Inference interface for maze diffusion model.

Provides easy-to-use functions for:
- Loading trained models
- Sampling maze solutions
- Batch processing
- Interactive solving
"""

import argparse
import json
import time
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw

from ..diffusion.ddim import DDIMSampler
from ..diffusion.scheduler import DiffusionScheduler
from ..models.unet import UNet
from ..train.ema import EMA
from ..train.eval_paths import validate_path, compute_optimality_gap


class MazeSolver:
    """
    High-level interface for solving mazes using diffusion models.
    """

    def __init__(
        self,
        checkpoint_path: str,
        device: Optional[torch.device] = None,
        use_ema: bool = True
    ):
        """
        Initialize maze solver.

        Args:
            checkpoint_path: Path to model checkpoint
            device: Device to run on (auto-detect if None)
            use_ema: Whether to use EMA weights for sampling
        """
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.checkpoint_path = Path(checkpoint_path)
        self.use_ema = use_ema

        # Load model and components
        self.load_checkpoint()

        print(f"Maze solver initialized on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

    def load_checkpoint(self):
        """Load model from checkpoint."""
        print(f"Loading checkpoint from {self.checkpoint_path}")

        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)

        # Extract config
        if 'config' in checkpoint:
            config = checkpoint['config']
        else:
            # Default config for older checkpoints
            config = {
                'model_dim': 128,
                'time_dim': 128,
                'num_levels': 3,
                'num_timesteps': 1000,
                'schedule': 'cosine',
                'image_size': 32
            }

        # Initialize model
        self.model = UNet(
            in_channels=4,
            out_channels=1,
            model_dim=config.get('model_dim', 128),
            time_dim=config.get('time_dim', 128),
            num_levels=config.get('num_levels', 3)
        ).to(self.device)

        # Load model weights
        if self.use_ema and 'ema_state_dict' in checkpoint:
            # Use EMA weights
            ema = EMA(self.model, decay=0.999)
            ema.load_state_dict(checkpoint['ema_state_dict'])
            ema.apply_shadow()
            print("Using EMA weights")
        else:
            # Use regular model weights
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print("Using regular model weights")

        self.model.eval()

        # Initialize scheduler
        self.scheduler = DiffusionScheduler(
            schedule_type=config.get('schedule', 'cosine'),
            num_timesteps=config.get('num_timesteps', 1000),
            device=self.device
        )

        # Initialize sampler
        self.sampler = DDIMSampler(
            model=self.model,
            scheduler=self.scheduler,
            device=self.device,
            progress_bar=False
        )

        # Store config
        self.config = config
        self.image_size = config.get('image_size', 32)

    def solve_maze(
        self,
        walls: np.ndarray,
        start_xy: Tuple[int, int],
        end_xy: Tuple[int, int],
        ddim_steps: int = 50,
        guidance_scale: float = 2.0,
        seed: Optional[int] = None,
        validate_solution: bool = True
    ) -> Dict[str, Any]:
        """
        Solve a single maze.

        Args:
            walls: Binary wall mask [H, W] where 1 = wall, 0 = free
            start_xy: Start position (x, y)
            end_xy: End position (x, y)
            ddim_steps: Number of DDIM sampling steps
            guidance_scale: CFG guidance scale
            seed: Random seed for reproducibility
            validate_solution: Whether to validate the solution

        Returns:
            Dictionary with solution and metadata
        """
        start_time = time.time()

        # Convert walls to tensor
        if walls.dtype != np.float32:
            walls = walls.astype(np.float32)

        walls_tensor = torch.from_numpy(walls).unsqueeze(0).unsqueeze(0).to(self.device)

        # Sample solution
        solution_tensor = self.sampler.sample_maze_solution(
            walls=walls_tensor,
            start_xy=start_xy,
            end_xy=end_xy,
            steps=ddim_steps,
            eta=0.0,  # Deterministic sampling
            guidance_scale=guidance_scale,
            batch_size=1,
            seed=seed
        )

        # Convert to numpy
        solution = solution_tensor[0, 0].cpu().numpy()  # [H, W] in [-1,1]

        # Convert to [0,1] range
        solution_binary = (solution + 1) / 2  # [H, W] in [0,1]

        # Validate solution if requested
        validation_result = None
        if validate_solution:
            is_valid, metrics = validate_path(walls, start_xy, end_xy, solution)
            validation_result = {
                'is_valid': is_valid,
                'metrics': metrics
            }

        # Timing
        solve_time = time.time() - start_time

        return {
            'solution': solution_binary,
            'solution_raw': solution,
            'walls': walls,
            'start_xy': start_xy,
            'end_xy': end_xy,
            'solve_time_ms': solve_time * 1000,
            'ddim_steps': ddim_steps,
            'guidance_scale': guidance_scale,
            'validation': validation_result,
            'seed': seed
        }

    def solve_batch(
        self,
        batch_data: List[Dict],
        ddim_steps: int = 50,
        guidance_scale: float = 2.0,
        batch_size: int = 8
    ) -> List[Dict]:
        """
        Solve multiple mazes in batch.

        Args:
            batch_data: List of dicts with 'walls', 'start_xy', 'end_xy'
            ddim_steps: Number of DDIM sampling steps
            guidance_scale: CFG guidance scale
            batch_size: Batch size for processing

        Returns:
            List of solution dictionaries
        """
        solutions = []

        # Process in batches
        for i in range(0, len(batch_data), batch_size):
            batch = batch_data[i:i + batch_size]

            # Prepare batch tensors
            walls_batch = []
            start_xy_batch = []
            end_xy_batch = []

            for item in batch:
                walls = item['walls'].astype(np.float32)
                if walls.ndim == 2:
                    walls = walls[None, None]  # [1, 1, H, W]
                elif walls.ndim == 3:
                    walls = walls[:, None]  # [B, 1, H, W]

                walls_batch.append(torch.from_numpy(walls))
                start_xy_batch.append(item['start_xy'])
                end_xy_batch.append(item['end_xy'])

            # Stack batch
            walls_tensor = torch.cat(walls_batch, dim=0).to(self.device)

            # Sample solutions
            solutions_tensor = self.sampler.sample_maze_solution(
                walls=walls_tensor,
                start_xy=start_xy_batch[0],  # Use first for now (TODO: support multiple)
                end_xy=end_xy_batch[0],
                steps=ddim_steps,
                eta=0.0,
                guidance_scale=guidance_scale,
                batch_size=len(batch)
            )

            # Convert to results
            for j, item in enumerate(batch):
                solution = solutions_tensor[j, 0].cpu().numpy()
                solution_binary = (solution + 1) / 2

                validation_result = None
                is_valid, metrics = validate_path(
                    item['walls'], item['start_xy'], item['end_xy'], solution
                )
                validation_result = {'is_valid': is_valid, 'metrics': metrics}

                solutions.append({
                    'solution': solution_binary,
                    'solution_raw': solution,
                    'walls': item['walls'],
                    'start_xy': item['start_xy'],
                    'end_xy': item['end_xy'],
                    'validation': validation_result,
                    'ddim_steps': ddim_steps,
                    'guidance_scale': guidance_scale
                })

        return solutions

    def solve_from_image(
        self,
        image_path: str,
        ddim_steps: int = 50,
        guidance_scale: float = 2.0,
        output_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Solve maze from image file.

        Expected image format:
        - Black pixels: walls
        - Green pixels: start position
        - Red pixels: end position
        - White pixels: free space

        Args:
            image_path: Path to maze image
            ddim_steps: Number of DDIM sampling steps
            guidance_scale: CFG guidance scale
            output_path: Optional path to save solution image

        Returns:
            Solution dictionary
        """
        # Load and parse image
        image = Image.open(image_path).convert('RGB')
        image_array = np.array(image)

        # Extract channels
        walls, start_xy, end_xy = self.parse_image(image_array)

        # Solve maze
        result = self.solve_maze(
            walls=walls,
            start_xy=start_xy,
            end_xy=end_xy,
            ddim_steps=ddim_steps,
            guidance_scale=guidance_scale
        )

        # Save solution image if requested
        if output_path:
            self.save_solution_image(result, output_path, image_array)

        return result

    def parse_image(self, image_array: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int], Tuple[int, int]]:
        """
        Parse maze image into walls, start, and end positions.

        Args:
            image_array: RGB image array [H, W, 3]

        Returns:
            Tuple of (walls, start_xy, end_xy)
        """
        # Define colors
        BLACK = np.array([0, 0, 0])
        GREEN = np.array([0, 255, 0])
        RED = np.array([255, 0, 0])
        WHITE = np.array([255, 255, 255])

        # Extract walls (black pixels)
        walls = np.all(image_array == BLACK[:, None, None], axis=0).astype(np.float32)

        # Extract start position (green pixels)
        start_mask = np.all(image_array == GREEN[:, None, None], axis=0)
        if start_mask.sum() != 1:
            raise ValueError(f"Expected exactly 1 green start pixel, found {start_mask.sum()}")
        start_xy = tuple(np.argwhere(start_mask)[0])

        # Extract end position (red pixels)
        end_mask = np.all(image_array == RED[:, None, None], axis=0)
        if end_mask.sum() != 1:
            raise ValueError(f"Expected exactly 1 red end pixel, found {end_mask.sum()}")
        end_xy = tuple(np.argwhere(end_mask)[0])

        return walls, start_xy, end_xy

    def save_solution_image(
        self,
        result: Dict[str, Any],
        output_path: str,
        original_image: Optional[np.ndarray] = None
    ):
        """
        Save solution as image.

        Args:
            result: Solution dictionary from solve_maze
            output_path: Path to save image
            original_image: Original maze image (optional)
        """
        height, width = result['walls'].shape

        if original_image is not None:
            # Start with original image
            output_image = Image.fromarray(original_image)
        else:
            # Create from scratch
            output_image = Image.new('RGB', (width, height), 'white')
            draw = ImageDraw.Draw(output_image)

            # Draw walls
            for i in range(height):
                for j in range(width):
                    if result['walls'][i, j]:
                        draw.point((j, i), fill='black')

            # Draw start and end
            sx, sy = result['start_xy']
            ex, ey = result['end_xy']
            draw.point((sy, sx), fill='green')
            draw.point((ey, ex), fill='red')

        # Overlay solution path in blue
        solution_mask = result['solution'] > 0.5
        output_array = np.array(output_image)

        # Create blue overlay
        blue_mask = np.zeros_like(output_array)
        blue_mask[solution_mask] = [0, 0, 255]  # Blue for path

        # Blend with original
        alpha = 0.7  # Transparency
        output_array = alpha * output_array + (1 - alpha) * blue_mask
        output_array = output_array.astype(np.uint8)

        # Save
        Image.fromarray(output_array).save(output_path)
        print(f"Solution image saved to {output_path}")

    def benchmark(
        self,
        num_samples: int = 100,
        ddim_steps: int = 50,
        guidance_scale: float = 2.0
    ) -> Dict[str, Any]:
        """
        Benchmark solver performance.

        Args:
            num_samples: Number of test mazes
            ddim_steps: Number of DDIM steps
            guidance_scale: CFG guidance scale

        Returns:
            Benchmark results
        """
        print(f"Benchmarking solver with {num_samples} samples...")

        # Generate test mazes (simple empty mazes for benchmarking)
        test_mazes = []
        for i in range(num_samples):
            # Create empty maze
            walls = np.zeros((self.image_size, self.image_size), dtype=np.float32)

            # Random start and end positions
            start_xy = (np.random.randint(0, self.image_size), np.random.randint(0, self.image_size))
            end_xy = (np.random.randint(0, self.image_size), np.random.randint(0, self.image_size))

            # Ensure start and end are different
            while end_xy == start_xy:
                end_xy = (np.random.randint(0, self.image_size), np.random.randint(0, self.image_size))

            test_mazes.append({
                'walls': walls,
                'start_xy': start_xy,
                'end_xy': end_xy
            })

        # Solve all mazes
        solve_times = []
        valid_count = 0

        for i, maze in enumerate(test_mazes):
            result = self.solve_maze(
                walls=maze['walls'],
                start_xy=maze['start_xy'],
                end_xy=maze['end_xy'],
                ddim_steps=ddim_steps,
                guidance_scale=guidance_scale,
                validate_solution=True
            )

            solve_times.append(result['solve_time_ms'])

            if result['validation']['is_valid']:
                valid_count += 1

            if (i + 1) % 10 == 0:
                print(f"Processed {i + 1}/{num_samples} mazes...")

        # Compute statistics
        solve_times = np.array(solve_times)
        validity_rate = valid_count / num_samples

        results = {
            'num_samples': num_samples,
            'ddim_steps': ddim_steps,
            'guidance_scale': guidance_scale,
            'validity_rate': validity_rate,
            'valid_count': valid_count,
            'invalid_count': num_samples - valid_count,
            'solve_time_stats': {
                'mean_ms': float(np.mean(solve_times)),
                'std_ms': float(np.std(solve_times)),
                'min_ms': float(np.min(solve_times)),
                'max_ms': float(np.max(solve_times)),
                'median_ms': float(np.median(solve_times))
            }
        }

        print(f"Benchmark completed:")
        print(f"  Validity rate: {validity_rate:.1%}")
        print(f"  Solve time: {results['solve_time_stats']['mean_ms']:.1f} ± {results['solve_time_stats']['std_ms']:.1f} ms")

        return results


def main():
    """Command line interface for maze solving."""
    parser = argparse.ArgumentParser(description="Solve mazes using diffusion models")
    parser.add_argument("checkpoint", help="Path to model checkpoint")
    parser.add_argument("--input", type=str, help="Input maze image")
    parser.add_argument("--output", type=str, help="Output solution image")
    parser.add_argument("--steps", type=int, default=50, help="DDIM steps")
    parser.add_argument("--guidance", type=float, default=2.0, help="CFG guidance scale")
    parser.add_argument("--seed", type=int, help="Random seed")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark")
    parser.add_argument("--benchmark_samples", type=int, default=100, help="Benchmark samples")
    return parser.parse_args()


if __name__ == "__main__":
    args = main()

    # Initialize solver
    solver = MazeSolver(args.checkpoint)

    if args.benchmark:
        # Run benchmark
        results = solver.benchmark(
            num_samples=args.benchmark_samples,
            ddim_steps=args.steps,
            guidance_scale=args.guidance
        )

        # Save results
        output_file = Path(args.checkpoint).parent / "benchmark_results.json"
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Benchmark results saved to {output_file}")

    elif args.input:
        # Solve single maze from image
        result = solver.solve_from_image(
            image_path=args.input,
            ddim_steps=args.steps,
            guidance_scale=args.guidance,
            output_path=args.output
        )

        print(f"Solve time: {result['solve_time_ms']:.1f} ms")
        if result['validation']['is_valid']:
            print("✓ Solution is valid!")
        else:
            print(f"✗ Solution is invalid: {result['validation']['metrics']['reason']}")

    else:
        print("Please provide either --input image or --benchmark flag")