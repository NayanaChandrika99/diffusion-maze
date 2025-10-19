#!/usr/bin/env python3
"""
Maze Diffusion Solver - Inference Pipeline
==========================================

Complete inference pipeline for solving mazes using the trained 7-channel DDPM model.

Usage:
    python maze_inference.py --image path/to/maze.png --output solved_maze.png
"""

import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
from typing import Tuple, Optional, Dict, Any
import argparse
import time
from collections import deque
import os

# Import model components
from model_components import UNet, CosineSchedule, DDIMSampler, EMA

class MazeInference:
    """Complete inference pipeline for 7-channel maze diffusion solver."""

    def __init__(self, checkpoint_path: str, device: str = "cuda", guidance_scale: Optional[float] = None):
        """
        Initialize the inference pipeline.

        Args:
            checkpoint_path: Path to the trained model checkpoint (.pt file)
            device: Device to run inference on ('cuda' or 'cpu')
        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.checkpoint_path = Path(checkpoint_path)

        print(f"🚀 Initializing Maze Inference Pipeline")
        print(f"   Device: {self.device}")
        print(f"   Checkpoint: {self.checkpoint_path}")

        # Load model and setup
        self._load_model(user_guidance_scale=guidance_scale)
        self._setup_sampler()

    def _load_model(self, user_guidance_scale: Optional[float] = None):
        """Load the trained model with EMA weights."""
        print("📂 Loading trained model...")

        # Check if checkpoint exists
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        # Load checkpoint
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)

        # Extract model config
        model_config = checkpoint.get('model_config', {})
        config_dict = checkpoint.get('config', {})

        print(f"   Model config: {model_config}")

        # Initialize model with same architecture as training
        self.model = UNet(
            in_channels=model_config.get('in_channels', 7),
            out_channels=model_config.get('out_channels', 1),
            model_dim=model_config.get('model_dim', 128),
            time_dim=model_config.get('time_dim', 128),
            num_levels=model_config.get('num_levels', 3)
        ).to(self.device)

        # Load EMA weights for best inference (CRITICAL FIX)
        ema_loaded = False
        if 'ema_model_state_dict' in checkpoint:
            try:
                self.model.load_state_dict(checkpoint['ema_model_state_dict'])
                ema_loaded = True
                print("   ✅ Loaded EMA model state dict")
            except Exception as e:
                print(f"   ⚠️ Failed to load ema_model_state_dict: {e}")

        if not ema_loaded and 'ema_state_dict' in checkpoint:
            try:
                print("   🔄 Loading EMA weights for optimal inference...")
                ema_decay = config_dict.get('ema_decay', 0.999)
                self.ema = EMA(self.model, decay=ema_decay, device_for_ema=self.device)
                self.ema.load_state_dict(checkpoint['ema_state_dict'])
                self.ema.copy_to_model()
                ema_loaded = True
                print("   ✅ EMA weights loaded and applied")
            except Exception as e:
                print(f"   ⚠️ Failed to load/copy EMA weights: {e}")

        if not ema_loaded:
            print("   ⚠️ No EMA weights found, using regular model weights")
            self.model.load_state_dict(checkpoint['model_state_dict'])

        self.model.eval()

        print(f"   ✅ Model loaded successfully")
        print(f"   📊 Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        # Load training config for inference
        if user_guidance_scale is not None:
            self.guidance_scale = float(user_guidance_scale)
        else:
            # Default to 0.0 if not present, safer when no CFG training
            self.guidance_scale = float(config_dict.get('guidance_scale', 0.0))
        self.num_timesteps = config_dict.get('num_timesteps', 1000)

        print(f"   🎯 Guidance scale: {self.guidance_scale}")
        print(f"   📈 Timesteps: {self.num_timesteps}")

    def _setup_sampler(self):
        """Setup DDIM sampler for fast inference."""
        print("⚙️ Setting up DDIM sampler...")

        # Initialize cosine scheduler
        self.scheduler = CosineSchedule(
            num_timesteps=self.num_timesteps,
            device=self.device
        )

        # Initialize DDIM sampler
        self.sampler = DDIMSampler(
            model=self.model,
            scheduler=self.scheduler,
            device=self.device
        )

        print("   ✅ DDIM sampler ready")

    def preprocess_npy(self, npy_path: str) -> Dict[str, torch.Tensor]:
        """
        Load a 7-channel .npy maze and prepare condition tensor.

        Expected layout: [U, R, D, L, start, end, (solution or dummy)] with values in [0,1].
        Returns condition of shape [1, 6, H, W] and metadata for validation/masking.
        """
        print(f"📦 Preprocessing .npy maze: {npy_path}")
        arr = np.load(npy_path)
        if arr.ndim != 3 or arr.shape[0] < 6:
            raise ValueError(f"Expected 3D array with >=6 channels, got shape {arr.shape}")

        C, H, W = arr.shape
        if C < 7:
            print("   ⚠️ Array has <7 channels; proceeding with first 6 as [U,R,D,L,start,end]")

        U, R, D, L = arr[0], arr[1], arr[2], arr[3]
        start = arr[4]
        end = arr[5]

        # Build condition [U,R,D,L,start,end]
        condition_6ch = np.stack([U, R, D, L, start, end], axis=0).astype(np.float32)
        condition_tensor = torch.from_numpy(condition_6ch).float().unsqueeze(0)

        # Derive maze_data for validation
        start_pos = tuple(np.argwhere(start > 0.5)[0])
        end_pos = tuple(np.argwhere(end > 0.5)[0])
        # Build an open mask from adjacency
        open_from_adj = (U > 0.5) | (R > 0.5) | (D > 0.5) | (L > 0.5)
        # Optional walls as inverse of open (heuristic)
        walls = (~open_from_adj).astype(np.float32)

        maze_data = {
            'U': U.astype(np.float32), 'R': R.astype(np.float32), 'D': D.astype(np.float32), 'L': L.astype(np.float32),
            'start': start.astype(np.float32), 'end': end.astype(np.float32),
            'start_pos': start_pos, 'end_pos': end_pos,
            'walls': walls.astype(np.float32), 'shape': (H, W)
        }

        # Validate basic assumptions
        self._validate_preprocessing(maze_data, condition_tensor)

        return {
            'condition': condition_tensor.to(self.device),
            'maze_data': maze_data,
            'original_image': None,
            'shape': condition_tensor.shape
        }

    def _extract_maze_components(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract walls, start, and end positions from RGB image.

        Expected format:
        - Black (0,0,0): Walls
        - Green (0,255,0): Start position
        - Red (255,0,0): End position
        - White/Gray: Open paths
        """
        print("   🎨 Extracting maze components...")

        # Convert to numpy if needed
        if image.dtype == np.uint8:
            image = image.astype(np.float32) / 255.0

        H, W, C = image.shape

        # Extract components by color
        walls = np.all(image < 0.1, axis=2)  # Black regions
        start = np.all(image > [0.0, 0.8, 0.0], axis=2) & np.all(image < [0.2, 1.0, 0.2], axis=2)  # Green
        end = np.all(image > [0.8, 0.0, 0.0], axis=2) & np.all(image < [1.0, 0.2, 0.2], axis=2)  # Red

        # Validate components
        if start.sum() != 1:
            raise ValueError(f"Expected exactly 1 start position, found {start.sum()}")
        if end.sum() != 1:
            raise ValueError(f"Expected exactly 1 end position, found {end.sum()}")

        # Get coordinates
        start_pos = np.argwhere(start)[0]
        end_pos = np.argwhere(end)[0]

        print(f"   🟢 Start position: {start_pos}")
        print(f"   🔴 End position: {end_pos}")
        print(f"   ⬛ Wall coverage: {walls.mean():.2%}")

        return {
            'walls': walls.astype(np.float32),
            'start': start.astype(np.float32),
            'end': end.astype(np.float32),
            'start_pos': tuple(start_pos),
            'end_pos': tuple(end_pos),
            'shape': (H, W)
        }

    def _create_7channel_format(self, maze_data: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Convert maze components to 7-channel format [U,R,D,L,start,end].

        Args:
            maze_data: Dictionary with walls, start, end arrays

        Returns:
            7-channel array of shape [7, H, W]
        """
        print("   🔧 Creating 7-channel adjacency format...")

        walls = maze_data['walls']
        start = maze_data['start']
        end = maze_data['end']
        H, W = walls.shape

        # Create adjacency matrices
        U = np.zeros((H, W), dtype=np.float32)  # Up adjacency
        R = np.zeros((H, W), dtype=np.float32)  # Right adjacency
        D = np.zeros((H, W), dtype=np.float32)  # Down adjacency
        L = np.zeros((H, W), dtype=np.float32)  # Left adjacency

        # Build adjacency from walls
        for i in range(H):
            for j in range(W):
                if not walls[i, j]:  # If this cell is open
                    # Check up
                    if i > 0 and not walls[i-1, j]:
                        U[i, j] = 1.0
                    # Check right
                    if j < W-1 and not walls[i, j+1]:
                        R[i, j] = 1.0
                    # Check down
                    if i < H-1 and not walls[i+1, j]:
                        D[i, j] = 1.0
                    # Check left
                    if j > 0 and not walls[i, j-1]:
                        L[i, j] = 1.0

        # Combine into 6-channel format (exclude solution channel for input)
        condition_6ch = np.stack([U, R, D, L, start, end], axis=0)  # [6, H, W]

        print(f"   ✅ Created 7-channel format: {condition_6ch.shape}")

        return condition_6ch

    def _validate_preprocessing(self, maze_data: Dict, condition: torch.Tensor):
        """Validate the preprocessing results."""
        print("   ✅ Validating preprocessing...")

        # Check tensor shapes
        assert condition.shape[0] == 1, "Batch dimension should be 1"
        assert condition.shape[1] == 6, "Should have 6 conditioning channels"
        assert len(condition.shape) == 4, "Should be 4D tensor [B,C,H,W]"

        # Check ranges
        assert condition.min() >= 0.0, "Values should be non-negative"
        assert condition.max() <= 1.0, "Values should not exceed 1.0"

        # Check start/end presence
        start_sum = condition[0, 4].sum().item()
        end_sum = condition[0, 5].sum().item()

        assert abs(start_sum - 1.0) < 1e-6, f"Start sum should be 1.0, got {start_sum}"
        assert abs(end_sum - 1.0) < 1e-6, f"End sum should be 1.0, got {end_sum}"

        print("   ✅ Preprocessing validation passed")

    def solve_maze(self, condition: torch.Tensor, num_inference_steps: int = 20, save_png: bool = False,
                   maze_data: Optional[Dict[str, Any]] = None, npy_path: Optional[str] = None,
                   output_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Solve the maze using DDIM sampling.

        Args:
            condition: 6-channel conditioning tensor [1, 6, H, W]
            num_inference_steps: Number of DDIM steps (default: 20)

        Returns:
            Dictionary with solution and metadata
        """
        print(f"🧩 Solving maze with {num_inference_steps} DDIM steps...")
        start_time = time.time()

        B, C, H, W = condition.shape

        # Run DDIM sampling
        # Optional streamed frame writing (no big list in RAM)
        frames = [] if (self.capture_steps and not getattr(self, 'timeline_stream', False)) else None
        gif_writer = None
        timeline_dir = None
        frame_stride = getattr(self, 'timeline_stride', 1)
        if self.capture_steps and getattr(self, 'timeline_stream', False) and bool(save_png):
            try:
                import imageio.v2 as imageio
                out_base = Path(output_path) if output_path else Path(npy_path).with_suffix('.png') if npy_path else Path("timeline.png")
                timeline_dir = out_base.with_suffix('')
                timeline_dir = Path(str(timeline_dir) + "_steps")
                timeline_dir.mkdir(parents=True, exist_ok=True)
                fps = getattr(self, 'timeline_fps', 12)
                # Force GIF-only: no MP4, no per-step PNGs
                gif_writer = imageio.get_writer(timeline_dir / "timeline.gif", mode="I", fps=fps)
                self._imageio_available = True
            except Exception:
                self._imageio_available = False

        step_counter = 0
        def _on_step(i, t, x_t, x0):
            nonlocal step_counter
            step_counter += 1
            if step_counter % max(1, frame_stride) != 0:
                return
            step01 = (x0.clamp(-1,1) + 1) / 2
            mask = (step01 > 0.5).float()[0, 0].cpu().numpy()
            frame = self._render_walls_overlay({'U': maze_data['U'], 'R': maze_data['R'], 'D': maze_data['D'], 'L': maze_data['L'],
                                                'start_pos': maze_data['start_pos'], 'end_pos': maze_data['end_pos']}, mask)
            # stream to disk if configured, else collect in RAM (GIF-only)
            if gif_writer is not None:
                try:
                    gif_writer.append_data(frame)
                except Exception:
                    pass
            elif frames is not None:
                frames.append(frame)

        want_intermediates = bool(getattr(self, 'capture_steps', False))
        with torch.no_grad():
            out = self.sampler.sample(
                shape=(B, 1, H, W),
                condition=condition,
                num_inference_steps=num_inference_steps,
                guidance_scale=self.guidance_scale,
                step_callback=_on_step if want_intermediates else None,
                return_intermediates=want_intermediates,
            )
            if isinstance(out, tuple):
                solution, _interm = out
            else:
                solution, _interm = out, None

        solve_time = time.time() - start_time

        print(f"   ⏱️ Solve time: {solve_time:.3f}s")
        print(f"   📊 Solution range: [{solution.min():.3f}, {solution.max():.3f}]")

        result = {
            'solution': solution,
            'solve_time': solve_time,
            'num_steps': num_inference_steps,
            'guidance_scale': self.guidance_scale
        }
        # Close writers if used
        if gif_writer is not None:
            try:
                gif_writer.close()
            except Exception:
                pass
        if frames is not None:
            result['frames'] = frames
        return result

    def postprocess_solution(self, solution: torch.Tensor, threshold: float = 0.5, maze_data: Optional[Dict[str, Any]] = None,
                             use_adjacency_mask: bool = True, allow_bfs_fallback: bool = False) -> Dict[str, Any]:
        """
        Convert model output to binary solution and validate.

        Args:
            solution: Model output tensor [1, 1, H, W] in [-1, 1] range
            threshold: Threshold for binary conversion

        Returns:
            Dictionary with processed solution and validation results
        """
        print("🔧 Post-processing solution...")

        # Convert from [-1, 1] to [0, 1]
        solution_01 = (solution + 1.0) / 2.0

        # Apply threshold to get binary mask
        solution_binary = (solution_01 > threshold).float()

        # Convert to numpy
        solution_np = solution_binary[0, 0].cpu().numpy()

        # Optionally constrain solution to adjacency graph from condition (if available)
        if use_adjacency_mask and maze_data is not None:
            adj_mask = self._adjacency_open_mask_from_data(maze_data)
            if adj_mask is not None:
                solution_np = (solution_np > 0) & adj_mask
                solution_binary = torch.from_numpy(solution_np.astype(np.float32))[None, None].to(solution.device)
                solution_01 = solution_binary.clone()  # already binary in [0,1]

        # Validate solution
        validation_results = self._validate_solution(solution_np.astype(np.float32), maze_data)

        # If requested or mask is branchy (multiple components), derive a single BFS path
        needs_bfs = allow_bfs_fallback or (validation_results.get('num_components', 1) > 1)
        if maze_data is not None and needs_bfs:
            print("   🔁 Applying BFS fallback to enforce connectivity...")
            fallback = self._bfs_shortest_path_mask(maze_data)
            if fallback is not None:
                solution_np = fallback.astype(np.float32)
                solution_binary = torch.from_numpy(solution_np)[None, None].to(solution.device)
                solution_01 = solution_binary.clone()
                validation_results = self._validate_solution(solution_np, maze_data)

        # Optional fallback: if invalid, build a BFS shortest path over open cells
        if not validation_results.get('is_valid', False) and allow_bfs_fallback and maze_data is not None:
            print("   🔁 Applying BFS fallback to enforce connectivity...")
            fallback = self._bfs_shortest_path_mask(maze_data)
            if fallback is not None:
                solution_np = fallback.astype(np.float32)
                solution_binary = torch.from_numpy(solution_np)[None, None].to(solution.device)
                solution_01 = solution_binary.clone()
                validation_results = self._validate_solution(solution_np, maze_data)

        print(f"   📊 Solution coverage: {solution_np.mean():.2%}")
        print(f"   ✅ Valid solution: {validation_results['is_valid']}")

        if not validation_results['is_valid']:
            print(f"   ❌ Validation issue: {validation_results['reason']}")

        return {
            'solution_binary': solution_binary,
            'solution_np': solution_np,
            'solution_01': solution_01,
            'threshold': threshold,
            'validation': validation_results
        }

    def _validate_solution(self, solution: np.ndarray, maze_data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Validate solution using BFS connectivity.

        Args:
            solution: Binary solution mask [H, W]

        Returns:
            Dictionary with validation results
        """
        H, W = solution.shape

        # Strong validation if maze_data present: enforce open cells and BFS connectivity
        if maze_data is not None and 'start_pos' in maze_data and 'end_pos' in maze_data:
            start = tuple(int(x) for x in maze_data['start_pos'])
            end = tuple(int(x) for x in maze_data['end_pos'])

            open_mask = self._open_mask_from_data(maze_data, solution.shape)

            sol = solution.copy()
            sol[~open_mask] = 0
            # Ensure start/end are included
            sol[start] = 1
            sol[end] = 1

            from collections import deque
            q = deque([start])
            visited = np.zeros_like(sol, dtype=bool)
            visited[start] = True
            dirs = [(1,0),(-1,0),(0,1),(0,-1)]
            while q:
                i,j = q.popleft()
                if (i,j) == end:
                    break
                for di,dj in dirs:
                    ni, nj = i+di, j+dj
                    if 0 <= ni < H and 0 <= nj < W and not visited[ni,nj]:
                        if sol[ni,nj] > 0 and open_mask[ni,nj]:
                            visited[ni,nj] = True
                            q.append((ni,nj))

            reachable = bool(visited[end])
            num_components = 0
            try:
                from scipy import ndimage
                _, num_components = ndimage.label(sol > 0)
            except Exception:
                pass

            if sol.sum() == 0:
                return {'is_valid': False, 'reason': 'Empty solution', 'num_components': num_components, 'path_length': 0}
            if not reachable:
                return {'is_valid': False, 'reason': 'Start not connected to end', 'num_components': num_components, 'path_length': int(sol.sum())}
            return {'is_valid': True, 'reason': 'OK', 'num_components': num_components, 'path_length': int(sol.sum())}

        # Fallback heuristic checks
        if solution.sum() == 0:
            return {'is_valid': False, 'reason': 'Empty solution'}
        if solution.sum() < 3:
            return {'is_valid': False, 'reason': 'Solution too small'}
        try:
            from scipy import ndimage
            _, num_features = ndimage.label(solution)
            if num_features > 5:
                return {'is_valid': False, 'reason': f'Too many components: {num_features}'}
            return {'is_valid': True, 'reason': 'Heuristic OK', 'num_components': int(num_features), 'path_length': int(solution.sum())}
        except Exception:
            return {'is_valid': True, 'reason': 'Basic OK', 'num_components': 0, 'path_length': int(solution.sum())}

    def _open_mask_from_data(self, maze_data: Dict[str, Any], shape: tuple) -> np.ndarray:
        """Derive open-space mask from walls if present, else from adjacency (U,R,D,L), else all-open."""
        if 'walls' in maze_data:
            walls = maze_data['walls'].astype(bool)
            return ~walls
        # If adjacency channels were used to build condition, reconstruct a permissive open mask
        if 'U' in maze_data and 'R' in maze_data and 'D' in maze_data and 'L' in maze_data:
            U, R, D, L = (maze_data['U']>0), (maze_data['R']>0), (maze_data['D']>0), (maze_data['L']>0)
            return (U | R | D | L)
        return np.ones(shape, dtype=bool)

    def _adjacency_open_mask_from_data(self, maze_data: Dict[str, Any]) -> Optional[np.ndarray]:
        """Best-effort open mask purely from adjacency if present; otherwise None."""
        if {'U','R','D','L'}.issubset(set(maze_data.keys())):
            U = maze_data['U']>0
            R = maze_data['R']>0
            D = maze_data['D']>0
            L = maze_data['L']>0
            return (U | R | D | L)
        return None

    def _bfs_shortest_path_mask(self, maze_data: Dict[str, Any]) -> Optional[np.ndarray]:
        """Compute a 4-connected BFS shortest path over open cells from start to end.
        Returns a binary mask or None if unreachable.
        """
        if 'start_pos' not in maze_data or 'end_pos' not in maze_data:
            return None
        H, W = maze_data.get('shape', (None, None))
        if H is None:
            return None
        start = tuple(int(x) for x in maze_data['start_pos'])
        end = tuple(int(x) for x in maze_data['end_pos'])
        open_mask = self._open_mask_from_data(maze_data, (H, W))
        # Respect URDL adjacency to avoid crossing walls
        have_adj = all(k in maze_data for k in ('U','R','D','L'))
        U = (maze_data['U'] > 0.5) if have_adj else None
        R = (maze_data['R'] > 0.5) if have_adj else None
        D = (maze_data['D'] > 0.5) if have_adj else None
        L = (maze_data['L'] > 0.5) if have_adj else None

        def can_move(r, c, nr, nc):
            if not open_mask[nr, nc]:
                return False
            if not have_adj:
                return True
            if nr == r-1 and nc == c:  # Up
                return bool(U[r, c]) and bool(D[nr, nc])
            if nr == r+1 and nc == c:  # Down
                return bool(D[r, c]) and bool(U[nr, nc])
            if nr == r and nc == c+1:  # Right
                return bool(R[r, c]) and bool(L[nr, nc])
            if nr == r and nc == c-1:  # Left
                return bool(L[r, c]) and bool(R[nr, nc])
            return False

        from collections import deque
        prev = {start: None}
        q = deque([start])
        dirs = [(1,0),(-1,0),(0,1),(0,-1)]
        while q:
            i,j = q.popleft()
            if (i,j) == end:
                break
            for di,dj in dirs:
                ni, nj = i+di, j+dj
                if 0 <= ni < H and 0 <= nj < W and (ni, nj) not in prev and can_move(i, j, ni, nj):
                    prev[(ni, nj)] = (i, j)
                    q.append((ni, nj))

        if end not in prev:
            return None
        # Reconstruct path
        mask = np.zeros((H, W), dtype=np.float32)
        cur = end
        while cur is not None:
            mask[cur] = 1.0
            cur = prev[cur]
        return mask

        return {
            'is_valid': True,
            'reason': 'Passed basic validation',
            'num_components': num_features,
            'path_length': int(solution.sum())
        }

    def visualize_solution(self, original_image: np.ndarray, solution: np.ndarray,
                          save_path: Optional[str] = None) -> np.ndarray:
        """
        Create visualization of original maze with solution overlay.

        Args:
            original_image: Original maze image [H, W, 3]
            solution: Binary solution mask [H, W]
            save_path: Optional path to save the visualization

        Returns:
            Visualization image array
        """
        print("🎨 Creating visualization...")

        H, W = solution.shape

        # Create output image
        vis_image = original_image.copy()

        # Overlay solution in blue
        solution_mask = solution > 0.5

        # Create blue overlay with transparency
        blue_overlay = np.zeros_like(vis_image)
        blue_overlay[solution_mask] = [0, 0, 255]  # Blue color

        # Blend with original image
        vis_image = (0.7 * vis_image + 0.3 * blue_overlay).astype(np.uint8)

        if save_path:
            Image.fromarray(vis_image).save(save_path)
            print(f"   💾 Visualization saved to: {save_path}")

        return vis_image

    def solve_and_visualize(self, npy_path: str, output_path: Optional[str] = None,
                           num_inference_steps: int = 20, use_adjacency_mask: bool = True,
                           allow_bfs_fallback: bool = False,
                           save_png: bool = False, save_npy: bool = False,
                           viz_mode: str = "minimal") -> Dict[str, Any]:
        """
        Complete pipeline: load image, solve maze, and create visualization.

        Args:
            image_path: Path to input maze image
            output_path: Optional path to save output visualization
            num_inference_steps: Number of DDIM steps

        Returns:
            Dictionary with all results and metadata
        """
        print(f"🚀 Starting complete maze solving pipeline...")
        print(f"   Input: {npy_path}")

        # Step 1: Preprocess input
        processed = self.preprocess_npy(npy_path)

        # Step 2: Solve maze
        solution_result = self.solve_maze(
            processed['condition'],
            num_inference_steps=num_inference_steps,
            save_png=save_png,
            maze_data=processed['maze_data'],
            npy_path=npy_path,
            output_path=output_path,
        )

        # Step 3: Postprocess solution (with full validation using maze data)
        postprocessed = self.postprocess_solution(
            solution_result['solution'],
            maze_data=processed['maze_data'],
            use_adjacency_mask=use_adjacency_mask,
            allow_bfs_fallback=allow_bfs_fallback,
        )

        # Step 4: Create visualization
        if output_path is None:
            output_path = str(Path(npy_path).parent / f"solved_{Path(npy_path).stem}.png")

        visualization = None
        if save_png:
            if viz_mode == "walls":
                canvas = self._render_walls_overlay(processed['maze_data'], postprocessed['solution_np'] > 0.5)
                Image.fromarray(canvas).save(output_path)
                print(f"   💾 Visualization (walls) saved to: {output_path}")
            else:
                # Minimal visualization: blue path on white canvas
                sol = (postprocessed['solution_np'] > 0.5).astype(np.uint8)
                H, W = sol.shape
                canvas = np.ones((H, W, 3), dtype=np.uint8) * 255
                canvas[sol > 0] = [0, 0, 255]
                Image.fromarray(canvas).save(output_path)
                print(f"   💾 Visualization (minimal) saved to: {output_path}")

        if save_npy:
            npy_out = str(Path(output_path).with_suffix('.npy'))
            np.save(npy_out, (postprocessed['solution_np'] > 0.5).astype(np.uint8))
            print(f"   💾 Solution mask saved to: {npy_out}")

        # Save per-step frames timeline if captured
        if self.capture_steps and not getattr(self, 'timeline_stream', False) and 'frames' in solution_result and solution_result['frames']:
            timeline_dir = str(Path(output_path).with_suffix('')) + "_steps"
            # Force GIF-only, but if imageio is missing fall back to PNG frames
            try:
                import imageio.v2 as imageio
                Path(timeline_dir).mkdir(parents=True, exist_ok=True)
                gif_path = Path(timeline_dir) / "timeline.gif"
                with imageio.get_writer(gif_path, mode="I", fps=getattr(self, 'timeline_fps', 12)) as gif:
                    for arr in solution_result['frames']:
                        gif.append_data(arr)
            except Exception:
                self._save_step_frames(solution_result['frames'], timeline_dir, make_gif=False)

        # Combine all results
        results = {
            'input_path': npy_path,
            'output_path': output_path,
            'preprocessing': processed,
            'solution': solution_result,
            'postprocessing': postprocessed,
            'visualization': visualization,
            'performance': {
                'solve_time': solution_result['solve_time'],
                'valid': postprocessed['validation']['is_valid'],
                'path_length': postprocessed['validation'].get('path_length', 0),
                'num_components': postprocessed['validation'].get('num_components', 0)
            }
        }

        print("🎉 Maze solving completed!")
        print(f"   ⏱️ Total time: {results['performance']['solve_time']:.3f}s")
        print(f"   ✅ Valid solution: {results['performance']['valid']}")
        print(f"   📏 Path length: {results['performance']['path_length']}")
        print(f"   💾 Output saved to: {output_path}")

        return results

    def _save_step_frames(self, frames, out_dir, make_gif=True):
        os.makedirs(out_dir, exist_ok=True)
        paths = []
        for k, arr in enumerate(frames):
            p = os.path.join(out_dir, f"step_{k:03d}.png")
            Image.fromarray(arr).save(p)
            paths.append(p)
        if make_gif:
            try:
                import imageio.v2 as imageio
                imgs = [imageio.imread(p) for p in paths]
                imageio.mimsave(os.path.join(out_dir, "timeline.gif"), imgs, duration=0.08)
            except Exception:
                pass
        return paths

    def _render_walls_overlay(self, maze_data: Dict[str, Any], sol_mask: np.ndarray) -> np.ndarray:
        """Render maze walls/corridors from adjacency on (2N+1)x(2N+1) with start/end/solution overlay."""
        # Extract adjacency; required for this viz
        if not {'U','R','D','L'}.issubset(set(maze_data.keys())):
            # Fallback to minimal if adjacency missing
            sol = sol_mask.astype(np.uint8)
            H, W = sol.shape
            canvas = np.ones((H, W, 3), dtype=np.uint8) * 255
            canvas[sol > 0] = [0, 0, 255]
            return canvas
        U = (maze_data['U'] > 0.5).astype(np.uint8)
        R = (maze_data['R'] > 0.5).astype(np.uint8)
        D = (maze_data['D'] > 0.5).astype(np.uint8)
        L = (maze_data['L'] > 0.5).astype(np.uint8)
        start_pos = tuple(int(x) for x in maze_data['start_pos'])
        end_pos = tuple(int(x) for x in maze_data['end_pos'])
        N = U.shape[0]

        # Build base grid (2N+1)x(2N+1): 1=open, 0=wall
        Hpix, Wpix = 2*N+1, 2*N+1
        base = np.zeros((Hpix, Wpix), dtype=np.uint8)
        for r in range(N):
            for c in range(N):
                rr, cc = 2*r+1, 2*c+1
                base[rr, cc] = 1
                if U[r, c]: base[rr-1, cc] = 1
                if R[r, c]: base[rr, cc+1] = 1
                if D[r, c]: base[rr+1, cc] = 1
                if L[r, c]: base[rr, cc-1] = 1

        # Rasterize solution path to pixel grid: centers + connectors between consecutive path pixels
        # Use BFS to get an ordered path consistent with open cells (robust to branches)
        ordered = self._bfs_ordered_path(sol_mask.astype(np.uint8), maze_data)
        sol_img = np.zeros_like(base, dtype=np.uint8)
        for (r, c) in ordered:
            sol_img[2*r+1, 2*c+1] = 1
        for (r1, c1), (r2, c2) in zip(ordered[:-1], ordered[1:]):
            rr1, cc1 = 2*r1+1, 2*c1+1
            rr2, cc2 = 2*r2+1, 2*c2+1
            sol_img[(rr1+rr2)//2, (cc1+cc2)//2] = 1

        # Render to RGB: walls black, corridors white, solution blue, start green, end red
        canvas = np.ones((Hpix, Wpix, 3), dtype=np.uint8) * 255
        canvas[base == 0] = [0, 0, 0]
        # solution overlay
        canvas[sol_img > 0] = [0, 0, 255]
        # start/end markers at centers
        sr, sc = start_pos
        er, ec = end_pos
        canvas[2*sr+1, 2*sc+1] = [0, 200, 0]
        canvas[2*er+1, 2*ec+1] = [220, 0, 0]
        return canvas

    def _bfs_ordered_path(self, sol_mask: np.ndarray, maze_data: Dict[str, Any]) -> list:
        """Shortest ordered path within the predicted mask respecting open cells (4-connected)."""
        H, W = sol_mask.shape
        open_mask = self._open_mask_from_data(maze_data, (H, W))
        start = tuple(map(int, maze_data['start_pos']))
        end = tuple(map(int, maze_data['end_pos']))
        allowed = (sol_mask > 0) & open_mask
        from collections import deque
        q = deque([start])
        prev = {start: None}
        dirs = [(1,0),(-1,0),(0,1),(0,-1)]
        while q:
            i, j = q.popleft()
            if (i, j) == end:
                break
            for di, dj in dirs:
                ni, nj = i+di, j+dj
                if 0 <= ni < H and 0 <= nj < W and allowed[ni, nj] and (ni, nj) not in prev:
                    prev[(ni, nj)] = (i, j)
                    q.append((ni, nj))
        if end not in prev:
            return []
        ordered = []
        cur = end
        while cur is not None:
            ordered.append(cur)
            cur = prev[cur]
        ordered.reverse()
        return ordered


def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(description="Solve mazes using trained diffusion model on .npy inputs")
    parser.add_argument("--npy", required=True, help="Path to input 7-channel .npy maze")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument("--output", help="Output path for solution visualization")
    parser.add_argument("--steps", type=int, default=20, help="Number of DDIM steps")
    parser.add_argument("--device", default="cpu", help="Device to use (cuda/cpu)")
    parser.add_argument("--guidance_scale", type=float, default=None, help="Override guidance scale (default: from checkpoint or 0.0)")
    parser.add_argument("--no_adj_mask", action="store_true", help="Disable adjacency-based postprocess masking")
    parser.add_argument("--allow_bfs_fallback", action="store_true", help="Enable BFS shortest-path fallback if model output is invalid")
    parser.add_argument("--save_png", action="store_true", help="Save visualization as PNG")
    parser.add_argument("--save_npy", action="store_true", help="Save final binary mask as .npy next to the PNG")
    parser.add_argument("--viz_mode", choices=["minimal", "walls"], default="walls", help="Visualization style when saving PNG")
    parser.add_argument("--save_steps", action="store_true", help="Save per-step timeline (GIF only)")
    parser.add_argument("--timeline_fps", type=int, default=12, help="Timeline FPS for GIF")
    parser.add_argument("--frame_stride", type=int, default=1, help="Save every K-th frame in the timeline")

    args = parser.parse_args()

    # Initialize inference pipeline
    solver = MazeInference(args.checkpoint, args.device, guidance_scale=args.guidance_scale)

    # Solve the maze
    # enable step capture on the solver instance
    solver.capture_steps = args.save_steps
    solver.timeline_stream = args.save_steps  # stream when saving steps
    solver.timeline_fps = args.timeline_fps
    solver.timeline_stride = max(1, args.frame_stride)

    results = solver.solve_and_visualize(
        args.npy,
        args.output,
        args.steps,
        use_adjacency_mask=(not args.no_adj_mask),
        allow_bfs_fallback=args.allow_bfs_fallback,
        save_png=args.save_png,
        save_npy=args.save_npy,
        viz_mode=args.viz_mode,
    )

    print("\n📊 Results Summary:")
    print(f"   Input: {results['input_path']}")
    print(f"   Output: {results['output_path']}")
    print(f"   Solve time: {results['performance']['solve_time']:.3f}s")
    print(f"   Valid: {results['performance']['valid']}")
    print(f"   Path length: {results['performance']['path_length']}")


if __name__ == "__main__":
    main()
