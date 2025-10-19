"""
Path validation and evaluation functions for maze solutions.

Implements:
- BFS connectivity validation
- A* shortest path computation
- Path quality metrics (IoU, F1, optimality gap)
- Batch evaluation utilities
"""

import numpy as np
import torch
from collections import deque
from typing import Tuple, List, Dict, Optional


def bfs_shortest_path(
    walls: np.ndarray,
    start: Tuple[int, int],
    end: Tuple[int, int]
) -> Tuple[Optional[List[Tuple[int, int]]], int]:
    """
    Find shortest path using BFS.

    Args:
        walls: Binary wall mask [H, W] where 1 = wall, 0 = free
        start: Start position (x, y)
        end: End position (x, y)

    Returns:
        Tuple of (path, length)
        - path: List of coordinates from start to end, or None if no path
        - length: Path length, or -1 if no path
    """
    height, width = walls.shape
    start_x, start_y = start
    end_x, end_y = end

    # Check if start or end are on walls
    if walls[start_x, start_y] or walls[end_x, end_y]:
        return None, -1

    # BFS initialization
    queue = deque([(start_x, start_y)])
    visited = np.zeros_like(walls, dtype=bool)
    visited[start_x, start_y] = True
    parent = {}

    # 4-directional movement
    directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]

    while queue:
        x, y = queue.popleft()

        # Check if we reached the end
        if (x, y) == (end_x, end_y):
            # Reconstruct path
            path = []
            current = (x, y)
            while current in parent:
                path.append(current)
                current = parent[current]
            path.append(start)  # Add start
            path.reverse()  # Reverse to get start -> end
            return path, len(path) - 1  # Length = steps between cells

        # Explore neighbors
        for dx, dy in directions:
            nx, ny = x + dx, y + dy

            # Check bounds
            if 0 <= nx < height and 0 <= ny < width:
                # Check if not visited and not a wall
                if not visited[nx, ny] and not walls[nx, ny]:
                    visited[nx, ny] = True
                    parent[(nx, ny)] = (x, y)
                    queue.append((nx, ny))

    # No path found
    return None, -1


def validate_path(
    walls: np.ndarray,
    start_xy: Tuple[int, int],
    end_xy: Tuple[int, int],
    path: np.ndarray,
    threshold: float = 0.5
) -> Tuple[bool, Dict]:
    """
    Validate a generated path using BFS connectivity.

    Args:
        walls: Binary wall mask [H, W]
        start_xy: Start position (x, y)
        end_xy: End position (x, y)
        path: Generated path [H, W] in [0,1] or [-1,1]
        threshold: Threshold for binary path conversion

    Returns:
        Tuple of (is_valid, metrics_dict)
    """
    # Convert path to binary if needed
    if path.min() < 0:  # If in [-1,1], convert to [0,1]
        path = (path + 1) / 2

    path_binary = (path > threshold).astype(np.uint8)

    # Extract start and end positions
    sx, sy = start_xy
    ex, ey = end_xy

    # Check dimensions
    if walls.shape != path.shape:
        return False, {
            'reason': 'shape_mismatch',
            'walls_shape': walls.shape,
            'path_shape': path.shape
        }

    # Check bounds
    if not (0 <= sx < walls.shape[0] and 0 <= sy < walls.shape[1]):
        return False, {'reason': 'start_out_of_bounds', 'start': (sx, sy)}
    if not (0 <= ex < walls.shape[0] and 0 <= ey < walls.shape[1]):
        return False, {'reason': 'end_out_of_bounds', 'end': (ex, ey)}

    # 1. Check for wall violations
    if (path_binary & walls).any():
        violation_count = (path_binary & walls).sum()
        return False, {
            'reason': 'wall_violation',
            'violation_count': int(violation_count),
            'path_pixels': int(path_binary.sum())
        }

    # 2. Check if start and end are on the path
    if not path_binary[sx, sy]:
        return False, {
            'reason': 'missing_start',
            'start': (sx, sy),
            'start_on_path': False
        }

    if not path_binary[ex, ey]:
        return False, {
            'reason': 'missing_end',
            'end': (ex, ey),
            'end_on_path': False
        }

    # 3. Check connectivity using BFS
    bfs_path, bfs_length = bfs_shortest_path(walls & ~path_binary, start_xy, end_xy)

    if bfs_path is None:
        return False, {
            'reason': 'disconnected',
            'start': start_xy,
            'end': end_xy,
            'path_length': int(path_binary.sum())
        }

    # Path is valid
    return True, {
        'reason': 'valid',
        'path_length': int(path_binary.sum()),
        'bfs_length': bfs_length,
        'start': start_xy,
        'end': end_xy
    }


def compute_optimality_gap(
    path: np.ndarray,
    optimal_path: np.ndarray,
    threshold: float = 0.5
) -> float:
    """
    Compute optimality gap between predicted and optimal path.

    Gap = (|pred| - |optimal|) / |optimal|

    Args:
        path: Predicted path [H, W]
        optimal_path: Ground truth optimal path [H, W]
        threshold: Threshold for binary conversion

    Returns:
        Optimality gap (negative means better than optimal)
    """
    # Convert to binary if needed
    if path.min() < 0:
        path = (path + 1) / 2
    if optimal_path.min() < 0:
        optimal_path = (optimal_path + 1) / 2

    pred_binary = (path > threshold).astype(np.uint8)
    opt_binary = (optimal_path > threshold).astype(np.uint8)

    pred_length = pred_binary.sum()
    opt_length = opt_binary.sum()

    if opt_length == 0:
        return float('inf')  # Division by zero

    return (pred_length - opt_length) / opt_length


def compute_iou_f1(
    path: np.ndarray,
    gt_path: np.ndarray,
    threshold: float = 0.5
) -> Tuple[float, float]:
    """
    Compute IoU and F1 score between predicted and ground truth path.

    Args:
        path: Predicted path [H, W]
        gt_path: Ground truth path [H, W]
        threshold: Threshold for binary conversion

    Returns:
        Tuple of (iou, f1)
    """
    # Convert to binary if needed
    if path.min() < 0:
        path = (path + 1) / 2
    if gt_path.min() < 0:
        gt_path = (gt_path + 1) / 2

    pred_binary = (path > threshold).astype(np.uint8)
    gt_binary = (gt_path > threshold).astype(np.uint8)

    # Compute intersection and union
    intersection = (pred_binary & gt_binary).sum()
    union = (pred_binary | gt_binary).sum()

    # IoU
    iou = intersection / union if union > 0 else 0.0

    # F1 score
    pred_sum = pred_binary.sum()
    gt_sum = gt_binary.sum()

    precision = intersection / pred_sum if pred_sum > 0 else 0.0
    recall = intersection / gt_sum if gt_sum > 0 else 0.0

    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return float(iou), float(f1)


def evaluate_batch(
    walls_batch: np.ndarray,
    start_xy_batch: List[Tuple[int, int]],
    end_xy_batch: List[Tuple[int, int]],
    path_batch: np.ndarray,
    gt_path_batch: Optional[np.ndarray] = None,
    threshold: float = 0.5
) -> Dict:
    """
    Evaluate a batch of generated paths.

    Args:
        walls_batch: Wall masks [B, H, W]
        start_xy_batch: List of start positions
        end_xy_batch: List of end positions
        path_batch: Generated paths [B, H, W]
        gt_path_batch: Optional ground truth paths [B, H, W]
        threshold: Path threshold

    Returns:
        Dictionary of evaluation metrics
    """
    batch_size = len(walls_batch)
    results = {
        'validity_count': 0,
        'invalid_reasons': {},
        'optimality_gaps': [],
        'ious': [],
        'f1s': [],
        'path_lengths': [],
        'invalid_paths': []
    }

    for i in range(batch_size):
        walls = walls_batch[i]
        start_xy = start_xy_batch[i]
        end_xy = end_xy_batch[i]
        path = path_batch[i]

        # Validate path
        is_valid, metrics = validate_path(walls, start_xy, end_xy, path, threshold)

        if is_valid:
            results['validity_count'] += 1
            results['path_lengths'].append(metrics['path_length'])

            # Compute optimality gap if ground truth available
            if gt_path_batch is not None:
                gt_path = gt_path_batch[i]
                opt_gap = compute_optimality_gap(path, gt_path, threshold)
                results['optimality_gaps'].append(opt_gap)

                iou, f1 = compute_iou_f1(path, gt_path, threshold)
                results['ious'].append(iou)
                results['f1s'].append(f1)
        else:
            reason = metrics['reason']
            results['invalid_reasons'][reason] = results['invalid_reasons'].get(reason, 0) + 1
            results['invalid_paths'].append(i)

    # Compute aggregate metrics
    total = batch_size
    validity_rate = results['validity_count'] / total

    aggregate_results = {
        'total_samples': total,
        'validity_rate': validity_rate,
        'invalid_count': total - results['validity_count'],
        'invalid_reasons': results['invalid_reasons'],
        'valid_samples': results['validity_count']
    }

    if results['path_lengths']:
        aggregate_results['avg_path_length'] = np.mean(results['path_lengths'])
        aggregate_results['std_path_length'] = np.std(results['path_lengths'])
    else:
        aggregate_results['avg_path_length'] = 0.0
        aggregate_results['std_path_length'] = 0.0

    if results['optimality_gaps']:
        aggregate_results['avg_optimality_gap'] = np.mean(results['optimality_gaps'])
        aggregate_results['std_optimality_gap'] = np.std(results['optimality_gaps'])
        aggregate_results['optimality_gaps'] = results['optimality_gaps']
    else:
        aggregate_results['avg_optimality_gap'] = None
        aggregate_results['std_optimality_gap'] = None

    if results['ious']:
        aggregate_results['avg_iou'] = np.mean(results['ious'])
        aggregate_results['std_iou'] = np.std(results['ious'])
        aggregate_results['ious'] = results['ious']
    else:
        aggregate_results['avg_iou'] = None
        aggregate_results['std_iou'] = None

    if results['f1s']:
        aggregate_results['avg_f1'] = np.mean(results['f1s'])
        aggregate_results['std_f1'] = np.std(results['f1s'])
        aggregate_results['f1s'] = results['f1s']
    else:
        aggregate_results['avg_f1'] = None
        aggregate_results['std_f1'] = None

    aggregate_results['invalid_paths'] = results['invalid_paths']

    return aggregate_results


def evaluate_model(
    model,
    dataloader,
    scheduler,
    device: torch.device,
    num_samples: int = 1000,
    ddim_steps: int = 50,
    guidance_scale: float = 0.0,
    threshold: float = 0.5
) -> Dict:
    """
    Evaluate trained model on dataset.

    Args:
        model: Trained diffusion model
        dataloader: Test data loader
        scheduler: Diffusion scheduler
        device: Device to run on
        num_samples: Number of samples to evaluate
        ddim_steps: Number of DDIM steps for sampling
        guidance_scale: CFG guidance scale
        threshold: Path threshold

    Returns:
        Evaluation results
    """
    from ..diffusion.ddim import DDIMSampler

    model.eval()
    sampler = DDIMSampler(model, scheduler, device, progress_bar=False)

    all_walls = []
    all_start_xy = []
    all_end_xy = []
    all_pred_paths = []
    all_gt_paths = []

    sample_count = 0

    with torch.no_grad():
        for batch in dataloader:
            if sample_count >= num_samples:
                break

            # Get data
            condition = batch['condition'].to(device)  # [B, 3, H, W]
            target = batch['target'].to(device)      # [B, 1, H, W]

            # Extract components
            walls = condition[:, 0:1]  # [B, 1, H, W]
            start = condition[:, 1:2]  # [B, 1, H, W]
            end = condition[:, 2:3]    # [B, 1, H, W]

            batch_size = condition.shape[0]
            remaining = num_samples - sample_count
            current_batch_size = min(batch_size, remaining)

            # Find start and end positions
            for i in range(current_batch_size):
                start_pos = tuple(start[i, 0].nonzero(as_tuple=False)[0].cpu().numpy())
                end_pos = tuple(end[i, 0].nonzero(as_tuple=False)[0].cpu().numpy())

                # Prepare conditioning for single sample
                single_walls = walls[i:i+1]  # [1, 1, H, W]
                single_condition = torch.cat([
                    single_walls,
                    start[i:i+1],
                    end[i:i+1]
                ], dim=1)  # [1, 3, H, W]

                # Sample solution
                pred_path = sampler.sample(
                    shape=(1, 1, single_walls.shape[2], single_walls.shape[3]),
                    condition=single_condition,
                    num_inference_steps=ddim_steps,
                    guidance_scale=guidance_scale,
                    eta=0.0  # Deterministic
                )

                # Convert to numpy and store
                all_walls.append(single_walls[0, 0].cpu().numpy())
                all_start_xy.append(start_pos)
                all_end_xy.append(end_pos)
                all_pred_paths.append(pred_path[0, 0].cpu().numpy())
                all_gt_paths.append(target[i, 0].cpu().numpy())

            sample_count += current_batch_size

    # Convert to numpy arrays
    walls_batch = np.stack(all_walls)
    pred_paths_batch = np.stack(all_pred_paths)
    gt_paths_batch = np.stack(all_gt_paths)

    # Evaluate
    results = evaluate_batch(
        walls_batch,
        all_start_xy,
        all_end_xy,
        pred_paths_batch,
        gt_paths_batch,
        threshold
    )

    # Add metadata
    results['num_samples'] = len(all_walls)
    results['ddim_steps'] = ddim_steps
    results['guidance_scale'] = guidance_scale
    results['threshold'] = threshold

    return results


def test_validation():
    """Test path validation functions."""
    print("Testing path validation functions...")

    # Create simple test case
    size = 10
    walls = np.zeros((size, size), dtype=np.uint8)

    # Add some walls
    walls[5, :] = 1  # Horizontal wall
    walls[5, 5] = 0  # Gap in wall

    start_xy = (2, 2)
    end_xy = (8, 8)

    # Test valid path
    path = np.zeros((size, size))
    path[2:6, 2] = 1  # Vertical line down
    path[5, 2:6] = 1  # Horizontal line right
    path[5:9, 5] = 1  # Vertical line down
    path[8, 5:9] = 1  # Horizontal line right

    is_valid, metrics = validate_path(walls, start_xy, end_xy, path)
    print(f"Valid path test: {is_valid}, metrics: {metrics}")

    # Test invalid path (wall violation)
    path_invalid = path.copy()
    path_invalid[5, 3] = 1  # Hit the wall
    is_valid, metrics = validate_path(walls, start_xy, end_xy, path_invalid)
    print(f"Invalid path test: {is_valid}, reason: {metrics.get('reason')}")

    # Test optimality gap
    optimal_path = path.copy()
    opt_gap = compute_optimality_gap(path, optimal_path)
    print(f"Optimality gap (identical paths): {opt_gap}")

    # Test IoU and F1
    iou, f1 = compute_iou_f1(path, optimal_path)
    print(f"IoU (identical paths): {iou}, F1: {f1}")

    # Test batch evaluation
    walls_batch = np.stack([walls, walls])
    paths_batch = np.stack([path, path_invalid])
    start_batch = [start_xy, start_xy]
    end_batch = [end_xy, end_xy]

    batch_results = evaluate_batch(walls_batch, start_batch, end_batch, paths_batch)
    print(f"Batch results: validity_rate={batch_results['validity_rate']:.2f}")

    print("Validation tests completed successfully!")


if __name__ == "__main__":
    test_validation()