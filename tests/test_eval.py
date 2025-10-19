"""
Unit tests for maze evaluation functions.

Tests:
- BFS path finding
- Path validation
- Optimality gap computation
- IoU and F1 scores
- Batch evaluation
"""

import pytest
import numpy as np
import torch

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.train.eval_paths import (
    bfs_shortest_path,
    validate_path,
    compute_optimality_gap,
    compute_iou_f1,
    evaluate_batch
)


class TestBFSShortestPath:
    """Test BFS shortest path algorithm."""

    def test_simple_path(self):
        """Test BFS on simple empty grid."""
        walls = np.zeros((5, 5), dtype=np.uint8)
        start = (0, 0)
        end = (4, 4)

        path, length = bfs_shortest_path(walls, start, end)

        assert path is not None
        assert length == 8  # Manhattan distance
        assert path[0] == start
        assert path[-1] == end
        assert len(path) - 1 == length

    def test_blocked_path(self):
        """Test BFS with blocked path."""
        walls = np.zeros((5, 5), dtype=np.uint8)
        walls[2, :] = 1  # Block middle row completely
        start = (0, 0)
        end = (4, 4)

        path, length = bfs_shortest_path(walls, start, end)

        assert path is None
        assert length == -1

    def test_partial_wall(self):
        """Test BFS with partial wall."""
        walls = np.zeros((5, 5), dtype=np.uint8)
        walls[2, :] = 1  # Block middle row
        walls[2, 2] = 0  # Add gap

        start = (0, 0)
        end = (4, 4)

        path, length = bfs_shortest_path(walls, start, end)

        assert path is not None
        assert path[0] == start
        assert path[-1] == end
        assert (2, 2) in path  # Should go through the gap

    def test_start_or_end_on_wall(self):
        """Test BFS when start or end is on a wall."""
        walls = np.zeros((5, 5), dtype=np.uint8)
        walls[0, 0] = 1  # Start on wall
        walls[4, 4] = 1  # End on wall

        start = (0, 0)
        end = (4, 4)

        path1, length1 = bfs_shortest_path(walls, start, end)
        path2, length2 = bfs_shortest_path(walls, (2, 2), end)

        assert path1 is None
        assert length1 == -1
        assert path2 is None
        assert length2 == -1

    def test_same_start_end(self):
        """Test BFS when start equals end."""
        walls = np.zeros((5, 5), dtype=np.uint8)
        start = (2, 2)
        end = (2, 2)

        path, length = bfs_shortest_path(walls, start, end)

        assert path is not None
        assert length == 0
        assert path == [start]


class TestPathValidation:
    """Test path validation functions."""

    def test_valid_path(self):
        """Test validation of valid path."""
        walls = np.zeros((5, 5), dtype=np.uint8)
        start = (0, 0)
        end = (4, 4)

        # Create a valid path
        path = np.zeros((5, 5))
        path[0, 0] = 1  # Start
        path[0, 1] = 1
        path[0, 2] = 1
        path[0, 3] = 1
        path[0, 4] = 1
        path[1, 4] = 1
        path[2, 4] = 1
        path[3, 4] = 1
        path[4, 4] = 1  # End

        is_valid, metrics = validate_path(walls, start, end, path)

        assert is_valid
        assert metrics['reason'] == 'valid'
        assert metrics['path_length'] == 9
        assert 'bfs_length' in metrics

    def test_wall_violation(self):
        """Test validation with wall violation."""
        walls = np.zeros((5, 5), dtype=np.uint8)
        walls[0, 2] = 1  # Wall
        start = (0, 0)
        end = (4, 4)

        # Path that goes through wall
        path = np.zeros((5, 5))
        path[0, 0] = 1
        path[0, 1] = 1
        path[0, 2] = 1  # Wall violation
        path[0, 3] = 1
        path[0, 4] = 1

        is_valid, metrics = validate_path(walls, start, end, path)

        assert not is_valid
        assert metrics['reason'] == 'wall_violation'
        assert metrics['violation_count'] == 1

    def test_missing_start(self):
        """Test validation with missing start."""
        walls = np.zeros((5, 5), dtype=np.uint8)
        start = (0, 0)
        end = (4, 4)

        # Path that doesn't include start
        path = np.zeros((5, 5))
        path[0, 1] = 1
        path[0, 2] = 1
        path[4, 4] = 1  # End

        is_valid, metrics = validate_path(walls, start, end, path)

        assert not is_valid
        assert metrics['reason'] == 'missing_start'

    def test_missing_end(self):
        """Test validation with missing end."""
        walls = np.zeros((5, 5), dtype=np.uint8)
        start = (0, 0)
        end = (4, 4)

        # Path that doesn't include end
        path = np.zeros((5, 5))
        path[0, 0] = 1  # Start
        path[0, 1] = 1
        path[0, 2] = 1

        is_valid, metrics = validate_path(walls, start, end, path)

        assert not is_valid
        assert metrics['reason'] == 'missing_end'

    def test_disconnected_path(self):
        """Test validation with disconnected path."""
        walls = np.zeros((5, 5), dtype=np.uint8)
        start = (0, 0)
        end = (4, 4)

        # Two separate path segments
        path = np.zeros((5, 5))
        path[0, 0] = 1  # Start
        path[0, 1] = 1
        path[4, 4] = 1  # End
        path[4, 3] = 1

        is_valid, metrics = validate_path(walls, start, end, path)

        assert not is_valid
        assert metrics['reason'] == 'disconnected'

    def test_negative_range_path(self):
        """Test validation with path in [-1, 1] range."""
        walls = np.zeros((5, 5), dtype=np.uint8)
        start = (0, 0)
        end = (4, 4)

        # Path in [-1, 1] range
        path = np.random.uniform(-1, 1, (5, 5))
        path[0, 0] = 1.0
        path[4, 4] = 1.0

        is_valid, metrics = validate_path(walls, start, end, path)

        # Should handle negative range correctly
        assert 'reason' in metrics


class TestMetricsComputation:
    """Test metric computation functions."""

    def test_optimality_gap_identical(self):
        """Test optimality gap with identical paths."""
        path = np.ones((5, 5))
        optimal_path = path.copy()

        gap = compute_optimality_gap(path, optimal_path)

        assert gap == 0.0

    def test_optimality_gap_longer(self):
        """Test optimality gap with longer path."""
        path = np.ones((5, 5))
        optimal_path = np.ones((5, 5))
        optimal_path[2, 2] = 0  # Make optimal shorter

        gap = compute_optimality_gap(path, optimal_path)

        assert gap > 0.0

    def test_optimality_gap_shorter(self):
        """Test optimality gap with shorter path."""
        path = np.ones((5, 5))
        path[2, 2] = 0  # Make predicted shorter
        optimal_path = np.ones((5, 5))

        gap = compute_optimality_gap(path, optimal_path)

        assert gap < 0.0

    def test_iou_f1_perfect(self):
        """Test IoU and F1 with perfect match."""
        path = np.ones((5, 5))
        gt_path = path.copy()

        iou, f1 = compute_iou_f1(path, gt_path)

        assert iou == 1.0
        assert f1 == 1.0

    def test_iou_f1_no_overlap(self):
        """Test IoU and F1 with no overlap."""
        path = np.zeros((5, 5))
        path[0, 0] = 1
        gt_path = np.zeros((5, 5))
        gt_path[4, 4] = 1

        iou, f1 = compute_iou_f1(path, gt_path)

        assert iou == 0.0
        assert f1 == 0.0

    def test_iou_f1_partial_overlap(self):
        """Test IoU and F1 with partial overlap."""
        path = np.ones((5, 5))
        gt_path = np.ones((5, 5))
        gt_path[2, 2] = 0  # Some difference

        iou, f1 = compute_iou_f1(path, gt_path)

        assert 0.0 < iou < 1.0
        assert 0.0 < f1 < 1.0

    def test_negative_range_metrics(self):
        """Test metrics with paths in [-1, 1] range."""
        path = np.random.uniform(-1, 1, (5, 5))
        path[path > 0.5] = 1.0
        path[path <= 0.5] = -1.0

        gt_path = np.random.uniform(-1, 1, (5, 5))
        gt_path[gt_path > 0.5] = 1.0
        gt_path[gt_path <= 0.5] = -1.0

        # Should not crash
        gap = compute_optimality_gap(path, gt_path)
        iou, f1 = compute_iou_f1(path, gt_path)

        assert isinstance(gap, float)
        assert isinstance(iou, float)
        assert isinstance(f1, float)


class TestBatchEvaluation:
    """Test batch evaluation functions."""

    def test_batch_valid_paths(self):
        """Test batch evaluation with all valid paths."""
        batch_size = 3
        walls_batch = np.zeros((batch_size, 5, 5), dtype=np.uint8)
        start_batch = [(0, 0), (1, 1), (2, 2)]
        end_batch = [(4, 4), (3, 3), (4, 4)]

        paths_batch = []
        for i in range(batch_size):
            path = np.zeros((5, 5))
            # Simple path from start to end
            sx, sy = start_batch[i]
            ex, ey = end_batch[i]
            path[sx, sy] = 1
            path[ex, ey] = 1
            path[min(sx, ex), max(sy, ey)] = 1  # Connect horizontally if possible
            paths_batch.append(path)

        paths_batch = np.stack(paths_batch)

        results = evaluate_batch(
            walls_batch, start_batch, end_batch, paths_batch
        )

        assert results['total_samples'] == batch_size
        assert results['validity_rate'] >= 0.0
        assert 'valid_samples' in results
        assert 'invalid_count' in results

    def test_batch_mixed_validity(self):
        """Test batch evaluation with mixed valid/invalid paths."""
        batch_size = 2
        walls_batch = np.zeros((batch_size, 5, 5), dtype=np.uint8)
        start_batch = [(0, 0), (0, 0)]
        end_batch = [(4, 4), (4, 4)]

        paths_batch = []
        # First path: valid
        path1 = np.zeros((5, 5))
        path1[0, 0] = 1
        path1[4, 4] = 1
        path1[0:5, 2] = 1  # Connect vertically

        # Second path: invalid (wall violation)
        path2 = np.zeros((5, 5))
        path2[0, 0] = 1
        path2[4, 4] = 1
        path2[2, 2] = 1  # Random disconnected pixel

        paths_batch = np.stack([path1, path2])

        results = evaluate_batch(
            walls_batch, start_batch, end_batch, paths_batch
        )

        assert results['total_samples'] == batch_size
        assert results['validity_rate'] < 1.0
        assert results['invalid_count'] > 0
        assert 'invalid_reasons' in results

    def test_batch_with_ground_truth(self):
        """Test batch evaluation with ground truth paths."""
        batch_size = 2
        walls_batch = np.zeros((batch_size, 5, 5), dtype=np.uint8)
        start_batch = [(0, 0), (1, 1)]
        end_batch = [(4, 4), (3, 3)]

        paths_batch = np.ones((batch_size, 5, 5))
        gt_paths_batch = np.ones((batch_size, 5, 5))

        results = evaluate_batch(
            walls_batch, start_batch, end_batch, paths_batch, gt_paths_batch
        )

        # Should have optimality gap metrics
        assert 'avg_optimality_gap' in results
        assert 'optimality_gaps' in results
        assert 'avg_iou' in results
        assert 'avg_f1' in results

        # With identical paths, gap should be 0
        assert results['avg_optimality_gap'] == 0.0
        assert results['avg_iou'] == 1.0
        assert results['avg_f1'] == 1.0


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_empty_path(self):
        """Test validation with empty path."""
        walls = np.zeros((5, 5), dtype=np.uint8)
        start = (0, 0)
        end = (4, 4)
        path = np.zeros((5, 5))

        is_valid, metrics = validate_path(walls, start, end, path)

        assert not is_valid
        assert metrics['reason'] in ['missing_start', 'missing_end']

    def test_single_pixel_path(self):
        """Test validation with single pixel path."""
        walls = np.zeros((5, 5), dtype=np.uint8)
        start = (2, 2)
        end = (2, 2)
        path = np.zeros((5, 5))
        path[2, 2] = 1

        is_valid, metrics = validate_path(walls, start, end, path)

        assert is_valid
        assert metrics['path_length'] == 1

    def test_out_of_bounds_positions(self):
        """Test validation with out of bounds positions."""
        walls = np.zeros((5, 5), dtype=np.uint8)
        path = np.zeros((5, 5))

        # Start out of bounds
        is_valid, metrics = validate_path(walls, (5, 5), (2, 2), path)
        assert not is_valid
        assert metrics['reason'] == 'start_out_of_bounds'

        # End out of bounds
        is_valid, metrics = validate_path(walls, (2, 2), (-1, 2), path)
        assert not is_valid
        assert metrics['reason'] == 'end_out_of_bounds'

    def test_shape_mismatch(self):
        """Test validation with shape mismatch."""
        walls = np.zeros((5, 5), dtype=np.uint8)
        path = np.zeros((6, 6))  # Different shape
        start = (0, 0)
        end = (4, 4)

        is_valid, metrics = validate_path(walls, start, end, path)

        assert not is_valid
        assert metrics['reason'] == 'shape_mismatch'


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])