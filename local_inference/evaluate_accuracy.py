#!/usr/bin/env python3
"""
Evaluate Maze Solver Accuracy
Tests model performance on maze validity and optimality metrics.
"""

import time
import numpy as np
from collections import deque
import torch
from maze_solver import MazeSolver

def bfs_shortest_path(walls, start, end):
    """Find shortest path using BFS"""
    H, W = walls.shape
    visited = np.zeros_like(walls, dtype=bool)
    parent = {}
    queue = deque([start])
    visited[start] = True

    while queue:
        current = queue.popleft()
        if current == end:
            # Reconstruct path
            path = set()
            while current in parent:
                path.add(current)
                current = parent[current]
            path.add(start)
            return len(path)

        x, y = current
        for dx, dy in [(0,1), (0,-1), (1,0), (-1,0)]:
            nx, ny = x + dx, y + dy
            if (0 <= nx < H and 0 <= ny < W and
                not walls[nx, ny] and not visited[nx, ny]):
                visited[nx, ny] = True
                parent[(nx, ny)] = current
                queue.append((nx, ny))

    return None  # No path found

def validate_solution(walls, start, end, solution, threshold=0.5):
    """Validate if solution is valid"""
    H, W = walls.shape
    solution_binary = (solution > threshold)

    # Check if start and end are in solution
    if not solution_binary[start] or not solution_binary[end]:
        return False, "Missing start or end point"

    # Check for wall violations
    if np.logical_and(solution_binary, walls > 0.5).any():
        return False, "Solution goes through walls"

    # Check connectivity using BFS
    visited = np.zeros_like(solution_binary, dtype=bool)
    queue = deque([start])
    visited[start] = True

    while queue:
        x, y = queue.popleft()
        if (x, y) == end:
            return True, "Valid solution"

        for dx, dy in [(0,1), (0,-1), (1,0), (-1,0)]:
            nx, ny = x + dx, y + dy
            if (0 <= nx < H and 0 <= ny < W and
                solution_binary[nx, ny] and not visited[nx, ny]):
                visited[nx, ny] = True
                queue.append((nx, ny))

    return False, "Path is not connected"

def generate_test_mazes(num_mazes=50):
    """Generate diverse test mazes"""
    mazes = []

    for i in range(num_mazes):
        H, W = 32, 32
        walls = np.zeros((H, W), dtype=np.float32)

        # Outer walls
        walls[0, :] = walls[-1, :] = 1
        walls[:, 0] = walls[:, -1] = 1

        # Add random obstacles based on maze type
        maze_type = i % 4

        if maze_type == 0:  # Simple box
            pass  # Just outer walls

        elif maze_type == 1:  # Grid with gaps
            for x in range(5, 27, 6):
                for y in range(5, 27, 6):
                    if np.random.random() > 0.3:  # 70% chance of wall
                        walls[x:min(x+3, H-1), y:min(y+3, W-1)] = 1

        elif maze_type == 2:  # Horizontal barriers with gaps
            for x in range(8, 24, 4):
                if x != 16:  # Leave main corridor
                    gap_start = np.random.randint(2, W-8)
                    gap_end = gap_start + np.random.randint(2, 4)
                    walls[x, 2:gap_start] = 1
                    walls[x, gap_end:W-2] = 1

        else:  # Vertical barriers with gaps
            for y in range(8, 24, 4):
                if y != 16:  # Leave main corridor
                    gap_start = np.random.randint(2, H-8)
                    gap_end = gap_start + np.random.randint(2, 4)
                    walls[2:gap_start, y] = 1
                    walls[gap_end:H-2, y] = 1

        # Ensure start and end are clear
        start, end = (2, 2), (29, 29)
        walls[start] = walls[end] = 0

        # Verify there's actually a path (BFS check)
        if bfs_shortest_path(walls, start, end) is not None:
            mazes.append((walls, start, end))

    return mazes

def evaluate_model(solver, test_mazes, ddim_steps=25, guidance_scale=2.0):
    """Evaluate model on test mazes"""
    print(f"🧪 Evaluating model on {len(test_mazes)} test mazes...")
    print(f"   Settings: DDIM steps={ddim_steps}, Guidance={guidance_scale}")
    print("-" * 60)

    results = {
        'total_mazes': len(test_mazes),
        'valid_solutions': 0,
        'invalid_solutions': 0,
        'solve_times': [],
        'optimality_gaps': [],
        'path_lengths': [],
        'invalid_reasons': {},
        'optimal_lengths': []
    }

    for i, (walls, start, end) in enumerate(test_mazes):
        print(f"\r🔄 Testing maze {i+1}/{len(test_mazes)}", end="", flush=True)

        # Solve maze
        start_time = time.time()
        result = solver.solve_maze(walls, start, end, ddim_steps, guidance_scale)
        solve_time = (time.time() - start_time) * 1000

        # Validate solution
        is_valid, reason = validate_solution(walls, start, end, result['solution'])

        # Get optimal path length
        optimal_length = bfs_shortest_path(walls, start, end)
        predicted_length = int(result['solution'].sum())

        # Calculate optimality gap
        if optimal_length is not None:
            optimality_gap = (predicted_length - optimal_length) / optimal_length
        else:
            optimality_gap = None

        # Store results
        results['solve_times'].append(solve_time)
        results['path_lengths'].append(predicted_length)
        if optimal_length is not None:
            results['optimal_lengths'].append(optimal_length)
            results['optimality_gaps'].append(optimality_gap)

        if is_valid:
            results['valid_solutions'] += 1
        else:
            results['invalid_solutions'] += 1
            results['invalid_reasons'][reason] = results['invalid_reasons'].get(reason, 0) + 1

    print()  # New line after progress
    return results

def print_results(results):
    """Print evaluation results"""
    print("\n" + "="*60)
    print("📊 EVALUATION RESULTS")
    print("="*60)

    # Validity metrics
    validity_rate = results['valid_solutions'] / results['total_mazes'] * 100
    print(f"🎯 Validity Rate: {validity_rate:.1f}% ({results['valid_solutions']}/{results['total_mazes']})")

    if results['invalid_reasons']:
        print(f"❌ Invalid solutions:")
        for reason, count in results['invalid_reasons'].items():
            print(f"   • {reason}: {count}")

    # Performance metrics
    avg_time = np.mean(results['solve_times'])
    median_time = np.median(results['solve_times'])
    print(f"⏱️  Performance:")
    print(f"   • Average solve time: {avg_time:.1f}ms")
    print(f"   • Median solve time: {median_time:.1f}ms")
    print(f"   • Fastest: {min(results['solve_times']):.1f}ms")
    print(f"   • Slowest: {max(results['solve_times']):.1f}ms")

    # Path quality metrics
    if results['optimality_gaps']:
        valid_gaps = [gap for gap in results['optimality_gaps'] if gap is not None]
        if valid_gaps:
            avg_gap = np.mean(valid_gaps) * 100
            median_gap = np.median(valid_gaps) * 100
            print(f"📏 Path Quality:")
            print(f"   • Average optimality gap: {avg_gap:.1f}%")
            print(f"   • Median optimality gap: {median_gap:.1f}%")
            print(f"   • Worst gap: {max(valid_gaps)*100:.1f}%")

    # Path length statistics
    print(f"📐 Path Statistics:")
    print(f"   • Average path length: {np.mean(results['path_lengths']):.1f}")
    print(f"   • Path length range: {min(results['path_lengths'])}-{max(results['path_lengths'])}")

def main():
    print("🔬 Maze Solver Accuracy Evaluation")
    print("=" * 60)

    # Initialize solver
    device = "cuda" if torch.cuda.is_available() else "cpu"
    solver = MazeSolver("maze_model_ema.pt", device=device)

    # Generate test mazes
    test_mazes = generate_test_mazes(num_mazes=30)  # Use 30 for faster evaluation
    print(f"📦 Generated {len(test_mazes)} test mazes")

    # Evaluate model
    results = evaluate_model(solver, test_mazes)

    # Print results
    print_results(results)

    # Overall assessment
    print(f"\n🎯 OVERALL ASSESSMENT:")
    validity_rate = results['valid_solutions'] / results['total_mazes'] * 100

    if validity_rate >= 95:
        print("   ✅ Excellent performance (>95% validity)")
    elif validity_rate >= 85:
        print("   ⭐ Good performance (85-95% validity)")
    elif validity_rate >= 70:
        print("   ⚠️  Fair performance (70-85% validity)")
    else:
        print("   ❌ Poor performance (<70% validity)")

    if results['optimality_gaps']:
        avg_gap = np.mean([g for g in results['optimality_gaps'] if g is not None])
        if avg_gap < 0.2:
            print("   ✅ Near-optimal paths (<20% overhead)")
        elif avg_gap < 0.5:
            print("   ⭐ Reasonable paths (20-50% overhead)")
        else:
            print("   ⚠️  Suboptimal paths (>50% overhead)")

if __name__ == "__main__":
    main()