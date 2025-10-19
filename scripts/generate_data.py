#!/usr/bin/env python3
"""
Generate maze datasets for diffusion training.
Uses maze-dataset package to create solvable mazes and saves as numpy arrays.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import tqdm
from maze_dataset import MazeDataset, MazeDatasetConfig


def parse_args():
    parser = argparse.ArgumentParser(description="Generate maze datasets")
    parser.add_argument("--n_samples", type=int, default=10000, help="Number of mazes to generate")
    parser.add_argument("--size", type=int, default=32, help="Grid size (NxN)")
    parser.add_argument("--algorithm", type=str, default="dfs", choices=["dfs", "prim", "wilson"],
                       help="Maze generation algorithm")
    parser.add_argument("--output", type=str, required=True, help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--val_split", type=float, default=0.1, help="Validation split ratio")
    parser.add_argument("--test_split", type=float, default=0.1, help="Test split ratio")
    return parser.parse_args()


def maze_to_tensors(maze):
    """
    Convert SolvedMaze to tensor format [walls, start, end, solution].

    Args:
        maze: SolvedMaze object from maze-dataset

    Returns:
        np.ndarray: Shape [4, H, W] with channels in [0,1]
    """
    # Get maze as pixels
    pixels = maze.as_pixels()  # HxW array

    # Convert to our format
    # Assuming maze.as_pixels() returns: 0=wall, 1=path, 2=start, 3=end
    # We'll need to check the actual encoding and adjust accordingly
    walls = (pixels == 0).astype(np.float32)

    # Extract start and end positions from solution path
    start_x, start_y = maze.solution[0]
    end_x, end_y = maze.solution[-1]

    # Create start and end maps
    start = np.zeros_like(walls)
    end = np.zeros_like(walls)
    start[start_x, start_y] = 1.0
    end[end_x, end_y] = 1.0

    # Create solution path
    solution = np.zeros_like(walls)
    for x, y in maze.solution:
        solution[x, y] = 1.0

    # Stack channels: [walls, start, end, solution]
    tensor = np.stack([walls, start, end, solution], axis=0)

    return tensor


def generate_mazes(config, output_dir, n_samples, seed=42):
    """Generate mazes and save as numpy arrays."""

    # Set random seed
    np.random.seed(seed)

    # Create output directories
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate maze dataset
    print(f"Generating {n_samples} mazes using {config.name} algorithm...")
    maze_ds = MazeDataset.generate(config)

    # Limit to requested number of samples
    if len(maze_ds) > n_samples:
        # Sample subset if available
        indices = np.random.choice(len(maze_ds), n_samples, replace=False)
        maze_ds = [maze_ds[i] for i in indices]

    # Convert and save
    print("Converting mazes to tensor format...")
    for i, maze in enumerate(tqdm.tqdm(maze_ds)):
        tensor = maze_to_tensors(maze)
        np.save(output_dir / f"maze_{i:06d}.npy", tensor)

    print(f"Saved {len(maze_ds)} mazes to {output_dir}")
    return len(maze_ds)


def split_dataset(data_dir, val_split=0.1, test_split=0.1, seed=42):
    """Split dataset into train/val/test and create text files with indices."""

    np.random.seed(seed)
    data_dir = Path(data_dir)

    # Get all maze files
    maze_files = sorted(data_dir.glob("maze_*.npy"))
    n_files = len(maze_files)

    # Calculate split sizes
    n_test = int(n_files * test_split)
    n_val = int(n_files * val_split)
    n_train = n_files - n_val - n_test

    # Random shuffle
    indices = np.random.permutation(n_files)

    # Split indices
    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train + n_val]
    test_indices = indices[n_train + n_val:]

    # Save split files
    np.save(data_dir / "train_indices.npy", train_indices)
    np.save(data_dir / "val_indices.npy", val_indices)
    np.save(data_dir / "test_indices.npy", test_indices)

    print(f"Dataset split: {len(train_indices)} train, {len(val_indices)} val, {len(test_indices)} test")

    return train_indices, val_indices, test_indices


def main():
    args = parse_args()

    # Create maze dataset config
    config = MazeDatasetConfig(
        name=f"{args.algorithm}{args.size}",
        grid_n=args.size,
        n_mazes=args.n_samples,
        # Algorithm-specific parameters
        # These might need adjustment based on maze-dataset API
    )

    # Generate mazes
    n_generated = generate_mazes(config, args.output, args.n_samples, args.seed)

    # Split dataset
    split_dataset(args.output, args.val_split, args.test_split, args.seed)

    print(f"Successfully generated {n_generated} mazes in {args.output}")


if __name__ == "__main__":
    main()