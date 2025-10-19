#!/usr/bin/env python3
"""
Test script for the maze inference pipeline.
"""

import torch
import numpy as np
from pathlib import Path
from maze_inference import MazeInference

def create_test_maze():
    """Create a simple test maze for testing."""
    # Create a 32x32 maze
    H, W = 32, 32
    maze = np.ones((H, W, 3), dtype=np.uint8) * 255  # White background

    # Add walls (black)
    # Border walls
    maze[0, :] = [0, 0, 0]
    maze[-1, :] = [0, 0, 0]
    maze[:, 0] = [0, 0, 0]
    maze[:, -1] = [0, 0, 0]

    # Add some internal walls to make it challenging
    maze[8:12, 8:24] = [0, 0, 0]
    maze[20:24, 8:24] = [0, 0, 0]
    maze[8:24, 12:16] = [0, 0, 0]
    maze[8:24, 20:24] = [0, 0, 0]

    # Add start (green)
    maze[4, 4] = [0, 255, 0]

    # Add end (red)
    maze[27, 27] = [255, 0, 0]

    return maze

def test_inference():
    """Test the complete inference pipeline."""
    print("🧪 Testing Maze Inference Pipeline")
    print("=" * 50)

    # Check if we have a trained checkpoint
    checkpoint_paths = [
        "./models/best.pt",
        "./models/latest.pt",
        "../models/best.pt",
        "../models/latest.pt"
    ]

    checkpoint_path = None
    for path in checkpoint_paths:
        if Path(path).exists():
            checkpoint_path = path
            break

    if checkpoint_path is None:
        print("❌ No trained checkpoint found!")
        print("Please train the model first and ensure a checkpoint exists in ./models/")
        return False

    print(f"✅ Found checkpoint: {checkpoint_path}")

    # Create test maze
    test_maze = create_test_maze()
    test_maze_path = "./test_maze.png"

    # Save test maze
    from PIL import Image
    Image.fromarray(test_maze).save(test_maze_path)
    print(f"✅ Created test maze: {test_maze_path}")

    try:
        # Initialize inference pipeline
        print("\n🚀 Initializing inference pipeline...")
        solver = MazeInference(checkpoint_path, device="cuda")

        # Test preprocessing
        print("\n📊 Testing preprocessing...")
        processed = solver.preprocess_image(test_maze_path)
        print(f"   ✅ Preprocessing successful")
        print(f"   📐 Shape: {processed['shape']}")

        # Test solving
        print("\n🧩 Testing maze solving...")
        results = solver.solve_and_visualize(
            test_maze_path,
            "./test_solution.png",
            num_inference_steps=20
        )

        # Print results
        print("\n📈 Results:")
        print(f"   ⏱️  Solve time: {results['performance']['solve_time']:.3f}s")
        print(f"   ✅ Valid solution: {results['performance']['valid']}")
        print(f"   📏 Path length: {results['performance']['path_length']}")
        print(f"   🔢 Components: {results['performance']['num_components']}")
        print(f"   💾 Output: {results['output_path']}")

        # Enforce validity in test; fail if invalid
        assert results['performance']['valid'], "Solution is not valid per BFS validation"
        return True

    except Exception as e:
        print(f"❌ Error during inference: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_inference()
    if success:
        print("\n🎉 Inference test completed successfully!")
    else:
        print("\n💥 Inference test failed!")
