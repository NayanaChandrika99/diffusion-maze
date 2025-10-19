#!/usr/bin/env python3
"""
Unit tests for BFS-based validation in maze_inference.
"""

import numpy as np
from maze_inference import MazeInference


def build_maze(h=8, w=8):
    walls = np.zeros((h, w), dtype=np.float32)
    # add border walls
    walls[0, :] = 1
    walls[-1, :] = 1
    walls[:, 0] = 1
    walls[:, -1] = 1
    # add a vertical wall with a gap
    walls[1:-1, 4] = 1
    walls[3, 4] = 0  # gap

    start = np.zeros((h, w), dtype=np.float32)
    end = np.zeros((h, w), dtype=np.float32)
    start_pos = (2, 2)
    end_pos = (5, 6)
    start[start_pos] = 1
    end[end_pos] = 1

    # adjacency (U,R,D,L) from walls
    U = np.zeros((h, w), dtype=np.float32)
    R = np.zeros((h, w), dtype=np.float32)
    D = np.zeros((h, w), dtype=np.float32)
    L = np.zeros((h, w), dtype=np.float32)
    open_cells = ~walls.astype(bool)
    for i in range(h):
        for j in range(w):
            if not open_cells[i, j]:
                continue
            if i > 0 and open_cells[i - 1, j]:
                U[i, j] = 1
            if j < w - 1 and open_cells[i, j + 1]:
                R[i, j] = 1
            if i < h - 1 and open_cells[i + 1, j]:
                D[i, j] = 1
            if j > 0 and open_cells[i, j - 1]:
                L[i, j] = 1

    maze_data = {
        'walls': walls,
        'start': start,
        'end': end,
        'start_pos': start_pos,
        'end_pos': end_pos,
        'U': U,
        'R': R,
        'D': D,
        'L': L,
    }
    return maze_data


def test_bfs_valid_path():
    mi = MazeInference.__new__(MazeInference)  # bypass init
    maze_data = build_maze()

    # Build a valid path that goes through the gap at (3,4)
    sol = np.zeros((8, 8), dtype=np.float32)
    for j in range(2, 5):
        sol[2, j] = 1
    for i in range(2, 6):
        sol[i, 4] = 1
    for j in range(4, 7):
        sol[5, j] = 1

    res = mi._validate_solution(sol, maze_data)
    assert res['is_valid'], f"Expected valid path, got: {res}"


def test_bfs_blocked_path_invalid():
    mi = MazeInference.__new__(MazeInference)
    maze_data = build_maze()

    # Path that tries to cross the wall where there is no gap
    sol = np.zeros((8, 8), dtype=np.float32)
    for j in range(2, 6):
        sol[2, j] = 1  # tries to cross column 4 at row 2 (blocked)
    for i in range(2, 6):
        sol[i, 5] = 1

    res = mi._validate_solution(sol, maze_data)
    assert not res['is_valid'], "Expected invalid path due to wall overlap or no connectivity"

