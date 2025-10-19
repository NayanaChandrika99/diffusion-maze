# Maze Diffusion Solver (Minimal)

Train a diffusion model to generate valid paths in 2D mazes by diffusing only the path channel, conditioned on walls, start, and end. All the diffusion components are self implemented.

## Repo Layout

```
src/
  data/        # Dataset + datamodule (loads [walls,start,end,solution])
  models/      # U-Net (noisy_path + 3 cond -> noise)
  diffusion/   # Schedules (linear/cosine), DDPM & DDIM samplers
  train/       # Train loop, EMA, evaluation (BFS/metrics)
  infer/       # Inference interface (MazeSolver)
demo/          # Gradio app
configs/       # Optional configs (if used)
scripts/       # Data generation utilities
```

## Quickstart

Install
- conda (optional): create env and install deps per your setup
- pip: `pip install -e .`

Data
- Expect `.npy` files shaped `[4,H,W]` in `[0,1]` with channels `[walls,start,end,solution]`.
- Provide split index files: `train_indices.npy`, `val_indices.npy`, `test_indices.npy` in the data folder.

Train
- Example: `python -m src.train.train --data_dir data/dfs32 --output_dir outputs`

Infer (CLI)
- Example image solve: `python -m src.infer.sample <checkpoint.pt> --input maze.png --output solution.png --steps 50 --guidance 2.0`
- Benchmark: `python -m src.infer.sample <checkpoint.pt> --benchmark --benchmark_samples 100`

Demo
- `python demo/app.py --checkpoint <checkpoint.pt>` and draw/upload (black=walls, green=start, red=end).

Notes
- Uses cosine schedule by default and DDIM for fast sampling (20–50 steps). EMA weights are preferred for inference. Validation uses BFS for 4-connectivity and wall constraints.

For a detailed spec, see `CLAUDE.md`.

## Notebook Workflow

If you are using the included notebooks for data generation/training on CPU:

- Data generation: `maze_data_generation.ipynb`
  - Produces `.npy` samples shaped `[4,H,W]` in `[0,1]` with channels `[walls, start, end, solution]`.
  - Create split index files in the same folder for loaders:
    - `train_indices.npy`, `val_indices.npy`, `test_indices.npy` (numpy arrays of integer indices).

- Training (CPU): `maze_diffusion_training_7ch.ipynb`
  - If trained with 7 input channels, your checkpoint expects `in_channels=7`.
  - The library defaults to 4 channels (noisy_path + 3 condition). To run inference with a 7ch model, ensure the solver constructs the same channel layout used during training, or retrain/export a 4ch model for deployment.

- Inference (local):
  - Scripted: `python -m src.infer.sample <checkpoint.pt> --input maze.png --output solution.png --steps 50 --guidance 2.0`
  - Programmatic: `maze_inference.py` (local helper) or `MazeSolver` from `src/infer/sample.py`.
