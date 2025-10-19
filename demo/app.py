"""
Gradio demo for maze diffusion solver.

Interactive web interface where users can:
- Draw/upload mazes
- Solve them using diffusion models
- Visualize solutions
- Adjust sampling parameters
"""

import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageDraw
import time
from pathlib import Path
import sys

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.infer.sample import MazeSolver


class MazeDemo:
    """Gradio demo for maze solving."""

    def __init__(self, checkpoint_path: str = None):
        """
        Initialize demo.

        Args:
            checkpoint_path: Path to model checkpoint
        """
        self.checkpoint_path = checkpoint_path
        self.solver = None
        self.current_maze = None

        # Initialize solver if checkpoint provided
        if checkpoint_path and Path(checkpoint_path).exists():
            self.load_solver(checkpoint_path)

    def load_solver(self, checkpoint_path: str):
        """Load maze solver from checkpoint."""
        try:
            print(f"Loading model from {checkpoint_path}...")
            self.solver = MazeSolver(checkpoint_path)
            self.checkpoint_path = checkpoint_path
            return f"✅ Model loaded successfully from {checkpoint_path}"
        except Exception as e:
            error_msg = f"❌ Failed to load model: {str(e)}"
            print(error_msg)
            return error_msg

    def create_empty_maze(self, size: int = 32) -> np.ndarray:
        """Create an empty maze canvas."""
        # White background with black border
        maze = np.ones((size, size, 3), dtype=np.uint8) * 255
        maze[0, :] = 0  # Top border
        maze[-1, :] = 0  # Bottom border
        maze[:, 0] = 0  # Left border
        maze[:, -1] = 0  # Right border
        return maze

    def parse_maze_image(self, image: np.ndarray) -> tuple:
        """
        Parse maze image to extract walls, start, and end.

        Expected colors:
        - Black: walls
        - Green: start
        - Red: end
        - White: free space
        """
        if image is None:
            return None, None, None, "Please draw or upload a maze"

        try:
            # Define colors
            BLACK = np.array([0, 0, 0])
            GREEN = np.array([0, 255, 0])
            RED = np.array([255, 0, 0])

            # Extract walls (black pixels)
            walls = np.all(image == BLACK[None, None, :], axis=2).astype(np.float32)

            # Extract start position (green pixels)
            start_mask = np.all(image == GREEN[None, None, :], axis=2)
            if start_mask.sum() == 0:
                return None, None, None, "❌ Please mark a start position with green color"
            elif start_mask.sum() > 1:
                return None, None, None, "❌ Please mark exactly one start position"
            start_xy = tuple(np.argwhere(start_mask)[0])

            # Extract end position (red pixels)
            end_mask = np.all(image == RED[None, None, :], axis=2)
            if end_mask.sum() == 0:
                return None, None, None, "❌ Please mark an end position with red color"
            elif end_mask.sum() > 1:
                return None, None, None, "❌ Please mark exactly one end position"
            end_xy = tuple(np.argwhere(end_mask)[0])

            return walls, start_xy, end_xy, "✅ Maze parsed successfully"

        except Exception as e:
            return None, None, None, f"❌ Error parsing maze: {str(e)}"

    def solve_maze(
        self,
        image: np.ndarray,
        ddim_steps: int,
        guidance_scale: float,
        seed: int,
        progress=gr.Progress()
    ) -> tuple:
        """
        Solve maze using diffusion model.

        Returns:
            Tuple of (solution_image, status_text, metrics_text)
        """
        if self.solver is None:
            return None, "❌ Please load a model first", ""

        progress(0.1, desc="Parsing maze...")
        walls, start_xy, end_xy, status = self.parse_maze_image(image)

        if walls is None:
            return None, status, ""

        progress(0.2, desc="Solving maze...")
        start_time = time.time()

        try:
            # Solve maze
            result = self.solver.solve_maze(
                walls=walls,
                start_xy=start_xy,
                end_xy=end_xy,
                ddim_steps=ddim_steps,
                guidance_scale=guidance_scale,
                seed=seed if seed > 0 else None,
                validate_solution=True
            )

            progress(0.8, desc="Creating solution visualization...")

            # Create solution image
            solution_image = self.create_solution_image(result, image)

            progress(1.0, desc="Done!")

            # Format status and metrics
            solve_time = result['solve_time_ms']
            validation = result['validation']

            if validation['is_valid']:
                status_text = f"✅ Solved in {solve_time:.1f}ms"
                metrics_text = f"Path length: {validation['metrics']['path_length']} pixels\n"
                metrics_text += f"DDIM steps: {ddim_steps}\n"
                metrics_text += f"Guidance scale: {guidance_scale}\n"
                if seed > 0:
                    metrics_text += f"Seed: {seed}"
            else:
                status_text = f"❌ Invalid solution: {validation['metrics']['reason']}"
                metrics_text = f"DDIM steps: {ddim_steps}\n"
                metrics_text += f"Guidance scale: {guidance_scale}\n"
                metrics_text += f"Time: {solve_time:.1f}ms"

            return solution_image, status_text, metrics_text

        except Exception as e:
            error_msg = f"❌ Error solving maze: {str(e)}"
            return None, error_msg, ""

    def create_solution_image(self, result: dict, original_image: np.ndarray) -> np.ndarray:
        """Create visualization of maze solution."""
        height, width = result['walls'].shape

        # Start with original image
        output = original_image.copy()

        # Get solution path
        solution = result['solution']
        path_mask = solution > 0.5

        # Overlay blue path with transparency
        blue_overlay = np.zeros_like(output)
        blue_overlay[path_mask] = [0, 0, 255]  # Blue for path

        # Blend with original
        alpha = 0.6
        output = alpha * output + (1 - alpha) * blue_overlay
        output = output.astype(np.uint8)

        return output

    def create_sample_mazes(self) -> list:
        """Create a few sample mazes for demonstration."""
        samples = []

        # Sample 1: Simple L-shaped maze
        size = 32
        maze1 = np.ones((size, size, 3), dtype=np.uint8) * 255
        draw1 = ImageDraw.Draw(Image.fromarray(maze1))

        # Add walls
        for i in range(size):
            maze1[0, i] = 0  # Top border
            maze1[-1, i] = 0  # Bottom border
            maze1[i, 0] = 0  # Left border
            maze1[i, -1] = 0  # Right border

        # Add some internal walls
        maze1[10, 5:20] = 0
        maze1[20, 10:25] = 0

        # Add start and end
        maze1[5, 5] = [0, 255, 0]  # Green start
        maze1[25, 25] = [255, 0, 0]  # Red end

        samples.append(maze1)

        # Sample 2: Maze with more walls
        maze2 = np.ones((size, size, 3), dtype=np.uint8) * 255

        # Add borders
        maze2[0, :] = 0
        maze2[-1, :] = 0
        maze2[:, 0] = 0
        maze2[:, -1] = 0

        # Add internal walls
        maze2[8, :] = 0
        maze2[8, 15:25] = 255  # Gap
        maze2[16, :] = 0
        maze2[16, 5:15] = 255  # Gap
        maze2[:, 12] = 0
        maze2[10:20, 12] = 255  # Gap

        # Add start and end
        maze2[4, 4] = [0, 255, 0]  # Green start
        maze2[25, 25] = [255, 0, 0]  # Red end

        samples.append(maze2)

        return samples

    def launch(self, share: bool = False, port: int = 7860):
        """Launch the Gradio demo."""
        with gr.Blocks(
            title="Maze Diffusion Solver",
            theme=gr.themes.Soft(),
            css="""
            .gradio-container {
                max-width: 1200px !important;
                margin: auto !important;
            }
            .main-header {
                text-align: center;
                color: #2c3e50;
                border-bottom: 2px solid #3498db;
                padding-bottom: 10px;
                margin-bottom: 20px;
            }
            """
        ) as demo:

            # Header
            gr.HTML("""
            <div class="main-header">
                <h1>🌟 Maze Diffusion Solver</h1>
                <p>Solve mazes using state-of-the-art diffusion models</p>
                <p><strong>Instructions:</strong> Draw or upload a maze (black=walls, green=start, red=end)</p>
            </div>
            """)

            with gr.Row():
                with gr.Column(scale=1):
                    # Model loading
                    gr.Markdown("### 📁 Model Settings")
                    checkpoint_input = gr.Textbox(
                        label="Checkpoint Path",
                        placeholder="path/to/checkpoint.pt",
                        value=self.checkpoint_path or ""
                    )
                    load_btn = gr.Button("Load Model", variant="primary")
                    model_status = gr.Textbox(label="Status", interactive=False)

                    # Maze input
                    gr.Markdown("### 🎨 Maze Input")
                    maze_input = gr.Sketchpad(
                        label="Draw Maze",
                        value=self.create_empty_maze(),
                        shape=(256, 256),
                        brush_radius=2,
                        brush_color="#000000"  # Black for walls
                    )

                    # Color palette
                    gr.Markdown("**Drawing Colors:**")
                    with gr.Row():
                        gr.HTML('<span style="color: black; font-weight: bold;">⬛ Walls</span>')
                        gr.HTML('<span style="color: green; font-weight: bold;">🟩 Start</span>')
                        gr.HTML('<span style="color: red; font-weight: bold;">🟥 End</span>')

                    with gr.Row():
                        black_btn = gr.Button("⬛ Black", size="sm")
                        green_btn = gr.Button("🟩 Green", size="sm")
                        red_btn = gr.Button("🟥 Red", size="sm")
                        clear_btn = gr.Button("🗑️ Clear", variant="secondary", size="sm")

                    # Sample mazes
                    gr.Markdown("### 📝 Sample Mazes")
                    sample_gallery = gr.Gallery(
                        label="Click to load sample",
                        value=self.create_sample_mazes(),
                        height=200,
                        show_label=False
                    )

                with gr.Column(scale=1):
                    # Parameters
                    gr.Markdown("### ⚙️ Sampling Parameters")
                    ddim_steps = gr.Slider(
                        label="DDIM Steps",
                        minimum=10,
                        maximum=100,
                        value=50,
                        step=5,
                        info="Fewer steps = faster, more steps = higher quality"
                    )
                    guidance_scale = gr.Slider(
                        label="Guidance Scale",
                        minimum=0.0,
                        maximum=5.0,
                        value=2.0,
                        step=0.5,
                        info="Higher = more accurate to constraints"
                    )
                    seed = gr.Number(
                        label="Random Seed",
                        value=-1,
                        precision=0,
                        info="-1 = random, fixed number for reproducibility"
                    )

                    # Solve button
                    solve_btn = gr.Button("🚀 Solve Maze", variant="primary", size="lg")

            # Results
            gr.Markdown("### 🎯 Solution")
            with gr.Row():
                with gr.Column():
                    solution_output = gr.Image(
                        label="Solution",
                        height=300,
                        show_label=True
                    )
                with gr.Column():
                    status_output = gr.Textbox(
                        label="Status",
                        interactive=False,
                        lines=2
                    )
                    metrics_output = gr.Textbox(
                        label="Metrics",
                        interactive=False,
                        lines=4
                    )

            # Instructions
            gr.Markdown("""
            ### 📖 How to Use
            1. **Load Model**: Enter the path to a trained checkpoint and click "Load Model"
            2. **Draw Maze**:
               - Use black to draw walls
               - Click green button then click once to place start
               - Click red button then click once to place end
            3. **Adjust Parameters**: Modify DDIM steps and guidance scale as needed
            4. **Solve**: Click "Solve Maze" to generate a solution
            5. **View Results**: The solution will be shown in blue overlay

            ### 💡 Tips
            - **DDIM Steps**: Start with 20-50 steps for good balance of speed/quality
            - **Guidance Scale**: 2.0 works well for most mazes
            - **Seed**: Use the same seed for reproducible results
            - **Maze Size**: Works best with 32x32 pixel mazes

            ### 🎯 Expected Performance
            - **Validity Rate**: ~95% of solutions should be valid
            - **Solve Time**: <1 second on modern GPU
            - **Path Quality**: Near-optimal paths with minimal detours
            """)

            # Event handlers
            def update_brush_color(color):
                return gr.Sketchpad(brush_color=color)

            load_btn.click(
                fn=self.load_solver,
                inputs=[checkpoint_input],
                outputs=[model_status]
            )

            black_btn.click(
                fn=lambda: gr.Sketchpad(brush_color="#000000"),
                outputs=[maze_input]
            )

            green_btn.click(
                fn=lambda: gr.Sketchpad(brush_color="#00ff00"),
                outputs=[maze_input]
            )

            red_btn.click(
                fn=lambda: gr.Sketchpad(brush_color="#ff0000"),
                outputs=[maze_input]
            )

            clear_btn.click(
                fn=lambda: self.create_empty_maze(),
                outputs=[maze_input]
            )

            def load_sample(image):
                if image is not None:
                    # Convert gallery image to sketchpad format
                    return image
                return gr.Sketchpad()

            sample_gallery.select(
                fn=load_sample,
                outputs=[maze_input]
            )

            solve_btn.click(
                fn=self.solve_maze,
                inputs=[maze_input, ddim_steps, guidance_scale, seed],
                outputs=[solution_output, status_output, metrics_output]
            )

        print(f"Launching demo on port {port}...")
        demo.launch(
            share=share,
            server_port=port,
            show_error=True,
            show_tips=True
        )


def main():
    """Main function to launch the demo."""
    import argparse

    parser = argparse.ArgumentParser(description="Launch maze diffusion demo")
    parser.add_argument("--checkpoint", type=str, help="Path to model checkpoint")
    parser.add_argument("--share", action="store_true", help="Create public link")
    parser.add_argument("--port", type=int, default=7860, help="Port to run on")
    args = parser.parse_args()

    # Create and launch demo
    demo = MazeDemo(args.checkpoint)
    demo.launch(share=args.share, port=args.port)


if __name__ == "__main__":
    main()