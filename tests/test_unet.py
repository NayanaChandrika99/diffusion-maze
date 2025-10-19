"""
Unit tests for U-Net model.

Tests:
- Model architecture
- Forward pass shapes
- Time embedding
- Skip connections
"""

import pytest
import torch
import torch.nn as nn

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.models.unet import UNet, SinusoidalTimeEmbedding


class TestSinusoidalTimeEmbedding:
    """Test sinusoidal time embedding."""

    def test_embedding_shape(self):
        """Test embedding output shape."""
        embedding_dim = 128
        time_emb = SinusoidalTimeEmbedding(embedding_dim)

        # Test different batch sizes
        for batch_size in [1, 4, 8]:
            t = torch.randint(0, 1000, (batch_size,))
            emb = time_emb(t)

            assert emb.shape == (batch_size, embedding_dim)

    def test_embedding_uniqueness(self):
        """Test that different timesteps produce different embeddings."""
        embedding_dim = 128
        time_emb = SinusoidalTimeEmbedding(embedding_dim)

        t1 = torch.tensor([0])
        t2 = torch.tensor([500])
        t3 = torch.tensor([999])

        emb1 = time_emb(t1)
        emb2 = time_emb(t2)
        emb3 = time_emb(t3)

        # Should be different
        assert not torch.allclose(emb1, emb2, atol=1e-6)
        assert not torch.allclose(emb2, emb3, atol=1e-6)
        assert not torch.allclose(emb1, emb3, atol=1e-6)

    def test_embedding_deterministic(self):
        """Test that same timestep produces same embedding."""
        embedding_dim = 128
        time_emb = SinusoidalTimeEmbedding(embedding_dim)

        t = torch.tensor([42])

        emb1 = time_emb(t)
        emb2 = time_emb(t)

        assert torch.allclose(emb1, emb2, atol=1e-6)

    def test_embedding_range(self):
        """Test that embedding values are in reasonable range."""
        embedding_dim = 128
        time_emb = SinusoidalTimeEmbedding(embedding_dim)

        t = torch.randint(0, 1000, (100,))
        emb = time_emb(t)

        # Should be roughly in [-1, 1] range
        assert torch.all(emb >= -1.5)
        assert torch.all(emb <= 1.5)


class TestUNet:
    """Test U-Net model."""

    @pytest.fixture
    def small_unet(self):
        """Create small U-Net for testing."""
        return UNet(
            in_channels=4,
            out_channels=1,
            model_dim=32,
            time_dim=32,
            num_levels=2
        )

    @pytest.fixture
    def full_unet(self):
        """Create full-sized U-Net for testing."""
        return UNet(
            in_channels=4,
            out_channels=1,
            model_dim=128,
            time_dim=128,
            num_levels=3
        )

    def test_model_initialization(self, small_unet, full_unet):
        """Test model initialization."""
        # Small model
        assert small_unet.model_dim == 32
        assert small_unet.time_dim == 32
        assert small_unet.num_levels == 2

        # Full model
        assert full_unet.model_dim == 128
        assert full_unet.time_dim == 128
        assert full_unet.num_levels == 3

        # Check that model has parameters
        assert sum(p.numel() for p in small_unet.parameters()) > 0
        assert sum(p.numel() for p in full_unet.parameters()) > 0

        # Full model should have more parameters
        small_params = sum(p.numel() for p in small_unet.parameters())
        full_params = sum(p.numel() for p in full_unet.parameters())
        assert full_params > small_params

    def test_forward_pass_shapes(self, small_unet):
        """Test forward pass output shapes."""
        batch_size = 4
        height, width = 32, 32
        in_channels = 4

        # Create input
        x = torch.randn(batch_size, in_channels, height, width)
        t = torch.randint(0, 1000, (batch_size,))

        # Forward pass
        output = small_unet(x, t)

        # Check output shape
        assert output.shape == (batch_size, 1, height, width)

    def test_different_input_sizes(self, small_unet):
        """Test model with different input sizes."""
        batch_size = 2

        for size in [16, 32, 64]:
            x = torch.randn(batch_size, 4, size, size)
            t = torch.randint(0, 1000, (batch_size,))

            output = small_unet(x, t)

            # Should preserve spatial dimensions
            assert output.shape == (batch_size, 1, size, size)

    def test_time_embedding_integration(self, small_unet):
        """Test that time embedding affects output."""
        batch_size = 2
        x = torch.randn(batch_size, 4, 32, 32)

        # Different timesteps should produce different outputs
        t1 = torch.tensor([0, 0])
        t2 = torch.tensor([999, 999])

        with torch.no_grad():
            output1 = small_unet(x, t1)
            output2 = small_unet(x, t2)

        # Should be different
        assert not torch.allclose(output1, output2, atol=1e-6)

    def test_deterministic_forward(self, small_unet):
        """Test that forward pass is deterministic."""
        batch_size = 2
        x = torch.randn(batch_size, 4, 32, 32)
        t = torch.tensor([100, 200])

        # Set model to eval mode
        small_unet.eval()

        with torch.no_grad():
            output1 = small_unet(x, t)
            output2 = small_unet(x, t)

        # Should be identical
        assert torch.allclose(output1, output2, atol=1e-6)

    def test_gradient_flow(self, small_unet):
        """Test that gradients flow properly."""
        batch_size = 2
        x = torch.randn(batch_size, 4, 32, 32, requires_grad=True)
        t = torch.tensor([100, 200])
        target = torch.randn(batch_size, 1, 32, 32)

        # Forward pass
        output = small_unet(x, t)
        loss = nn.MSELoss()(output, target)

        # Backward pass
        loss.backward()

        # Check that input has gradients
        assert x.grad is not None
        assert torch.all(x.grad != 0)

        # Check that model parameters have gradients
        for param in small_unet.parameters():
            if param.requires_grad:
                assert param.grad is not None
                assert torch.all(param.grad != 0)

    def test_skip_connections(self, small_unet):
        """Test that skip connections are working (simplified test)."""
        # This is a simplified test - in practice, skip connections
        # are hard to test directly without accessing intermediate layers

        batch_size = 2
        x = torch.randn(batch_size, 4, 32, 32)
        t = torch.tensor([100, 200])

        with torch.no_grad():
            output = small_unet(x, t)

        # Output should depend on input in a spatially-varying way
        # (skip connections preserve spatial information)
        assert output.std() > 0.01  # Should have variation

    def test_model_device_compatibility(self, small_unet):
        """Test model works on different devices."""
        x = torch.randn(2, 4, 32, 32)
        t = torch.tensor([100, 200])

        # CPU
        small_unet_cpu = small_unet.to('cpu')
        output_cpu = small_unet_cpu(x.to('cpu'), t.to('cpu'))
        assert output_cpu.device.type == 'cpu'

        # CUDA if available
        if torch.cuda.is_available():
            small_unet_gpu = small_unet.to('cuda')
            output_gpu = small_unet_gpu(x.to('cuda'), t.to('cuda'))
            assert output_gpu.device.type == 'cuda'

    def test_model_with_batch_size_one(self, small_unet):
        """Test model with batch size of 1."""
        x = torch.randn(1, 4, 32, 32)
        t = torch.tensor([100])

        output = small_unet(x, t)

        assert output.shape == (1, 1, 32, 32)

    def test_model_output_range(self, small_unet):
        """Test that model output doesn't have extreme values."""
        batch_size = 4
        x = torch.randn(batch_size, 4, 32, 32)
        t = torch.randint(0, 1000, (batch_size,))

        with torch.no_grad():
            output = small_unet(x, t)

        # Should not have NaN or Inf values
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()

        # Should have reasonable magnitude (not too extreme)
        assert torch.abs(output).max() < 100  # Reasonable upper bound

    def test_parameter_count(self):
        """Test that parameter counts are reasonable."""
        small_model = UNet(4, 1, model_dim=32, time_dim=32, num_levels=2)
        medium_model = UNet(4, 1, model_dim=64, time_dim=64, num_levels=3)

        small_params = sum(p.numel() for p in small_model.parameters())
        medium_params = sum(p.numel() for p in medium_model.parameters())

        # Should have reasonable number of parameters
        assert 10000 < small_params < 1000000
        assert 100000 < medium_params < 10000000

        # Medium model should have more parameters
        assert medium_params > small_params


class TestUNetIntegration:
    """Integration tests for U-Net with diffusion components."""

    def test_unet_with_scheduler(self):
        """Test U-Net works with diffusion scheduler."""
        from src.diffusion.scheduler import DiffusionScheduler

        # Create model and scheduler
        model = UNet(4, 1, model_dim=32, time_dim=32, num_levels=2)
        scheduler = DiffusionScheduler("cosine", num_timesteps=100)

        # Create test data
        batch_size = 2
        condition = torch.randn(batch_size, 3, 32, 32)
        target = torch.randn(batch_size, 1, 32, 32)
        t = torch.randint(0, 100, (batch_size,))

        # Add noise to target
        noise = torch.randn_like(target)
        x_t = scheduler.add_noise(target, noise, t)

        # Predict noise
        model_input = torch.cat([x_t, condition], dim=1)
        noise_pred = model(model_input, t)

        # Should have correct shape
        assert noise_pred.shape == target.shape

        # Should be different from random
        assert not torch.allclose(noise_pred, torch.randn_like(noise_pred), atol=1e-6)


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])