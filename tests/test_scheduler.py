"""
Unit tests for diffusion scheduler.

Tests:
- Schedule properties (monotonicity, bounds)
- Forward diffusion correctness
- Posterior sampling
- DDIM coefficients
"""

import pytest
import torch
import numpy as np

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.diffusion.scheduler import LinearSchedule, CosineSchedule, DiffusionScheduler


class TestLinearSchedule:
    """Test linear noise schedule."""

    def test_initialization(self):
        """Test schedule initialization."""
        schedule = LinearSchedule(num_timesteps=100)
        assert schedule.num_timesteps == 100
        assert schedule.betas.shape == (100,)
        assert schedule.alphas.shape == (100,)
        assert schedule.alpha_bars.shape == (100,)

    def test_schedule_bounds(self):
        """Test that schedule values are in correct bounds."""
        schedule = LinearSchedule(num_timesteps=1000)

        # Betas should be in [0, 1]
        assert torch.all(schedule.betas >= 0)
        assert torch.all(schedule.betas <= 1)

        # Alphas should be in [0, 1]
        assert torch.all(schedule.alphas >= 0)
        assert torch.all(schedule.alphas <= 1)

        # Alpha bars should be monotonic decreasing
        assert torch.all(schedule.alpha_bars[:-1] >= schedule.alpha_bars[1:])

        # First alpha bar should be 1.0
        assert torch.allclose(schedule.alpha_bars[0], torch.tensor(1.0))

        # Last alpha bar should be close to 0
        assert schedule.alpha_bars[-1] < 0.01

    def test_forward_diffusion(self):
        """Test forward diffusion process."""
        schedule = LinearSchedule(num_timesteps=100)

        # Create test data
        x0 = torch.randn(2, 3, 8, 8)
        noise = torch.randn_like(x0)
        timesteps = torch.tensor([10, 50])

        # Forward diffusion
        x_t = schedule.add_noise(x0, noise, timesteps)

        # Check shapes
        assert x_t.shape == x0.shape

        # Check that forward diffusion is correct
        sqrt_alpha_bars = schedule.sqrt_alpha_bars[timesteps]
        sqrt_one_minus_alpha_bars = schedule.sqrt_one_minus_alpha_bars[timesteps]

        sqrt_alpha_bars = sqrt_alpha_bars.view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_bars = sqrt_one_minus_alpha_bars.view(-1, 1, 1, 1)

        expected = sqrt_alpha_bars * x0 + sqrt_one_minus_alpha_bars * noise
        assert torch.allclose(x_t, expected, atol=1e-6)


class TestCosineSchedule:
    """Test cosine noise schedule."""

    def test_initialization(self):
        """Test cosine schedule initialization."""
        schedule = CosineSchedule(num_timesteps=100)
        assert schedule.num_timesteps == 100
        assert schedule.alpha_bars.shape == (100,)

    def test_schedule_properties(self):
        """Test cosine schedule properties."""
        schedule = CosineSchedule(num_timesteps=1000)

        # Alpha bars should be monotonic decreasing
        assert torch.all(schedule.alpha_bars[:-1] >= schedule.alpha_bars[1:])

        # First alpha bar should be 1.0
        assert torch.allclose(schedule.alpha_bars[0], torch.tensor(1.0))

        # Last alpha bar should be small but not zero
        assert schedule.alpha_bars[-1] > 0
        assert schedule.alpha_bars[-1] < 0.01

    def test_cosine_vs_linear(self):
        """Test that cosine schedule differs from linear."""
        linear = LinearSchedule(num_timesteps=100)
        cosine = CosineSchedule(num_timesteps=100)

        # They should be different
        assert not torch.allclose(linear.alpha_bars, cosine.alpha_bars, atol=1e-6)

        # Cosine should generally have higher alpha bars (less noise) early on
        early_ratio = cosine.alpha_bars[10] / linear.alpha_bars[10]
        assert early_ratio > 1.0  # Cosine preserves more signal early


class TestDiffusionScheduler:
    """Test main diffusion scheduler."""

    @pytest.fixture
    def linear_scheduler(self):
        """Create linear scheduler for testing."""
        return DiffusionScheduler("linear", num_timesteps=100)

    @pytest.fixture
    def cosine_scheduler(self):
        """Create cosine scheduler for testing."""
        return DiffusionScheduler("cosine", num_timesteps=100)

    def test_initialization(self, linear_scheduler, cosine_scheduler):
        """Test scheduler initialization."""
        assert linear_scheduler.schedule_type == "linear"
        assert cosine_scheduler.schedule_type == "cosine"
        assert linear_scheduler.num_timesteps == 100
        assert cosine_scheduler.num_timesteps == 100

    def test_forward_diffusion_batch(self, linear_scheduler):
        """Test forward diffusion with batch."""
        batch_size = 4
        x0 = torch.randn(batch_size, 1, 16, 16)
        noise = torch.randn_like(x0)
        timesteps = torch.randint(0, 100, (batch_size,))

        x_t = linear_scheduler.add_noise(x0, noise, timesteps)

        assert x_t.shape == x0.shape

        # Test each timestep individually
        for i in range(batch_size):
            t = timesteps[i]
            sqrt_alpha_bar = linear_scheduler.schedule.sqrt_alpha_bars[t]
            sqrt_one_minus_alpha_bar = linear_scheduler.schedule.sqrt_one_minus_alpha_bars[t]

            expected = sqrt_alpha_bar * x0[i] + sqrt_one_minus_alpha_bar * noise[i]
            assert torch.allclose(x_t[i], expected, atol=1e-6)

    def test_loss_weights(self, linear_scheduler):
        """Test loss weight computation."""
        timesteps = torch.tensor([0, 10, 50, 90])
        weights = linear_scheduler.get_loss_weights(timesteps)

        # Weights should be in [0, 1]
        assert torch.all(weights >= 0)
        assert torch.all(weights <= 1)

        # Should be monotonic (higher t = lower weight)
        assert weights[0] > weights[1] > weights[2] > weights[3]

    def test_posterior_sampling(self, linear_scheduler):
        """Test posterior sampling."""
        batch_size = 2
        x_t = torch.randn(batch_size, 1, 8, 8)
        x0_pred = torch.randn_like(x_t)
        t = torch.tensor([50, 90])

        x_prev = linear_scheduler.sample_posterior(x_t, x0_pred, t)

        # Check shape
        assert x_prev.shape == x_t.shape

        # For t=0, should return x0_pred (no noise)
        t0 = torch.tensor([0])
        x_prev_t0 = linear_scheduler.sample_posterior(x_t[:1], x0_pred[:1], t0)
        assert torch.allclose(x_prev_t0, x0_pred[:1], atol=1e-6)

    def test_ddim_coefficients(self, linear_scheduler):
        """Test DDIM coefficient computation."""
        t = torch.tensor([80])
        t_prev = torch.tensor([20])
        eta = 0.0

        alpha_t, alpha_t_prev, sigma, c1, c2 = linear_scheduler.get_ddim_coefficients(t, t_prev, eta)

        # Check shapes and ranges
        assert alpha_t.shape == (1,)
        assert alpha_t_prev.shape == (1,)
        assert sigma.shape == (1,)

        # Alpha values should be in [0, 1]
        assert 0 <= alpha_t.item() <= 1
        assert 0 <= alpha_t_prev.item() <= 1

        # For deterministic sampling (eta=0), sigma should be 0
        assert sigma.item() == 0

        # Alpha_t_prev should be greater than alpha_t (going backwards in time)
        assert alpha_t_prev.item() > alpha_t.item()

    def test_ddim_deterministic(self, linear_scheduler):
        """Test DDIM deterministic sampling consistency."""
        x_t = torch.randn(1, 1, 8, 8)
        eps_pred = torch.randn_like(x_t)
        t = torch.tensor([50])
        t_prev = torch.tensor([20])
        eta = 0.0  # Deterministic

        # Sample twice with same seed should give same result
        torch.manual_seed(42)
        x_prev1 = linear_scheduler.sample_posterior(x_t, eps_pred, t)

        torch.manual_seed(42)
        x_prev2 = linear_scheduler.sample_posterior(x_t, eps_pred, t)

        assert torch.allclose(x_prev1, x_prev2, atol=1e-6)


class TestSchedulerIntegration:
    """Integration tests for scheduler components."""

    def test_end_to_end_diffusion(self):
        """Test complete forward and reverse process."""
        # Create scheduler
        scheduler = DiffusionScheduler("cosine", num_timesteps=10)

        # Original data
        x0 = torch.randn(1, 1, 4, 4)

        # Forward diffusion
        noise = torch.randn_like(x0)
        t = torch.tensor([5])
        x_t = scheduler.add_noise(x0, noise, t)

        # Reverse process (simple noise prediction)
        # In practice, this would be from a trained model
        eps_pred = noise  # Perfect prediction for test

        # Sample posterior
        x_prev = scheduler.sample_posterior(x_t, eps_pred, t)

        # Should be closer to x0 than x_t was
        prev_distance = (x_prev - x0).abs().mean()
        t_distance = (x_t - x0).abs().mean()

        assert prev_distance < t_distance

    def test_schedule_consistency(self):
        """Test that different schedules are internally consistent."""
        num_timesteps = 100

        # Create schedules
        linear = DiffusionScheduler("linear", num_timesteps)
        cosine = DiffusionScheduler("cosine", num_timesteps)

        # Test that both can process the same inputs
        x0 = torch.randn(4, 1, 8, 8)
        noise = torch.randn_like(x0)
        timesteps = torch.randint(0, num_timesteps, (4,))

        x_t_linear = linear.add_noise(x0, noise, timesteps)
        x_t_cosine = cosine.add_noise(x0, noise, timesteps)

        # Should have same shape
        assert x_t_linear.shape == x_t_cosine.shape

        # But different values (except for t=0 and t=T)
        for i in range(4):
            t = timesteps[i]
            if t > 0 and t < num_timesteps - 1:
                assert not torch.allclose(x_t_linear[i], x_t_cosine[i], atol=1e-6)


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])