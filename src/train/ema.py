"""
Exponential Moving Average (EMA) for model weights.

EMA provides more stable sampling by maintaining a moving average
of model parameters during training. This reduces noise and improves
generation quality.
"""

import copy
from typing import Any

import torch
import torch.nn as nn


class EMA:
    """
    Exponential Moving Average for model parameters.

    Maintains a shadow copy of model parameters with exponential decay.
    The EMA model is used for evaluation and sampling while the original
    model continues training.
    """

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.999,
        min_decay: float = 0.0,
        update_after_step: int = 0,
        device: torch.device = None
    ):
        """
        Initialize EMA.

        Args:
            model: Model to track
            decay: EMA decay rate (higher = more smoothing)
            min_decay: Minimum decay rate
            update_after_step: Start EMA updates after this many steps
            device: Device for EMA parameters
        """
        self.model = model
        self.decay = decay
        self.min_decay = min_decay
        self.update_after_step = update_after_step
        self.device = device or next(model.parameters()).device

        # Create shadow copy of model
        self.shadow_model = copy.deepcopy(model)
        self.shadow_model.to(self.device)
        self.shadow_model.eval()

        # Track number of updates
        self.step = 0

        # Initial sync
        self.copy_to_shadow_model()

    @torch.no_grad()
    def copy_to_shadow_model(self):
        """Copy current model parameters to shadow model."""
        for shadow_param, param in zip(
            self.shadow_model.parameters(), self.model.parameters()
        ):
            shadow_param.data.copy_(param.data)

    @torch.no_grad()
    def update(self, model: nn.Module = None):
        """
        Update EMA parameters.

        Args:
            model: Model to update from (uses self.model if None)
        """
        if model is None:
            model = self.model

        self.step += 1

        # Don't update for first few steps
        if self.step < self.update_after_step:
            return

        # Compute current decay rate
        decay = self.get_decay()

        # Update shadow parameters
        for shadow_param, param in zip(
            self.shadow_model.parameters(), model.parameters()
        ):
            if param.requires_grad:
                # EMA update: shadow = decay * shadow + (1 - decay) * param
                shadow_param.data.mul_(decay).add_(param.data, alpha=1 - decay)

    def get_decay(self) -> float:
        """Get current decay rate."""
        if self.step < self.update_after_step:
            return 0.0

        # Linearly increase from min_decay to decay over first 10000 steps
        if self.step < 10000:
            step_ratio = self.step / 10000
            return self.min_decay + step_ratio * (self.decay - self.min_decay)

        return self.decay

    @torch.no_grad()
    def apply_shadow(self) -> nn.Module:
        """
        Apply shadow model parameters to the original model.

        Returns:
            Original model with shadow parameters applied
        """
        for param, shadow_param in zip(
            self.model.parameters(), self.shadow_model.parameters()
        ):
            param.data.copy_(shadow_param.data)
        return self.model

    @torch.no_grad()
    def store(self) -> dict:
        """Store current model parameters."""
        store_dict = {}
        for name, param in self.model.named_parameters():
            store_dict[name] = param.data.clone()
        return store_dict

    @torch.no_grad()
    def restore(self, stored_params: dict):
        """Restore model parameters from stored dict."""
        for name, param in self.model.named_parameters():
            if name in stored_params:
                param.data.copy_(stored_params[name])

    def state_dict(self) -> dict:
        """Get EMA state dict for checkpointing."""
        return {
            'step': self.step,
            'shadow_model_state_dict': self.shadow_model.state_dict(),
            'decay': self.decay,
            'min_decay': self.min_decay,
            'update_after_step': self.update_after_step,
        }

    def load_state_dict(self, state_dict: dict):
        """Load EMA state dict from checkpoint."""
        self.step = state_dict['step']
        self.shadow_model.load_state_dict(state_dict['shadow_model_state_dict'])
        self.decay = state_dict.get('decay', self.decay)
        self.min_decay = state_dict.get('min_decay', self.min_decay)
        self.update_after_step = state_dict.get('update_after_step', self.update_after_step)

    def __call__(self, *args, **kwargs) -> Any:
        """Make EMA callable like the original model."""
        return self.shadow_model(*args, **kwargs)


def test_ema():
    """Test EMA implementation."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Create a simple model
    model = nn.Sequential(
        nn.Linear(10, 5),
        nn.ReLU(),
        nn.Linear(5, 1)
    ).to(device)

    # Create EMA
    ema = EMA(model, decay=0.9, device=device)

    print(f"Initial EMA step: {ema.step}")
    print(f"Initial decay: {ema.get_decay():.3f}")

    # Test parameter copying
    original_param = next(model.parameters()).clone()
    ema_param = next(ema.shadow_model.parameters()).clone()

    assert torch.allclose(original_param, ema_param), "Parameters should be equal initially"
    print("✓ Initial parameter copy successful")

    # Simulate training step
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    x = torch.randn(4, 10, device=device)
    y = torch.randn(4, 1, device=device)

    optimizer.zero_grad()
    pred = model(x)
    loss = nn.MSELoss()(pred, y)
    loss.backward()
    optimizer.step()

    # Update EMA
    ema.update()

    print(f"After update - EMA step: {ema.step}")
    print(f"After update - decay: {ema.get_decay():.3f}")

    # Check that parameters are different
    updated_original = next(model.parameters()).clone()
    updated_ema = next(ema.shadow_model.parameters()).clone()

    assert not torch.allclose(updated_original, updated_ema), "Parameters should differ after update"
    print("✓ EMA update successful")

    # Test state dict
    state_dict = ema.state_dict()
    ema2 = EMA(model, decay=0.9, device=device)
    ema2.load_state_dict(state_dict)

    assert ema2.step == ema.step, "Step should be restored"
    print("✓ State dict save/load successful")

    # Test shadow model application
    ema.apply_shadow()
    restored_param = next(model.parameters()).clone()
    assert torch.allclose(restored_param, updated_ema), "Shadow parameters should be applied"
    print("✓ Shadow model application successful")

    print("\nEMA test completed successfully!")


if __name__ == "__main__":
    test_ema()