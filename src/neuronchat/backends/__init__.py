"""Compute backend factory."""

from __future__ import annotations

from neuronchat.backends.base import ComputeBackend


def get_backend(device: str = "cpu") -> ComputeBackend:
    """Create a compute backend.

    Parameters
    ----------
    device : str
        'cpu' for NumPy backend, 'cuda' or 'cuda:N' for PyTorch GPU backend.
    """
    if device == "cpu":
        from neuronchat.backends.numpy_backend import NumpyBackend

        return NumpyBackend()
    elif device.startswith("cuda"):
        from neuronchat.backends.torch_backend import TorchBackend

        return TorchBackend(device=device)
    else:
        raise ValueError(f"Unknown device: '{device}'. Choose 'cpu' or 'cuda'.")
