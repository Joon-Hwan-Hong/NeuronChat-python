import pytest
from neuronchat.backends import get_backend
from neuronchat.backends.base import ComputeBackend


def test_cpu_backend_returns_compute_backend():
    backend = get_backend("cpu")
    assert isinstance(backend, ComputeBackend)


def test_invalid_device_raises():
    with pytest.raises(ValueError, match="Unknown device"):
        get_backend("tpu")
