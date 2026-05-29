"""Tests for cross-platform device detection utility."""

from __future__ import annotations

from unittest.mock import patch

import pytest

import sltk.utils.device as device_mod
from sltk.utils.device import auto_detect_device, is_cuda_device, resolve_device

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

requires_torch = pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")


@pytest.fixture(autouse=True)
def _reset_warning_flag():
    """Reset the one-time warning flag between tests."""
    device_mod._cuda_warning_shown = False
    yield
    device_mod._cuda_warning_shown = False


# Suppress the nvidia-smi subprocess call in tests that mock CUDA away
_no_nvidia = patch("sltk.utils.device._check_nvidia_gpu_without_cuda", return_value=False)


class TestAutoDetectDevice:
    """Tests for auto_detect_device()."""

    def test_returns_valid_device(self):
        result = auto_detect_device()
        # CUDA is returned in indexed form (e.g. "cuda:0") so downstream code
        # can parse the integer GPU id; cpu/mps are returned bare.
        assert result in ("cpu", "mps") or result.startswith("cuda")

    def test_returns_cpu_when_torch_missing(self):
        """When torch can't be imported, should return cpu."""
        with patch.dict("sys.modules", {"torch": None}):
            # Force re-evaluation by calling directly
            # (the function catches ImportError internally)
            from sltk.utils.device import auto_detect_device as _detect

            assert _detect() == "cpu"

    @requires_torch
    @_no_nvidia
    @patch("sltk.utils.device.os.environ.get", return_value="0")
    def test_returns_cpu_when_no_cuda_no_mps(self, _mock_env, _mock_nv):
        """When CUDA and MPS are unavailable, returns cpu."""
        with (
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.backends.mps.is_available", return_value=False),
        ):
            assert auto_detect_device() == "cpu"

    @requires_torch
    def test_returns_cuda_when_available(self):
        with patch("torch.cuda.is_available", return_value=True):
            assert auto_detect_device() == "cuda:0"

    @requires_torch
    @_no_nvidia
    def test_mps_not_used_without_env_var(self, _mock_nv):
        """MPS is opt-in via SLTK_ENABLE_MPS=1."""
        with (
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.backends.mps.is_available", return_value=True),
            patch.dict("os.environ", {}, clear=True),
        ):
            assert auto_detect_device() == "cpu"

    @requires_torch
    @_no_nvidia
    def test_mps_used_with_env_var(self, _mock_nv):
        with (
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.backends.mps.is_available", return_value=True),
            patch.dict("os.environ", {"SLTK_ENABLE_MPS": "1"}),
        ):
            assert auto_detect_device() == "mps"

    @requires_torch
    def test_warns_when_nvidia_gpu_but_no_cuda(self, caplog):
        """Should warn once if nvidia-smi finds a GPU but torch has no CUDA."""
        import logging

        with (
            patch("torch.cuda.is_available", return_value=False),
            patch("sltk.utils.device._check_nvidia_gpu_without_cuda", return_value=True),
            patch("torch.backends.mps.is_available", return_value=False),
            patch.dict("os.environ", {}, clear=True),
            caplog.at_level(logging.WARNING, logger="sltk.utils.device"),
        ):
            result = auto_detect_device()

        assert result == "cpu"
        assert "NVIDIA GPU detected but PyTorch was installed without CUDA" in caplog.text
        assert "pip install torch torchvision --index-url" in caplog.text

    @requires_torch
    def test_nvidia_warning_only_shown_once(self, caplog):
        """The nvidia-smi warning should only fire once."""
        import logging

        with (
            patch("torch.cuda.is_available", return_value=False),
            patch("sltk.utils.device._check_nvidia_gpu_without_cuda", return_value=True),
            patch("torch.backends.mps.is_available", return_value=False),
            patch.dict("os.environ", {}, clear=True),
            caplog.at_level(logging.WARNING, logger="sltk.utils.device"),
        ):
            auto_detect_device()
            auto_detect_device()

        assert caplog.text.count("NVIDIA GPU detected") == 1


class TestResolveDevice:
    """Tests for resolve_device()."""

    def test_auto_resolves(self):
        result = resolve_device("auto")
        assert result in ("cpu", "mps") or result.startswith("cuda")

    def test_explicit_cuda_passes_through(self):
        assert resolve_device("cuda:0") == "cuda:0"

    def test_explicit_cpu_passes_through(self):
        assert resolve_device("cpu") == "cpu"

    def test_explicit_mps_passes_through(self):
        assert resolve_device("mps") == "mps"


class TestIsCudaDevice:
    """Tests for is_cuda_device()."""

    def test_cuda_zero(self):
        assert is_cuda_device("cuda:0") is True

    def test_cuda_bare(self):
        assert is_cuda_device("cuda") is True

    def test_cpu(self):
        assert is_cuda_device("cpu") is False

    def test_mps(self):
        assert is_cuda_device("mps") is False

    @requires_torch
    def test_torch_device(self):
        import torch

        assert is_cuda_device(torch.device("cpu")) is False


class TestExtractionConfigDeviceResolution:
    """Test that ExtractionConfig resolves 'auto' device."""

    def test_default_resolves_auto(self):
        from sltk.extraction.base import ExtractionConfig

        config = ExtractionConfig()
        assert config.device != "auto"
        assert config.device in ("cpu", "mps") or config.device.startswith("cuda")

    def test_explicit_device_preserved(self):
        from sltk.extraction.base import ExtractionConfig

        config = ExtractionConfig(device="cpu")
        assert config.device == "cpu"
