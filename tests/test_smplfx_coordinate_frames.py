"""Regression tests for SMPLFX export coordinate-frame handling."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
import pytest

if TYPE_CHECKING:
    import torch
else:
    torch = pytest.importorskip("torch")

from sltk.extraction.smplfx_fitting import SMPLFXFitter


def _mock_params() -> dict[str, torch.Tensor]:
    """Build minimal parameter payload used by the exporter."""
    return {
        "transl": torch.randn(2, 3),
        "global_orient": torch.randn(2, 1, 3, 3),
        "body_pose": torch.randn(2, 21, 3, 3),
        "betas": torch.randn(1, 10),
    }


def _install_fake_utils_module(
    monkeypatch: pytest.MonkeyPatch,
    fake_get_smplx_out,
) -> None:
    """Inject a lightweight ``utils_smplx`` module used by the exporter."""
    fake_module = ModuleType("sltk.extraction.smplfx_deps.utils_smplx")
    setattr(fake_module, "getSMPLXOut", fake_get_smplx_out)
    monkeypatch.setitem(
        sys.modules,
        "sltk.extraction.smplfx_deps.utils_smplx",
        fake_module,
    )


def test_save_keypoints_uses_body_centred_features(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """H5 export stays camera-space while location features use body-centred params."""
    calls: list[dict[str, Any]] = []

    def fake_get_smplx_out(
        smplx_kwargs: dict,
        device: str,
        params: dict,
        BS: int = 512,
        run_with_verts: bool = True,
    ) -> tuple[dict[str, torch.Tensor], object]:
        del smplx_kwargs, device, BS
        calls.append(
            {
                "run_with_verts": run_with_verts,
                "keys": set(params.keys()),
            }
        )
        # Both passes now use run_with_verts=False; return joints only.
        return ({"joints": torch.full((2, 127, 3), 7.0 if "transl" in params else 3.0)}, object())

    _install_fake_utils_module(monkeypatch, fake_get_smplx_out)

    h5_path = tmp_path / "body_smplfx.h5"
    SMPLFXFitter._save_keypoints_h5(
        smplx_kwargs={"dummy": 1},
        smplx_params=_mock_params(),
        others={},
        output_path=h5_path,
        device="cpu",
    )

    # Two getSMPLXOut calls: first camera-space (no verts), then body-centred (with verts)
    assert len(calls) == 2
    assert calls[0]["run_with_verts"] is False
    assert calls[1]["run_with_verts"] is False
    # Camera-space call uses full params (including transl / global_orient)
    assert {"transl", "global_orient"}.issubset(calls[0]["keys"])
    # Body-centred call strips transl and global_orient
    assert "transl" not in calls[1]["keys"]
    assert "global_orient" not in calls[1]["keys"]

    assert h5_path.exists()
    with h5py.File(str(h5_path), "r") as hf:
        # v2 schema: keypoints_3d shape is (T, D, J, 3) = (2, 1, 127, 3)
        kp3d = hf["keypoints_3d"][:]
        assert kp3d.shape == (2, 1, 127, 3)
        np.testing.assert_allclose(kp3d, 7.0)

        # location_features: joints-only (T, 127, 3), body-centred
        assert "location_features" in hf
        loc = hf["location_features"][:]
        assert loc.shape == (2, 127, 3)
        np.testing.assert_allclose(loc, 3.0)


def test_save_keypoints_still_writes_h5_when_body_centred_export_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Failure in body-centred vertex pass should not break camera-space H5 output."""

    call_count = 0

    def fake_get_smplx_out(
        smplx_kwargs: dict,
        device: str,
        params: dict,
        BS: int = 512,
        run_with_verts: bool = True,
    ) -> tuple[dict[str, torch.Tensor], object]:
        nonlocal call_count
        del smplx_kwargs, device, BS
        call_count += 1
        if call_count == 2:
            raise RuntimeError("body-centred pass failed")
        return ({"joints": torch.full((2, 127, 3), 11.0)}, object())

    _install_fake_utils_module(monkeypatch, fake_get_smplx_out)

    h5_path = tmp_path / "body_smplfx.h5"
    SMPLFXFitter._save_keypoints_h5(
        smplx_kwargs={"dummy": 1},
        smplx_params=_mock_params(),
        others={},
        output_path=h5_path,
        device="cpu",
    )

    assert call_count == 2
    assert h5_path.exists()
    with h5py.File(str(h5_path), "r") as hf:
        # Camera-space joints still written despite body-centred pass failing
        kp3d = hf["keypoints_3d"][:]
        assert kp3d.shape == (2, 1, 127, 3)
        np.testing.assert_allclose(kp3d, 11.0)
        # location_features absent when second pass raises
        assert "location_features" not in hf
