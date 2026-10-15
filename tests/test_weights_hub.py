"""Tests for weight resolution and HuggingFace Hub auto-download system."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


class TestWeightRegistries:
    """Test that all weight registries are consistent."""

    def test_all_model_files_have_sizes(self):
        from sltk.weights.hub import MODEL_FILES, MODEL_SIZES_MB

        for model in MODEL_FILES:
            assert model in MODEL_SIZES_MB, f"{model} missing from MODEL_SIZES_MB"

    def test_all_model_files_have_env_vars(self):
        from sltk.weights.hub import MODEL_ENV_VARS, MODEL_FILES

        for model in MODEL_FILES:
            assert model in MODEL_ENV_VARS, f"{model} missing from MODEL_ENV_VARS"

    def test_weight_to_model_maps_to_valid_models(self):
        from sltk.weights.hub import MODEL_FILES, WEIGHT_TO_MODEL

        for weight_name, model in WEIGHT_TO_MODEL.items():
            assert model in MODEL_FILES, (
                f"WEIGHT_TO_MODEL['{weight_name}'] = '{model}' " f"but '{model}' not in MODEL_FILES"
            )

    def test_weight_paths_relative_consistent_with_hub(self):
        """Every entry in WEIGHT_PATHS_RELATIVE that is in WEIGHT_TO_MODEL
        should have its relative path present in the corresponding MODEL_FILES list."""
        from sltk.extraction.weights import WEIGHT_PATHS_RELATIVE
        from sltk.weights.hub import MODEL_FILES, WEIGHT_TO_MODEL

        for name, rel_path in WEIGHT_PATHS_RELATIVE.items():
            model = WEIGHT_TO_MODEL.get(name)
            if model is None:
                continue  # Not all weights are auto-downloadable
            assert rel_path in MODEL_FILES[model], (
                f"WEIGHT_PATHS_RELATIVE['{name}'] = '{rel_path}' " f"not in MODEL_FILES['{model}']"
            )

    def test_teaser_in_all_registries(self):
        """Verify teaser is fully registered across all weight system dicts."""
        from sltk.extraction.weights import ENV_OVERRIDES, WEIGHT_PATHS_RELATIVE
        from sltk.weights.hub import (
            MODEL_ENV_VARS,
            MODEL_FILES,
            MODEL_SIZES_MB,
            WEIGHT_TO_MODEL,
        )

        # Hub registries
        assert "teaser" in MODEL_FILES
        assert "teaser/Teaser.pt" in MODEL_FILES["teaser"]
        # HF-mirrored FLAME assets that TEASER needs are in the teaser group.
        assert "body_models/flame/neck_rings.json" in MODEL_FILES["teaser"]
        assert "body_models/flame/flame_static_embedding.pkl" in MODEL_FILES["teaser"]
        # The portal-sourced FLAME assets are NOT in the teaser group.
        assert not any("eyelid" in f for f in MODEL_FILES["teaser"])
        assert not any("landmark_embedding" in f for f in MODEL_FILES["teaser"])
        assert "teaser" in MODEL_SIZES_MB
        assert MODEL_SIZES_MB["teaser"] == 520.0
        assert "teaser" in MODEL_ENV_VARS
        assert MODEL_ENV_VARS["teaser"] == "SLTK_TEASER_CHECKPOINT"
        assert "teaser_checkpoint" in WEIGHT_TO_MODEL
        assert WEIGHT_TO_MODEL["teaser_checkpoint"] == "teaser"

        # weights.py registries
        assert "teaser_checkpoint" in WEIGHT_PATHS_RELATIVE
        assert WEIGHT_PATHS_RELATIVE["teaser_checkpoint"] == "teaser/Teaser.pt"
        assert "teaser_checkpoint" in ENV_OVERRIDES
        assert ENV_OVERRIDES["teaser_checkpoint"] == "SLTK_TEASER_CHECKPOINT"

    def test_ipn_in_all_registries(self):
        """Verify the Index Proposal Network (ipn) is fully registered."""
        from sltk.extraction.weights import ENV_OVERRIDES, WEIGHT_PATHS_RELATIVE
        from sltk.weights.hub import (
            MODEL_ENV_VARS,
            MODEL_FILES,
            MODEL_SIZES_MB,
            WEIGHT_TO_MODEL,
        )

        # Hub registries
        assert "ipn" in MODEL_FILES
        assert "ipn/ipn-b/config.json" in MODEL_FILES["ipn"]
        assert "ipn/ipn-b/model.safetensors" in MODEL_FILES["ipn"]
        assert "ipn/ipn-m/config.json" in MODEL_FILES["ipn"]
        assert "ipn/ipn-m/model.safetensors" in MODEL_FILES["ipn"]
        assert "ipn" in MODEL_SIZES_MB
        assert "ipn" in MODEL_ENV_VARS
        assert MODEL_ENV_VARS["ipn"] == "SLTK_IPN_DIR"
        for name in ("ipn_b_config", "ipn_b_weights", "ipn_m_config", "ipn_m_weights"):
            assert WEIGHT_TO_MODEL[name] == "ipn"

        # weights.py registries
        assert WEIGHT_PATHS_RELATIVE["ipn_b_config"] == "ipn/ipn-b/config.json"
        assert WEIGHT_PATHS_RELATIVE["ipn_b_weights"] == "ipn/ipn-b/model.safetensors"
        assert WEIGHT_PATHS_RELATIVE["ipn_m_config"] == "ipn/ipn-m/config.json"
        assert WEIGHT_PATHS_RELATIVE["ipn_m_weights"] == "ipn/ipn-m/model.safetensors"
        # One folder-level override; no per-file ones (a model is a config + weights pair).
        assert ENV_OVERRIDES["ipn"] == "SLTK_IPN_DIR"
        assert not any(k.startswith("ipn_") for k in ENV_OVERRIDES)

    def test_resolve_index_weights_dir_via_sltk_ipn_dir(self, tmp_path, monkeypatch):
        """sltk.indexing.base.resolve_index_weights_dir honours SLTK_IPN_DIR."""
        from sltk.indexing.base import resolve_index_weights_dir

        b_dir = tmp_path / "ipn-b"
        b_dir.mkdir()
        (b_dir / "config.json").write_text("{}")
        (b_dir / "model.safetensors").write_bytes(b"")
        monkeypatch.setenv("SLTK_IPN_DIR", str(tmp_path))

        assert resolve_index_weights_dir("bsl") == b_dir

    def test_resolve_index_weights_dir_incomplete_sltk_ipn_dir_raises(self, tmp_path, monkeypatch):
        from sltk.indexing.base import resolve_index_weights_dir

        (tmp_path / "ipn-b").mkdir()
        (tmp_path / "ipn-b" / "config.json").write_text("{}")
        monkeypatch.setenv("SLTK_IPN_DIR", str(tmp_path))

        with pytest.raises(FileNotFoundError, match="missing model.safetensors"):
            resolve_index_weights_dir("bsl")

    def test_resolve_index_weights_dir_repairs_partial_cache(self, tmp_path, monkeypatch):
        """A cache holding only config.json (interrupted download) fetches the weights file."""
        from sltk.indexing.base import resolve_index_weights_dir
        from sltk.weights import hub

        monkeypatch.delenv("SLTK_IPN_DIR", raising=False)
        monkeypatch.setenv("SLTK_WEIGHTS_DIR", str(tmp_path))
        monkeypatch.setattr(hub, "_DEFAULT_CACHE_DIR", tmp_path)
        b_dir = tmp_path / "ipn" / "ipn-b"
        b_dir.mkdir(parents=True)
        (b_dir / "config.json").write_text("{}")

        downloaded = []

        def fake_ensure_weights(model):
            downloaded.append(model)
            (b_dir / "model.safetensors").write_bytes(b"")
            return {
                "ipn/ipn-b/config.json": b_dir / "config.json",
                "ipn/ipn-b/model.safetensors": b_dir / "model.safetensors",
            }

        monkeypatch.setattr(hub, "ensure_weights", fake_ensure_weights)

        assert resolve_index_weights_dir("bsl") == b_dir
        assert downloaded == ["ipn"]

    def test_resolve_index_weights_dir_unknown_language_raises(self):
        from sltk.indexing.base import resolve_index_weights_dir

        with pytest.raises(ValueError, match="transfers poorly"):
            resolve_index_weights_dir("asl")

    def test_resolve_index_weights_dir_explicit_override(self, tmp_path):
        from sltk.indexing.base import resolve_index_weights_dir

        (tmp_path / "config.json").write_text("{}")
        (tmp_path / "model.safetensors").write_bytes(b"")
        assert resolve_index_weights_dir("bsl", weights_dir=tmp_path) == tmp_path

    def test_signseek_in_all_registries(self):
        """Verify the SignSeek pose embedder is fully registered."""
        from sltk.extraction.weights import (
            ENV_OVERRIDES,
            WEIGHT_DESCRIPTIONS,
            WEIGHT_PATHS_RELATIVE,
        )
        from sltk.weights.hub import (
            MODEL_ENV_VARS,
            MODEL_FILES,
            MODEL_SIZES_MB,
            WEIGHT_TO_MODEL,
        )

        folder = "signseek/signseek-agcn-rtm"
        assert MODEL_FILES["signseek"] == [f"{folder}/config.json", f"{folder}/model.safetensors"]
        assert MODEL_SIZES_MB["signseek"] == 40.0
        assert MODEL_ENV_VARS["signseek"] == "SLTK_SIGNSEEK_DIR"
        for name in ("signseek_config", "signseek_weights"):
            assert WEIGHT_TO_MODEL[name] == "signseek"
            assert name in WEIGHT_DESCRIPTIONS
        assert WEIGHT_PATHS_RELATIVE["signseek_config"] == f"{folder}/config.json"
        assert WEIGHT_PATHS_RELATIVE["signseek_weights"] == f"{folder}/model.safetensors"
        # One folder-level override; no per-file ones (a model is a config + weights pair).
        assert ENV_OVERRIDES["signseek"] == "SLTK_SIGNSEEK_DIR"
        assert not any(k.startswith("signseek_") for k in ENV_OVERRIDES)

    def test_resolve_signseek_weights_dir_via_sltk_signseek_dir(self, tmp_path, monkeypatch):
        from sltk.embedding.signseek.weights import resolve_signseek_weights_dir

        (tmp_path / "config.json").write_text("{}")
        (tmp_path / "model.safetensors").write_bytes(b"")
        monkeypatch.setenv("SLTK_SIGNSEEK_DIR", str(tmp_path))

        assert resolve_signseek_weights_dir() == tmp_path

    def test_resolve_signseek_weights_dir_incomplete_folder_raises(self, tmp_path, monkeypatch):
        from sltk.embedding.signseek.weights import resolve_signseek_weights_dir

        (tmp_path / "config.json").write_text("{}")
        monkeypatch.setenv("SLTK_SIGNSEEK_DIR", str(tmp_path))
        with pytest.raises(FileNotFoundError, match="missing model.safetensors"):
            resolve_signseek_weights_dir()

    def test_resolve_signseek_weights_dir_explicit_override_wins(self, tmp_path, monkeypatch):
        from sltk.embedding.signseek.weights import resolve_signseek_weights_dir

        monkeypatch.setenv("SLTK_SIGNSEEK_DIR", str(tmp_path / "env"))  # would be incomplete
        (tmp_path / "config.json").write_text("{}")
        (tmp_path / "model.safetensors").write_bytes(b"")
        assert resolve_signseek_weights_dir(tmp_path) == tmp_path
        with pytest.raises(FileNotFoundError, match="weights_dir"):
            resolve_signseek_weights_dir(tmp_path / "elsewhere")

    def test_resolve_signseek_weights_dir_repairs_partial_cache(self, tmp_path, monkeypatch):
        """A cache holding only config.json (interrupted download) fetches the weights file."""
        from sltk.embedding.signseek.weights import resolve_signseek_weights_dir
        from sltk.weights import hub

        monkeypatch.delenv("SLTK_SIGNSEEK_DIR", raising=False)
        monkeypatch.setenv("SLTK_WEIGHTS_DIR", str(tmp_path))
        monkeypatch.setattr(hub, "_DEFAULT_CACHE_DIR", tmp_path)
        folder = tmp_path / "signseek" / "signseek-agcn-rtm"
        folder.mkdir(parents=True)
        (folder / "config.json").write_text("{}")

        downloaded = []

        def fake_ensure_weights(model):
            downloaded.append(model)
            (folder / "model.safetensors").write_bytes(b"")
            return {
                "signseek/signseek-agcn-rtm/config.json": folder / "config.json",
                "signseek/signseek-agcn-rtm/model.safetensors": folder / "model.safetensors",
            }

        monkeypatch.setattr(hub, "ensure_weights", fake_ensure_weights)

        assert resolve_signseek_weights_dir() == folder
        assert downloaded == ["signseek"]

    def test_resolve_signseek_weights_dir_not_found_advertises_working_overrides(
        self, tmp_path, monkeypatch
    ):
        """The error names SLTK_SIGNSEEK_DIR, weights_dir and SLTK_AUTO_DOWNLOAD, all of
        which are honoured."""
        from sltk.embedding.signseek.weights import resolve_signseek_weights_dir
        from sltk.weights import hub

        monkeypatch.delenv("SLTK_SIGNSEEK_DIR", raising=False)
        monkeypatch.setenv("SLTK_WEIGHTS_DIR", str(tmp_path))
        monkeypatch.setattr(hub, "_DEFAULT_CACHE_DIR", tmp_path)

        def declined(model):
            raise RuntimeError("declined")

        monkeypatch.setattr(hub, "ensure_weights", declined)

        with pytest.raises(FileNotFoundError) as err:
            resolve_signseek_weights_dir()
        message = str(err.value)
        assert "SLTK_SIGNSEEK_DIR" in message and "weights_dir" in message
        assert "convert_signseek_checkpoint.py" in message
        assert "SLTK_AUTO_DOWNLOAD" in message


class TestGetWeightPath:
    """Tests for the get_weight_path resolution chain."""

    def test_custom_path_takes_priority(self, tmp_path):
        from sltk.extraction.weights import get_weight_path

        custom = tmp_path / "custom_model.pt"
        custom.touch()

        result = get_weight_path("teaser_checkpoint", custom_path=str(custom))
        assert result == custom

    def test_custom_path_nonexistent_falls_through(self, tmp_path):
        from sltk.extraction.weights import get_weight_path

        result = get_weight_path(
            "teaser_checkpoint",
            custom_path=str(tmp_path / "nonexistent.pt"),
        )
        # Should not return the nonexistent custom path
        assert result is None or result != tmp_path / "nonexistent.pt"

    def test_env_var_override(self, tmp_path, monkeypatch):
        from sltk.extraction.weights import get_weight_path

        env_model = tmp_path / "env_teaser.pt"
        env_model.touch()
        monkeypatch.setenv("SLTK_TEASER_CHECKPOINT", str(env_model))

        result = get_weight_path("teaser_checkpoint")
        assert result == env_model

    def test_env_var_nonexistent_falls_through(self, monkeypatch):
        from sltk.extraction.weights import get_weight_path

        monkeypatch.setenv("SLTK_TEASER_CHECKPOINT", "/nonexistent/Teaser.pt")

        # Should not return the nonexistent env path — falls through
        result = get_weight_path("teaser_checkpoint")
        if result is not None:
            assert result.exists()

    def test_cached_path_found(self, tmp_path, monkeypatch):
        """If weight exists in HF cache dir, return it without downloading."""
        from sltk.extraction.weights import get_weight_path

        # Point cache dir to tmp_path and create the file at its correct subpath.
        monkeypatch.setattr("sltk.weights.hub.get_cache_dir", lambda: tmp_path)
        cached = tmp_path / "teaser" / "Teaser.pt"
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.touch()

        # Clear env var so it doesn't interfere
        monkeypatch.delenv("SLTK_TEASER_CHECKPOINT", raising=False)

        result = get_weight_path("teaser_checkpoint")
        assert result is not None
        assert result == cached

    @pytest.fixture(autouse=True)
    def _reset_migration_guard(self):
        """Clear the per-process migration guard so each test migrates fresh."""
        import sltk.extraction.weights as w

        w._migrated_roots.clear()
        yield
        w._migrated_roots.clear()

    def test_legacy_cache_layout_migrates_file(self, tmp_path, monkeypatch):
        """A file in the pre-body_models/ layout is moved into the new layout."""
        from sltk.extraction.weights import get_weight_path

        monkeypatch.setattr("sltk.weights.hub.get_cache_dir", lambda: tmp_path)
        monkeypatch.setattr("sltk.weights.hub._DEFAULT_CACHE_DIR", tmp_path)
        monkeypatch.delenv("SLTK_SMPLFX_FLAME_MASKS", raising=False)

        # The new body_models/flame/FLAME_masks.pkl is absent, but the old
        # teaser/flame_assets/FLAME_masks.pkl still exists in the cache.
        legacy = tmp_path / "teaser" / "flame_assets" / "FLAME_masks.pkl"
        legacy.parent.mkdir(parents=True, exist_ok=True)
        legacy.write_bytes(b"masks")

        new = tmp_path / "body_models" / "flame" / "FLAME_masks.pkl"

        result = get_weight_path("smplfx_flame_masks")
        assert result == new
        assert new.exists()
        assert new.read_bytes() == b"masks"
        # The legacy file was moved, not copied.
        assert not legacy.exists()

    def test_flame_group_migrated_together(self, tmp_path, monkeypatch):
        """The whole FLAME asset group moves together, not one file at a time.

        Resolving a single FLAME file must not leave the FLAME dir half-migrated
        (which previously broke _resolve_flame_assets — generic_model.pkl left
        behind in the legacy dir).
        """
        from sltk.extraction.weights import get_weight_path

        monkeypatch.setattr("sltk.weights.hub.get_cache_dir", lambda: tmp_path)
        monkeypatch.setattr("sltk.weights.hub._DEFAULT_CACHE_DIR", tmp_path)
        monkeypatch.delenv("SLTK_SMPLFX_FLAME_MASKS", raising=False)

        legacy_dir = tmp_path / "teaser" / "flame_assets"
        legacy_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("FLAME_masks.pkl", "generic_model.pkl", "landmark_embedding.npy"):
            (legacy_dir / fname).write_bytes(fname.encode())

        # Resolving just the masks file triggers a full-group migration.
        get_weight_path("smplfx_flame_masks")

        new_dir = tmp_path / "body_models" / "flame"
        assert (new_dir / "FLAME_masks.pkl").exists()
        assert (new_dir / "generic_model.pkl").exists()
        assert (new_dir / "landmark_embedding.npy").exists()
        # Legacy dir emptied and pruned.
        assert not legacy_dir.exists()

    def test_migration_preserves_existing_new_file(self, tmp_path, monkeypatch):
        """Migration never clobbers a file already present in the new layout."""
        from sltk.extraction.weights import migrate_legacy_weights_cache

        monkeypatch.setattr("sltk.weights.hub.get_cache_dir", lambda: tmp_path)
        monkeypatch.setattr("sltk.weights.hub._DEFAULT_CACHE_DIR", tmp_path)

        legacy = tmp_path / "teaser" / "flame_assets" / "FLAME_masks.pkl"
        legacy.parent.mkdir(parents=True, exist_ok=True)
        legacy.write_bytes(b"legacy")
        new = tmp_path / "body_models" / "flame" / "FLAME_masks.pkl"
        new.parent.mkdir(parents=True, exist_ok=True)
        new.write_bytes(b"new")

        migrate_legacy_weights_cache()

        assert new.read_bytes() == b"new"  # untouched
        assert legacy.exists()  # left in place (destination already present)

    def test_smplx_adjacent_assets_replicated(self, tmp_path, monkeypatch):
        """J14/vmask are copied to body_models/ root for the external smplx lib.

        The external smplx lib resolves these as <models_root>/<NAME> (one level
        above the smplx/ dir). Their canonical homes differ (J14 in smplx/, vmask
        in shared/); migration copies both to the root without disturbing them.
        """
        from sltk.extraction.weights import migrate_legacy_weights_cache

        monkeypatch.setattr("sltk.weights.hub.get_cache_dir", lambda: tmp_path)
        monkeypatch.setattr("sltk.weights.hub._DEFAULT_CACHE_DIR", tmp_path)

        bm = tmp_path / "body_models"
        (bm / "smplx").mkdir(parents=True, exist_ok=True)
        (bm / "smplx" / "SMPLX_NEUTRAL.npz").touch()
        (bm / "smplx" / "SMPLX_to_J14.pkl").write_bytes(b"j14")  # canonical: smplx/
        shared = bm / "shared"
        shared.mkdir(parents=True, exist_ok=True)
        (shared / "smplx_vert_segmentation.json").write_bytes(b"{}")  # canonical: shared/

        migrate_legacy_weights_cache()

        # Replicated one level above smplx/ (where the external lib looks).
        assert (bm / "SMPLX_to_J14.pkl").read_bytes() == b"j14"
        assert (bm / "smplx_vert_segmentation.json").read_bytes() == b"{}"
        # Canonical copies remain where their consumers expect them.
        assert (bm / "smplx" / "SMPLX_to_J14.pkl").exists()
        assert (shared / "smplx_vert_segmentation.json").exists()

    def test_incomplete_new_dir_does_not_shadow_stranded_files(self, tmp_path, monkeypatch):
        """A partial body_models/shared must not block migrating stranded files.

        Reproduces the EHM failure: body_models/shared/ already exists (holding
        only some files) so resolving 'shared_assets_dir' used to return it
        immediately without migrating, leaving SMPL-X__FLAME_vertex_ids.npy
        stranded in nlf/. Eager migration must move it into shared/.
        """
        from sltk.extraction.weights import get_weight_path

        monkeypatch.setattr("sltk.weights.hub.get_cache_dir", lambda: tmp_path)
        monkeypatch.setattr("sltk.weights.hub._DEFAULT_CACHE_DIR", tmp_path)
        monkeypatch.delenv("SLTK_SHARED_ASSETS_DIR", raising=False)

        # New-layout smplx model present; shared dir exists but is incomplete.
        (tmp_path / "body_models" / "smplx").mkdir(parents=True, exist_ok=True)
        (tmp_path / "body_models" / "smplx" / "SMPLX_NEUTRAL.npz").touch()
        shared = tmp_path / "body_models" / "shared"
        shared.mkdir(parents=True, exist_ok=True)
        (shared / "FLAME_masks.pkl").touch()  # unrelated file already there
        # The correspondence file is still stranded in the old nlf/ location.
        stranded = tmp_path / "nlf" / "SMPL-X__FLAME_vertex_ids.npy"
        stranded.parent.mkdir(parents=True, exist_ok=True)
        stranded.write_bytes(b"corr")

        shared_dir = get_weight_path("shared_assets_dir")
        assert shared_dir == shared
        # Eager migration relocated the stranded file into the (existing) shared dir.
        assert (shared / "SMPL-X__FLAME_vertex_ids.npy").read_bytes() == b"corr"
        assert not stranded.exists()

    def test_legacy_mano_directory_migrated(self, tmp_path, monkeypatch):
        """The dedicated wilor/mano_data dir is merged into body_models/mano."""
        from sltk.extraction.weights import get_weight_path

        monkeypatch.setattr("sltk.weights.hub.get_cache_dir", lambda: tmp_path)
        monkeypatch.setattr("sltk.weights.hub._DEFAULT_CACHE_DIR", tmp_path)
        monkeypatch.delenv("SLTK_MANO_DIR", raising=False)

        legacy = tmp_path / "wilor" / "mano_data"
        legacy.mkdir(parents=True, exist_ok=True)
        (legacy / "MANO_LEFT.pkl").touch()

        new_dir = tmp_path / "body_models" / "mano"
        result = get_weight_path("wilor_mano_dir")
        assert result == new_dir
        assert (new_dir / "MANO_LEFT.pkl").exists()
        assert not legacy.exists()

    def test_new_layout_preferred_over_legacy(self, tmp_path, monkeypatch):
        """When both layouts exist, the new body_models/ path wins."""
        from sltk.extraction.weights import get_weight_path

        monkeypatch.setattr("sltk.weights.hub.get_cache_dir", lambda: tmp_path)
        monkeypatch.setattr("sltk.weights.hub._DEFAULT_CACHE_DIR", tmp_path)
        monkeypatch.delenv("SLTK_SMPLFX_FLAME_MASKS", raising=False)

        new = tmp_path / "body_models" / "flame" / "FLAME_masks.pkl"
        new.parent.mkdir(parents=True, exist_ok=True)
        new.touch()
        legacy = tmp_path / "teaser" / "flame_assets" / "FLAME_masks.pkl"
        legacy.parent.mkdir(parents=True, exist_ok=True)
        legacy.touch()

        result = get_weight_path("smplfx_flame_masks")
        assert result == new

    def test_legacy_fallback_none_for_unchanged_weight(self, tmp_path, monkeypatch):
        """Weights whose layout never moved have no legacy fallback."""
        from sltk.extraction.weights import _resolve_legacy_cache_path

        monkeypatch.setattr("sltk.weights.hub.get_cache_dir", lambda: tmp_path)
        assert _resolve_legacy_cache_path("wilor_checkpoint") is None
        assert _resolve_legacy_cache_path("unknown_weight") is None


class TestEnsureWeights:
    """Tests for the ensure_weights download function."""

    def test_unknown_model_raises(self):
        from sltk.weights.hub import ensure_weights

        with pytest.raises(ValueError, match="Unknown model"):
            ensure_weights("nonexistent_model")

    def test_all_cached_returns_immediately(self, tmp_path, monkeypatch):
        from sltk.weights.hub import MODEL_FILES, ensure_weights

        monkeypatch.setattr("sltk.weights.hub.get_cache_dir", lambda: tmp_path)

        # Create all teaser files so ensure_weights finds them cached and returns immediately.
        for rel in MODEL_FILES["teaser"]:
            p = tmp_path / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"fake weights")

        paths = ensure_weights("teaser")
        assert "teaser/Teaser.pt" in paths
        assert paths["teaser/Teaser.pt"] == tmp_path / "teaser" / "Teaser.pt"

    @patch("sltk.weights.hub._prompt_download", return_value=False)
    def test_declined_download_raises(self, mock_prompt, tmp_path, monkeypatch):
        from sltk.weights.hub import ensure_weights

        monkeypatch.setattr("sltk.weights.hub.get_cache_dir", lambda: tmp_path)
        monkeypatch.delenv("SLTK_AUTO_DOWNLOAD", raising=False)

        with pytest.raises(RuntimeError, match="Download declined"):
            ensure_weights("teaser", confirm=True)

    @patch("sltk.weights.hub._should_auto_download", return_value=True)
    def test_auto_download_skips_prompt(self, mock_auto, tmp_path, monkeypatch):
        from sltk.weights.hub import MODEL_FILES, ensure_weights

        monkeypatch.setattr("sltk.weights.hub.get_cache_dir", lambda: tmp_path)

        mock_hf_download = MagicMock(return_value=str(tmp_path / "teaser" / "Teaser.pt"))
        with patch("sltk.weights.hub.hf_hub_download", mock_hf_download, create=True):
            with patch.dict(
                "sys.modules",
                {"huggingface_hub": MagicMock(hf_hub_download=mock_hf_download)},
            ):
                ensure_weights("teaser", confirm=True)

        # One call per missing file in MODEL_FILES["teaser"]
        assert mock_hf_download.call_count == len(MODEL_FILES["teaser"])
        filenames = [
            c.kwargs.get("filename") or c[1].get("filename")
            for c in mock_hf_download.call_args_list
        ]
        assert "teaser/Teaser.pt" in filenames

    def test_confirm_false_skips_prompt(self, tmp_path, monkeypatch):
        from sltk.weights.hub import MODEL_FILES, ensure_weights

        monkeypatch.setattr("sltk.weights.hub.get_cache_dir", lambda: tmp_path)
        monkeypatch.delenv("SLTK_AUTO_DOWNLOAD", raising=False)

        mock_hf_download = MagicMock(return_value=str(tmp_path / "teaser" / "Teaser.pt"))

        with patch.dict(
            "sys.modules",
            {"huggingface_hub": MagicMock(hf_hub_download=mock_hf_download)},
        ):
            ensure_weights("teaser", confirm=False)

        # One call per missing file in MODEL_FILES["teaser"] — no prompt was shown
        assert mock_hf_download.call_count == len(MODEL_FILES["teaser"])

    def test_prompt_download_shows_teaser_info(self, monkeypatch):
        """Verify _prompt_download displays correct teaser info."""
        from io import StringIO

        from sltk.weights.hub import _prompt_download

        stderr = StringIO()
        monkeypatch.setattr("sys.stderr", stderr)
        # Simulate non-interactive (no TTY)
        monkeypatch.setattr("sys.stdin", MagicMock(isatty=lambda: False))

        result = _prompt_download("teaser")

        assert result is False  # Non-interactive declines
        output = stderr.getvalue()
        assert "TEASER" in output
        assert "520 MB" in output
        assert "SLTK_TEASER_CHECKPOINT" in output
        assert "cogvis-cvssp/vltk" in output


class TestEnsureWeightByName:
    """Tests for ensure_weight_by_name integration."""

    def test_unknown_name_returns_none(self):
        from sltk.weights.hub import ensure_weight_by_name

        result = ensure_weight_by_name("totally_unknown_weight")
        assert result is None

    def test_teaser_checkpoint_resolves(self, tmp_path, monkeypatch):
        from sltk.weights.hub import MODEL_FILES, ensure_weight_by_name

        monkeypatch.setattr("sltk.weights.hub.get_cache_dir", lambda: tmp_path)
        # Populate all teaser files so ensure_weights finds them all cached
        # and returns immediately without triggering a download prompt.
        for rel in MODEL_FILES["teaser"]:
            p = tmp_path / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"fake")

        result = ensure_weight_by_name("teaser_checkpoint")
        assert result == tmp_path / "teaser" / "Teaser.pt"
