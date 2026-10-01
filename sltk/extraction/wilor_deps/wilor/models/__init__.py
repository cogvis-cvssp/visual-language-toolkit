from .discriminator import Discriminator
from .mano_wrapper import MANO
from .wilor import WiLoR


def load_wilor(checkpoint_path, cfg_path, config_only=False):
    from pathlib import Path

    from wilor.configs import get_config

    print("Loading ", checkpoint_path)
    model_cfg = get_config(cfg_path, update_cachedir=True)

    # Override some config values, to crop bbox correctly
    if ("vit" in model_cfg.MODEL.BACKBONE.TYPE) and ("BBOX_SHAPE" not in model_cfg.MODEL):

        model_cfg.defrost()
        assert (
            model_cfg.MODEL.IMAGE_SIZE == 256
        ), f"MODEL.IMAGE_SIZE ({model_cfg.MODEL.IMAGE_SIZE}) should be 256 for ViT backbone"
        model_cfg.MODEL.BBOX_SHAPE = [192, 256]
        model_cfg.freeze()

    # Update config to be compatible with demo
    if "PRETRAINED_WEIGHTS" in model_cfg.MODEL.BACKBONE:
        model_cfg.defrost()
        model_cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS")
        model_cfg.freeze()

        # Update config to be compatible with demo

    if "DATA_DIR" in model_cfg.MANO:
        import os

        # Resolve mano data path relative to checkpoint (bundled weights)
        # Use absolute() to preserve symlink behavior, not resolve()
        checkpoint_dir = Path(checkpoint_path).absolute().parent
        # Canonical layout: body_models/mano/ (sibling of the wilor/ checkpoint
        # dir).  Legacy layout: wilor/mano_data/ (next to the checkpoint).
        _weights_root = checkpoint_dir.parent
        _bundled_weights = Path(__file__).parent.parent.parent.parent / "weights"
        mano_data_dir = _weights_root / "body_models" / "mano"

        # Fallback paths in order of preference:
        #   1. SLTK_MANO_DIR env var (user-provided; download from https://mano.is.tue.mpg.de)
        #   2. canonical body_models/mano/ (next to the checkpoint's parent)
        #   3. legacy wilor/mano_data/ (next to the checkpoint)
        #   4. SLTK weight cache (~/.cache/sltk/weights/body_models/mano/ then legacy)
        #   5. bundled sltk/weights/{body_models/mano,wilor/mano_data}/
        #   6. current working directory mano_data/
        _env_mano = os.environ.get("SLTK_MANO_DIR")
        _cache_root = Path.home() / ".cache" / "sltk" / "weights"
        fallback_paths = [
            Path(_env_mano) if _env_mano else None,
            mano_data_dir,
            checkpoint_dir / "mano_data",
            _cache_root / "body_models" / "mano",
            _cache_root / "wilor" / "mano_data",
            _bundled_weights / "body_models" / "mano",
            _bundled_weights / "wilor" / "mano_data",
            Path("./mano_data"),
        ]
        fallback_paths = [p for p in fallback_paths if p is not None]

        # Require the gated model file (MANO_RIGHT.pkl) to be present, not just
        # a dir that exists: body_models/mano/ may hold only the non-gated
        # extras (mano_mean_params.npz / selected_hand_ver.npy) that
        # auto-download, in which case the MANO wrapper would otherwise fail
        # later with a cryptic 'Path ... does not exist!' assert from smplx.
        for candidate in fallback_paths:
            if (candidate / "MANO_RIGHT.pkl").exists():
                mano_data_dir = candidate
                break
        else:
            raise FileNotFoundError(
                "MANO model files (MANO_LEFT.pkl, MANO_RIGHT.pkl) not found. "
                "The MANO hand model is license-gated and cannot be "
                "auto-downloaded.\n"
                "\n"
                "To download:\n"
                "  1. Register and sign in at https://mano.is.tue.mpg.de\n"
                "  2. Download 'Models & Code' and extract MANO_LEFT.pkl and "
                "MANO_RIGHT.pkl\n"
                f"  3. Place both files in: {_cache_root / 'body_models' / 'mano'}\n"
                "     (or set SLTK_MANO_DIR=/path/to/dir containing the .pkl files)\n"
                "\n"
                "The non-gated extras (mano_mean_params.npz, selected_hand_ver.npy) "
                "download automatically; only the two .pkl models need this manual step."
            )

        mano_data_str = str(mano_data_dir) + "/"
        mean_params_path = str(mano_data_dir / "mano_mean_params.npz")

        model_cfg.defrost()
        model_cfg.MANO.DATA_DIR = mano_data_str
        model_cfg.MANO.MODEL_PATH = mano_data_str
        model_cfg.MANO.MEAN_PARAMS = mean_params_path
        model_cfg.freeze()

    if config_only:
        return model_cfg
    model = WiLoR.load_from_checkpoint(checkpoint_path, strict=False, cfg=model_cfg)
    return model, model_cfg
