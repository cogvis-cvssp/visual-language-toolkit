"""Collection of dataclasses used to build body models, being expanded as needed to work with other codebases."""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Optional, Union
import warnings



class BodyModelType(Enum):
    """Enumeration of supported body model types."""
    SMPL = "SMPL"
    SMPLH = "SMPLH"
    SMPLX = "SMPLX"
    SMPLFX = "SMPLFX"
    MANO = "MANO"
    FLAME = "FLAME"



@dataclass
class SubBodyModelConfig:
    """Configuration for creating a body model. Leaving fields blank will use defaults from the model class."""
    model_type: BodyModelType
    model_path: Optional[Union[str, Path]] = None 
    num_betas: Optional[int] = None
    gender: Optional[str] = None
    ext: Optional[str] = None
    v_mask_path: Optional[str] = None
    use_face_contour: Optional[bool] = False
    extra_kwargs: Mapping[str, Any] = field(default_factory=dict)

    # MANO Specific
    is_rhand: Optional[bool] = True
    use_pca: Optional[bool] = False
    flat_hand_mean: Optional[bool] = True

    # FLAME Specific
    num_expression_coeffs: Optional[int] = None
    use_eyelids: Optional[bool] = True
    add_teeth: Optional[bool] = True

    # SMPLFX Specific
    neck_blend: Optional[str] = None  # None: SMPLFX's default
    corr_fname: Optional[str] = None

    def __post__init__(self):

        if self.model_path is None:
            warnings.warn(
                f"Model path not specified for {self.model_type}. Assuming this will be given before initiating model."
            )
        if isinstance(self.model_type, str):
            self.model_type = BodyModelType(self.model_type.upper())
    
            
        if self.model_type == BodyModelType.SMPLFX and (self.flame_config is None or self.corr_fname is None):
            raise ValueError("flame_config must be provided for SMPLFX model type.")

    def to_kwargs(self) -> dict:
        """Convert the dataclass to a dictionary of keyword arguments for model creation."""
        kwargs = self.__dict__.copy()
        kwargs.pop("model_type") 
        kwargs.pop("extra_kwargs")
        if self.extra_kwargs:
            kwargs.update(self.extra_kwargs)
        # Remove None values to use defaults in model creation
        kwargs = {k: v for k, v in kwargs.items() if v is not None}
        return kwargs

@dataclass
class BodyModelConfig:
    # Main configureation for 3DMM
    main: SubBodyModelConfig
    # Used only in SMPLFX do provide full FLAME config in addition to main
    extra: Optional[SubBodyModelConfig] = None

def get_body_model_from_config(config: BodyModelConfig, model_path: Optional[Union[str, Path]] = None) -> SMPLFX.SMPL:
    """Create a body model instance from a BodyModelConfig dataclass, using the appropriate SMPLFX class."""
    from . import body_models as SMPLFX

    main_config = config.main
    if isinstance(main_config.model_type, str):
        main_config.model_type = BodyModelType(main_config.model_type.upper())
    if main_config.model_type == BodyModelType.MANO:
        model = SMPLFX.MANO
    elif main_config.model_type == BodyModelType.FLAME:
        model = SMPLFX.FLAME
    elif main_config.model_type == BodyModelType.SMPL:
        raise NotImplementedError("SMPL model not implemented in this function. Use SMPLH or SMPLX instead.")
        model = SMPLFX.SMPL
    elif main_config.model_type == BodyModelType.SMPLX:
        model = SMPLFX.SMPLX
    elif main_config.model_type == BodyModelType.SMPLFX:
        model = SMPLFX.SMPLFX
    else:
        raise ValueError(f"Unsupported body model type: {main_config.model_type}")
    if not hasattr(model, "from_config"):
        raise NotImplementedError(f"The model class {model} does not have a from_config method.")

    return model.from_config(config, model_path)

if __name__ == "__main__":
    # Example usage
    config = BodyModelConfig(
        model_type=BodyModelType.MANO,
        model_path="path/to/mano",
        num_betas=10
    )
    print(config.to_kwargs())