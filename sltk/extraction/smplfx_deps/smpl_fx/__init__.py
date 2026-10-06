"""SMPL-FX body model on top of the official `smplx` package (model files from MPI, see body_models)."""

from smplx import SMPL, SMPLH, FLAMELayer, MANOLayer, SMPLHLayer, SMPLLayer, SMPLXLayer, build_layer
from smplx.utils import FLAMEOutput, MANOOutput, SMPLHOutput, SMPLOutput, SMPLXOutput

from .body_configs import (
    BodyModelConfig,
    BodyModelType,
    SubBodyModelConfig,
    get_body_model_from_config,
)
from .body_models import FLAME, MANO, SMPLFX, SMPLX, create
from .metrics import DTW_JPE, JPE
