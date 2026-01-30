"""Head models for SignRep."""

from vltk.embedding.signrep_models.heads.dict_head import (
    MLP,
    PermuteLayer,
    ProjectionModel,
)

__all__ = ["MLP", "PermuteLayer", "ProjectionModel"]
