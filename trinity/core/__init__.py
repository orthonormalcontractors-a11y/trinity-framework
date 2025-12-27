"""Core mathematical foundations for the Trinity framework."""

from trinity.core.geometry import SequenceSpace, StructureSpace
from trinity.core.operators import (
    RotationOperator,
    OrthogonalRotation,
    NearOrthogonalRotation,
    NonUnitaryRotation,
)
from trinity.core.projections import FoldingProjection
from trinity.core.alignment import AlignmentMetric
from trinity.core.time_evolution import TimeOrderedExponential, EvolutionOperator

__all__ = [
    "SequenceSpace",
    "StructureSpace",
    "RotationOperator",
    "OrthogonalRotation",
    "NearOrthogonalRotation",
    "NonUnitaryRotation",
    "FoldingProjection",
    "AlignmentMetric",
    "TimeOrderedExponential",
    "EvolutionOperator",
]

