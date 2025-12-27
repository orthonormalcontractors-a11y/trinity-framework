"""
Trinity Framework: OTR-based computational framework for sequence-structure-intervention modeling.

This framework models the relationship between genetic sequences, protein structures,
and pathological perturbations using Orthogonal Tensor Rotation (OTR) theory.
"""

__version__ = "0.1.0"

from trinity.core.geometry import SequenceSpace, StructureSpace
from trinity.core.operators import (
    RotationOperator,
    OrthogonalRotation,
    NearOrthogonalRotation,
    NonUnitaryRotation,
)
from trinity.core.projections import FoldingProjection
from trinity.core.alignment import AlignmentMetric

# Genetic-specific modules
try:
    from trinity.genetics import (
        GeneTensor,
        GenerationalOTRRotation,
        MutationLikelihood,
        SuperfieldRepresentation,
    )
    _genetics_available = True
except ImportError:
    _genetics_available = False

__all__ = [
    "SequenceSpace",
    "StructureSpace",
    "RotationOperator",
    "OrthogonalRotation",
    "NearOrthogonalRotation",
    "NonUnitaryRotation",
    "FoldingProjection",
    "AlignmentMetric",
]

if _genetics_available:
    __all__.extend([
        "GeneTensor",
        "GenerationalOTRRotation",
        "MutationLikelihood",
        "SuperfieldRepresentation",
    ])

