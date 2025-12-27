"""Representation layer for sequence and structure embeddings."""

from trinity.representation.sequence_embedding import SequenceEmbedder
from trinity.representation.structure_encoding import (
    GeometricEncoder,
    GraphEncoder,
    StructureRepresentation,
)
from trinity.representation.space_mapping import SpaceMapper

__all__ = [
    "SequenceEmbedder",
    "GeometricEncoder",
    "GraphEncoder",
    "StructureRepresentation",
    "SpaceMapper",
]

