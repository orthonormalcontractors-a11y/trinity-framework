"""Genetic-specific OTR modules for gene tensor operations."""

from trinity.genetics.gene_tensors import GeneTensor, NucleotideTensor
from trinity.genetics.otr_rotations import GenerationalOTRRotation, FundamentalRotation
from trinity.genetics.mutation_projections import (
    MutationProjection,
    HiggsProjection,
    MutationLikelihood,
)
from trinity.genetics.superfield import SuperfieldRepresentation
from trinity.genetics.efficient_computation import (
    BlockDiagonalRotation,
    SparseGeneTensor,
    KroneckerRotation,
)
from trinity.genetics.fourier_analysis import TensorFourierTransform

# Molecular design and therapeutic targeting modules
from trinity.genetics.hotspot_identification import HotspotIdentifier
from trinity.genetics.molecule_tensors import MoleculeTensor as GeneticsMoleculeTensor
from trinity.genetics.interaction_tensors import DNAInteractionTensor
from trinity.genetics.binding_projections import BindingProjection
from trinity.genetics.molecular_design import MolecularDesigner
from trinity.genetics.therapeutic_strategies import CrossLinkerDesigner, IsotopeDesigner
from trinity.genetics.molecular_optimization import MolecularOptimizationPipeline
from trinity.genetics.visualization import OTRGeneAnalyzer, OTRPlotGenerator

__all__ = [
    "GeneTensor",
    "NucleotideTensor",
    "GenerationalOTRRotation",
    "FundamentalRotation",
    "MutationProjection",
    "HiggsProjection",
    "MutationLikelihood",
    "SuperfieldRepresentation",
    "BlockDiagonalRotation",
    "SparseGeneTensor",
    "KroneckerRotation",
    "TensorFourierTransform",
    # Molecular design exports
    "HotspotIdentifier",
    "GeneticsMoleculeTensor",
    "DNAInteractionTensor",
    "BindingProjection",
    "MolecularDesigner",
    "CrossLinkerDesigner",
    "IsotopeDesigner",
    "MolecularOptimizationPipeline",
    # Visualization exports
    "OTRGeneAnalyzer",
    "OTRPlotGenerator",
]

