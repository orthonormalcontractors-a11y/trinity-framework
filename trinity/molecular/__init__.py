"""Molecular design and therapeutic targeting using OTR framework."""

from trinity.molecular.mutation_hotspots import MutationHotspotDetector, HotspotScorer, TargetRegionSelector
from trinity.molecular.molecule_tensors import MoleculeTensor, SmallMoleculeTensor, PeptideTensor, IsotopeCarrierTensor
from trinity.molecular.interaction_tensors import InteractionTensor, BindingScoreCalculator, BindingProjection
from trinity.molecular.molecular_design import MolecularDesigner, MoleculeRotator, AlignmentOptimizer, EffectivenessEvaluator
from trinity.molecular.temporal_optimization import TemporalPredictor, ReactivityRotator, TimingOptimizer
from trinity.molecular.optimization_pipeline import MolecularDesignPipeline
from trinity.molecular.therapeutic_strategies import CrossLinkerDesigner, IsotopeCarrierDesigner, StrategySelector, SafetyEvaluator
from trinity.molecular.skeletal_generator import SkeletalMoleculeGenerator, SkeletalDesignPipeline
from trinity.molecular.structure_generation import SMILESGenerator, StructureBuilder, FeatureToAtomMapper
from trinity.molecular.structure_visualization import MolecularDrawer, StructureRenderer, CoordinateGenerator
from trinity.molecular.otr_structure_generation import OTRRingGenerator, RingProjection
from trinity.molecular.otr_functional_groups import OTRFunctionalGroupAttacher, FunctionalGroupRotation
from trinity.molecular.otr_sidechains import OTRSideChainGenerator, EsterLinkageRotation
from trinity.molecular.chemical_visualization import ChemicalStructureDrawer
from trinity.molecular.otr_structure_optimization import OTRStructureOptimizer
from trinity.molecular.quantum_support import (
    MolecularOrbitalCalculator,
    QMOTRValidator,
    QMEnhancedFunctionalGroup,
    FunctionalGroupTrainingData,
)
from trinity.molecular.iupac_naming import IUPACNameGenerator
from trinity.molecular.qm_functional_groups import (
    QMOTRFunctionalGroupAttacher,
    ComplexFunctionalGroupLibrary,
)

__all__ = [
    # Mutation hotspots
    "MutationHotspotDetector",
    "HotspotScorer",
    "TargetRegionSelector",
    # Molecule tensors
    "MoleculeTensor",
    "SmallMoleculeTensor",
    "PeptideTensor",
    "IsotopeCarrierTensor",
    # Interaction tensors
    "InteractionTensor",
    "BindingScoreCalculator",
    "BindingProjection",
    # Molecular design
    "MolecularDesigner",
    "MoleculeRotator",
    "AlignmentOptimizer",
    "EffectivenessEvaluator",
    # Temporal optimization
    "TemporalPredictor",
    "ReactivityRotator",
    "TimingOptimizer",
    # Pipeline
    "MolecularDesignPipeline",
    # Therapeutic strategies
    "CrossLinkerDesigner",
    "IsotopeCarrierDesigner",
    "StrategySelector",
    "SafetyEvaluator",
    # Skeletal molecule generation
    "SkeletalMoleculeGenerator",
    "SkeletalDesignPipeline",
    # Structure generation and visualization
    "SMILESGenerator",
    "StructureBuilder",
    "FeatureToAtomMapper",
    "MolecularDrawer",
    "StructureRenderer",
    "CoordinateGenerator",
    # OTR-based complex structure generation
    "OTRRingGenerator",
    "RingProjection",
    "OTRFunctionalGroupAttacher",
    "FunctionalGroupRotation",
    "OTRSideChainGenerator",
    "EsterLinkageRotation",
    "ChemicalStructureDrawer",
    "OTRStructureOptimizer",
    # Quantum mechanical support for OTR
    "MolecularOrbitalCalculator",
    "QMOTRValidator",
    "QMEnhancedFunctionalGroup",
    "FunctionalGroupTrainingData",
    "QMOTRFunctionalGroupAttacher",
    "ComplexFunctionalGroupLibrary",
    # IUPAC naming
    "IUPACNameGenerator",
]

