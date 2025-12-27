"""
Complete optimization pipeline for molecular design.

Implements the full pipeline: mutation prediction → target selection → 
molecule generation → OTR alignment → temporal optimization → evaluation.
"""

import jax.numpy as jnp
from jax import Array
from typing import List, Dict, Optional, Tuple
import numpy as np

from trinity.genetics.gene_tensors import GeneTensor
from trinity.molecular.mutation_hotspots import MutationHotspotDetector, TargetRegionSelector
from trinity.molecular.molecule_tensors import MoleculeTensor, SmallMoleculeTensor, IsotopeCarrierTensor
from trinity.molecular.molecular_design import MolecularDesigner, EffectivenessEvaluator
from trinity.molecular.temporal_optimization import TimingOptimizer
from trinity.molecular.therapeutic_strategies import StrategySelector, SafetyEvaluator
from trinity.molecular.sparse_operators import BlockDiagonalRotation, SparseGeneTensor


class PipelineStep:
    """Individual pipeline step."""
    
    def __init__(self, name: str, function: callable):
        """
        Initialize pipeline step.
        
        Args:
            name: Step name
            function: Step function
        """
        self.name = name
        self.function = function
    
    def execute(self, *args, **kwargs):
        """Execute step."""
        return self.function(*args, **kwargs)


class MolecularDesignPipeline:
    """
    Complete molecular design pipeline.
    
    Pipeline steps:
    1. Mutation Prediction: G → Ω_f → P_H → ΔG
    2. Target Selection: Identify top-k hotspots
    3. Molecule Generation: Initialize M
    4. OTR Alignment: Rotate M → M' to maximize binding
    5. Temporal Optimization: Compute τ and rotate R_M
    6. Effectiveness Evaluation: E(M) = Σ_i ||P_bind · (Ω_M · M) · (Ω_f · G_i)||² · w_i
    """
    
    def __init__(
        self,
        use_sparse: bool = False,
        use_block_diagonal: bool = True,
    ):
        """
        Initialize pipeline.
        
        Args:
            use_sparse: Use sparse tensor operations
            use_block_diagonal: Use block-diagonal rotations
        """
        self.use_sparse = use_sparse
        self.use_block_diagonal = use_block_diagonal
        
        # Initialize components
        self.hotspot_detector = MutationHotspotDetector()
        self.target_selector = TargetRegionSelector(self.hotspot_detector)
        self.molecular_designer = MolecularDesigner()
        self.timing_optimizer = TimingOptimizer()
        self.strategy_selector = StrategySelector()
        self.safety_evaluator = SafetyEvaluator()
        
        # Block-diagonal rotation if enabled
        if use_block_diagonal:
            self.block_rotation = None  # Will be initialized per-gene
    
    def step1_mutation_prediction(
        self,
        gene_tensor: GeneTensor,
        generation: int = 1,
    ) -> Array:
        """
        Step 1: Mutation prediction.
        
        G → Ω_f → P_H → ΔG
        
        Args:
            gene_tensor: Gene tensor G
            generation: Generational cycle
            
        Returns:
            Mutation tensor ΔG
        """
        delta_g = self.hotspot_detector.detect(gene_tensor, generation)
        return delta_g
    
    def step2_target_selection(
        self,
        gene_tensor: GeneTensor,
        delta_g: Array,
        top_k: int = 10,
    ) -> List[Dict]:
        """
        Step 2: Target selection.
        
        Identify top-k hotspots.
        
        Args:
            gene_tensor: Gene tensor
            delta_g: Mutation tensor
            top_k: Number of top hotspots
            
        Returns:
            List of target regions
        """
        targets = self.target_selector.select_targets(
            gene_tensor,
            top_k=top_k,
        )
        return targets
    
    def step3_molecule_generation(
        self,
        strategy: str = "cross_linker",
        num_atoms: int = 20,
        isotope_type: Optional[str] = None,
        use_skeletal_structure: bool = True,
    ) -> MoleculeTensor:
        """
        Step 3: Molecule generation.
        
        Initialize M (small molecule, peptide, or isotope carrier).
        Uses OTR-based skeletal structure generation for complex molecules.
        
        Args:
            strategy: Strategy type ("cross_linker" or "isotope")
            num_atoms: Number of atoms
            isotope_type: Isotope type if strategy is "isotope"
            use_skeletal_structure: Use OTR-based skeletal structure generation
            
        Returns:
            Initial molecule tensor with skeletal structure
        """
        if strategy == "isotope":
            molecule = IsotopeCarrierTensor(
                num_atoms=num_atoms,
                isotope_type=isotope_type or "I-131",
            )
        elif use_skeletal_structure:
            # Use OTR-based complex skeletal structure generation with QM support
            try:
                from trinity.molecular.otr_structure_generation import OTRRingGenerator
                from trinity.molecular.qm_functional_groups import QMOTRFunctionalGroupAttacher
                from trinity.molecular.otr_sidechains import OTRSideChainGenerator
                
                ring_gen = OTRRingGenerator()
                
                # Generate fused ring system (like Paclitaxel core)
                # Use ring sizes based on num_atoms
                if num_atoms >= 20:
                    # Large molecule: fused ring system
                    ring_sizes = [6, 8, 4]  # 6-membered, 8-membered, oxetane
                    molecule = ring_gen.generate_fused_ring_system(ring_sizes)
                    
                    # Attach functional groups with QM enhancement
                    func_attacher = QMOTRFunctionalGroupAttacher(use_qm_enhancement=True)
                    molecule, _ = func_attacher.attach_ester(molecule, position=2, validate_with_qm=True)
                    molecule, _ = func_attacher.attach_hydroxyl(molecule, position=5, validate_with_qm=True)
                    
                    # Attach side chain if molecule is large enough
                    if molecule.num_atoms < num_atoms:
                        sidechain_gen = OTRSideChainGenerator()
                        sidechain = sidechain_gen.generate_peptide_sidechain(
                            length=num_atoms - molecule.num_atoms
                        )
                        molecule = sidechain_gen.attach_via_ester(molecule, sidechain)
                elif num_atoms >= 10:
                    # Medium molecule: single ring with side chain
                    molecule = ring_gen.generate_6_membered_ring()
                    # Use QM-enhanced functional group attachment
                    func_attacher = QMOTRFunctionalGroupAttacher(use_qm_enhancement=True)
                    molecule, _ = func_attacher.attach_hydroxyl(molecule, position=2, validate_with_qm=True)
                    
                    if molecule.num_atoms < num_atoms:
                        sidechain_gen = OTRSideChainGenerator()
                        sidechain = sidechain_gen.generate_peptide_sidechain(
                            length=num_atoms - molecule.num_atoms
                        )
                        molecule = sidechain_gen.attach_via_ester(molecule, sidechain)
                else:
                    # Small molecule: simple ring
                    molecule = ring_gen.generate_6_membered_ring()
                    
            except ImportError:
                # Fallback to simple molecule if OTR not available
                molecule = SmallMoleculeTensor(num_atoms=num_atoms)
        else:
            molecule = SmallMoleculeTensor(num_atoms=num_atoms)
        
        return molecule
    
    def step4_otr_alignment(
        self,
        molecule: MoleculeTensor,
        delta_g_list: List[Array],
        weights: Optional[Array] = None,
    ) -> Dict:
        """
        Step 4: OTR alignment.
        
        Rotate M → M' to maximize binding.
        
        Args:
            molecule: Initial molecule
            delta_g_list: List of mutation tensors
            weights: Hotspot weights
            
        Returns:
            Alignment results
        """
        result = self.molecular_designer.design_molecule(
            initial_molecule=molecule,
            delta_g_list=delta_g_list,
            weights=weights,
            optimize=True,
        )
        return result
    
    def step5_temporal_optimization(
        self,
        gene_tensor: GeneTensor,
        delta_g: Array,
        molecule: MoleculeTensor,
        reactivity: Optional[Array] = None,
    ) -> Dict:
        """
        Step 5: Temporal optimization.
        
        Compute τ and rotate R_M.
        
        Args:
            gene_tensor: Gene tensor
            delta_g: Mutation tensor
            molecule: Molecule tensor
            reactivity: Optional reactivity tensor
            
        Returns:
            Timing optimization results
        """
        result = self.timing_optimizer.optimize_timing(
            gene_tensor=gene_tensor,
            delta_g=delta_g,
            molecule=molecule,
            reactivity=reactivity,
        )
        return result
    
    def step6_effectiveness_evaluation(
        self,
        molecule: MoleculeTensor,
        delta_g_list: List[Array],
        weights: Optional[Array] = None,
    ) -> Dict:
        """
        Step 6: Effectiveness evaluation.
        
        E(M) = Σ_i ||P_bind · (Ω_M · M) · (Ω_f · G_i)||² · w_i
        
        Args:
            molecule: Designed molecule
            delta_g_list: List of mutation tensors
            weights: Hotspot weights
            
        Returns:
            Effectiveness metrics
        """
        evaluator = EffectivenessEvaluator()
        effectiveness = evaluator.evaluate(
            molecule,
            delta_g_list,
            weights,
        )
        return effectiveness
    
    def design_therapeutic(
        self,
        gene_tensor: GeneTensor,
        strategy: str = "auto",  # "auto", "cross_linker", "isotope"
        top_k_hotspots: int = 10,
        generation: int = 1,
        urgency: str = "medium",
        weights: Optional[Array] = None,
    ) -> Dict:
        """
        Run complete therapeutic design pipeline.
        
        Args:
            gene_tensor: Gene tensor
            strategy: Therapeutic strategy ("auto" = select automatically)
            top_k_hotspots: Number of top hotspots
            generation: Generational cycle
            urgency: Urgency level
            weights: Hotspot weights (None = uniform)
            
        Returns:
            Complete design results
        """
        # Step 1: Mutation prediction
        delta_g = self.step1_mutation_prediction(gene_tensor, generation)
        
        # Step 2: Target selection
        targets = self.step2_target_selection(gene_tensor, delta_g, top_k_hotspots)
        
        # Extract delta_g for each target
        delta_g_list = [target["delta_g"] for target in targets]
        
        # Step 3: Strategy selection and molecule generation
        if strategy == "auto":
            # Use strategy selector
            strategy_result = self.strategy_selector.select_strategy(
                delta_g_list[0] if delta_g_list else delta_g,
                urgency=urgency,
            )
            molecule = strategy_result["molecule"]
            selected_strategy = strategy_result["strategy"]
        else:
            # Use specified strategy with skeletal structure
            molecule = self.step3_molecule_generation(
                strategy=strategy,
                use_skeletal_structure=True  # Always use skeletal structures
            )
            selected_strategy = strategy
        
        # Step 4: OTR alignment
        alignment_result = self.step4_otr_alignment(
            molecule,
            delta_g_list,
            weights,
        )
        optimized_molecule = alignment_result["molecule"]
        
        # Step 5: Temporal optimization
        timing_result = self.step5_temporal_optimization(
            gene_tensor,
            delta_g_list[0] if delta_g_list else delta_g,
            optimized_molecule,
        )
        
        # Step 6: Effectiveness evaluation
        effectiveness = self.step6_effectiveness_evaluation(
            optimized_molecule,
            delta_g_list,
            weights,
        )
        
        # Safety evaluation
        safety = self.safety_evaluator.evaluate_safety(
            optimized_molecule,
            delta_g_list[0] if delta_g_list else delta_g,
        )
        
        return {
            "molecule": optimized_molecule,
            "strategy": selected_strategy,
            "targets": targets,
            "effectiveness": effectiveness,
            "timing": timing_result,
            "safety": safety,
            "alignment": alignment_result,
        }
    
    def run_pipeline(
        self,
        gene_tensor: GeneTensor,
        **kwargs
    ) -> Dict:
        """
        Run pipeline (alias for design_therapeutic).
        
        Args:
            gene_tensor: Gene tensor
            **kwargs: Pipeline parameters
            
        Returns:
            Design results
        """
        return self.design_therapeutic(gene_tensor, **kwargs)

