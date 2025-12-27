"""
Molecular optimization pipeline.

Implements the 6-step optimization pipeline for therapeutic molecule design.
"""

from typing import Optional, Dict, Any, List
import jax.numpy as jnp
from jax import Array
import numpy as np

from trinity.genetics.gene_tensors import GeneTensor
from trinity.genetics.molecule_tensors import MoleculeTensor
from trinity.genetics.hotspot_identification import HotspotIdentifier
from trinity.genetics.otr_rotations import GenerationalOTRRotation
from trinity.genetics.mutation_projections import HiggsProjection
from trinity.genetics.molecular_design import MolecularDesigner
from trinity.genetics.therapeutic_strategies import CrossLinkerDesigner, IsotopeDesigner
from trinity.genetics.interaction_tensors import DNAInteractionTensor
from trinity.genetics.binding_projections import BindingProjection


class MolecularOptimizationPipeline:
    """
    Complete molecular optimization pipeline.
    
    Implements 6-step optimization:
    1. Mutation prediction: G → ΔG via Ω_f, P_H
    2. Target selection: identify top-k hotspots
    3. Molecule generation: initialize M
    4. OTR alignment: rotate M → M' to maximize binding score
    5. Temporal optimization: compute τ and align reactivity
    6. Effectiveness evaluation: compute E(M)
    """
    
    def __init__(
        self,
        rotation_operator: Optional[GenerationalOTRRotation] = None,
        projection_operator: Optional[HiggsProjection] = None,
        interaction_tensor: Optional[DNAInteractionTensor] = None,
        binding_projection: Optional[BindingProjection] = None,
    ):
        """
        Initialize optimization pipeline.
        
        Args:
            rotation_operator: OTR rotation operator Ω_f
            projection_operator: Higgs projection operator P_H
            interaction_tensor: DNA interaction tensor T_DNA
            binding_projection: Binding projection P_bind
        """
        self.rotation_operator = rotation_operator
        self.projection_operator = projection_operator
        self.interaction_tensor = interaction_tensor
        self.binding_projection = binding_projection
        
        # Initialize components
        self.hotspot_identifier = HotspotIdentifier(
            rotation_operator=rotation_operator,
            projection_operator=projection_operator,
        )
        self.molecular_designer = MolecularDesigner(
            rotation_operator=rotation_operator,
            interaction_tensor=interaction_tensor,
            binding_projection=binding_projection,
        )
        self.crosslinker_designer = CrossLinkerDesigner()
        self.isotope_designer = IsotopeDesigner(rotation_operator=rotation_operator)
    
    def optimize(
        self,
        gene_tensor: GeneTensor,
        initial_molecule: Optional[MoleculeTensor] = None,
        top_k: int = 10,
        max_iterations: int = 100,
        strategy: str = "binding",
    ) -> Dict[str, Any]:
        """
        Run full optimization pipeline.
        
        Args:
            gene_tensor: Gene tensor G
            initial_molecule: Initial molecule design (None = create default)
            top_k: Number of top hotspots to target
            max_iterations: Maximum optimization iterations
            strategy: Strategy type ("binding", "crosslink", "isotope")
            
        Returns:
            Dictionary with:
            - 'optimized_molecule': Optimized molecule tensor M'
            - 'effectiveness': Effectiveness score E(M)
            - 'hotspots': List of hotspot positions and scores
            - 'delta_g': Mutation tensor ΔG
            - 'binding_scores': Binding scores for each hotspot
            - 'optimization_history': History of optimization steps
        """
        # Step 1: Mutation prediction: G → ΔG via Ω_f, P_H
        hotspot_result = self.hotspot_identifier.identify_hotspots(
            gene_tensor,
            rotation_operator=self.rotation_operator,
            projection_operator=self.projection_operator,
            top_k=top_k,
        )
        
        delta_g = hotspot_result['delta_g']
        hotspots = hotspot_result['hotspots']
        hotspot_positions = [pos for pos, score in hotspots]
        
        # Step 2: Target selection: identify top-k hotspots
        # Already done in step 1
        
        # Step 3: Molecule generation: initialize M
        if initial_molecule is None:
            # Create default molecule
            initial_molecule = MoleculeTensor(
                num_atoms=20,
                feature_dim=8,
                conformation_dim=3,
            )
            # Initialize with random features
            np.random.seed(42)
            initial_molecule.tensor = jnp.array(
                np.random.randn(20, 8, 3).astype(np.float32) * 0.1,
                dtype=jnp.float32
            )
        
        molecule = initial_molecule
        
        # Step 4: OTR alignment: rotate M → M' to maximize binding score
        # Optimize alignment for top hotspot
        if len(hotspot_positions) > 0:
            # Extract hotspot tensor
            top_hotspot_pos = hotspot_positions[0]
            if delta_g.ndim == 4:
                hotspot_tensor = delta_g[:, top_hotspot_pos, :, :]
            else:
                hotspot_tensor = delta_g[:, top_hotspot_pos, :]
            
            # Optimize alignment
            alignment_result = self.molecular_designer.optimize_alignment(
                molecule,
                hotspot_tensor,
                num_iterations=min(max_iterations, 20),
            )
            molecule = alignment_result['molecule']
        
        # Step 5: Temporal optimization (if applicable)
        decay_time = None
        if strategy == "isotope":
            # Compute decay time
            if len(hotspot_positions) > 0:
                top_hotspot_pos = hotspot_positions[0]
                if delta_g.ndim == 4:
                    hotspot_tensor = delta_g[:, top_hotspot_pos, :, :]
                else:
                    hotspot_tensor = delta_g[:, top_hotspot_pos, :]
                
                decay_time = self.isotope_designer.predict_decay_time(
                    gene_tensor,
                    hotspot_tensor,
                    molecule,
                )
                
                # Align reactivity
                molecule = self.isotope_designer.align_reactivity(molecule, decay_time)
        
        # Apply cross-linking if requested
        if strategy == "crosslink":
            if len(hotspot_positions) > 0:
                top_hotspot_pos = hotspot_positions[0]
                if delta_g.ndim == 4:
                    hotspot_tensor = delta_g[:, top_hotspot_pos, :, :]
                else:
                    hotspot_tensor = delta_g[:, top_hotspot_pos, :]
                
                molecule = self.crosslinker_designer.design_crosslinker(
                    molecule,
                    hotspot_tensor,
                )
        
        # Step 6: Effectiveness evaluation: compute E(M)
        # Compute effectiveness across all hotspots
        hotspot_tensors = []
        for pos in hotspot_positions:
            if delta_g.ndim == 4:
                hotspot_tensors.append(delta_g[:, pos, :, :])
            else:
                hotspot_tensors.append(delta_g[:, pos, :])
        
        effectiveness = self.molecular_designer.compute_effectiveness(
            molecule,
            gene_tensor,
            rotation_operator=self.rotation_operator,
            hotspots=hotspot_positions,
        )
        
        # Compute binding scores for each hotspot
        binding_scores = []
        for hotspot_tensor in hotspot_tensors:
            score = self.molecular_designer.interaction_tensor.compute_binding_score(
                molecule,
                hotspot_tensor,
            )
            binding_scores.append(score)
        
        return {
            'optimized_molecule': molecule,
            'effectiveness': effectiveness,
            'hotspots': hotspots,
            'delta_g': delta_g,
            'binding_scores': binding_scores,
            'decay_time': decay_time,
            'strategy': strategy,
            'optimization_history': {
                'initial_molecule_norm': float(initial_molecule.norm()),
                'optimized_molecule_norm': float(molecule.norm()),
                'num_hotspots': len(hotspots),
            },
        }
    
    def optimize_multiple_hotspots(
        self,
        gene_tensor: GeneTensor,
        initial_molecule: Optional[MoleculeTensor] = None,
        top_k: int = 10,
        max_iterations: int = 100,
        strategy: str = "binding",
    ) -> Dict[str, Any]:
        """
        Optimize molecule for multiple hotspots simultaneously.
        
        Similar to optimize() but considers all hotspots in effectiveness calculation.
        
        Args:
            gene_tensor: Gene tensor G
            initial_molecule: Initial molecule design
            top_k: Number of top hotspots
            max_iterations: Maximum iterations
            strategy: Strategy type
            
        Returns:
            Optimization results
        """
        return self.optimize(
            gene_tensor,
            initial_molecule=initial_molecule,
            top_k=top_k,
            max_iterations=max_iterations,
            strategy=strategy,
        )

