"""
Intervention simulation.

Simulates application of intervention operators and measures efficacy.
"""

from typing import Optional, Dict, Any
import jax.numpy as jnp
from jax import Array
from trinity.operators import PathologyRotation, InterventionRotation
from trinity.operators.projection_operators import FoldingOperator
from trinity.evaluation.metrics import AlignmentScore, StructuralSimilarity


class InterventionSimulator:
    """
    Intervention simulator.
    
    Simulates intervention application and measures efficacy.
    """
    
    def __init__(
        self,
        folding_operator: FoldingOperator,
        alignment_metric: Optional[AlignmentScore] = None,
    ):
        """
        Initialize intervention simulator.
        
        Args:
            folding_operator: Folding operator for projection
            alignment_metric: Optional alignment metric
        """
        self.folding_operator = folding_operator
        self.alignment_metric = alignment_metric or AlignmentScore()
    
    def simulate(
        self,
        sequence: Array,
        pathology: PathologyRotation,
        intervention: InterventionRotation,
        target_structure: Optional[Array] = None,
    ) -> Dict[str, Any]:
        """
        Simulate intervention application.
        
        Args:
            sequence: Initial sequence S_0
            pathology: Pathology rotation Ω_d
            intervention: Intervention rotation Ω_c
            target_structure: Optional target structure. If None, uses Π_f(S_0).
            
        Returns:
            Dictionary with simulation results:
            - 'before_intervention': Structure before intervention
            - 'after_intervention': Structure after intervention
            - 'target_structure': Target structure
            - 'efficacy': Intervention efficacy score
            - 'alignment_score': Alignment score
        """
        sequence = jnp.array(sequence)
        
        # Compute target structure
        if target_structure is None:
            target_structure = self.folding_operator.project(sequence)
        else:
            target_structure = jnp.array(target_structure)
        
        # Apply pathology
        diseased_sequence = pathology.apply(sequence)
        before_structure = self.folding_operator.project(diseased_sequence)
        
        # Apply intervention
        intervened_sequence = intervention.apply(diseased_sequence)
        after_structure = self.folding_operator.project(intervened_sequence)
        
        # Compute efficacy
        efficacy = self._compute_efficacy(
            before_structure, after_structure, target_structure
        )
        
        # Compute alignment score
        alignment_score = self.alignment_metric.compute(
            sequence1=intervened_sequence,
            sequence2=sequence,
            structure1=after_structure,
            structure2=target_structure,
        )
        
        return {
            "before_intervention": before_structure,
            "after_intervention": after_structure,
            "target_structure": target_structure,
            "efficacy": efficacy,
            "alignment_score": alignment_score,
            "diseased_sequence": diseased_sequence,
            "intervened_sequence": intervened_sequence,
        }
    
    def _compute_efficacy(
        self,
        before_structure: Array,
        after_structure: Array,
        target_structure: Array,
    ) -> float:
        """
        Compute intervention efficacy.
        
        Measures improvement: (distance_before - distance_after) / distance_before
        
        Args:
            before_structure: Structure before intervention
            after_structure: Structure after intervention
            target_structure: Target structure
            
        Returns:
            Efficacy score (0-1, higher = more effective)
        """
        struct_sim = StructuralSimilarity()
        
        before_sim = struct_sim.compute(before_structure, target_structure)
        after_sim = struct_sim.compute(after_structure, target_structure)
        
        # Efficacy = improvement in similarity
        if before_sim < 1e-10:
            return 1.0 if after_sim > 1e-10 else 0.0
        
        efficacy = (after_sim - before_sim) / (1.0 - before_sim + 1e-10)
        return float(jnp.clip(efficacy, 0.0, 1.0))
    
    def compare_interventions(
        self,
        sequence: Array,
        pathology: PathologyRotation,
        interventions: list[InterventionRotation],
        target_structure: Optional[Array] = None,
    ) -> Dict[str, Any]:
        """
        Compare multiple interventions.
        
        Args:
            sequence: Initial sequence
            pathology: Pathology rotation
            interventions: List of intervention rotations to compare
            target_structure: Optional target structure
            
        Returns:
            Dictionary with comparison results:
            - 'interventions': List of intervention results
            - 'best_intervention': Index of best intervention
            - 'comparison': Comparison metrics
        """
        results = []
        
        for i, intervention in enumerate(interventions):
            result = self.simulate(
                sequence=sequence,
                pathology=pathology,
                intervention=intervention,
                target_structure=target_structure,
            )
            result["intervention_index"] = i
            results.append(result)
        
        # Find best intervention
        efficacies = [r["efficacy"] for r in results]
        best_idx = int(jnp.argmax(jnp.array(efficacies)))
        
        return {
            "interventions": results,
            "best_intervention": best_idx,
            "comparison": {
                "efficacies": efficacies,
                "alignment_scores": [r["alignment_score"] for r in results],
            },
        }

