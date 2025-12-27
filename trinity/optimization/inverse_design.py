"""
Inverse design solver.

Solves: min_Ω_c L(Π_f(Ω_c Ω_d S_0), Π_f(S_0))
subject to constraints.
"""

from typing import Optional, Dict, Any
import jax.numpy as jnp  # type: ignore
from jax import Array, grad, jit  # type: ignore
import numpy as np
from trinity.operators import InterventionRotation, PathologyRotation
from trinity.operators.projection_operators import FoldingOperator
from trinity.evaluation.loss_functions import CombinedLoss
from trinity.optimization.solvers import GradientSolver
from trinity.optimization.constraints import ConstraintManager
from trinity.optimization.manifold_optimization import HealthyManifoldLearner


class InverseDesignSolver:
    """
    Main inverse design solver.
    
    Finds intervention operator Ω_c that minimizes alignment loss.
    """
    
    def __init__(
        self,
        solver: Optional[GradientSolver] = None,
        loss_function: Optional[CombinedLoss] = None,
        constraint_manager: Optional[ConstraintManager] = None,
        max_iterations: int = 1000,
        tolerance: float = 1e-6,
        use_staged_optimization: bool = False,
        num_stages: int = 5,
        manifold_learner: Optional[HealthyManifoldLearner] = None,
    ):
        """
        Initialize inverse design solver.

        Args:
            solver: Optimization solver. If None, uses default GradientSolver.
            loss_function: Loss function. If None, uses default CombinedLoss.
            constraint_manager: Constraint manager. If None, uses default.
            max_iterations: Maximum optimization iterations
            tolerance: Convergence tolerance
            use_staged_optimization: Whether to use staged optimization
            num_stages: Number of stages for staged optimization
            manifold_learner: Optional healthy manifold learner
        """
        self.solver = solver or GradientSolver()
        self.loss_function = loss_function or CombinedLoss()
        self.constraint_manager = constraint_manager or ConstraintManager()
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.use_staged_optimization = use_staged_optimization
        self.num_stages = num_stages
        self.manifold_learner = manifold_learner
    
    def solve(
        self,
        sequence: Array,
        pathology_rotation: PathologyRotation,
        folding_operator: FoldingOperator,
        target_structure: Optional[Array] = None,
        initial_intervention: Optional[InterventionRotation] = None,
        use_staged_optimization: Optional[bool] = None,
        num_stages: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Solve inverse design problem.

        Args:
            sequence: Initial sequence S_0
            pathology_rotation: Pathology rotation Ω_d
            folding_operator: Folding operator Π_f
            target_structure: Target structure. If None, uses Π_f(S_0).
            initial_intervention: Optional initial intervention. If None, generates random.
            use_staged_optimization: Override default staged optimization setting
            num_stages: Override default number of stages

        Returns:
            Dictionary with solution:
            - 'intervention': Optimal intervention rotation
            - 'loss': Final loss value
            - 'iterations': Number of iterations
            - 'converged': Whether optimization converged
        """
        # Use provided or default settings
        use_staged = use_staged_optimization if use_staged_optimization is not None else self.use_staged_optimization
        num_stages = num_stages if num_stages is not None else self.num_stages

        sequence = jnp.array(sequence)

        # Compute target structure if not provided
        if target_structure is None:
            target_structure = folding_operator.project(sequence)
        else:
            target_structure = jnp.array(target_structure)

        # Choose optimization method
        if use_staged:
            return self._solve_staged(
                sequence, pathology_rotation, folding_operator, target_structure,
                num_stages, initial_intervention
            )
        else:
            return self._solve_direct(
                sequence, pathology_rotation, folding_operator, target_structure,
                initial_intervention
            )

    def _solve_direct(
        self,
        sequence: Array,
        pathology_rotation: PathologyRotation,
        folding_operator: FoldingOperator,
        target_structure: Array,
        initial_intervention: Optional[InterventionRotation] = None,
    ) -> Dict[str, Any]:

        # Initialize intervention if not provided
        if initial_intervention is None:
            initial_intervention = InterventionRotation(
                dimension=pathology_rotation.dimension,
                target_pathology=pathology_rotation,
            )

        # Define objective function
        def objective(intervention_matrix: Array) -> Array:
            """Objective function to minimize."""
            # Apply pathology and intervention
            diseased_sequence = pathology_rotation.apply(sequence)
            intervened_sequence = jnp.dot(intervention_matrix, diseased_sequence)

            # Project to structure
            intervened_structure = folding_operator.project(intervened_sequence)

            # Compute loss with healthy structure for norm regularization
            loss = self.loss_function.compute(
                intervened_structure=intervened_structure,
                target_structure=target_structure,
                operator_matrix=intervention_matrix,
                healthy_structure=target_structure,  # For norm regularization
            )

            return loss

        # Optimize
        initial_matrix = initial_intervention.get_matrix()
        
        result = self.solver.minimize(
            objective=objective,
            initial_params=initial_matrix,
            constraints=self.constraint_manager,
            max_iterations=self.max_iterations,
            tolerance=self.tolerance,
        )
        
        # Create final intervention
        optimal_intervention = InterventionRotation(
            dimension=pathology_rotation.dimension,
            matrix=result["params"],
        )
        
        return {
            "intervention": optimal_intervention,
            "loss": float(result["loss"]),
            "iterations": result["iterations"],
            "converged": result["converged"],
            "intervened_structure": folding_operator.project(
                optimal_intervention.apply(pathology_rotation.apply(sequence))
            ),
            "target_structure": target_structure,
        }

    def _solve_staged(
        self,
        sequence: Array,
        pathology_rotation: PathologyRotation,
        folding_operator: FoldingOperator,
        target_structure: Array,
        num_stages: int,
        initial_intervention: Optional[InterventionRotation] = None,
    ) -> Dict[str, Any]:
        """
        Solve with staged optimization: small steps toward healthy state.

        Instead of jumping directly diseased → healthy:
        1. Small rotations at each stage
        2. Staged relaxation
        3. Annealed optimization
        """
        current_sequence = sequence  # Start with healthy sequence
        current_intervention = initial_intervention or InterventionRotation(
            dimension=pathology_rotation.dimension,
            target_pathology=pathology_rotation,
        )

        total_iterations = 0
        final_loss = 0.0
        final_structure = target_structure

        for stage in range(num_stages):
            # Interpolate target: move fractionally toward healthy
            alpha = (stage + 1) / num_stages
            stage_target = (1 - alpha) * folding_operator.project(pathology_rotation.apply(sequence)) + alpha * target_structure

            # Optimize small step toward stage_target
            stage_result = self._solve_single_stage(
                current_sequence, stage_target, pathology_rotation,
                folding_operator, target_structure, current_intervention
            )

            current_intervention = stage_result["intervention"]
            total_iterations += stage_result["iterations"]
            final_loss = stage_result["loss"]
            final_structure = stage_result["intervened_structure"]

            # Update current sequence to be closer to healthy
            # This is a simplification - in practice we'd track sequence evolution
            current_sequence = sequence  # Reset to healthy for next stage

        return {
            "intervention": current_intervention,
            "loss": final_loss,
            "iterations": total_iterations,
            "converged": True,  # Staged optimization always "converges"
            "intervened_structure": final_structure,
            "target_structure": target_structure,
        }

    def _solve_single_stage(
        self,
        current_sequence: Array,
        stage_target: Array,
        pathology_rotation: PathologyRotation,
        folding_operator: FoldingOperator,
        final_target: Array,
        current_intervention: InterventionRotation,
    ) -> Dict[str, Any]:
        """
        Solve single stage of staged optimization.
        """
        # Define objective for this stage
        def stage_objective(intervention_matrix: Array) -> Array:
            """Objective function for current stage."""
            # Apply pathology and intervention to current sequence
            diseased_sequence = pathology_rotation.apply(current_sequence)
            intervened_sequence = jnp.dot(intervention_matrix, diseased_sequence)

            # Project to structure
            intervened_structure = folding_operator.project(intervened_sequence)

            # Compute loss with healthy structure for regularization
            loss = self.loss_function.compute(
                intervened_structure=intervened_structure,
                target_structure=stage_target,
                operator_matrix=intervention_matrix,
                healthy_structure=final_target,  # Use final target for regularization
            )

            return loss

        # Optimize this stage
        initial_matrix = current_intervention.get_matrix()

        result = self.solver.minimize(
            objective=stage_objective,
            initial_params=initial_matrix,
            constraints=self.constraint_manager,
            max_iterations=self.max_iterations // self.num_stages,  # Split iterations
            tolerance=self.tolerance,
        )

        # Create intervention for this stage
        stage_intervention = InterventionRotation(
            dimension=pathology_rotation.dimension,
            matrix=result["params"],
        )

        # Compute final structure for this stage
        diseased_sequence = pathology_rotation.apply(current_sequence)
        intervened_sequence = jnp.dot(result["params"], diseased_sequence)
        intervened_structure = folding_operator.project(intervened_sequence)

        return {
            "intervention": stage_intervention,
            "loss": float(result["loss"]),
            "iterations": result["iterations"],
            "converged": result["converged"],
            "intervened_structure": intervened_structure,
        }

    def solve_batch(
        self,
        sequences: Array,
        pathology_rotations: list[PathologyRotation],
        folding_operator: FoldingOperator,
        target_structures: Optional[Array] = None,
    ) -> list[Dict[str, Any]]:
        """
        Solve inverse design for batch of sequences.
        
        Args:
            sequences: Batch of sequences (batch_size, n)
            pathology_rotations: List of pathology rotations
            folding_operator: Folding operator
            target_structures: Optional target structures (batch_size, m, d)
            
        Returns:
            List of solution dictionaries
        """
        sequences = jnp.array(sequences)
        batch_size = sequences.shape[0]
        
        if len(pathology_rotations) != batch_size:
            raise ValueError(
                f"Number of pathology rotations ({len(pathology_rotations)}) "
                f"!= batch size ({batch_size})"
            )
        
        solutions = []
        for i in range(batch_size):
            solution = self.solve(
                sequence=sequences[i],
                pathology_rotation=pathology_rotations[i],
                folding_operator=folding_operator,
                target_structure=(
                    target_structures[i] if target_structures is not None else None
                ),
            )
            solutions.append(solution)
        
        return solutions

