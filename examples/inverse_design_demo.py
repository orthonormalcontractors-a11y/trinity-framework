"""
Inverse design demonstration.

Shows how to find intervention operators that restore alignment.
"""

import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
from trinity import SequenceSpace, StructureSpace
from trinity.operators import PathologyRotation, InterventionRotation
from trinity.operators.projection_operators import FoldingOperator
from trinity.optimization import (
    InverseDesignSolver, ConstraintManager, NormBoundConstraint, HealthyManifoldLearner
)
from trinity.evaluation import CombinedLoss, StructureNormRegularizationLoss
from trinity.evaluation import AlignmentScore, StructuralSimilarity


def main():
    """Run inverse design demonstration."""
    print("Trinity Framework - Inverse Design Demonstration")
    print("=" * 60)
    
    # Setup
    seq_dim = 64
    struct_dim = 32
    geom_dim = 3
    
    np.random.seed(123)
    S_0 = jnp.array(np.random.randn(seq_dim).astype(np.float32))
    
    # Create folding operator
    folding_op = FoldingOperator(
        input_dim=seq_dim,
        output_dim=struct_dim,
        geometric_dim=geom_dim,
        linear=False,  # Use nonlinear for more realistic model
    )
    
    P_0 = folding_op.project(S_0)
    print(f"Initial sequence: shape {S_0.shape}")
    print(f"Target structure: shape {P_0.shape}")
    
    # Create pathology with different severities
    print("\n" + "-" * 60)
    print("Testing interventions for different pathology severities:")
    print("-" * 60)
    
    severities = [0.1, 0.3, 0.5, 0.7]
    
    for severity in severities:
        print(f"\nSeverity: {severity}")
        
        # Create pathology
        pathology = PathologyRotation(
            dimension=seq_dim,
            severity=severity,
        )
        
        # Apply pathology
        S_disease = pathology.apply(S_0)
        P_disease = folding_op.project(S_disease)
        
        # Compute initial deviation
        initial_deviation = jnp.linalg.norm(P_disease - P_0)
        print(f"  Initial deviation: {initial_deviation:.4f}")
        
        # Create enhanced loss function with norm regularization
        structure_norm_loss = StructureNormRegularizationLoss(lambda_norm=0.5)
        loss_function = CombinedLoss(
            alignment_weight=1.0,
            structure_weight=0.5,
            regularization_weight=0.1,
            structure_norm_weight=0.5,  # Enable norm regularization
            structure_norm_loss=structure_norm_loss,
        )

        # Create healthy manifold learner
        manifold_learner = HealthyManifoldLearner(n_components=8, method="pca")

        # Fit manifold on healthy structure (with some noise for robustness)
        healthy_variations = jnp.stack([
            P_0 + 0.1 * jrandom.normal(jrandom.PRNGKey(i), P_0.shape)
            for i in range(10)
        ])
        manifold_learner.fit(healthy_variations)

        # Solve inverse design with enhanced features
        constraint_manager = ConstraintManager()
        constraint_manager.add_constraint(NormBoundConstraint(bound=2.0))

        solver = InverseDesignSolver(
            loss_function=loss_function,
            constraint_manager=constraint_manager,
            max_iterations=200,
            use_staged_optimization=True,  # Use staged optimization
            num_stages=5,
            manifold_learner=manifold_learner,
        )
        
        solution = solver.solve(
            sequence=S_0,
            pathology_rotation=pathology,
            folding_operator=folding_op,
            target_structure=P_0,
        )
        
        # Evaluate with enhanced metrics
        P_restored = solution["intervened_structure"]
        final_deviation = jnp.linalg.norm(P_restored - P_0)

        # Compute improvement metrics
        improvement = initial_deviation - final_deviation
        restoration_ratio = (improvement / initial_deviation) * 100 if initial_deviation > 0 else 0

        # Compute structure norms for monitoring
        healthy_norm = jnp.linalg.norm(P_0)
        diseased_norm = jnp.linalg.norm(P_disease)
        restored_norm = jnp.linalg.norm(P_restored)

        print(f"  Final deviation: {final_deviation:.4f}")
        print(f"  Improvement: {improvement:.4f} ({restoration_ratio:.1f}%)")
        print(f"  Structure norms: Healthy={healthy_norm:.2f}, Diseased={diseased_norm:.2f}, Restored={restored_norm:.2f}")
        print(f"  Converged: {solution['converged']}")
        print(f"  Iterations: {solution['iterations']}")
        print(f"  Final loss: {solution['loss']:.6f}")
        
        # Compute metrics
        alignment_score = AlignmentScore()
        score = alignment_score.compute(
            sequence1=solution["intervention"].apply(S_disease),
            sequence2=S_0,
            structure1=P_restored,
            structure2=P_0,
        )
        print(f"  Alignment score: {score:.4f}")
    
    print("\n" + "=" * 60)
    print("Inverse design demonstration completed!")


if __name__ == "__main__":
    main()

