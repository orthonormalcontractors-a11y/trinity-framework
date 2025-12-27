"""
Toy model example: Simple proof-of-concept with synthetic data.

Demonstrates basic OTR operations and inverse design.
"""

import jax.numpy as jnp
import numpy as np
from trinity.core import SequenceSpace, StructureSpace
from trinity.operators import PathologyRotation, InterventionRotation
from trinity.operators.projection_operators import FoldingOperator
from trinity.optimization import InverseDesignSolver
from trinity.evaluation import AlignmentScore


def main():
    """Run toy model example."""
    print("Trinity Framework - Toy Model Example")
    print("=" * 50)
    
    # Setup dimensions
    seq_dim = 32
    struct_dim = 16
    geom_dim = 3
    
    # Create spaces
    seq_space = SequenceSpace(dimension=seq_dim)
    struct_space = StructureSpace(dimension=struct_dim, geometric_dim=geom_dim)
    
    print(f"Created sequence space: {seq_dim}D")
    print(f"Created structure space: {struct_dim}×{geom_dim}D")
    
    # Generate synthetic sequence
    np.random.seed(42)
    S_0 = jnp.array(np.random.randn(seq_dim).astype(np.float32))
    print(f"\nGenerated synthetic sequence: shape {S_0.shape}")
    
    # Create folding operator
    folding_op = FoldingOperator(
        input_dim=seq_dim,
        output_dim=struct_dim,
        geometric_dim=geom_dim,
        linear=True,  # Use linear for speed
    )
    
    # Project to structure
    P_0 = folding_op.project(S_0)
    print(f"Projected to structure: shape {P_0.shape}")
    
    # Create pathology rotation
    pathology = PathologyRotation(
        dimension=seq_dim,
        severity=0.3,
    )
    print(f"\nCreated pathology rotation (severity=0.3)")
    
    # Apply pathology
    S_disease = pathology.apply(S_0)
    P_disease = folding_op.project(S_disease)
    
    # Compute deviation
    deviation = jnp.linalg.norm(P_disease - P_0)
    print(f"Pathology deviation: {deviation:.4f}")
    
    # Solve inverse design problem
    print("\nSolving inverse design problem...")
    solver = InverseDesignSolver(max_iterations=100)
    
    solution = solver.solve(
        sequence=S_0,
        pathology_rotation=pathology,
        folding_operator=folding_op,
        target_structure=P_0,
    )
    
    print(f"Optimization converged: {solution['converged']}")
    print(f"Final loss: {solution['loss']:.6f}")
    print(f"Iterations: {solution['iterations']}")
    
    # Evaluate intervention
    intervention = solution["intervention"]
    S_intervened = intervention.apply(S_disease)
    P_intervened = folding_op.project(S_intervened)
    
    restoration = jnp.linalg.norm(P_intervened - P_0)
    print(f"\nRestoration error: {restoration:.4f}")
    print(f"Improvement: {deviation - restoration:.4f}")
    
    # Compute alignment score
    alignment_metric = AlignmentScore()
    score = alignment_metric.compute(
        sequence1=S_intervened,
        sequence2=S_0,
        structure1=P_intervened,
        structure2=P_0,
    )
    print(f"Alignment score: {score:.4f}")
    
    print("\n" + "=" * 50)
    print("Toy model example completed successfully!")


if __name__ == "__main__":
    main()

