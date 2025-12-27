"""
Evolution simulation example.

Demonstrates time-ordered evolution: S(t) = T-exp(∫Ω(t)dt) S(0)
"""

import jax.numpy as jnp
import numpy as np
from trinity.core import SequenceSpace
from trinity.operators import PathologyRotation
from trinity.operators.projection_operators import FoldingOperator
from trinity.simulation import EvolutionSimulator, HealthyToDiseaseScenario
from trinity.utils.visualization import plot_evolution, plot_structure_comparison


def main():
    """Run evolution simulation example."""
    print("Trinity Framework - Evolution Simulation Example")
    print("=" * 60)
    
    # Setup
    seq_dim = 48
    struct_dim = 24
    geom_dim = 3
    
    np.random.seed(42)
    S_0 = jnp.array(np.random.randn(seq_dim).astype(np.float32))
    
    # Create folding operator
    folding_op = FoldingOperator(
        input_dim=seq_dim,
        output_dim=struct_dim,
        geometric_dim=geom_dim,
        linear=True,
    )
    
    # Create pathology
    pathology = PathologyRotation(
        dimension=seq_dim,
        severity=0.4,
    )
    
    print("Simulating healthy → disease transition...")
    
    # Create scenario
    scenario = HealthyToDiseaseScenario(
        initial_sequence=S_0,
        pathology_rotation=pathology,
        folding_operator=folding_op,
    )
    
    # Simulate
    results = scenario.simulate(transition_time=0.5)
    
    time_points = results["time_points"]
    sequences = results["sequences"]
    structures = results["structures"]
    
    print(f"  Simulated {len(time_points)} time points")
    print(f"  Sequence evolution: {sequences.shape}")
    print(f"  Structure evolution: {structures.shape}")
    
    # Analyze evolution
    initial_structure = structures[0]
    final_structure = structures[-1]
    
    deviation = jnp.linalg.norm(final_structure - initial_structure)
    print(f"\n  Total structural deviation: {deviation:.4f}")
    
    # Plot evolution
    print("\nGenerating plots...")
    
    # Plot sequence evolution (first few dimensions)
    plot_evolution(
        time_points=time_points,
        states=sequences[:, :5],  # First 5 dimensions
        title="Sequence Evolution",
        save_path="sequence_evolution.png",
    )
    print("  Saved: sequence_evolution.png")
    
    # Plot structure comparison
    plot_structure_comparison(
        structure1=initial_structure,
        structure2=final_structure,
        labels=("Healthy", "Diseased"),
        title="Structure Comparison: Healthy vs Diseased",
        save_path="structure_comparison.png",
    )
    print("  Saved: structure_comparison.png")
    
    # Time-ordered exponential example
    print("\nDemonstrating time-ordered exponential...")
    
    def operator_func(t: float) -> jnp.ndarray:
        """Time-dependent operator."""
        # Oscillating pathology
        omega_0 = pathology.get_matrix()
        identity = jnp.eye(seq_dim, dtype=omega_0.dtype)
        
        # Interpolate with oscillation
        alpha = 0.5 * (1 + jnp.sin(2 * jnp.pi * t))
        return (1 - alpha) * identity + alpha * omega_0
    
    simulator = EvolutionSimulator(
        operator_func=operator_func,
        initial_state=S_0,
        t_start=0.0,
        t_end=1.0,
        num_steps=50,
    )
    
    time_points_osc, states_osc = simulator.evolve_trajectory()
    print(f"  Oscillating evolution: {len(time_points_osc)} steps")
    
    plot_evolution(
        time_points=time_points_osc,
        states=states_osc[:, :5],
        title="Oscillating Evolution",
        save_path="oscillating_evolution.png",
    )
    print("  Saved: oscillating_evolution.png")
    
    print("\n" + "=" * 60)
    print("Evolution simulation example completed!")


if __name__ == "__main__":
    main()

