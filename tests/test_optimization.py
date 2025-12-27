"""
Tests for optimization layer.
"""

import pytest
import jax.numpy as jnp
import numpy as np
from trinity.optimization import (
    InverseDesignSolver,
    GradientSolver,
    ConstraintManager,
    NormBoundConstraint,
)
from trinity.operators import PathologyRotation
from trinity.operators.projection_operators import FoldingOperator


def test_inverse_design_solver():
    """Test InverseDesignSolver."""
    seq_dim = 32
    struct_dim = 16
    
    np.random.seed(42)
    S_0 = jnp.array(np.random.randn(seq_dim).astype(np.float32))
    
    pathology = PathologyRotation(dimension=seq_dim, severity=0.2)
    folding_op = FoldingOperator(
        input_dim=seq_dim,
        output_dim=struct_dim,
        geometric_dim=3,
        linear=True,
    )
    
    solver = InverseDesignSolver(max_iterations=10)  # Small for testing
    
    solution = solver.solve(
        sequence=S_0,
        pathology_rotation=pathology,
        folding_operator=folding_op,
    )
    
    assert "intervention" in solution
    assert "loss" in solution
    assert "iterations" in solution
    assert solution["iterations"] <= 10


def test_gradient_solver():
    """Test GradientSolver."""
    def objective(x):
        return jnp.sum(x ** 2)
    
    solver = GradientSolver(learning_rate=0.1, max_iterations=50)
    initial = jnp.array(np.random.randn(10).astype(np.float32))
    
    result = solver.minimize(
        objective=objective,
        initial_params=initial,
    )
    
    assert "params" in result
    assert "loss" in result
    assert result["loss"] < 1.0  # Should minimize


def test_constraint_manager():
    """Test ConstraintManager."""
    manager = ConstraintManager()
    manager.add_constraint(NormBoundConstraint(bound=2.0))
    
    params = jnp.array(np.random.randn(10).astype(np.float32)) * 10  # Large values
    grads = jnp.ones_like(params)
    
    constrained_params, _ = manager.apply(params, grads)
    
    # Check norm is bounded
    norm = jnp.linalg.norm(constrained_params)
    assert norm <= 2.0 + 1e-5  # Allow small tolerance


if __name__ == "__main__":
    pytest.main([__file__])

