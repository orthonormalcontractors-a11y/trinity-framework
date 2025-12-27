"""
Tests for operator layer.
"""

import pytest
import jax.numpy as jnp
import numpy as np
from trinity.operators import (
    OTRRotation,
    PathologyRotation,
    InterventionRotation,
    FoldingOperator,
)


def test_otr_rotation():
    """Test OTRRotation."""
    rot = OTRRotation(dimension=32, orthogonal=True)
    assert rot.orthogonal
    assert rot.is_orthogonal()
    
    vec = jnp.array(np.random.randn(32).astype(np.float32))
    rotated = rot.apply(vec)
    assert rotated.shape == (32,)


def test_pathology_rotation():
    """Test PathologyRotation."""
    pathology = PathologyRotation(dimension=32, severity=0.3)
    assert not pathology.orthogonal
    assert pathology.severity == 0.3
    
    vec = jnp.array(np.random.randn(32).astype(np.float32))
    diseased = pathology.apply(vec)
    assert diseased.shape == (32,)


def test_intervention_rotation():
    """Test InterventionRotation."""
    pathology = PathologyRotation(dimension=32, severity=0.3)
    intervention = InterventionRotation(
        dimension=32,
        target_pathology=pathology,
    )
    
    assert intervention.orthogonal
    
    # Test effectiveness
    effectiveness = intervention.effectiveness(pathology)
    assert effectiveness >= 0


def test_folding_operator():
    """Test FoldingOperator."""
    op = FoldingOperator(
        input_dim=64,
        output_dim=32,
        geometric_dim=3,
        linear=True,
    )
    
    seq = jnp.array(np.random.randn(64).astype(np.float32))
    struct = op.project(seq)
    assert struct.shape == (32, 3)


def test_operator_composition():
    """Test operator composition."""
    rot1 = OTRRotation(dimension=32, orthogonal=True)
    rot2 = OTRRotation(dimension=32, orthogonal=True)
    
    vec = jnp.array(np.random.randn(32).astype(np.float32))
    
    # Compose operators
    composed = rot1 @ rot2
    result1 = composed.apply(vec)
    
    # Apply sequentially
    result2 = rot1.apply(rot2.apply(vec))
    
    assert jnp.allclose(result1, result2, atol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__])

