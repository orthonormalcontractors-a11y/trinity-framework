"""
Tests for core mathematical modules.
"""

import pytest
import jax.numpy as jnp
import numpy as np
from trinity.core import (
    SequenceSpace,
    StructureSpace,
    OrthogonalRotation,
    NonUnitaryRotation,
    FoldingProjection,
)


def test_sequence_space():
    """Test SequenceSpace."""
    space = SequenceSpace(dimension=32)
    assert space.dimension == 32
    
    # Test embedding
    seq = jnp.array(np.random.randn(32).astype(np.float32))
    embedded = space.embed(seq)
    assert embedded.shape == (32,)


def test_structure_space():
    """Test StructureSpace."""
    space = StructureSpace(dimension=16, geometric_dim=3)
    assert space.dimension == 16
    assert space.geometric_dim == 3
    
    # Test encoding
    coords = jnp.array(np.random.randn(16, 3).astype(np.float32))
    encoded = space.embed(coords)
    assert encoded.shape == (16, 3)
    
    # Test distance matrix
    dist_matrix = space.compute_distance_matrix(coords)
    assert dist_matrix.shape == (16, 16)


def test_orthogonal_rotation():
    """Test OrthogonalRotation."""
    rot = OrthogonalRotation(dimension=32)
    assert rot.dimension == 32
    assert rot.is_orthogonal()
    
    # Test application
    vec = jnp.array(np.random.randn(32).astype(np.float32))
    rotated = rot.apply(vec)
    assert rotated.shape == (32,)
    
    # Test inverse
    inv_rot = rot.inverse()
    restored = inv_rot.apply(rotated)
    assert jnp.allclose(restored, vec, atol=1e-5)


def test_non_unitary_rotation():
    """Test NonUnitaryRotation."""
    rot = NonUnitaryRotation(dimension=32)
    assert rot.dimension == 32
    assert not rot.is_orthogonal()
    
    # Test application
    vec = jnp.array(np.random.randn(32).astype(np.float32))
    rotated = rot.apply(vec)
    assert rotated.shape == (32,)


def test_folding_projection():
    """Test FoldingProjection."""
    proj = FoldingProjection(
        input_dim=64,
        output_dim=32,
        geometric_dim=3,
    )
    
    seq = jnp.array(np.random.randn(64).astype(np.float32))
    struct = proj.project(seq)
    assert struct.shape == (32, 3)


if __name__ == "__main__":
    pytest.main([__file__])

