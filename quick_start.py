#!/usr/bin/env python3
"""
Trinity Framework - Quick Start Interactive Script

Run this script to explore the framework interactively.
"""

import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("=" * 70)
print("Trinity Framework - Interactive Quick Start")
print("=" * 70)
print()

# Import core modules
print("Loading Trinity Framework...")
from trinity.core import SequenceSpace, StructureSpace
from trinity.operators import OTRRotation, PathologyRotation, InterventionRotation, FoldingOperator
from trinity.optimization import InverseDesignSolver
from trinity.genetics import (
    GeneTensor,
    GenerationalOTRRotation,
    MutationLikelihood,
    HiggsProjection,
    SuperfieldRepresentation,
)
import jax.numpy as jnp
import numpy as np

print("✓ Framework loaded successfully!")
print()

# Example 1: Basic Sequence-Structure Modeling
print("Example 1: Basic Sequence-Structure Modeling")
print("-" * 70)
seq_dim = 64
struct_dim = 32

# Create spaces
seq_space = SequenceSpace(dimension=seq_dim)
struct_space = StructureSpace(dimension=struct_dim, geometric_dim=3)
print(f"  Created sequence space: {seq_dim}D")
print(f"  Created structure space: {struct_dim}×3D")

# Generate sequence
np.random.seed(42)
S_0 = jnp.array(np.random.randn(seq_dim).astype(np.float32))
print(f"  Generated sequence: shape {S_0.shape}")

# Create folding operator
folding_op = FoldingOperator(
    input_dim=seq_dim,
    output_dim=struct_dim,
    geometric_dim=3,
    linear=True
)
P_0 = folding_op.project(S_0)
print(f"  Projected to structure: shape {P_0.shape}")
print()

# Example 2: Pathology and Intervention
print("Example 2: Pathology and Intervention")
print("-" * 70)
pathology = PathologyRotation(dimension=seq_dim, severity=0.3)
S_disease = pathology.apply(S_0)
P_disease = folding_op.project(S_disease)

deviation = jnp.linalg.norm(P_disease - P_0)
print(f"  Pathology deviation: {deviation:.4f}")

# Solve for intervention
solver = InverseDesignSolver(max_iterations=50)
solution = solver.solve(
    sequence=S_0,
    pathology_rotation=pathology,
    folding_operator=folding_op,
    target_structure=P_0
)

print(f"  Optimization loss: {solution['loss']:.6f}")
print(f"  Converged: {solution['converged']}")
print()

# Example 3: Genetic OTR
print("Example 3: Genetic OTR Operations")
print("-" * 70)
gene = GeneTensor(length=50, context_dim=8)
gene.from_sequence("ATGCATGC" * 6, context_data=np.random.randn(50, 8).astype(np.float32))
print(f"  Gene tensor shape: {gene.tensor.shape}")

# Generational rotation
rot_gen1 = GenerationalOTRRotation(
    dimension=gene.tensor.size,
    generation=1,
    theta_0=42.0 * np.pi / 180.0
)
print(f"  Generation 1 rotation angle: {rot_gen1.get_rotation_angle():.4f} rad ({rot_gen1.get_rotation_angle() * 180 / np.pi:.1f}°)")

# Mutation likelihood
higgs_proj = HiggsProjection(dimension=gene.tensor.size, num_attractors=3)
mut_likelihood = MutationLikelihood(higgs_projection=higgs_proj)
mutation_prob = mut_likelihood.compute(
    gene_tensor=gene.tensor,
    rotation_operator=rot_gen1.get_matrix()
)
print(f"  Mutation probability: {mutation_prob:.4f}")
print()

# Example 4: Superfield Representation
print("Example 4: Superfield Representation")
print("-" * 70)
histone_patterns = np.random.randn(*gene.tensor.shape).astype(np.float32) * 0.1
superfield = SuperfieldRepresentation(
    gene_tensor=gene,
    histone_patterns=histone_patterns,
    eta=0.3
)
psi = superfield.compute_superfield()
print(f"  Superfield shape: {psi.shape}")
print(f"  Epigenetic contribution: {jnp.linalg.norm(superfield.get_epigenetic_contribution()):.4f}")
print()

print("=" * 70)
print("Quick Start Complete!")
print("=" * 70)
print()
print("Next steps:")
print("  1. Explore examples/ directory for detailed demos")
print("  2. Check README.md for full documentation")
print("  3. Run: python examples/toy_model.py")
print("  4. Run: python examples/genetic_otr_example.py")
print()

