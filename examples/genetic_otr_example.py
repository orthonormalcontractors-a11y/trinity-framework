"""
Genetic OTR example: Demonstrates advanced genetic-specific features.

Shows generational rotations, mutation likelihood, superfield representations,
and efficient computation methods.
"""

import jax.numpy as jnp
import numpy as np
from trinity.genetics import (
    GeneTensor,
    GenerationalOTRRotation,
    MutationLikelihood,
    HiggsProjection,
    SuperfieldRepresentation,
    BlockDiagonalRotation,
    SparseGeneTensor,
    KroneckerRotation,
    TensorFourierTransform,
)


def main():
    """Run genetic OTR example."""
    print("Trinity Framework - Genetic OTR Example")
    print("=" * 60)
    
    # 1. Gene Tensor Representation
    print("\n1. Gene Tensor Representation")
    print("-" * 60)
    
    gene = GeneTensor(length=100, context_dim=8)
    sequence = "ATGCATGCATGC" * 8  # Repeat to 96 bases, will pad
    
    # Create context data (methylation, expression, etc.)
    context_data = np.random.randn(100, 8).astype(np.float32)
    gene.from_sequence(sequence[:100], context_data=context_data)
    
    print(f"  Gene tensor shape: {gene.tensor.shape}")
    print(f"  Gene norm: {gene.norm():.4f}")
    
    # 2. Generational OTR Rotations
    print("\n2. Generational OTR Rotations")
    print("-" * 60)
    
    # Create rotation for generation 0
    rot_gen0 = GenerationalOTRRotation(
        dimension=gene.tensor.size, generation=0
    )
    print(f"  Generation 0 rotation angle: {rot_gen0.get_rotation_angle():.4f} rad")
    
    # Advance to generation 1
    rot_gen1 = rot_gen0.advance_generation(1)
    print(f"  Generation 1 rotation angle: {rot_gen1.get_rotation_angle():.4f} rad")
    
    # Apply rotation
    gene_flat = gene.flatten()
    rotated_gene = rot_gen1.apply(gene_flat)
    print(f"  Rotated gene norm: {jnp.linalg.norm(rotated_gene):.4f}")
    
    # 3. Mutation Likelihood
    print("\n3. Mutation Likelihood Calculation")
    print("-" * 60)
    
    # Create Higgs projection
    higgs_proj = HiggsProjection(
        dimension=gene.tensor.size, num_attractors=3
    )
    
    # Create mutation likelihood calculator
    mut_likelihood = MutationLikelihood(higgs_projection=higgs_proj)
    
    # Compute mutation probability
    mutation_prob = mut_likelihood.compute(
        gene_tensor=gene.tensor, rotation_operator=rot_gen1.get_matrix()
    )
    print(f"  Mutation probability: {mutation_prob:.4f}")
    
    # Test different generations
    print("\n  Mutation probability by generation:")
    for gen in [0, 1, 2, 3]:
        rot = GenerationalOTRRotation(
            dimension=gene.tensor.size, generation=gen
        )
        prob = mut_likelihood.compute(
            gene_tensor=gene.tensor, rotation_operator=rot.get_matrix()
        )
        print(f"    Generation {gen}: {prob:.4f}")
    
    # 4. Superfield Representation
    print("\n4. Superfield Representation")
    print("-" * 60)
    
    # Create histone modification patterns
    histone_patterns = np.random.randn(*gene.tensor.shape).astype(
        np.float32
    ) * 0.1
    
    # Create superfield
    superfield = SuperfieldRepresentation(
        gene_tensor=gene,
        histone_patterns=histone_patterns,
        eta=0.3,  # Epigenetic scaling
    )
    
    psi = superfield.compute_superfield()
    print(f"  Superfield shape: {psi.shape}")
    print(f"  Epigenetic contribution norm: {jnp.linalg.norm(superfield.get_epigenetic_contribution()):.4f}")
    
    # Advance generation
    superfield.advance_generation(1)
    psi_gen1 = superfield.compute_superfield()
    print(f"  Superfield after generation advance: norm = {jnp.linalg.norm(psi_gen1):.4f}")
    
    # 5. Efficient Computation
    print("\n5. Efficient Computation Methods")
    print("-" * 60)
    
    # Block-diagonal rotation
    block_sizes = [32, 32, 36]  # Split into 3 blocks
    block_rot = BlockDiagonalRotation(block_sizes=block_sizes, generation=1)
    print(f"  Block-diagonal rotation: {len(block_sizes)} blocks")
    
    # Sparse tensor
    sparse_gene = SparseGeneTensor(
        length=1000, context_dim=8, hotspot_positions=[10, 50, 100, 500]
    )
    print(f"  Sparse tensor density: {sparse_gene.get_density():.4f}")
    
    # Kronecker rotation
    rotations = [
        GenerationalOTRRotation(dimension=16, generation=i)
        for i in range(3)
    ]
    kronecker_rot = KroneckerRotation(rotations=rotations)
    orig_complexity, reduced_complexity = (
        kronecker_rot.compute_complexity_reduction()
    )
    print(f"  Kronecker rotation complexity reduction:")
    print(f"    Original: O({orig_complexity})")
    print(f"    Reduced: O({reduced_complexity})")
    print(f"    Speedup: {orig_complexity / reduced_complexity:.2f}x")
    
    # 6. Tensor Fourier Transform
    print("\n6. Tensor Fourier Transform")
    print("-" * 60)
    
    fft = TensorFourierTransform()
    
    # Analyze motifs
    motif_analysis = fft.analyze_motifs(gene.tensor, motif_length=5)
    print(f"  Dominant frequencies: {motif_analysis['dominant_frequencies']}")
    
    # Compute spectral entropy
    entropy = fft.compute_spectral_entropy(gene.tensor)
    print(f"  Spectral entropy: {entropy:.4f}")
    
    # 7. Mutation Simulation
    print("\n7. Mutation Simulation")
    print("-" * 60)
    
    # Apply mutation
    mutated_gene = gene.mutate(position=50, new_nucleotide=2, mutation_strength=1.0)
    mutation_diff = gene.compute_mutation_difference(mutated_gene)
    print(f"  Mutation difference norm: {jnp.linalg.norm(mutation_diff):.4f}")
    
    # Compute mutation likelihood for mutated gene
    mut_prob_mutated = mut_likelihood.compute(
        gene_tensor=mutated_gene.tensor, rotation_operator=rot_gen1.get_matrix()
    )
    print(f"  Mutation probability (mutated gene): {mut_prob_mutated:.4f}")
    print(f"  Change in probability: {mut_prob_mutated - mutation_prob:.4f}")
    
    print("\n" + "=" * 60)
    print("Genetic OTR example completed!")


if __name__ == "__main__":
    main()

