#!/usr/bin/env python3
"""
Example: Molecular design using genetics module OTR framework.

Demonstrates the complete pipeline for designing therapeutic molecules
using the genetics module classes.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax.numpy as jnp
import numpy as np

from trinity.genetics import (
    GeneTensor,
    GenerationalOTRRotation,
    HiggsProjection,
    HotspotIdentifier,
    GeneticsMoleculeTensor,
    DNAInteractionTensor,
    BindingProjection,
    MolecularDesigner,
    CrossLinkerDesigner,
    IsotopeDesigner,
    MolecularOptimizationPipeline,
)


def example_hotspot_identification():
    """Example: Identify mutation hotspots."""
    print("=" * 60)
    print("Example 1: Hotspot Identification")
    print("=" * 60)
    
    # Create gene tensor with rank-4 support
    gene = GeneTensor(length=100, context_dim=8, environment_dim=4)
    gene.from_sequence("ATGCATGC" * 12)
    
    # Create rotation and projection operators
    rotation = GenerationalOTRRotation(dimension=8, generation=0)
    projection = HiggsProjection(dimension=3200, num_attractors=3)  # 4*100*8
    
    # Identify hotspots
    identifier = HotspotIdentifier(
        rotation_operator=rotation,
        projection_operator=projection,
    )
    
    result = identifier.identify_hotspots(gene, top_k=10)
    
    print(f"Gene length: {gene.length}")
    print(f"Delta G shape: {result['delta_g'].shape}")
    print(f"Top 5 hotspots:")
    for i, (pos, score) in enumerate(result['hotspots'][:5]):
        print(f"  {i+1}. Position {pos}: score = {score:.4f}")


def example_molecule_tensor():
    """Example: Create and manipulate molecule tensor."""
    print("\n" + "=" * 60)
    print("Example 2: Molecule Tensor")
    print("=" * 60)
    
    # Create molecule tensor
    molecule = GeneticsMoleculeTensor(
        num_atoms=20,
        feature_dim=8,
        conformation_dim=3,
    )
    
    # Initialize with random features
    np.random.seed(42)
    molecule.tensor = jnp.array(
        np.random.randn(20, 8, 3).astype(np.float32) * 0.1,
        dtype=jnp.float32
    )
    
    print(f"Molecule shape: {molecule.tensor.shape}")
    print(f"Molecule norm: {molecule.norm():.4f}")
    
    # Get feature vector
    features = molecule.get_feature_vector(atom_index=0)
    print(f"Feature vector for atom 0: shape = {features.shape}")
    
    # Get conformation
    coords = molecule.get_conformation(conformation_index=0)
    print(f"3D coordinates: shape = {coords.shape}")


def example_binding_score():
    """Example: Compute binding score."""
    print("\n" + "=" * 60)
    print("Example 3: Binding Score Calculation")
    print("=" * 60)
    
    # Create gene tensor and identify hotspot
    gene = GeneTensor(length=50, context_dim=8)
    gene.from_sequence("ATGC" * 12)
    
    identifier = HotspotIdentifier()
    hotspot_result = identifier.identify_hotspots(gene, top_k=5)
    delta_g = hotspot_result['delta_g']
    
    # Extract hotspot tensor
    hotspot_pos = hotspot_result['hotspots'][0][0]
    hotspot_tensor = delta_g[:, hotspot_pos, :]
    
    # Create molecule
    molecule = GeneticsMoleculeTensor(num_atoms=15, feature_dim=8, conformation_dim=3)
    np.random.seed(42)
    molecule.tensor = jnp.array(
        np.random.randn(15, 8, 3).astype(np.float32) * 0.1,
        dtype=jnp.float32
    )
    
    # Compute binding score
    interaction_tensor = DNAInteractionTensor()
    binding_score = interaction_tensor.compute_binding_score(molecule, hotspot_tensor)
    
    print(f"Hotspot position: {hotspot_pos}")
    print(f"Binding score: {binding_score:.4f}")


def example_molecular_alignment():
    """Example: Align molecule with DNA hotspot."""
    print("\n" + "=" * 60)
    print("Example 4: Molecular Alignment")
    print("=" * 60)
    
    # Create gene tensor
    gene = GeneTensor(length=80, context_dim=8)
    gene.from_sequence("ATGC" * 20)
    
    # Identify hotspot
    identifier = HotspotIdentifier()
    hotspot_result = identifier.identify_hotspots(gene, top_k=3)
    delta_g = hotspot_result['delta_g']
    hotspot_pos = hotspot_result['hotspots'][0][0]
    hotspot_tensor = delta_g[:, hotspot_pos, :]
    
    # Create molecule
    molecule = GeneticsMoleculeTensor(num_atoms=18, feature_dim=8, conformation_dim=3)
    np.random.seed(42)
    molecule.tensor = jnp.array(
        np.random.randn(18, 8, 3).astype(np.float32) * 0.1,
        dtype=jnp.float32
    )
    
    # Align molecule
    designer = MolecularDesigner()
    aligned_molecule = designer.align_molecule(molecule, hotspot_tensor)
    
    print(f"Original molecule norm: {molecule.norm():.4f}")
    print(f"Aligned molecule norm: {aligned_molecule.norm():.4f}")
    
    # Compute effectiveness
    effectiveness = designer.compute_effectiveness(
        aligned_molecule,
        gene,
        hotspots=[hotspot_pos],
    )
    
    print(f"Effectiveness score: {effectiveness:.4f}")


def example_crosslinker_design():
    """Example: Design cross-linker."""
    print("\n" + "=" * 60)
    print("Example 5: Cross-Linker Design")
    print("=" * 60)
    
    # Create gene and identify hotspot
    gene = GeneTensor(length=100, context_dim=8)
    gene.from_sequence("ATGC" * 25)
    
    identifier = HotspotIdentifier()
    hotspot_result = identifier.identify_hotspots(gene, top_k=5)
    delta_g = hotspot_result['delta_g']
    hotspot_pos = hotspot_result['hotspots'][0][0]
    hotspot_tensor = delta_g[:, hotspot_pos, :]
    
    # Create base molecule
    molecule = GeneticsMoleculeTensor(num_atoms=20, feature_dim=8, conformation_dim=3)
    np.random.seed(42)
    molecule.tensor = jnp.array(
        np.random.randn(20, 8, 3).astype(np.float32) * 0.1,
        dtype=jnp.float32
    )
    
    # Design cross-linker
    crosslinker_designer = CrossLinkerDesigner()
    crosslinker = crosslinker_designer.design_crosslinker(molecule, hotspot_tensor)
    
    print(f"Base molecule norm: {molecule.norm():.4f}")
    print(f"Cross-linker norm: {crosslinker.norm():.4f}")
    print(f"Cross-linker designed for hotspot at position {hotspot_pos}")


def example_isotope_targeting():
    """Example: Isotope targeting with decay time prediction."""
    print("\n" + "=" * 60)
    print("Example 6: Isotope Targeting")
    print("=" * 60)
    
    # Create gene and identify hotspot
    gene = GeneTensor(length=120, context_dim=8)
    gene.from_sequence("ATGC" * 30)
    
    identifier = HotspotIdentifier()
    hotspot_result = identifier.identify_hotspots(gene, top_k=5)
    delta_g = hotspot_result['delta_g']
    hotspot_pos = hotspot_result['hotspots'][0][0]
    hotspot_tensor = delta_g[:, hotspot_pos, :]
    
    # Create molecule
    molecule = GeneticsMoleculeTensor(num_atoms=16, feature_dim=8, conformation_dim=3)
    np.random.seed(42)
    molecule.tensor = jnp.array(
        np.random.randn(16, 8, 3).astype(np.float32) * 0.1,
        dtype=jnp.float32
    )
    
    # Predict decay time
    isotope_designer = IsotopeDesigner()
    decay_time = isotope_designer.predict_decay_time(gene, hotspot_tensor, molecule)
    
    print(f"Predicted decay time: {decay_time:.2f} (arbitrary units)")
    
    # Align reactivity
    aligned_molecule = isotope_designer.align_reactivity(molecule, decay_time)
    
    print(f"Original molecule norm: {molecule.norm():.4f}")
    print(f"Aligned molecule norm: {aligned_molecule.norm():.4f}")


def example_optimization_pipeline():
    """Example: Complete optimization pipeline."""
    print("\n" + "=" * 60)
    print("Example 7: Complete Optimization Pipeline")
    print("=" * 60)
    
    # Create gene tensor
    gene = GeneTensor(length=200, context_dim=8, environment_dim=4)
    gene.from_sequence("ATGC" * 50)
    
    # Create initial molecule
    initial_molecule = GeneticsMoleculeTensor(num_atoms=25, feature_dim=8, conformation_dim=3)
    np.random.seed(42)
    initial_molecule.tensor = jnp.array(
        np.random.randn(25, 8, 3).astype(np.float32) * 0.1,
        dtype=jnp.float32
    )
    
    # Run optimization pipeline
    pipeline = MolecularOptimizationPipeline()
    
    result = pipeline.optimize(
        gene_tensor=gene,
        initial_molecule=initial_molecule,
        top_k=10,
        max_iterations=20,
        strategy="binding",
    )
    
    print("Optimization Results:")
    print(f"  Effectiveness: {result['effectiveness']:.6f}")
    print(f"  Number of hotspots: {len(result['hotspots'])}")
    print(f"  Top 3 hotspots:")
    for i, (pos, score) in enumerate(result['hotspots'][:3]):
        print(f"    {i+1}. Position {pos}: score = {score:.4f}")
    print(f"  Binding scores: {[f'{s:.4f}' for s in result['binding_scores'][:3]]}")
    print(f"  Strategy: {result['strategy']}")
    print(f"  Initial molecule norm: {result['optimization_history']['initial_molecule_norm']:.4f}")
    print(f"  Optimized molecule norm: {result['optimization_history']['optimized_molecule_norm']:.4f}")


def example_isotope_pipeline():
    """Example: Optimization pipeline with isotope strategy."""
    print("\n" + "=" * 60)
    print("Example 8: Isotope Strategy Pipeline")
    print("=" * 60)
    
    # Create gene tensor
    gene = GeneTensor(length=150, context_dim=8)
    gene.from_sequence("ATGC" * 37)
    
    # Run optimization with isotope strategy
    pipeline = MolecularOptimizationPipeline()
    
    result = pipeline.optimize(
        gene_tensor=gene,
        initial_molecule=None,  # Will create default
        top_k=8,
        max_iterations=15,
        strategy="isotope",
    )
    
    print("Isotope Strategy Results:")
    print(f"  Effectiveness: {result['effectiveness']:.6f}")
    print(f"  Decay time: {result['decay_time']:.2f} (arbitrary units)" if result['decay_time'] else "  Decay time: N/A")
    print(f"  Number of hotspots: {len(result['hotspots'])}")


if __name__ == "__main__":
    print("Genetics Module Molecular Design Examples")
    print("=" * 60)
    
    try:
        example_hotspot_identification()
        example_molecule_tensor()
        example_binding_score()
        example_molecular_alignment()
        example_crosslinker_design()
        example_isotope_targeting()
        example_optimization_pipeline()
        example_isotope_pipeline()
        
        print("\n" + "=" * 60)
        print("All examples completed!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()

