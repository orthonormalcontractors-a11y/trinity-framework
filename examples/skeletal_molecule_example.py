#!/usr/bin/env python3
"""
Example: Skeletal molecule generation for DNA counteraction.

Demonstrates generating skeletal molecules that target specific DNA regions
using OTR mathematics.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax.numpy as jnp
import numpy as np

from trinity.genetics.gene_tensors import GeneTensor
from trinity.molecular.skeletal_generator import SkeletalMoleculeGenerator, SkeletalDesignPipeline


def example_minimal_binder():
    """Example: Generate minimal binding unit."""
    print("=" * 60)
    print("Example 1: Minimal Binding Unit")
    print("=" * 60)
    
    # Create target DNA
    gene = GeneTensor(length=100, context_dim=8)
    gene.from_sequence("ATGCATGC" * 12)
    
    # Generate minimal binder
    generator = SkeletalMoleculeGenerator()
    molecule = generator.generate_skeletal_molecule(
        target_dna=gene,
        skeletal_type="minimal_binder",
        num_atoms=6,
    )
    
    print(f"Generated minimal binder:")
    print(f"  Atoms: {molecule.num_atoms}")
    print(f"  Features: {molecule.num_features}")
    print(f"  Norm: {molecule.norm():.4f}")


def example_scaffold_generation():
    """Example: Generate molecular scaffold."""
    print("\n" + "=" * 60)
    print("Example 2: Molecular Scaffold")
    print("=" * 60)
    
    # Create target DNA
    gene = GeneTensor(length=150, context_dim=8)
    gene.from_sequence("ATGC" * 37)
    
    # Generate scaffold
    generator = SkeletalMoleculeGenerator()
    molecule = generator.generate_skeletal_molecule(
        target_dna=gene,
        skeletal_type="scaffold",
    )
    
    print(f"Generated scaffold:")
    print(f"  Atoms: {molecule.num_atoms}")
    print(f"  Type: scaffold")
    print(f"  Norm: {molecule.norm():.4f}")


def example_chain_structure():
    """Example: Generate chain structure."""
    print("\n" + "=" * 60)
    print("Example 3: Chain Structure")
    print("=" * 60)
    
    # Create target DNA
    gene = GeneTensor(length=200, context_dim=8)
    gene.from_sequence("ATGC" * 50)
    
    # Generate chain
    generator = SkeletalMoleculeGenerator()
    molecule = generator.generate_skeletal_molecule(
        target_dna=gene,
        skeletal_type="chain",
        num_atoms=10,
    )
    
    print(f"Generated chain:")
    print(f"  Atoms: {molecule.num_atoms}")
    print(f"  Type: chain")
    print(f"  Norm: {molecule.norm():.4f}")


def example_ring_structure():
    """Example: Generate ring structure."""
    print("\n" + "=" * 60)
    print("Example 4: Ring Structure")
    print("=" * 60)
    
    # Create target DNA
    gene = GeneTensor(length=180, context_dim=8)
    gene.from_sequence("ATGC" * 45)
    
    # Generate ring
    generator = SkeletalMoleculeGenerator()
    molecule = generator.generate_skeletal_molecule(
        target_dna=gene,
        skeletal_type="ring",
        num_atoms=8,
    )
    
    print(f"Generated ring:")
    print(f"  Atoms: {molecule.num_atoms}")
    print(f"  Type: ring")
    print(f"  Norm: {molecule.norm():.4f}")


def example_counteraction_molecule():
    """Example: Generate counteraction molecule."""
    print("\n" + "=" * 60)
    print("Example 5: Counteraction Molecule")
    print("=" * 60)
    
    # Create target DNA
    gene = GeneTensor(length=250, context_dim=8)
    gene.from_sequence("ATGC" * 62)
    
    # Generate counteraction molecule
    generator = SkeletalMoleculeGenerator()
    result = generator.generate_counteraction_molecule(
        target_dna=gene,
        target_sequence=None,  # Use OTR hotspots
        counteraction_type="neutralize",
    )
    
    print(f"Generated counteraction molecule:")
    print(f"  Type: {result['counteraction_type']}")
    print(f"  Target locus: {result['target_region']['locus_index']}")
    print(f"  Binding score: {result['binding_score']:.4f}")
    print(f"  Effectiveness: {result['effectiveness']:.4f}")


def example_targeted_sequence():
    """Example: Target specific DNA sequence."""
    print("\n" + "=" * 60)
    print("Example 6: Target Specific Sequence")
    print("=" * 60)
    
    # Create target DNA with specific sequence
    target_seq = "ATGCATGC"
    gene = GeneTensor(length=100, context_dim=8)
    gene.from_sequence("ATGCATGC" + "T" * 92)  # Put target at start
    
    # Generate counteraction for specific sequence
    generator = SkeletalMoleculeGenerator()
    result = generator.generate_counteraction_molecule(
        target_dna=gene,
        target_sequence=target_seq,
        counteraction_type="bind",
    )
    
    print(f"Targeted sequence: {target_seq}")
    print(f"  Counteraction type: {result['counteraction_type']}")
    print(f"  Binding score: {result['binding_score']:.4f}")
    print(f"  Effectiveness: {result['effectiveness']:.4f}")


def example_design_pipeline():
    """Example: Complete design pipeline."""
    print("\n" + "=" * 60)
    print("Example 7: Complete Design Pipeline")
    print("=" * 60)
    
    # Create target DNA
    gene = GeneTensor(length=300, context_dim=8)
    gene.from_sequence("ATGC" * 75)
    
    # Run design pipeline
    pipeline = SkeletalDesignPipeline()
    designs = pipeline.design_counteraction(
        target_dna=gene,
        counteraction_type="neutralize",
        num_variants=5,
    )
    
    print(f"Generated {len(designs)} counteraction designs:")
    for i, design in enumerate(designs[:3]):  # Show top 3
        print(f"\n  Design {i+1}:")
        print(f"    Effectiveness: {design['effectiveness']:.4f}")
        print(f"    Binding score: {design['binding_score']:.4f}")
        print(f"    Atoms: {design['molecule'].num_atoms}")


if __name__ == "__main__":
    print("Skeletal Molecule Generation Examples")
    print("=" * 60)
    
    try:
        example_minimal_binder()
        example_scaffold_generation()
        example_chain_structure()
        example_ring_structure()
        example_counteraction_molecule()
        example_targeted_sequence()
        example_design_pipeline()
        
        print("\n" + "=" * 60)
        print("All examples completed!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()

