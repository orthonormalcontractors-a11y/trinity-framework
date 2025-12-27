#!/usr/bin/env python3
"""
Example: Molecular design using OTR framework.

Demonstrates the complete pipeline for designing therapeutic molecules.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax.numpy as jnp
import numpy as np

from trinity.genetics.gene_tensors import GeneTensor
from trinity.molecular.optimization_pipeline import MolecularDesignPipeline
from trinity.molecular.mutation_hotspots import MutationHotspotDetector
from trinity.molecular.therapeutic_strategies import StrategySelector


def example_mutation_hotspot_detection():
    """Example: Detect mutation hotspots."""
    print("=" * 60)
    print("Example 1: Mutation Hotspot Detection")
    print("=" * 60)
    
    # Create gene tensor
    gene = GeneTensor(length=100, context_dim=8)
    gene.from_sequence("ATGCATGC" * 12)  # Simplified
    
    # Detect hotspots
    detector = MutationHotspotDetector()
    delta_g = detector.detect(gene, generation=1)
    
    # Get scores
    scores = detector.get_hotspot_scores(gene, generation=1)
    
    print(f"Gene length: {gene.length}")
    print(f"Mutation tensor shape: {delta_g.shape}")
    print(f"Hotspot scores shape: {scores.shape}")
    print(f"Top 5 hotspot scores: {sorted(scores, reverse=True)[:5]}")


def example_molecular_design():
    """Example: Design therapeutic molecule."""
    print("\n" + "=" * 60)
    print("Example 2: Molecular Design")
    print("=" * 60)
    
    # Create gene tensor
    gene = GeneTensor(length=200, context_dim=8)
    gene.from_sequence("ATGC" * 50)
    
    # Initialize pipeline
    pipeline = MolecularDesignPipeline()
    
    # Design therapeutic
    result = pipeline.design_therapeutic(
        gene_tensor=gene,
        strategy="auto",
        top_k_hotspots=5,
        urgency="medium",
    )
    
    print(f"Strategy: {result['strategy']}")
    print(f"Number of targets: {len(result['targets'])}")
    print(f"Effectiveness: {result['effectiveness']['effectiveness']:.4f}")
    print(f"Safety score: {result['safety']['safety_score']:.4f}")
    print(f"Optimal timing: {result['timing']['optimal_timing']:.2f} hours")


def example_cross_linker_design():
    """Example: Design cross-linker."""
    print("\n" + "=" * 60)
    print("Example 3: Cross-Linker Design")
    print("=" * 60)
    
    from trinity.molecular.therapeutic_strategies import CrossLinkerDesigner
    from trinity.molecular.mutation_hotspots import MutationHotspotDetector
    
    # Create gene and detect hotspot
    gene = GeneTensor(length=150, context_dim=8)
    gene.from_sequence("ATGC" * 37)
    
    detector = MutationHotspotDetector()
    delta_g = detector.detect(gene)
    
    # Design cross-linker
    designer = CrossLinkerDesigner()
    result = designer.design_cross_linker(delta_g, num_atoms=25)
    
    print(f"Cross-linker designed")
    print(f"Effectiveness: {result['effectiveness']['effectiveness']:.4f}")
    print(f"Reactivity: {result['reactivity'][:5]}...")


def example_isotope_carrier_design():
    """Example: Design isotope carrier."""
    print("\n" + "=" * 60)
    print("Example 4: Isotope Carrier Design")
    print("=" * 60)
    
    from trinity.molecular.therapeutic_strategies import IsotopeCarrierDesigner
    from trinity.molecular.mutation_hotspots import MutationHotspotDetector
    
    # Create gene and detect hotspot
    gene = GeneTensor(length=180, context_dim=8)
    gene.from_sequence("ATGC" * 45)
    
    detector = MutationHotspotDetector()
    delta_g = detector.detect(gene)
    
    # Design isotope carrier
    designer = IsotopeCarrierDesigner()
    result = designer.design_isotope_carrier(
        delta_g,
        isotope_type="I-131",
        num_atoms=18
    )
    
    print(f"Isotope carrier designed")
    print(f"Isotope type: {result['isotope_type']}")
    print(f"Half-life: {result['half_life']:.2f} hours")
    print(f"Optimal timing: {result['optimal_timing']:.2f} hours")
    print(f"Effectiveness: {result['effectiveness']['effectiveness']:.4f}")


def example_complete_pipeline():
    """Example: Complete pipeline."""
    print("\n" + "=" * 60)
    print("Example 5: Complete Pipeline")
    print("=" * 60)
    
    # Create gene tensor
    gene = GeneTensor(length=500, context_dim=8)
    gene.from_sequence("ATGC" * 125)
    
    # Initialize pipeline
    pipeline = MolecularDesignPipeline(use_block_diagonal=True)
    
    # Run complete pipeline
    result = pipeline.design_therapeutic(
        gene_tensor=gene,
        strategy="auto",
        top_k_hotspots=10,
        urgency="high",
    )
    
    print("Pipeline Results:")
    print(f"  Strategy: {result['strategy']}")
    print(f"  Targets found: {len(result['targets'])}")
    print(f"  Effectiveness: {result['effectiveness']['effectiveness']:.6f}")
    print(f"  Weighted binding score: {result['effectiveness']['weighted_binding_score']:.4f}")
    print(f"  Safety score: {result['safety']['safety_score']:.4f}")
    print(f"  Selectivity: {result['safety']['selectivity']:.4f}")
    print(f"  Optimal timing: {result['timing']['optimal_timing']:.2f} hours")
    
    if result['strategy'] == "isotope_decay":
        print(f"  Decay timing: {result['timing'].get('decay_timing', 'N/A')}")


if __name__ == "__main__":
    print("Molecular Design Examples")
    print("=" * 60)
    
    try:
        example_mutation_hotspot_detection()
        example_molecular_design()
        example_cross_linker_design()
        example_isotope_carrier_design()
        example_complete_pipeline()
        
        print("\n" + "=" * 60)
        print("All examples completed!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()

